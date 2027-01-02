#!/usr/bin/env python3
"""Profile a real HuggingFace Qwen3 + PEFT LoRA + ``patch_hf`` training step on Aurora HIP.

Demonstrates ``torch_aurora.profiler`` (Vulkan hardware GPU timestamps with zero
mid-step synchronization):

1. Builds an unmodified HuggingFace ``Qwen3ForCausalLM`` wrapped in ``peft``
   LoRA and accelerated with ``aurora_training.patch_hf(model)``.
2. Runs warmup steps, then profiles a full ``forward`` + ``backward`` +
   ``optimizer`` step using ``torch_aurora.profiler.profile`` and
   ``torch_aurora.profiler.record_function``.
3. Prints the top-20 GPU-time op summary table, wall time vs GPU busy time (%),
   peak VRAM, and per-scope breakdown.
4. Exports a Perfetto / Chrome Trace JSON file (``--trace``) and validates it
   programmatically (metadata, CPU/GPU slices, non-zero hardware GPU timestamps
   across both forward & backward scopes, matched CPU->GPU flow arrows, and
   VRAM counter samples).
5. Measures end-to-end profiler overhead vs unprofiled training steps (interleaved).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import time
from typing import Any

import torch
import torch.nn as nn

import torch_aurora  # type: ignore[import-not-found]
import torch_aurora.profiler  # noqa: F401  # ensure submodule attribute is bound


@dataclass(frozen=True)
class ModelPreset:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab_size: int
    seq_len: int
    batch_size: int

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


PRESETS: dict[str, ModelPreset] = {
    "tiny": ModelPreset(
        name="tiny",
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=768,
        vocab_size=2048,
        seq_len=128,
        batch_size=4,
    ),
    "125m": ModelPreset(
        name="125m",
        n_layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        vocab_size=32000,
        seq_len=512,
        batch_size=2,
    ),
    "1b": ModelPreset(
        name="1b",
        n_layers=22,
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        d_ff=5632,
        vocab_size=32000,
        seq_len=512,
        batch_size=1,
    ),
}

DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

LORA_TARGETS: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def build_qwen3_lora(
    preset: ModelPreset,
    dtype_name: str,
    lora_rank: int,
    lora_alpha: float,
    use_patch_hf: bool,
    seq_len: int,
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build a real HuggingFace ``Qwen3ForCausalLM`` + ``peft`` LoRA model."""
    import peft
    from peft import LoraConfig, get_peft_model
    import transformers
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    base_dtype = DTYPE_MAP[dtype_name]

    cfg = Qwen3Config(
        vocab_size=preset.vocab_size,
        hidden_size=preset.d_model,
        intermediate_size=preset.d_ff,
        num_hidden_layers=preset.n_layers,
        num_attention_heads=preset.n_heads,
        num_key_value_heads=preset.n_kv_heads,
        head_dim=preset.head_dim,
        max_position_embeddings=max(seq_len, preset.seq_len),
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
        use_cache=False,
        attn_implementation="sdpa",
    )
    model: nn.Module = Qwen3ForCausalLM(cfg)
    if base_dtype != torch.float32:
        model = model.to(dtype=base_dtype)
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    # Keep trainable LoRA weights in FP32 master precision for AdamW stability.
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

    patch_summary: dict[str, Any] = {}
    if use_patch_hf:
        import aurora_training

        patch_summary = aurora_training.patch_hf(model)

    model = model.to("aurora")
    model.train()

    meta = {
        "transformers_version": getattr(transformers, "__version__", "unknown"),
        "peft_version": getattr(peft, "__version__", "unknown"),
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "patch_hf": patch_summary,
    }
    return model, meta


def make_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long)
    return ids.to(device=device)


def run_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    dtype_name: str,
    *,
    with_scopes: bool = True,
) -> torch.Tensor:
    """Execute one full forward + backward + optimizer training step."""
    autocast_ctx = (
        nullcontext()
        if dtype_name == "fp32"
        else torch.amp.autocast("aurora", dtype=DTYPE_MAP[dtype_name], enabled=True)
    )
    scope_fwd = torch_aurora.profiler.record_function("forward") if with_scopes else nullcontext()
    scope_bwd = torch_aurora.profiler.record_function("backward") if with_scopes else nullcontext()
    scope_opt = torch_aurora.profiler.record_function("optimizer") if with_scopes else nullcontext()

    optimizer.zero_grad(set_to_none=True)
    with scope_fwd:
        with autocast_ctx:
            out = model(input_ids=input_ids, labels=input_ids)
            loss = out.loss
    with scope_bwd:
        loss.backward()
    with scope_opt:
        optimizer.step()
    return loss


def validate_chrome_trace(trace_path: Path) -> dict[str, Any]:
    """Programmatically validate a Perfetto / Chrome Trace JSON file."""
    if not trace_path.is_file():
        raise AssertionError(f"Trace file does not exist: {trace_path}")

    with trace_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    assert isinstance(data, dict), "Top-level trace JSON must be an object"
    assert "traceEvents" in data and isinstance(data["traceEvents"], list), "Missing traceEvents list"
    assert data.get("displayTimeUnit") == "ms", f"Unexpected displayTimeUnit: {data.get('displayTimeUnit')}"
    assert isinstance(data.get("metadata"), dict), "Missing metadata dict"

    events = data["traceEvents"]
    assert len(events) > 0, "traceEvents must be non-empty"

    meta_events = [e for e in events if e.get("ph") == "M"]
    cpu_ops = [e for e in events if e.get("ph") == "X" and e.get("cat") == "cpu_op"]
    gpu_ops = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]
    scopes = [e for e in events if e.get("ph") == "X" and e.get("cat") == "user_annotation"]
    flow_starts = [e for e in events if e.get("ph") == "s"]
    flow_ends = [e for e in events if e.get("ph") == "f"]
    mem_counters = [e for e in events if e.get("ph") == "C" and e.get("name") == "Aurora GPU Memory"]

    # Check required process/thread metadata names
    thread_names = {
        e["args"]["name"]
        for e in meta_events
        if e.get("name") == "thread_name" and isinstance(e.get("args"), dict)
    }
    for req_name in ("CPU (Python/ATen)", "GPU (Aurora Vulkan Stream)", "User Scopes"):
        assert req_name in thread_names, f"Missing required thread metadata: {req_name!r}"

    # Check user scopes
    scope_names = [s.get("name") for s in scopes]
    for req_scope in ("forward", "backward", "optimizer"):
        assert req_scope in scope_names, f"Missing user scope {req_scope!r}; found {scope_names}"

    # Check hardware GPU timestamps > 0 across BOTH forward and backward!
    assert len(cpu_ops) > 0, "Expected non-empty CPU ops"
    assert len(gpu_ops) > 0, "Expected non-empty GPU hardware-timed ops"
    positive_gpu_ops = [e for e in gpu_ops if float(e.get("dur", 0.0)) > 0.0]
    assert len(positive_gpu_ops) > 0, "Expected GPU ops with positive hardware duration > 0"

    fwd_gpu_ops = [
        e for e in positive_gpu_ops
        if str(e.get("args", {}).get("scope", "")).startswith("forward")
    ]
    bwd_gpu_ops = [
        e for e in positive_gpu_ops
        if str(e.get("args", {}).get("scope", "")).startswith("backward")
    ]
    opt_gpu_ops = [
        e for e in positive_gpu_ops
        if str(e.get("args", {}).get("scope", "")).startswith("optimizer")
    ]
    assert len(fwd_gpu_ops) > 0, "Expected positive-duration GPU kernels in 'forward' scope!"
    assert len(bwd_gpu_ops) > 0, "Expected positive-duration GPU kernels in 'backward' scope!"

    # Check all GPU timestamps are non-negative and finite
    for e in gpu_ops:
        ts = float(e["ts"])
        dur = float(e["dur"])
        assert ts >= 0.0 and dur >= 0.0, f"Invalid GPU event timing: {e}"

    # Check CPU->GPU flow arrow pairing
    assert len(flow_starts) == len(gpu_ops), (
        f"Flow start count ({len(flow_starts)}) != GPU op count ({len(gpu_ops)})"
    )
    assert len(flow_ends) == len(gpu_ops), (
        f"Flow end count ({len(flow_ends)}) != GPU op count ({len(gpu_ops)})"
    )
    start_ids = {e["id"] for e in flow_starts}
    end_ids = {e["id"] for e in flow_ends}
    assert start_ids == end_ids and len(start_ids) == len(gpu_ops), "Mismatched CPU->GPU flow IDs"

    # Check memory counter events
    assert len(mem_counters) >= 2, f"Expected >=2 memory counter samples, got {len(mem_counters)}"
    for mc in mem_counters:
        args = mc.get("args", {})
        assert "Allocated (MiB)" in args and "Reserved (MiB)" in args, (
            f"Malformed memory counter event: {mc}"
        )

    return {
        "file_size_kb": trace_path.stat().st_size / 1024.0,
        "total_trace_events": len(events),
        "cpu_ops": len(cpu_ops),
        "gpu_ops": len(gpu_ops),
        "positive_gpu_ops": len(positive_gpu_ops),
        "forward_gpu_ops": len(fwd_gpu_ops),
        "backward_gpu_ops": len(bwd_gpu_ops),
        "optimizer_gpu_ops": len(opt_gpu_ops),
        "flow_pairs": len(start_ids),
        "memory_counters": len(mem_counters),
        "scopes": scope_names,
    }


def verify_schedule_workflow(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    dtype_name: str,
) -> dict[str, Any]:
    """Verify ``schedule(wait=1, warmup=1, active=1)`` + ``prof.step()`` ergonomics."""
    captured: list[dict[str, Any]] = []

    def _on_ready(p: torch_aurora.profiler.AuroraProfiler) -> None:
        captured.append(p.summary())

    sched = torch_aurora.profiler.schedule(wait=1, warmup=1, active=1, repeat=1)
    with torch_aurora.profiler.profile(
        record_shapes=True,
        profile_memory=True,
        with_gpu_timestamps=True,
        schedule=sched,
        on_trace_ready=_on_ready,
    ) as prof:
        for _ in range(3):
            run_train_step(model, optimizer, input_ids, dtype_name, with_scopes=True)
            prof.step()

    assert len(captured) == 1, f"Expected 1 schedule capture, got {len(captured)}"
    assert captured[0]["gpu_ops"] > 0, "Scheduled profiler window captured 0 GPU ops"
    return captured[0]


def measure_overhead(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    input_ids: torch.Tensor,
    dtype_name: str,
    iters: int,
    with_flops: bool,
) -> dict[str, float]:
    """Interleaved A/B timing of unprofiled vs profiled training steps."""
    unprofiled_ms: list[float] = []
    profiled_ms: list[float] = []

    for i in range(iters):
        # Unprofiled step
        torch.aurora.synchronize()
        t0 = time.perf_counter()
        run_train_step(model, optimizer, input_ids, dtype_name, with_scopes=False)
        torch.aurora.synchronize()
        unprofiled_ms.append((time.perf_counter() - t0) * 1000.0)

        # Profiled step (including profiler enter/exit sync + timestamp readback)
        torch.aurora.synchronize()
        t1 = time.perf_counter()
        with torch_aurora.profiler.profile(
            record_shapes=True,
            profile_memory=True,
            with_gpu_timestamps=True,
            with_flops=with_flops,
        ):
            run_train_step(model, optimizer, input_ids, dtype_name, with_scopes=True)
        profiled_ms.append((time.perf_counter() - t1) * 1000.0)

    med_unprof = statistics.median(unprofiled_ms)
    med_prof = statistics.median(profiled_ms)
    overhead_ms = med_prof - med_unprof
    overhead_pct = (100.0 * overhead_ms / med_unprof) if med_unprof > 0.0 else 0.0
    return {
        "iters": float(iters),
        "unprofiled_median_ms": med_unprof,
        "profiled_median_ms": med_prof,
        "overhead_ms": overhead_ms,
        "overhead_pct": overhead_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile a HuggingFace Qwen3 + PEFT LoRA training step on Aurora HIP."
    )
    parser.add_argument("--size", choices=sorted(PRESETS), default="125m")
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP), default="bf16")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--bench-steps", type=int, default=5)
    parser.add_argument("--strict", action="store_true", help="Fail on any Aurora CPU fallback")
    parser.add_argument("--trace", type=str, default="/tmp/aurora_qwen3_profile.json")
    parser.add_argument("--row-limit", type=int, default=20)
    parser.add_argument("--with-flops", action="store_true")
    parser.add_argument("--group-by-input-shape", action="store_true")
    parser.add_argument("--no-patch-hf", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.aurora.is_available():
        raise RuntimeError("No Aurora HIP device available.")

    if args.strict:
        torch.aurora.strict_mode(True)

    preset = PRESETS[args.size]
    batch_size = args.batch_size or preset.batch_size
    seq_len = args.seq_len or preset.seq_len

    print(f"Device: {torch.aurora.get_device_name()} (strict={args.strict})")
    model, meta = build_qwen3_lora(
        preset=preset,
        dtype_name=args.dtype,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        use_patch_hf=not args.no_patch_hf,
        seq_len=seq_len,
        seed=args.seed,
    )
    print(
        f"Model: Qwen3-{preset.name} + PEFT LoRA (r={args.lora_rank}, dtype={args.dtype}, "
        f"B={batch_size}, S={seq_len}) | params={meta['total_params']:,} "
        f"(trainable={meta['trainable_params']:,})"
    )
    if meta["patch_hf"]:
        print(f"patch_hf: {meta['patch_hf']}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=0.01,
    )
    input_ids = make_batch(batch_size, seq_len, preset.vocab_size, args.seed, torch.device("aurora"))

    # Warmup steps (compile pipelines, populate caching allocator)
    for _ in range(args.warmup_steps):
        run_train_step(model, optimizer, input_ids, args.dtype, with_scopes=False)
    torch.aurora.synchronize()
    torch.aurora.reset_peak_memory_stats()

    fallbacks_before = torch.aurora.cpu_fallback_count()

    # Profile one complete training step with ZERO mid-step sync
    with torch_aurora.profiler.profile(
        record_shapes=True,
        profile_memory=True,
        with_gpu_timestamps=True,
        with_flops=args.with_flops,
    ) as prof:
        loss = run_train_step(model, optimizer, input_ids, args.dtype, with_scopes=True)

    fallbacks_after = torch.aurora.cpu_fallback_count()
    step_fallbacks = fallbacks_after - fallbacks_before

    print(f"\nLoss: {float(loss.detach().cpu()):.4f} | CPU fallbacks: {step_fallbacks}")
    if args.strict:
        assert step_fallbacks == 0, f"Expected 0 CPU fallbacks in --strict mode, got {step_fallbacks}"

    # Print Top-N GPU-time op table
    print("\n" + prof.key_averages(group_by_input_shape=args.group_by_input_shape).table(
        sort_by="gpu_time_total",
        row_limit=args.row_limit,
        header=f"Aurora GPU Profiler — Qwen3-{preset.name} LoRA ({args.dtype}, B={batch_size}, S={seq_len})",
    ))

    # Print summary & per-scope breakdown
    summary = prof.summary()
    print(
        f"\nSummary: wall={summary['wall_time_ms']:.3f} ms | "
        f"gpu_busy={summary['gpu_busy_ms']:.3f} ms ({summary['gpu_utilization_pct']:.1f}%) | "
        f"peak_vram={summary['peak_memory_allocated_mib']:.1f} MiB alloc / "
        f"{summary['peak_memory_reserved_mib']:.1f} MiB res | "
        f"ops={summary['total_ops']} (gpu={summary['gpu_ops']}, view={summary['view_ops']}, "
        f"alloc={summary['alloc_ops']})"
    )
    print("Scopes:")
    for sc in summary["scopes"]:
        print(
            f"  - {sc['name']:<12s}  cpu={sc['cpu_time_ms']:8.3f} ms  "
            f"gpu={sc['gpu_time_ms']:8.3f} ms  ops={sc['op_count']}"
        )

    # Export and programmatically validate Perfetto / Chrome Trace JSON
    trace_path = prof.export_chrome_trace(args.trace)
    val = validate_chrome_trace(trace_path)
    print(
        f"\nTrace validated: {trace_path} ({val['file_size_kb']:.1f} KiB)\n"
        f"  traceEvents={val['total_trace_events']} | cpu_ops={val['cpu_ops']} | "
        f"gpu_ops={val['gpu_ops']} (positive={val['positive_gpu_ops']}: "
        f"fwd={val['forward_gpu_ops']}, bwd={val['backward_gpu_ops']}, opt={val['optimizer_gpu_ops']}) | "
        f"flow_pairs={val['flow_pairs']} | mem_counters={val['memory_counters']}"
    )

    # Verify schedule(wait=1, warmup=1, active=1) + prof.step()
    sched_summary = verify_schedule_workflow(model, optimizer, input_ids, args.dtype)
    print(
        f"Schedule check (wait=1, warmup=1, active=1): PASS "
        f"(gpu_ops={sched_summary['gpu_ops']}, gpu_busy={sched_summary['gpu_busy_ms']:.3f} ms, "
        f"fallbacks={sched_summary['cpu_fallbacks']})"
    )

    # Measure interleaved profiler overhead vs unprofiled training steps
    overhead = measure_overhead(
        model, optimizer, input_ids, args.dtype, iters=args.bench_steps, with_flops=args.with_flops
    )
    print(
        f"\nProfiler overhead (median of {int(overhead['iters'])} interleaved steps): "
        f"unprofiled={overhead['unprofiled_median_ms']:.3f} ms, "
        f"profiled={overhead['profiled_median_ms']:.3f} ms, "
        f"delta={overhead['overhead_ms']:+.3f} ms ({overhead['overhead_pct']:+.2f}%)"
    )

    if args.strict:
        total_fb = torch.aurora.cpu_fallback_count()
        assert total_fb == 0, f"Total CPU fallbacks must be 0 in --strict mode, got {total_fb}"
        print("STRICT CHECK PASSED: 0 CPU fallbacks across entire run.")


if __name__ == "__main__":
    main()
