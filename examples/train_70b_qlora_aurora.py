#!/usr/bin/env python3
"""End-to-end 70B-parameter QLoRA fine-tuning & benchmark on Aurora HIP.

Demonstrates drop-in 4-bit NF4 / INT4 QLoRA training of unmodified HuggingFace
``transformers`` models (``LlamaForCausalLM`` / ``Qwen3ForCausalLM``) backed by
``libaurora_qlora`` (``QloraLinear``), ``torch_aurora.patch_hf`` (fused
RMSNorm, RoPE, SwiGLU, and chunked cross-entropy), and ``AdamW8bit`` on
``device="aurora"`` with **zero CPU fallbacks** and **zero steady-state
``hipMalloc``s**.

Uses ``with torch.device("meta"): ...`` plus streaming layer-by-layer NF4
materialization (``quantize_model_qlora(..., from_meta_init=True)``) so a full
70.5B ``Llama-3-70B`` model initializes in ~40 GiB instead of 140+ GiB, fitting
comfortably on a single 128 GB Apple M5 Max.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import resource
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# QLoRA model presets (tiny -> 7B/8B -> 32B -> 70B)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QloraPreset:
    name: str
    default_arch: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab_size: int
    seq_len: int
    rope_theta: float = 500_000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = False
    default_batch_size: int = 1

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


QLORA_PRESETS: dict[str, QloraPreset] = {
    "tiny-qlora": QloraPreset(
        name="tiny-qlora",
        default_arch="llama",
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=768,
        vocab_size=4096,
        seq_len=128,
        rope_theta=500_000.0,
        rms_norm_eps=1e-5,
        tie_embeddings=False,
        default_batch_size=4,
    ),
    "7b-qlora": QloraPreset(
        name="7b-qlora",
        default_arch="llama",
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        d_ff=14336,
        vocab_size=128256,
        seq_len=1024,
        rope_theta=500_000.0,
        rms_norm_eps=1e-5,
        tie_embeddings=False,
        default_batch_size=1,
    ),
    "32b-qlora": QloraPreset(
        name="32b-qlora",
        default_arch="qwen3",
        n_layers=64,
        d_model=5120,
        n_heads=40,
        n_kv_heads=8,
        d_ff=25600,
        vocab_size=151936,
        seq_len=1024,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=False,
        default_batch_size=1,
    ),
    "70b-qlora": QloraPreset(
        name="70b-qlora",
        default_arch="llama",
        n_layers=80,
        d_model=8192,
        n_heads=64,
        n_kv_heads=8,
        d_ff=28672,
        vocab_size=128256,
        seq_len=1024,
        rope_theta=500_000.0,
        rms_norm_eps=1e-5,
        tie_embeddings=False,
        default_batch_size=1,
    ),
}

DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


# ---------------------------------------------------------------------------
# Device & Aurora runtime telemetry helper
# ---------------------------------------------------------------------------

class DeviceRuntime:
    """Thin abstraction over ``torch.aurora`` / CPU telemetry."""

    def __init__(self, device_name: str):
        self.device_name = device_name
        self.ta_mod: Any | None = None
        if device_name == "aurora":
            try:
                import torch_aurora  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Requested --device aurora, but `torch_aurora` could not be imported. "
                    "Build & install `torch_aurora` (see docs/training-stack.md) or run "
                    "with --device cpu."
                ) from exc
            self.ta_mod = torch_aurora
            if not hasattr(torch, "aurora"):
                init_fn = getattr(torch_aurora, "init", None)
                if callable(init_fn):
                    init_fn()
        self.device = torch.device(device_name)

    def _aurora_attr(self, name: str) -> Any | None:
        torch_ns = getattr(torch, "aurora", None)
        if torch_ns is not None and hasattr(torch_ns, name):
            return getattr(torch_ns, name)
        if self.ta_mod is not None and hasattr(self.ta_mod, name):
            return getattr(self.ta_mod, name)
        return None

    def synchronize(self) -> None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("synchronize")
            if callable(fn):
                fn()

    def set_strict_mode(self, enabled: bool) -> None:
        if self.device_name != "aurora":
            return
        fn = self._aurora_attr("strict_mode")
        if not callable(fn):
            raise RuntimeError(
                "--strict requested, but torch_aurora.strict_mode is unavailable."
            )
        fn(bool(enabled))

    def empty_cache(self) -> None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("empty_cache")
            if callable(fn):
                fn()

    def reset_peak_memory_stats(self) -> None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("reset_peak_memory_stats")
            if callable(fn):
                fn()

    def cpu_fallback_count(self) -> int | None:
        if self.device_name != "aurora":
            return 0
        fn = self._aurora_attr("cpu_fallback_count")
        return int(fn()) if callable(fn) else None

    def hip_malloc_count(self) -> int | None:
        if self.device_name != "aurora":
            return None
        fn = self._aurora_attr("hip_malloc_count")
        if callable(fn):
            return int(fn())
        stats_fn = self._aurora_attr("memory_stats")
        if callable(stats_fn):
            stats = stats_fn()
            if isinstance(stats, dict) and "hip_malloc_calls" in stats:
                return int(stats["hip_malloc_calls"])
        return None

    def memory_allocated(self) -> int | None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("memory_allocated")
            return int(fn()) if callable(fn) else None
        return None

    def memory_reserved(self) -> int | None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("memory_reserved")
            return int(fn()) if callable(fn) else None
        return None

    def max_memory_allocated(self) -> int | None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("max_memory_allocated")
            return int(fn()) if callable(fn) else None
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    def autocast_context(self, dtype_name: str):
        if dtype_name == "fp32":
            return nullcontext()
        return torch.amp.autocast(
            device_type=self.device_name,
            dtype=DTYPE_MAP[dtype_name],
            enabled=True,
        )


# ---------------------------------------------------------------------------
# Streaming meta-device HuggingFace QLoRA model builder
# ---------------------------------------------------------------------------

def _build_hf_config(preset: QloraPreset, arch: str, seq_len: int, attn_impl: str):
    try:
        import transformers
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "This example requires HuggingFace `transformers`. "
            "Install with: uv pip install transformers safetensors"
        ) from exc

    max_pos = max(seq_len, preset.seq_len)
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=preset.vocab_size,
            hidden_size=preset.d_model,
            intermediate_size=preset.d_ff,
            num_hidden_layers=preset.n_layers,
            num_attention_heads=preset.n_heads,
            num_key_value_heads=preset.n_kv_heads,
            max_position_embeddings=max_pos,
            rms_norm_eps=preset.rms_norm_eps,
            rope_theta=preset.rope_theta,
            tie_word_embeddings=preset.tie_embeddings,
            use_cache=False,
            attn_implementation=attn_impl,
        )
        return cfg, LlamaForCausalLM, getattr(transformers, "__version__", "unknown")

    if arch == "qwen3":
        Qwen3Config = getattr(transformers, "Qwen3Config", None)
        Qwen3ForCausalLM = getattr(transformers, "Qwen3ForCausalLM", None)
        if Qwen3Config is None or Qwen3ForCausalLM is None:
            raise RuntimeError(
                f"Installed transformers ({transformers.__version__}) does not expose "
                "Qwen3Config / Qwen3ForCausalLM. Pass --arch llama."
            )
        cfg = Qwen3Config(
            vocab_size=preset.vocab_size,
            hidden_size=preset.d_model,
            intermediate_size=preset.d_ff,
            num_hidden_layers=preset.n_layers,
            num_attention_heads=preset.n_heads,
            num_key_value_heads=preset.n_kv_heads,
            head_dim=preset.head_dim,
            max_position_embeddings=max_pos,
            rms_norm_eps=preset.rms_norm_eps,
            rope_theta=preset.rope_theta,
            tie_word_embeddings=preset.tie_embeddings,
            use_cache=False,
            attn_implementation=attn_impl,
        )
        return cfg, Qwen3ForCausalLM, getattr(transformers, "__version__", "unknown")

    raise ValueError(f"Unsupported --arch: {arch}")


def build_qlora_model(
    preset: QloraPreset,
    arch: str,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct a HuggingFace CausalLM on ``meta`` and stream-quantize layer-by-layer to NF4/INT4."""
    from torch_aurora.qlora import (  # type: ignore[import-not-found]
        DEFAULT_QLORA_TARGET_MODULES,
        QloraLinear,
        quantize_model_qlora,
    )

    seq_len = args.seq_len or preset.seq_len
    cfg, model_cls, tf_version = _build_hf_config(preset, arch, seq_len, args.attn_impl)
    compute_dtype = DTYPE_MAP[args.dtype]

    t0 = time.perf_counter()
    with torch.device("meta"):
        model = model_cls(cfg)
    model.config.use_cache = False

    quantize_model_qlora(
        model,
        target_modules=DEFAULT_QLORA_TARGET_MODULES,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        block_size=args.block_size,
        fmt=args.qlora_format,
        compute_dtype=compute_dtype,
        lora_dtype=torch.float32,
        device=runtime.device,
        from_meta_init=True,
        init_std=0.02,
        seed=args.seed,
        freeze_base=True,
        release_temp_cache=True,
    )

    if args.grad_checkpoint:
        if hasattr(model, "activation_checkpointing_enable"):
            try:
                model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.activation_checkpointing_enable(use_reentrant=False)
        else:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    patch_summary: dict[str, Any] | None = None
    if args.patch_hf and runtime.device_name == "aurora":
        import torch_aurora  # type: ignore[import-not-found]

        patch_summary = torch_aurora.patch_hf(
            model,
            ce_chunk_size=args.ce_chunk_size,
            qlora=False,  # Already stream-quantized from meta above
        )

    runtime.synchronize()
    init_time_s = time.perf_counter() - t0

    # Measure exact quantized vs dense BF16 weight footprint.
    quant_linear_bytes = 0
    dense_bf16_linear_bytes = 0
    quant_linear_params = 0
    qlora_layers = 0
    lora_param_bytes = 0
    for mod in model.modules():
        if isinstance(mod, QloraLinear):
            qlora_layers += 1
            quant_linear_bytes += mod.quantized_weight_bytes()
            dense_bf16_linear_bytes += mod.dense_weight_bytes(torch.bfloat16)
            quant_linear_params += mod.out_features * mod.in_features
            if mod.lora_A is not None:
                lora_param_bytes += mod.lora_A.numel() * mod.lora_A.element_size()
            if mod.lora_B is not None:
                lora_param_bytes += mod.lora_B.numel() * mod.lora_B.element_size()

    seen_p: set[int] = set()
    non_qlora_base_bytes = 0
    non_qlora_base_params = 0
    trainable_params = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen_p:
            continue
        seen_p.add(pid)
        if p.requires_grad:
            trainable_params += p.numel()
        else:
            non_qlora_base_params += p.numel()
            non_qlora_base_bytes += p.numel() * p.element_size()

    total_base_params = quant_linear_params + non_qlora_base_params
    total_qlora_weight_bytes = quant_linear_bytes + non_qlora_base_bytes
    total_dense_bf16_bytes = dense_bf16_linear_bytes + non_qlora_base_params * 2

    meta: dict[str, Any] = {
        "preset": preset.name,
        "arch": getattr(model.config, "model_type", arch),
        "transformers_version": tf_version,
        "n_layers": int(model.config.num_hidden_layers),
        "d_model": int(model.config.hidden_size),
        "n_heads": int(model.config.num_attention_heads),
        "n_kv_heads": int(
            getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)
        ),
        "head_dim": int(
            getattr(
                model.config,
                "head_dim",
                model.config.hidden_size // model.config.num_attention_heads,
            )
        ),
        "d_ff": int(model.config.intermediate_size),
        "vocab_size": int(model.config.vocab_size),
        "seq_len": int(seq_len),
        "qlora_layers": qlora_layers,
        "qlora_format": args.qlora_format,
        "block_size": args.block_size,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "init_time_s": init_time_s,
        "init_peak_memory_bytes": runtime.max_memory_allocated(),
        "total_base_params": total_base_params,
        "quant_linear_params": quant_linear_params,
        "trainable_params": trainable_params,
        "quant_linear_bytes": quant_linear_bytes,
        "dense_bf16_linear_bytes": dense_bf16_linear_bytes,
        "non_qlora_base_bytes": non_qlora_base_bytes,
        "total_qlora_weight_bytes": total_qlora_weight_bytes,
        "total_dense_bf16_bytes": total_dense_bf16_bytes,
        "lora_param_bytes": lora_param_bytes,
        "linear_compression_ratio": (
            dense_bf16_linear_bytes / quant_linear_bytes if quant_linear_bytes > 0 else 1.0
        ),
        "total_compression_ratio": (
            total_dense_bf16_bytes / total_qlora_weight_bytes
            if total_qlora_weight_bytes > 0
            else 1.0
        ),
        "patch_hf": patch_summary,
    }
    return model, meta


# ---------------------------------------------------------------------------
# Exact QLoRA FLOP accounting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelStats:
    total_base_params: int
    trainable_params: int
    active_matmul_params: int
    flops_per_step: int
    gemm_flops_per_step: int
    attn_flops_per_step: int
    tokens_per_step: int


def compute_qlora_stats(
    meta: dict[str, Any],
    batch_size: int,
    grad_accum: int,
    grad_checkpoint: bool,
) -> ModelStats:
    n_layers = meta["n_layers"]
    d = meta["d_model"]
    n_heads = meta["n_heads"]
    n_kv_heads = meta["n_kv_heads"]
    head_dim = meta["head_dim"]
    d_ff = meta["d_ff"]
    vocab_size = meta["vocab_size"]
    seq_len = meta["seq_len"]
    r = meta["lora_rank"]

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    n_layer_qkv = d * q_dim + 2 * d * kv_dim
    n_layer_o = q_dim * d
    n_layer_mlp = 3 * d * d_ff
    n_layer = n_layer_qkv + n_layer_o + n_layer_mlp
    n_head = d * vocab_size
    n_active = n_layers * n_layer + n_head

    tokens_per_step = batch_size * grad_accum * seq_len
    # Standard model FLOPs (excluding checkpoint recompute overhead so MFU matches
    # published LoRA/QLoRA numbers; note checkpoint recompute adds ~1x forward).
    attn_flops = 12 * n_layers * batch_size * grad_accum * n_heads * (seq_len ** 2) * head_dim

    lora_params = meta["trainable_params"]
    layer0_qkv_lora_a = 3 * r * d
    n_base_bwd = n_active - (0 if grad_checkpoint else n_layer_qkv)
    # Forward (2*N) + backward dX through frozen base (2*N_bwd) + LoRA fwd/bwd (6*N_lora).
    gemm_flops = (
        2 * n_active
        + 2 * n_base_bwd
        + 6 * lora_params
        - (0 if grad_checkpoint else 2 * layer0_qkv_lora_a)
    ) * tokens_per_step

    return ModelStats(
        total_base_params=meta["total_base_params"],
        trainable_params=lora_params,
        active_matmul_params=n_active,
        flops_per_step=gemm_flops + attn_flops,
        gemm_flops_per_step=gemm_flops,
        attn_flops_per_step=attn_flops,
        tokens_per_step=tokens_per_step,
    )


# ---------------------------------------------------------------------------
# Optimizer, synthetic batches & training step
# ---------------------------------------------------------------------------

def make_optimizer(
    params: list[nn.Parameter],
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    device_name: str,
) -> torch.optim.Optimizer:
    if optimizer_name == "adamw8bit":
        from torch_aurora.optim import AdamW8bit  # type: ignore[import-not-found]

        return AdamW8bit(
            params,
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=weight_decay,
            block_size=256,
        )
    return torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=weight_decay,
        fused=(device_name == "aurora"),
    )


def optimizer_state_bytes(opt: torch.optim.Optimizer) -> int:
    if hasattr(opt, "state_memory_bytes") and callable(opt.state_memory_bytes):
        return int(opt.state_memory_bytes())
    total = 0
    for st in opt.state.values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


def make_synthetic_input_ids(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randint(0, vocab_size, (batch_size, 1), generator=gen, dtype=torch.long)
    stride = torch.randint(1, max(2, min(17, vocab_size)), (batch_size, 1), generator=gen)
    noise = torch.randint(0, max(2, min(8, vocab_size)), (batch_size, seq_len), generator=gen)
    pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    ids = ((base + stride * pos + noise) % vocab_size).contiguous()
    if device.type != "cpu":
        ids = ids.to(device=device, non_blocking=False)
    return ids


def run_qlora_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    runtime: DeviceRuntime,
    batches: list[torch.Tensor],
    dtype_name: str,
    max_grad_norm: float,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    grad_accum = len(batches)
    total_loss = 0.0

    for input_ids in batches:
        with runtime.autocast_context(dtype_name):
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            loss = out.loss
            scaled_loss = loss / grad_accum
        scaled_loss.backward()
        total_loss += float(loss.detach().cpu().item()) / grad_accum

    if max_grad_norm > 0.0:
        trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if trainable:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)

    optimizer.step()
    return total_loss


# ---------------------------------------------------------------------------
# Exact dequantized-weight CPU reference parity oracle
# ---------------------------------------------------------------------------

class _RefDequantLoraLinear(nn.Module):
    """Exact dense CPU reference for :class:`QloraLinear` using dequantized base weights."""

    def __init__(
        self,
        base_weight: torch.Tensor,
        bias: torch.Tensor | None,
        lora_A: torch.Tensor | None,
        lora_B: torch.Tensor | None,
        scaling: float,
        compute_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", base_weight.detach().to("cpu", dtype=compute_dtype).clone())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to("cpu", dtype=compute_dtype).clone())
        else:
            self.register_buffer("bias", None)
        self.scaling = float(scaling)
        self.compute_dtype = compute_dtype
        if lora_A is not None and lora_B is not None:
            self.lora_A = nn.Parameter(lora_A.detach().to("cpu", dtype=torch.float32).clone())
            self.lora_B = nn.Parameter(lora_B.detach().to("cpu", dtype=torch.float32).clone())
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled("cpu"):
            dt = torch.get_autocast_dtype("cpu")
        else:
            dt = self.compute_dtype
        x_c = x.to(dt)
        w_c = self.weight.to(dt)
        b_c = None if self.bias is None else self.bias.to(dt)
        base = F.linear(x_c, w_c, b_c)
        if self.lora_A is None or self.lora_B is None:
            return base
        out_dt = base.dtype
        lora_out = F.linear(F.linear(x_c.to(out_dt), self.lora_A.to(out_dt)), self.lora_B.to(out_dt))
        if self.scaling != 1.0:
            lora_out = lora_out * self.scaling
        return base + lora_out


@torch.no_grad()
def _build_dequantized_cpu_twin(
    qlora_model: nn.Module,
    preset: QloraPreset,
    arch: str,
    seq_len: int,
    attn_impl: str,
    compute_dtype: torch.dtype,
) -> nn.Module:
    """Build a CPU twin with exact dequantized base weights + identical LoRA parameters."""
    from torch_aurora.qlora import QloraLinear  # type: ignore[import-not-found]

    cfg, model_cls, _ = _build_hf_config(preset, arch, seq_len, attn_impl)
    ref_model = model_cls(cfg)
    ref_model.config.use_cache = False

    # Copy all non-QloraLinear parameters & buffers from qlora_model -> CPU ref_model.
    src_modules = dict(qlora_model.named_modules())
    for name, ref_mod in list(ref_model.named_modules()):
        if not name:
            continue
        src_mod = src_modules.get(name)
        if src_mod is None:
            continue
        if isinstance(src_mod, QloraLinear):
            parent_name, _, child_name = name.rpartition(".")
            parent = ref_model.get_submodule(parent_name) if parent_name else ref_model
            w_deq = src_mod.dequantize_weight(dtype=compute_dtype)
            ref_layer = _RefDequantLoraLinear(
                base_weight=w_deq,
                bias=src_mod.bias,
                lora_A=src_mod.lora_A,
                lora_B=src_mod.lora_B,
                scaling=src_mod.scaling,
                compute_dtype=compute_dtype,
            )
            setattr(parent, child_name, ref_layer)
            continue

        for pname, p in list(ref_mod._parameters.items()):
            if p is None:
                continue
            sp = src_mod._parameters.get(pname)
            if sp is not None:
                dt = compute_dtype if sp.is_floating_point() else sp.dtype
                ref_mod._parameters[pname] = nn.Parameter(
                    sp.detach().to("cpu", dtype=dt).clone(),
                    requires_grad=False,
                )
        non_persistent = getattr(ref_mod, "_non_persistent_buffers_set", set())
        for bname, b in list(ref_mod._buffers.items()):
            if b is None:
                continue
            sb = src_mod._buffers.get(bname)
            if sb is not None:
                ref_mod.register_buffer(
                    bname,
                    sb.detach().to("cpu").clone(),
                    persistent=(bname not in non_persistent),
                )

    return ref_model


def tensor_diff_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float]:
    a = ref.detach().cpu().to(torch.float64).reshape(-1)
    b = got.detach().cpu().to(torch.float64).reshape(-1)
    diff = (a - b).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = a.abs().clamp_min(1e-6)
    max_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = max(-1.0, min(1.0, float(torch.dot(a, b).item() / (na * nb))))
    return max_abs, max_rel, cos


def parity_tolerances(dtype_name: str, optimizer_name: str) -> dict[str, tuple[float, float]]:
    if dtype_name == "fp32":
        opt_mul = 4.0 if optimizer_name == "adamw8bit" else 1.0
        return {
            "loss": (5e-4, 5e-4),
            "grad": (2e-3, 3e-3),
            "param": (5e-4 * opt_mul, 2e-3 * opt_mul),
        }
    if dtype_name == "fp16":
        return {
            "loss": (2e-2, 2e-2),
            "grad": (6e-2, 6e-2),
            "param": (2e-2, 3e-2),
        }
    return {
        "loss": (3e-2, 3e-2),
        "grad": (1e-1, 1e-1),
        "param": (3e-2, 4e-2),
    }


def run_parity_check(
    model: nn.Module,
    runtime: DeviceRuntime,
    preset: QloraPreset,
    arch: str,
    args: argparse.Namespace,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Verify QLoRA forward loss, LoRA dA/dB grads, merge_to_linear, and multi-step trajectory."""
    from torch_aurora.qlora import QloraLinear  # type: ignore[import-not-found]

    compute_dtype = DTYPE_MAP[args.dtype]
    cpu_runtime = DeviceRuntime("cpu")
    tols = parity_tolerances(args.dtype, args.optimizer)

    ref_model = _build_dequantized_cpu_twin(
        model, preset, arch, meta["seq_len"], args.attn_impl, compute_dtype
    )

    # First verify single-layer `merge_to_linear()` forward parity on a live QloraLinear.
    first_qlora: QloraLinear | None = None
    for mod in model.modules():
        if isinstance(mod, QloraLinear):
            first_qlora = mod
            break
    merge_max_abs = 0.0
    if first_qlora is not None:
        with torch.no_grad():
            x_probe = torch.randn(
                2, 16, first_qlora.in_features, dtype=compute_dtype, device=runtime.device
            )
            y_qlora = first_qlora(x_probe)
            merged = first_qlora.merge_to_linear(dtype=compute_dtype)
            y_merged = merged(x_probe)
            runtime.synchronize()
            merge_max_abs, _, _ = tensor_diff_metrics(y_merged, y_qlora)

    ref_params = [(n, p) for n, p in ref_model.named_parameters() if p.requires_grad]
    tgt_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert [n for n, _ in ref_params] == [n for n, _ in tgt_params], (
        "Trainable LoRA parameter mismatch between CPU reference and QLoRA model"
    )

    ref_opt = make_optimizer(
        [p for _, p in ref_params], args.optimizer, args.lr, args.weight_decay, "cpu"
    )
    tgt_opt = make_optimizer(
        [p for _, p in tgt_params],
        args.optimizer,
        args.lr,
        args.weight_decay,
        runtime.device_name,
    )

    if args.strict:
        runtime.set_strict_mode(True)
    fallbacks_start = runtime.cpu_fallback_count()

    worst_loss_abs = 0.0
    worst_da_abs = 0.0
    worst_da_cos = 1.0
    worst_db_abs = 0.0
    worst_db_cos = 1.0
    worst_param_abs = 0.0
    worst_param_cos = 1.0
    nonzero_da_checked = False
    failures: list[str] = []

    steps = max(2, args.steps)  # >= 2 ensures lora_B != 0 on step 2 so dA is non-zero!
    print(
        f"\n[parity] Running {steps} step(s): exact dequantized CPU ref vs "
        f"{runtime.device_name} QLoRA ({args.qlora_format}, block={args.block_size}, "
        f"dtype={args.dtype}, opt={args.optimizer}, patch_hf={args.patch_hf})"
    )
    print(f"  merge_to_linear forward max_abs Δ = {merge_max_abs:.3e}")

    for step in range(steps):
        cpu_batches: list[torch.Tensor] = []
        tgt_batches: list[torch.Tensor] = []
        for accum in range(args.grad_accum):
            bseed = args.seed + 10_000 + step * args.grad_accum + accum
            x_cpu = make_synthetic_input_ids(
                args.batch_size,
                meta["seq_len"],
                meta["vocab_size"],
                bseed,
                torch.device("cpu"),
            )
            cpu_batches.append(x_cpu)
            tgt_batches.append(
                x_cpu.clone() if runtime.device.type == "cpu" else x_cpu.to(runtime.device)
            )

        ref_opt.zero_grad(set_to_none=True)
        tgt_opt.zero_grad(set_to_none=True)
        ref_loss = 0.0
        tgt_loss = 0.0

        for x_c, x_t in zip(cpu_batches, tgt_batches):
            with cpu_runtime.autocast_context(args.dtype):
                loss_c = ref_model(input_ids=x_c, labels=x_c, use_cache=False).loss
            (loss_c / args.grad_accum).backward()
            ref_loss += float(loss_c.detach().item()) / args.grad_accum

            with runtime.autocast_context(args.dtype):
                loss_t = model(input_ids=x_t, labels=x_t, use_cache=False).loss
            (loss_t / args.grad_accum).backward()
            runtime.synchronize()
            tgt_loss += float(loss_t.detach().cpu().item()) / args.grad_accum

        if args.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in ref_params if p.grad is not None], args.max_grad_norm
            )
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in tgt_params if p.grad is not None], args.max_grad_norm
            )
            runtime.synchronize()

        loss_abs = abs(ref_loss - tgt_loss)
        worst_loss_abs = max(worst_loss_abs, loss_abs)
        l_atol, l_rtol = tols["loss"]
        if not (math.isfinite(tgt_loss) and loss_abs <= l_atol + l_rtol * abs(ref_loss)):
            failures.append(
                f"step {step} loss mismatch: ref={ref_loss:.6f} got={tgt_loss:.6f} abs={loss_abs:.3e}"
            )

        step_da_abs = 0.0
        step_da_cos = 1.0
        step_db_abs = 0.0
        step_db_cos = 1.0
        g_atol, g_rtol = tols["grad"]
        for (name, rp), (_, tp) in zip(ref_params, tgt_params):
            if rp.grad is None or tp.grad is None:
                if rp.grad is not None or tp.grad is not None:
                    failures.append(f"step {step} grad None mismatch on {name}")
                continue
            g_abs, _, g_cos = tensor_diff_metrics(rp.grad, tp.grad)
            if name.endswith(".lora_A"):
                step_da_abs = max(step_da_abs, g_abs)
                step_da_cos = min(step_da_cos, g_cos)
                if float(rp.grad.abs().max().item()) > 1e-7:
                    nonzero_da_checked = True
            elif name.endswith(".lora_B"):
                step_db_abs = max(step_db_abs, g_abs)
                step_db_cos = min(step_db_cos, g_cos)
            try:
                torch.testing.assert_close(
                    tp.grad.detach().cpu().float(),
                    rp.grad.detach().cpu().float(),
                    atol=g_atol,
                    rtol=g_rtol,
                )
            except AssertionError:
                failures.append(
                    f"step {step} grad mismatch on {name}: max_abs={g_abs:.3e} cos={g_cos:.6f}"
                )

        worst_da_abs = max(worst_da_abs, step_da_abs)
        worst_da_cos = min(worst_da_cos, step_da_cos)
        worst_db_abs = max(worst_db_abs, step_db_abs)
        worst_db_cos = min(worst_db_cos, step_db_cos)

        ref_opt.step()
        tgt_opt.step()
        runtime.synchronize()

        step_param_abs = 0.0
        step_param_cos = 1.0
        p_atol, p_rtol = tols["param"]
        for (name, rp), (_, tp) in zip(ref_params, tgt_params):
            p_abs, _, p_cos = tensor_diff_metrics(rp, tp)
            step_param_abs = max(step_param_abs, p_abs)
            step_param_cos = min(step_param_cos, p_cos)
            try:
                torch.testing.assert_close(
                    tp.detach().cpu().float(),
                    rp.detach().cpu().float(),
                    atol=p_atol,
                    rtol=p_rtol,
                )
            except AssertionError:
                failures.append(
                    f"step {step} param mismatch on {name}: max_abs={p_abs:.3e} cos={p_cos:.6f}"
                )
        worst_param_abs = max(worst_param_abs, step_param_abs)
        worst_param_cos = min(worst_param_cos, step_param_cos)

        print(
            f"  step {step + 1:2d}/{steps} | loss ref={ref_loss:.5f} got={tgt_loss:.5f} "
            f"(Δ={loss_abs:.2e}) | dA Δ={step_da_abs:.2e} cos={step_da_cos:.6f} | "
            f"dB Δ={step_db_abs:.2e} cos={step_db_cos:.6f} | "
            f"param Δ={step_param_abs:.2e} cos={step_param_cos:.6f}"
        )

    if not nonzero_da_checked:
        failures.append("Expected non-zero d(lora_A) gradients after step 1, but all were zero")

    fallbacks_end = runtime.cpu_fallback_count()
    fallback_delta = (
        None
        if fallbacks_start is None or fallbacks_end is None
        else fallbacks_end - fallbacks_start
    )
    if args.strict and runtime.device_name == "aurora":
        if fallbacks_end is None or fallbacks_end != 0:
            failures.append(
                f"strict zero-fallback violated: cpu_fallback_count={fallbacks_end}"
            )

    passed = len(failures) == 0
    status = "PASS" if passed else "FAIL"
    print(
        f"[parity] {status}: worst_loss_Δ={worst_loss_abs:.3e}, "
        f"dA Δ={worst_da_abs:.3e} (min cos={worst_da_cos:.6f}), "
        f"dB Δ={worst_db_abs:.3e} (min cos={worst_db_cos:.6f}), "
        f"param Δ={worst_param_abs:.3e} (min cos={worst_param_cos:.6f}), "
        f"cpu_fallbacks={fallbacks_end}"
    )
    if failures:
        for msg in failures[:10]:
            print(f"  ERROR: {msg}", file=sys.stderr)
        if len(failures) > 10:
            print(f"  ... and {len(failures) - 10} more failure(s)", file=sys.stderr)

    return {
        "passed": passed,
        "steps": steps,
        "merge_to_linear_max_abs": merge_max_abs,
        "worst_loss_abs": worst_loss_abs,
        "worst_dA_abs": worst_da_abs,
        "worst_dA_cos": worst_da_cos,
        "worst_dB_abs": worst_db_abs,
        "worst_dB_cos": worst_db_cos,
        "worst_param_abs": worst_param_abs,
        "worst_param_cos": worst_param_cos,
        "nonzero_dA_checked": nonzero_da_checked,
        "cpu_fallback_count": fallbacks_end,
        "cpu_fallback_delta": fallback_delta,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Safetensors LoRA adapter round-trip check
# ---------------------------------------------------------------------------

def verify_adapter_roundtrip(
    model: nn.Module,
    runtime: DeviceRuntime,
    save_path: str | Path,
) -> dict[str, Any]:
    """Save ONLY LoRA weights to ``save_path``, zero them in-place, reload, and verify bit-exact."""
    from torch_aurora.qlora import (  # type: ignore[import-not-found]
        load_lora_adapters,
        lora_state_dict,
        save_lora_adapters,
    )

    out_path = Path(save_path)
    before = {k: v.detach().cpu().clone() for k, v in lora_state_dict(model).items()}
    saved_path = save_lora_adapters(
        model,
        out_path,
        metadata={"format": "aurora_qlora_adapter"},
    )
    file_bytes = saved_path.stat().st_size

    # Zero trainable adapters in-place, then reload from disk and verify exact match.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.zero_()
    runtime.synchronize()

    load_lora_adapters(model, saved_path, strict=True)
    runtime.synchronize()

    after = {k: v.detach().cpu() for k, v in lora_state_dict(model).items()}
    max_diff = 0.0
    for key, ref_t in before.items():
        diff = float((ref_t - after[key]).abs().max().item()) if ref_t.numel() else 0.0
        max_diff = max(max_diff, diff)

    passed = (len(before) == len(after)) and (max_diff == 0.0)
    print(
        f"[adapter] {'PASS' if passed else 'FAIL'} | path={saved_path} | "
        f"tensors={len(before)} | size={file_bytes / (1024 ** 2):.2f} MiB | "
        f"roundtrip_max_diff={max_diff:.3e}"
    )
    if not passed:
        raise AssertionError(
            f"Adapter round-trip failed: tensors {len(before)} vs {len(after)}, max_diff={max_diff}"
        )
    return {
        "passed": passed,
        "path": str(saved_path),
        "num_tensors": len(before),
        "file_bytes": file_bytes,
        "roundtrip_max_diff": max_diff,
    }


# ---------------------------------------------------------------------------
# Benchmark loop & telemetry reporting
# ---------------------------------------------------------------------------

def _fmt_gib(val: int | None) -> str:
    if val is None:
        return "n/a"
    return f"{val / (1024 ** 3):.2f} GiB ({val / (1024 ** 2):.1f} MiB)"


def run_benchmark(
    model: nn.Module,
    runtime: DeviceRuntime,
    stats: ModelStats,
    args: argparse.Namespace,
    meta: dict[str, Any],
) -> dict[str, Any]:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(
        trainable_params,
        args.optimizer,
        args.lr,
        args.weight_decay,
        runtime.device_name,
    )

    if args.strict:
        runtime.set_strict_mode(True)

    batches = [
        make_synthetic_input_ids(
            args.batch_size,
            meta["seq_len"],
            meta["vocab_size"],
            args.seed + 100 + idx,
            runtime.device,
        )
        for idx in range(args.grad_accum)
    ]

    runtime.reset_peak_memory_stats()

    for _ in range(args.warmup):
        run_qlora_step(model, optimizer, runtime, batches, args.dtype, args.max_grad_norm)
    runtime.synchronize()

    fallbacks_before = runtime.cpu_fallback_count()
    hip_mallocs_before = runtime.hip_malloc_count()

    step_times_s: list[float] = []
    losses: list[float] = []
    t_total_start = time.perf_counter()
    for _ in range(args.steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        loss_val = run_qlora_step(
            model, optimizer, runtime, batches, args.dtype, args.max_grad_norm
        )
        runtime.synchronize()
        t1 = time.perf_counter()
        step_times_s.append(t1 - t0)
        losses.append(loss_val)
    total_time_s = time.perf_counter() - t_total_start

    fallbacks_after = runtime.cpu_fallback_count()
    hip_mallocs_after = runtime.hip_malloc_count()
    mem_alloc = runtime.memory_allocated()
    mem_reserved = runtime.memory_reserved()
    peak_mem = runtime.max_memory_allocated()
    opt_bytes = optimizer_state_bytes(optimizer)

    steady_fallbacks = (
        None
        if fallbacks_before is None or fallbacks_after is None
        else fallbacks_after - fallbacks_before
    )
    steady_hip_mallocs = (
        None
        if hip_mallocs_before is None or hip_mallocs_after is None
        else hip_mallocs_after - hip_mallocs_before
    )

    if args.strict and runtime.device_name == "aurora":
        if fallbacks_after is None or fallbacks_after != 0:
            raise AssertionError(
                f"--strict failed: cpu_fallback_count={fallbacks_after} "
                f"(steady-state delta={steady_fallbacks})"
            )

    mean_step_s = sum(step_times_s) / len(step_times_s)
    sorted_t = sorted(step_times_s)
    median_step_s = sorted_t[len(sorted_t) // 2]
    tokens_per_sec = stats.tokens_per_step / mean_step_s
    achieved_tflops = (stats.flops_per_step / mean_step_s) / 1e12
    mfu_pct = (
        (100.0 * achieved_tflops / args.peak_tflops)
        if args.peak_tflops is not None and args.peak_tflops > 0.0
        else None
    )

    print("\n[benchmark] QLoRA Summary")
    print(
        f"  Preset / Arch       : {meta['preset']} ({meta['arch']}, "
        f"L={meta['n_layers']}, d={meta['d_model']}, H={meta['n_heads']}/{meta['n_kv_heads']}, "
        f"ff={meta['d_ff']}, V={meta['vocab_size']})"
    )
    print(
        f"  QLoRA Config        : fmt={meta['qlora_format']}, block_size={meta['block_size']}, "
        f"r={meta['lora_rank']}, alpha={meta['lora_alpha']}, layers={meta['qlora_layers']}, "
        f"dtype={args.dtype}, opt={args.optimizer}"
    )
    print(
        f"  Stack               : transformers={meta['transformers_version']}, "
        f"patch_hf={meta['patch_hf']}"
    )
    print(
        f"  Init (meta -> NF4)  : {meta['init_time_s']:.2f} s | "
        f"init peak VRAM={_fmt_gib(meta['init_peak_memory_bytes'])}"
    )
    print(
        f"  Weight Compression  : linear NF4={_fmt_gib(meta['quant_linear_bytes'])} vs "
        f"dense BF16={_fmt_gib(meta['dense_bf16_linear_bytes'])} "
        f"({meta['linear_compression_ratio']:.2f}x) | "
        f"total={_fmt_gib(meta['total_qlora_weight_bytes'])} vs "
        f"{_fmt_gib(meta['total_dense_bf16_bytes'])} ({meta['total_compression_ratio']:.2f}x)"
    )
    print(
        f"  Parameters          : base={meta['total_base_params'] / 1e9:.3f}B, "
        f"trainable LoRA={meta['trainable_params'] / 1e6:.2f}M "
        f"({100.0 * meta['trainable_params'] / meta['total_base_params']:.3f}%), "
        f"opt_state={_fmt_gib(opt_bytes)}"
    )
    print(
        f"  Shape               : B={args.batch_size}, grad_accum={args.grad_accum}, "
        f"S={meta['seq_len']} ({stats.tokens_per_step:,} tok/step), "
        f"grad_checkpoint={'ON' if args.grad_checkpoint else 'OFF'}"
    )
    print(f"  Loss (start -> end) : {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(
        f"  Step time           : mean={mean_step_s * 1e3:.2f} ms, "
        f"median={median_step_s * 1e3:.2f} ms ({args.steps} steps, total={total_time_s:.2f} s)"
    )
    print(f"  Throughput          : {tokens_per_sec:,.1f} tokens/s")
    mfu_str = (
        f"  |  MFU = {mfu_pct:.2f}% (peak={args.peak_tflops:.1f} TFLOP/s)"
        if mfu_pct is not None
        else ""
    )
    print(f"  Achieved TFLOP/s    : {achieved_tflops:.3f} TFLOP/s{mfu_str}")
    print(
        f"  GPU Memory          : alloc={_fmt_gib(mem_alloc)} | "
        f"peak={_fmt_gib(peak_mem)} | reserved={_fmt_gib(mem_reserved)}"
    )
    print(f"  CPU fallback count  : total={fallbacks_after} (steady-state={steady_fallbacks})")
    print(f"  Steady hipMallocs   : {steady_hip_mallocs if steady_hip_mallocs is not None else 'n/a'}")

    return {
        "preset": meta["preset"],
        "arch": meta["arch"],
        "device": runtime.device_name,
        "dtype": args.dtype,
        "optimizer": args.optimizer,
        "qlora_format": args.qlora_format,
        "block_size": args.block_size,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": meta["seq_len"],
        "grad_checkpoint": args.grad_checkpoint,
        "warmup": args.warmup,
        "steps": args.steps,
        "meta": meta,
        "stats": asdict(stats),
        "optimizer_state_bytes": opt_bytes,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "mean_step_ms": mean_step_s * 1e3,
        "median_step_ms": median_step_s * 1e3,
        "tokens_per_sec": tokens_per_sec,
        "achieved_tflops": achieved_tflops,
        "peak_tflops": args.peak_tflops,
        "mfu_pct": mfu_pct,
        "memory_allocated_bytes": mem_alloc,
        "memory_reserved_bytes": mem_reserved,
        "max_memory_allocated_bytes": peak_mem,
        "cpu_fallback_count": fallbacks_after,
        "steady_cpu_fallbacks": steady_fallbacks,
        "steady_hip_mallocs": steady_hip_mallocs,
    }


# ---------------------------------------------------------------------------
# CLI & entry point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end 70B-parameter HuggingFace QLoRA fine-tuning & benchmark "
            "on Aurora HIP (device='aurora')."
        )
    )
    parser.add_argument(
        "--size",
        choices=tuple(QLORA_PRESETS.keys()),
        default="tiny-qlora",
        help="QLoRA model preset (default: tiny-qlora).",
    )
    parser.add_argument(
        "--arch",
        choices=("llama", "qwen3"),
        default=None,
        help="HuggingFace architecture override (defaults per preset).",
    )
    parser.add_argument(
        "--device",
        choices=("aurora", "cpu"),
        default="aurora",
        help="Target PyTorch device (default: aurora).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="QLoRA compute precision (default: bf16).",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw8bit", "adamw"),
        default="adamw8bit",
        help="Optimizer for trainable LoRA adapters (default: adamw8bit).",
    )
    parser.add_argument(
        "--qlora-format",
        choices=("nf4", "int4"),
        default="nf4",
        help="4-bit quantization format (default: nf4).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        choices=(64, 128),
        default=64,
        help="4-bit quantization block size (default: 64).",
    )
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank r (default: 16).")
    parser.add_argument("--lora-alpha", type=float, default=32.0, help="LoRA alpha (default: 32.0).")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout (default: 0.0).")
    parser.add_argument(
        "--attn-impl",
        choices=("sdpa", "eager"),
        default="sdpa",
        help="HuggingFace attention implementation (default: sdpa).",
    )
    parser.add_argument(
        "--patch-hf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable torch_aurora.patch_hf(model) fused RMSNorm/RoPE/SwiGLU/ChunkedCE (default: ON).",
    )
    parser.add_argument(
        "--ce-chunk-size",
        type=int,
        default=1024,
        help="Chunk size for fused chunked_cross_entropy (default: 1024).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size.")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length override.")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (default: 1).")
    parser.add_argument("--steps", type=int, default=5, help="Timed / parity steps (default: 5).")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup steps before timing (default: 2).")
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable HF gradient checkpointing (use_reentrant=False).",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4).")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01).")
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Max gradient L2 norm for clip_grad_norm_ (0 disables; default: 1.0).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable torch_aurora.strict_mode(True) and assert cpu_fallback_count() == 0.",
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="Verify QLoRA forward loss + LoRA dA/dB grads against exact dequantized CPU reference.",
    )
    parser.add_argument(
        "--save-adapter",
        type=str,
        default=None,
        help="Save LoRA adapters to PATH (e.g. adapter.safetensors) and verify bit-exact reload.",
    )
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="Hardware peak TFLOP/s for MFU %% calculation (e.g. 60.0 for M5 Max).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path (or '-' for stdout) to write structured JSON results.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps <= 0:
        raise ValueError("--steps must be >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.grad_accum <= 0:
        raise ValueError("--grad-accum must be >= 1")

    preset = QLORA_PRESETS[args.size]
    arch = args.arch or preset.default_arch
    if args.batch_size is None:
        args.batch_size = preset.default_batch_size

    # Initialize backend first so device="aurora" is registered before any allocation.
    runtime = DeviceRuntime(args.device)

    model, meta = build_qlora_model(preset, arch, runtime, args)
    stats = compute_qlora_stats(meta, args.batch_size, args.grad_accum, args.grad_checkpoint)

    print(
        f"Aurora QLoRA | preset={meta['preset']} ({meta['arch']}, "
        f"L={meta['n_layers']}, d={meta['d_model']}, H={meta['n_heads']}/{meta['n_kv_heads']}, "
        f"ff={meta['d_ff']}, V={meta['vocab_size']}, S={meta['seq_len']}) | "
        f"fmt={args.qlora_format} (bs={args.block_size}, r={args.lora_rank}) | "
        f"dtype={args.dtype} | opt={args.optimizer} | device={runtime.device_name}"
    )
    print(
        f"  Streamed from meta in {meta['init_time_s']:.2f}s | "
        f"NF4 linear={meta['quant_linear_bytes'] / (1024 ** 3):.2f} GiB vs "
        f"BF16={meta['dense_bf16_linear_bytes'] / (1024 ** 3):.2f} GiB "
        f"({meta['linear_compression_ratio']:.2f}x) | "
        f"total weights={meta['total_qlora_weight_bytes'] / (1024 ** 3):.2f} GiB vs "
        f"{meta['total_dense_bf16_bytes'] / (1024 ** 3):.2f} GiB"
    )

    results: dict[str, Any] = {}
    exit_code = 0

    if args.check_parity:
        parity_res = run_parity_check(model, runtime, preset, arch, args, meta)
        results["parity"] = parity_res
        if not parity_res["passed"]:
            exit_code = 1
    else:
        bench_res = run_benchmark(model, runtime, stats, args, meta)
        results["benchmark"] = bench_res

    if args.save_adapter is not None and exit_code == 0:
        if args.save_adapter == "auto":
            with tempfile.TemporaryDirectory(prefix="aurora-qlora-adapter-") as tmpdir:
                results["adapter"] = verify_adapter_roundtrip(
                    model, runtime, Path(tmpdir) / "adapter.safetensors"
                )
        else:
            results["adapter"] = verify_adapter_roundtrip(model, runtime, args.save_adapter)

    if args.json is not None:
        payload = json.dumps(results, indent=2)
        if args.json == "-":
            print(payload)
        else:
            with open(args.json, "w", encoding="utf-8") as fh:
                fh.write(payload + "\n")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
