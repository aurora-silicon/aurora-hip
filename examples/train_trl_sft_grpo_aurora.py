#!/usr/bin/env python3
"""Real HuggingFace SFT & GRPO (RLVR) training showcase on Aurora HIP.

Demonstrates end-to-end post-training workloads using upstream HuggingFace
``transformers`` (``Qwen3ForCausalLM`` / ``LlamaForCausalLM``) and ``peft``
(``LoraConfig`` / ``get_peft_model``) accelerated with 1-line
``aurora_training.patch_hf(model)``:

1. ``--task sft``: Chat-formatted Supervised Fine-Tuning with prompt tokens
   masked to ``-100`` in labels (loss computed solely on assistant response
   tokens), optional ``aurora_training.patch_hf(model)`` acceleration (default ON,
   ``--no-patch-hf`` for A/B comparison, or ``--ab-patch-hf`` for an
   interleaved A/B benchmark), ``safetensors`` LoRA adapter save/reload
   verification, and CPU numerical parity (``--check-parity``).

2. ``--task grpo``: Group Relative Policy Optimization (DeepSeek-R1 /
   ``trl.GRPOTrainer`` RLVR algorithm): generates ``G`` completions per prompt
   on GPU, scores them with a deterministic verifiable reward function,
   computes group-normalized advantages ``A_i = (r_i - mean(r)) / (std(r) + 1e-4)``,
   evaluates per-token policy and frozen reference log-probabilities via fused
   unreduced cross-entropy (zero ``torch.gather`` or CPU fallbacks), minimizes
   the clipped GRPO surrogate + Schulman KL objective, and verifies exact CPU
   vs Aurora loss & gradient parity (``--check-parity``).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import copy
import inspect
from dataclasses import asdict, dataclass
import json
import math
import os
import resource
import sys
import tempfile
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SizePreset:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab_size: int
    seq_len: int
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = False
    default_batch_size: int = 1

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


SIZE_PRESETS: dict[str, SizePreset] = {
    "tiny": SizePreset(
        name="tiny",
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=768,
        vocab_size=2048,
        seq_len=128,
        rope_theta=500_000.0,
        tie_embeddings=True,
        default_batch_size=4,
    ),
    "125m": SizePreset(
        name="125m",
        n_layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        vocab_size=32000,
        seq_len=1024,
        rope_theta=500_000.0,
        tie_embeddings=False,
        default_batch_size=2,
    ),
    "1b": SizePreset(
        name="1b",
        n_layers=22,
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        d_ff=5632,
        vocab_size=32000,
        seq_len=1024,
        rope_theta=500_000.0,
        tie_embeddings=True,
        default_batch_size=4,
    ),
    "7b": SizePreset(
        name="7b",
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        d_ff=11264,
        vocab_size=151936,
        seq_len=2048,
        rope_theta=1_000_000.0,
        tie_embeddings=False,
        default_batch_size=1,
    ),
}

LORA_TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


# ---------------------------------------------------------------------------
# Device runtime helper
# ---------------------------------------------------------------------------

class DeviceRuntime:
    """Thin telemetry wrapper for ``aurora``, ``cuda``, and ``cpu``."""

    def __init__(self, device_name: str):
        self.device_name = device_name
        self.ta_mod: Any | None = None
        if device_name == "aurora":
            try:
                import torch_aurora  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Requested --device aurora, but `torch_aurora` could not be imported. "
                    "Build/install `torch_aurora` (see docs/training-stack.md) or use --device cpu."
                ) from exc
            self.ta_mod = torch_aurora
        elif device_name == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Requested --device cuda, but CUDA is not available.")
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
        elif self.device_name == "cuda":
            torch.cuda.synchronize(self.device)

    def set_strict_mode(self, enabled: bool) -> None:
        if self.device_name != "aurora":
            return
        fn = self._aurora_attr("strict_mode")
        if not callable(fn):
            raise RuntimeError("--strict requested, but torch_aurora.strict_mode is unavailable.")
        fn(bool(enabled))

    def cpu_fallback_count(self) -> int:
        if self.device_name != "aurora":
            return 0
        fn = self._aurora_attr("cpu_fallback_count")
        return int(fn()) if callable(fn) else 0

    def hip_malloc_count(self) -> int | None:
        if self.device_name != "aurora":
            return None
        fn = self._aurora_attr("hip_malloc_count")
        return int(fn()) if callable(fn) else None

    def memory_allocated(self) -> int | None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("memory_allocated")
            return int(fn()) if callable(fn) else None
        if self.device_name == "cuda":
            return int(torch.cuda.memory_allocated(self.device))
        return None

    def max_memory_allocated(self) -> int | None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("max_memory_allocated")
            return int(fn()) if callable(fn) else None
        if self.device_name == "cuda":
            return int(torch.cuda.max_memory_allocated(self.device))
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    def reset_peak_memory_stats(self) -> None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("reset_peak_memory_stats")
            if callable(fn):
                fn()
        elif self.device_name == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def empty_cache(self) -> None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("empty_cache")
            if callable(fn):
                fn()
        elif self.device_name == "cuda":
            torch.cuda.empty_cache()

    def autocast_context(self, dtype_name: str):
        if dtype_name == "fp32":
            return nullcontext()
        return torch.amp.autocast(
            device_type=self.device_name,
            dtype=DTYPE_MAP[dtype_name],
            enabled=True,
        )


# ---------------------------------------------------------------------------
# Model & optimizer construction
# ---------------------------------------------------------------------------

def build_hf_model(
    arch: str,
    size_name: str,
    model_path: str | None,
    mode: str,
    dtype_name: str,
    lora_rank: int,
    lora_alpha: float,
    lora_dropout: float,
    grad_checkpoint: bool,
    seed: int,
    seq_len_override: int | None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build an upstream HuggingFace ``transformers`` + ``peft`` causal LM."""
    try:
        import transformers
        from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "Requires HuggingFace `transformers`. Install with: uv pip install transformers peft safetensors"
        ) from exc

    torch.manual_seed(seed)
    base_weight_dtype = (
        DTYPE_MAP[dtype_name]
        if (mode == "lora" and dtype_name in ("bf16", "fp16"))
        else torch.float32
    )

    if model_path is not None:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=base_weight_dtype, attn_implementation="sdpa"
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=base_weight_dtype, attn_implementation="sdpa"
            )
        cfg = model.config
        seq_len = seq_len_override or min(int(getattr(cfg, "max_position_embeddings", 2048)), 2048)
        model_label = model_path
    else:
        preset = SIZE_PRESETS[size_name]
        seq_len = seq_len_override or preset.seq_len
        if arch == "qwen3":
            Qwen3Config = getattr(transformers, "Qwen3Config", None)
            Qwen3ForCausalLM = getattr(transformers, "Qwen3ForCausalLM", None)
            if Qwen3Config is None or Qwen3ForCausalLM is None:
                raise RuntimeError(
                    f"Installed transformers ({transformers.__version__}) lacks Qwen3ForCausalLM."
                )
            cfg = Qwen3Config(
                vocab_size=preset.vocab_size,
                hidden_size=preset.d_model,
                intermediate_size=preset.d_ff,
                num_hidden_layers=preset.n_layers,
                num_attention_heads=preset.n_heads,
                num_key_value_heads=preset.n_kv_heads,
                head_dim=preset.head_dim,
                max_position_embeddings=max(seq_len, preset.seq_len),
                rms_norm_eps=preset.rms_norm_eps,
                rope_theta=preset.rope_theta,
                tie_word_embeddings=preset.tie_embeddings,
                use_cache=False,
                attn_implementation="sdpa",
            )
            model = Qwen3ForCausalLM(cfg)
        elif arch == "llama":
            cfg = LlamaConfig(
                vocab_size=preset.vocab_size,
                hidden_size=preset.d_model,
                intermediate_size=preset.d_ff,
                num_hidden_layers=preset.n_layers,
                num_attention_heads=preset.n_heads,
                num_key_value_heads=preset.n_kv_heads,
                max_position_embeddings=max(seq_len, preset.seq_len),
                rms_norm_eps=preset.rms_norm_eps,
                rope_theta=preset.rope_theta,
                tie_word_embeddings=preset.tie_embeddings,
                use_cache=False,
                attn_implementation="sdpa",
            )
            model = LlamaForCausalLM(cfg)
        else:
            raise ValueError(f"Unsupported --arch: {arch}")

        if base_weight_dtype != torch.float32:
            model = model.to(dtype=base_weight_dtype)
        model_label = f"{arch}-{size_name}"

    model.config.use_cache = False

    if grad_checkpoint:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    peft_version: str | None = None
    if mode == "lora":
        try:
            import peft
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise RuntimeError(
                "--mode lora requires `peft`. Install with: uv pip install peft"
            ) from exc

        peft_version = getattr(peft, "__version__", "unknown")
        if grad_checkpoint and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)

    meta = {
        "model_label": model_label,
        "transformers_version": getattr(transformers, "__version__", "unknown"),
        "peft_version": peft_version,
        "arch": getattr(model.config, "model_type", arch),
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
    }
    return model, meta


def make_optimizer(
    params: list[nn.Parameter],
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    device_name: str,
) -> torch.optim.Optimizer:
    if optimizer_name == "adamw8bit":
        from aurora_training import AdamW8bit  # type: ignore[import-not-found]

        return AdamW8bit(
            params,
            lr=lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=weight_decay,
        )
    return torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=weight_decay,
        fused=(device_name == "aurora"),
    )


@dataclass(frozen=True)
class ModelStats:
    total_params: int
    trainable_params: int
    flops_per_step: int
    tokens_per_step: int


def compute_model_stats(
    model: nn.Module,
    meta: dict[str, Any],
    mode: str,
    batch_size: int,
    grad_accum: int,
    lora_rank: int,
) -> ModelStats:
    n_layers = meta["n_layers"]
    d = meta["d_model"]
    n_heads = meta["n_heads"]
    n_kv_heads = meta["n_kv_heads"]
    head_dim = meta["head_dim"]
    d_ff = meta["d_ff"]
    vocab_size = meta["vocab_size"]
    seq_len = meta["seq_len"]

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    n_layer_qkv = d * q_dim + 2 * d * kv_dim
    n_layer_o = q_dim * d
    n_layer_mlp = 3 * d * d_ff
    n_layer = n_layer_qkv + n_layer_o + n_layer_mlp
    n_head = d * vocab_size
    n_active = n_layers * n_layer + n_head

    tokens_per_step = batch_size * grad_accum * seq_len
    attn_flops = 12 * n_layers * batch_size * grad_accum * n_heads * (seq_len ** 2) * head_dim

    seen_ids: set[int] = set()
    total_params = 0
    trainable_params = 0
    for p in model.parameters():
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        total_params += p.numel()
        if p.requires_grad:
            trainable_params += p.numel()

    if mode == "pretrain":
        gemm_flops = 6 * n_active * tokens_per_step
    else:
        lora_layer_a = lora_rank * (5 * d + q_dim + d_ff)
        lora_layer_b = lora_rank * (q_dim + 2 * kv_dim + d + 2 * d_ff + d)
        lora_params = n_layers * (lora_layer_a + lora_layer_b)
        layer0_qkv_lora_a = 3 * lora_rank * d
        n_base_bwd = n_active - n_layer_qkv
        gemm_flops = (
            2 * n_active + 2 * n_base_bwd + 6 * lora_params - 2 * layer0_qkv_lora_a
        ) * tokens_per_step

    return ModelStats(
        total_params=total_params,
        trainable_params=trainable_params,
        flops_per_step=gemm_flops + attn_flops,
        tokens_per_step=tokens_per_step,
    )


# ---------------------------------------------------------------------------
# Synthetic chat-formatted SFT dataset (prompt masked with -100)
# ---------------------------------------------------------------------------

def make_sft_chat_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    device: torch.device,
    prompt_fraction: float = 0.4,
    *,
    host_labels: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a chat-formatted SFT batch ``(input_ids, labels)``.

    Structured as ``[BOS, USER_START, <prompt tokens>, USER_END, ASST_START,
    <assistant response tokens>, ASST_END]`` where all prompt tokens (through
    ``ASST_START``) are masked to ``-100`` in ``labels`` so SFT cross-entropy
    is computed exclusively on assistant response tokens.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bos_tok = 1 % vocab_size
    user_start = 2 % vocab_size
    user_end = 3 % vocab_size
    asst_start = 4 % vocab_size
    asst_end = 5 % vocab_size

    content_lo = min(8, vocab_size - 1)
    input_ids = torch.randint(
        content_lo, vocab_size, (batch_size, seq_len), generator=gen, dtype=torch.long
    )
    labels = input_ids.clone()

    min_prompt = min(max(4, int(seq_len * prompt_fraction)), max(4, seq_len - 4))
    max_prompt = min(max(min_prompt + 1, int(seq_len * (prompt_fraction + 0.15))), seq_len - 2)
    prompt_lens = torch.randint(min_prompt, max_prompt + 1, (batch_size,), generator=gen)

    for b in range(batch_size):
        p_len = int(prompt_lens[b].item())
        input_ids[b, 0] = bos_tok
        input_ids[b, 1] = user_start
        input_ids[b, p_len - 2] = user_end
        input_ids[b, p_len - 1] = asst_start
        input_ids[b, -1] = asst_end
        # Mask user prompt tokens (including assistant header) from loss.
        labels[b, :p_len] = -100

    input_ids = input_ids.contiguous()
    labels = labels.contiguous()
    if device.type != "cpu":
        input_ids = input_ids.to(device=device)
        if not host_labels:
            labels = labels.to(device=device)
    return input_ids, labels


def verify_safetensors_adapter_roundtrip(model: nn.Module) -> dict[str, Any]:
    """Save PEFT LoRA adapter as ``safetensors``, reload it, and verify exact match."""
    from safetensors.torch import load_file

    with tempfile.TemporaryDirectory(prefix="aurora-sft-adapter-") as tmpdir:
        model.save_pretrained(tmpdir, safe_serialization=True)
        st_path = os.path.join(tmpdir, "adapter_model.safetensors")
        if not os.path.isfile(st_path):
            raise RuntimeError(f"Expected {st_path} after save_pretrained(safe_serialization=True)")
        size_bytes = os.path.getsize(st_path)
        loaded = load_file(st_path, device="cpu")

        # Match every saved adapter tensor against the live model parameter.
        model_params = {k: v.detach().cpu() for k, v in model.named_parameters()}
        matched = 0
        max_diff = 0.0
        for key, tensor in loaded.items():
            # PEFT strips the active adapter name (e.g. `.default`) on save.
            live = model_params.get(key)
            if live is None:
                # Re-insert `.default.` before `.weight` if present in live model.
                parts = key.rsplit(".", 1)
                if len(parts) == 2:
                    live = model_params.get(f"{parts[0]}.default.{parts[1]}")
            if live is None:
                raise AssertionError(f"Saved adapter key {key!r} not found in live model")
            diff = float((live.float() - tensor.float()).abs().max().item())
            max_diff = max(max_diff, diff)
            if diff != 0.0:
                raise AssertionError(f"Adapter roundtrip mismatch on {key}: max_diff={diff}")
            matched += 1

    return {
        "verified": True,
        "tensors_checked": matched,
        "file_bytes": size_bytes,
        "max_abs_diff": max_diff,
    }


# ---------------------------------------------------------------------------
# Parity helpers
# ---------------------------------------------------------------------------

def tensor_diff_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    a = ref.detach().cpu().to(torch.float64).reshape(-1)
    b = got.detach().cpu().to(torch.float64).reshape(-1)
    diff = (a - b).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = max(-1.0, min(1.0, float(torch.dot(a, b).item() / (na * nb))))
    return max_abs, cos


def parity_tolerances(dtype_name: str) -> dict[str, tuple[float, float]]:
    if dtype_name == "fp32":
        return {"loss": (1e-4, 1e-4), "grad": (5e-4, 1e-3), "param": (2e-4, 1e-3)}
    if dtype_name == "fp16":
        return {"loss": (1.5e-2, 1.5e-2), "grad": (5e-2, 5e-2), "param": (1.5e-2, 2e-2)}
    return {"loss": (3e-2, 3e-2), "grad": (1e-1, 1e-1), "param": (2.5e-2, 3e-2)}


# ---------------------------------------------------------------------------
# Task 1: SFT (train, parity, interleaved A/B)
# ---------------------------------------------------------------------------

def run_sft_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    runtime: DeviceRuntime,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    dtype_name: str,
    max_grad_norm: float,
) -> float:
    optimizer.zero_grad(set_to_none=True)
    grad_accum = len(batches)
    total_loss = 0.0
    for index, (input_ids, labels) in enumerate(batches, start=1):
        with runtime.autocast_context(dtype_name):
            out = model(input_ids=input_ids, labels=labels, use_cache=False)
            loss = out.loss
            scaled_loss = loss / grad_accum
        scaled_loss.backward()
        if index == grad_accum:
            # Queue clipping and the update before waiting for the last loss.
            if max_grad_norm > 0.0:
                trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                if trainable:
                    torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
            optimizer.step()
        total_loss += float(loss.detach().cpu().item()) / grad_accum

    return total_loss


def run_sft_parity(
    cpu_model: nn.Module,
    target_model: nn.Module,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
    meta: dict[str, Any],
) -> dict[str, Any]:
    cpu_rt = DeviceRuntime("cpu")
    tols = parity_tolerances(args.dtype)

    patch_summary = None
    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        patch_summary = aurora_training.patch_hf(target_model, ce_chunk_size=args.ce_chunk_size)

    cpu_params = [(n, p) for n, p in cpu_model.named_parameters() if p.requires_grad]
    tgt_params = [(n, p) for n, p in target_model.named_parameters() if p.requires_grad]
    cpu_opt = make_optimizer(
        [p for _, p in cpu_params], args.optimizer, args.lr, args.weight_decay, "cpu"
    )
    tgt_opt = make_optimizer(
        [p for _, p in tgt_params], args.optimizer, args.lr, args.weight_decay, runtime.device_name
    )

    if args.strict:
        runtime.set_strict_mode(True)

    worst_loss_abs = 0.0
    worst_grad_abs = 0.0
    worst_grad_cos = 1.0
    worst_param_abs = 0.0
    worst_param_cos = 1.0
    failures: list[str] = []

    print(
        f"\n[sft-parity] Running {args.steps} step(s): unpatched CPU twin vs "
        f"{'patched ' if patch_summary else ''}{runtime.device_name} "
        f"(model={meta['model_label']}, mode={args.mode}, dtype={args.dtype}, "
        f"patch={patch_summary})"
    )

    for step in range(args.steps):
        x_c, y_c = make_sft_chat_batch(
            args.batch_size, meta["seq_len"], meta["vocab_size"], args.seed + 500 + step, torch.device("cpu")
        )
        x_t = x_c.to(runtime.device) if runtime.device.type != "cpu" else x_c.clone()
        host_labels = patch_summary and patch_summary.get("chunked_ce")
        y_t = y_c.clone() if host_labels else y_c.to(runtime.device)

        cpu_opt.zero_grad(set_to_none=True)
        tgt_opt.zero_grad(set_to_none=True)

        with cpu_rt.autocast_context(args.dtype):
            loss_c = cpu_model(input_ids=x_c, labels=y_c, use_cache=False).loss
        loss_c.backward()
        cpu_loss = float(loss_c.detach().item())

        with runtime.autocast_context(args.dtype):
            out_t = target_model(input_ids=x_t, labels=y_t, use_cache=False)
            loss_t = out_t.loss
        if patch_summary and patch_summary.get("chunked_ce") and out_t.logits is not None:
            failures.append("Expected logits=None under chunked_ce when labels is not None")
        loss_t.backward()
        runtime.synchronize()
        tgt_loss = float(loss_t.detach().cpu().item())

        if args.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in cpu_params if p.grad is not None], args.max_grad_norm
            )
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in tgt_params if p.grad is not None], args.max_grad_norm
            )
            runtime.synchronize()

        loss_abs = abs(cpu_loss - tgt_loss)
        worst_loss_abs = max(worst_loss_abs, loss_abs)
        l_atol, l_rtol = tols["loss"]
        if not (math.isfinite(tgt_loss) and loss_abs <= l_atol + l_rtol * abs(cpu_loss)):
            failures.append(
                f"step {step} loss mismatch: cpu={cpu_loss:.6f} tgt={tgt_loss:.6f} abs={loss_abs:.3e}"
            )

        step_g_abs = 0.0
        step_g_cos = 1.0
        g_atol, g_rtol = tols["grad"]
        for (name, cp), (_, tp) in zip(cpu_params, tgt_params):
            if cp.grad is None and tp.grad is None:
                continue
            if cp.grad is None or tp.grad is None:
                failures.append(f"step {step} grad None mismatch on {name}")
                continue
            g_abs, g_cos = tensor_diff_metrics(cp.grad, tp.grad)
            step_g_abs = max(step_g_abs, g_abs)
            step_g_cos = min(step_g_cos, g_cos)
            try:
                torch.testing.assert_close(
                    tp.grad.detach().cpu().float(),
                    cp.grad.detach().cpu().float(),
                    atol=g_atol,
                    rtol=g_rtol,
                )
            except AssertionError:
                failures.append(f"step {step} grad mismatch on {name}: Δ={g_abs:.3e} cos={g_cos:.6f}")
        worst_grad_abs = max(worst_grad_abs, step_g_abs)
        worst_grad_cos = min(worst_grad_cos, step_g_cos)

        cpu_opt.step()
        tgt_opt.step()
        runtime.synchronize()

        step_p_abs = 0.0
        step_p_cos = 1.0
        p_atol, p_rtol = tols["param"]
        for (name, cp), (_, tp) in zip(cpu_params, tgt_params):
            p_abs, p_cos = tensor_diff_metrics(cp, tp)
            step_p_abs = max(step_p_abs, p_abs)
            step_p_cos = min(step_p_cos, p_cos)
            try:
                torch.testing.assert_close(
                    tp.detach().cpu().float(),
                    cp.detach().cpu().float(),
                    atol=p_atol,
                    rtol=p_rtol,
                )
            except AssertionError:
                failures.append(f"step {step} param mismatch on {name}: Δ={p_abs:.3e} cos={p_cos:.6f}")
        worst_param_abs = max(worst_param_abs, step_p_abs)
        worst_param_cos = min(worst_param_cos, step_p_cos)

        print(
            f"  step {step + 1:2d}/{args.steps} | loss cpu={cpu_loss:.5f} tgt={tgt_loss:.5f} "
            f"(Δ={loss_abs:.2e}) | grad Δ={step_g_abs:.2e} cos={step_g_cos:.6f} | "
            f"param Δ={step_p_abs:.2e} cos={step_p_cos:.6f}"
        )

    fallbacks = runtime.cpu_fallback_count()
    if args.strict and runtime.device_name == "aurora" and fallbacks != 0:
        failures.append(f"strict zero-fallback violated: cpu_fallback_count={fallbacks}")

    adapter_check = None
    if args.mode == "lora" and args.save_adapter_check:
        adapter_check = verify_safetensors_adapter_roundtrip(target_model)
        print(
            f"[sft-parity] safetensors adapter save/reload: PASS "
            f"({adapter_check['tensors_checked']} tensors, {adapter_check['file_bytes']:,} bytes)"
        )

    passed = len(failures) == 0
    print(
        f"[sft-parity] {'PASS' if passed else 'FAIL'}: "
        f"loss_Δ={worst_loss_abs:.3e}, grad_Δ={worst_grad_abs:.3e} (min cos={worst_grad_cos:.6f}), "
        f"param_Δ={worst_param_abs:.3e} (min cos={worst_param_cos:.6f}), fallbacks={fallbacks}"
    )
    for msg in failures[:10]:
        print(f"  ERROR: {msg}", file=sys.stderr)

    return {
        "passed": passed,
        "patch_hf": patch_summary,
        "worst_loss_abs": worst_loss_abs,
        "worst_grad_abs": worst_grad_abs,
        "worst_grad_cos": worst_grad_cos,
        "worst_param_abs": worst_param_abs,
        "worst_param_cos": worst_param_cos,
        "cpu_fallback_count": fallbacks,
        "adapter_roundtrip": adapter_check,
        "failures": failures,
    }


def run_sft_benchmark(
    model: nn.Module,
    runtime: DeviceRuntime,
    stats: ModelStats,
    args: argparse.Namespace,
    meta: dict[str, Any],
    enable_patch: bool,
) -> dict[str, Any]:
    patch_summary = None
    if enable_patch and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        patch_summary = aurora_training.patch_hf(model, ce_chunk_size=args.ce_chunk_size)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(trainable, args.optimizer, args.lr, args.weight_decay, runtime.device_name)

    if args.strict:
        runtime.set_strict_mode(True)

    batches = [
        make_sft_chat_batch(
            args.batch_size,
            meta["seq_len"],
            meta["vocab_size"],
            args.seed + 100 + idx,
            runtime.device,
            # Keep the prompt mask visible to the loss. The label transfer
            # and prefix selection are both included in each timed step.
            host_labels=bool(patch_summary and patch_summary.get("chunked_ce")),
        )
        for idx in range(args.grad_accum)
    ]

    runtime.reset_peak_memory_stats()
    for _ in range(args.warmup):
        run_sft_step(model, optimizer, runtime, batches, args.dtype, args.max_grad_norm)
    runtime.synchronize()

    fb_before = runtime.cpu_fallback_count()
    hm_before = runtime.hip_malloc_count()
    runtime.reset_peak_memory_stats()

    step_times: list[float] = []
    losses: list[float] = []
    for _ in range(args.steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        loss_val = run_sft_step(model, optimizer, runtime, batches, args.dtype, args.max_grad_norm)
        runtime.synchronize()
        t1 = time.perf_counter()
        step_times.append(t1 - t0)
        losses.append(loss_val)

    fb_after = runtime.cpu_fallback_count()
    hm_after = runtime.hip_malloc_count()
    peak_mem = runtime.max_memory_allocated()

    if args.strict and runtime.device_name == "aurora" and fb_after != 0:
        raise AssertionError(f"--strict failed: cpu_fallback_count={fb_after}")

    mean_s = sum(step_times) / len(step_times)
    median_s = sorted(step_times)[len(step_times) // 2]
    tok_s = stats.tokens_per_step / mean_s
    tflops = (stats.flops_per_step / mean_s) / 1e12
    mfu = (100.0 * tflops / args.peak_tflops) if (args.peak_tflops and args.peak_tflops > 0) else None

    adapter_check = None
    if args.mode == "lora" and args.save_adapter_check:
        adapter_check = verify_safetensors_adapter_roundtrip(model)

    label = "patched (patch_hf)" if enable_patch else "unpatched (HF baseline)"
    peak_gib = (peak_mem / (1024**3)) if peak_mem is not None else float("nan")
    mfu_s = f" | MFU={mfu:.2f}%" if mfu is not None else ""
    print(
        f"\n[sft-bench | {label}]\n"
        f"  Model / Mode      : {meta['model_label']} / {args.mode} (dtype={args.dtype}, opt={args.optimizer})\n"
        f"  patch_hf          : {patch_summary}\n"
        f"  Shape             : B={args.batch_size}, grad_accum={args.grad_accum}, S={meta['seq_len']} "
        f"({stats.tokens_per_step:,} tok/step)\n"
        f"  Loss              : {losses[0]:.4f} -> {losses[-1]:.4f}\n"
        f"  Step time         : mean={mean_s * 1e3:.2f} ms, median={median_s * 1e3:.2f} ms\n"
        f"  Throughput        : {tok_s:,.1f} tok/s | {tflops:.3f} TFLOP/s{mfu_s}\n"
        f"  Peak VRAM         : {peak_gib:.2f} GiB\n"
        f"  CPU fallbacks     : total={fb_after} (steady={fb_after - fb_before}) | "
        f"steady hipMallocs={None if hm_before is None or hm_after is None else hm_after - hm_before}"
    )
    if adapter_check is not None:
        print(
            f"  Adapter roundtrip : PASS ({adapter_check['tensors_checked']} tensors, "
            f"{adapter_check['file_bytes']:,} bytes)"
        )

    return {
        "label": label,
        "patch_hf": patch_summary,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "mean_step_ms": mean_s * 1e3,
        "median_step_ms": median_s * 1e3,
        "tokens_per_sec": tok_s,
        "achieved_tflops": tflops,
        "mfu_pct": mfu,
        "peak_vram_bytes": peak_mem,
        "cpu_fallback_count": fb_after,
        "steady_cpu_fallbacks": fb_after - fb_before,
        "steady_hip_mallocs": None if hm_before is None or hm_after is None else hm_after - hm_before,
        "adapter_roundtrip": adapter_check,
    }


# ---------------------------------------------------------------------------
# Task 2: GRPO (DeepSeek-R1 / trl.GRPOTrainer RLVR loop)
# ---------------------------------------------------------------------------

def _logits_kwargs(model: nn.Module, count: int) -> dict[str, int]:
    # PEFT passes model kwargs through to the underlying causal LM.
    # A generic **kwargs alone does not establish support on older models.
    get_base = getattr(model, "get_base_model", None)
    base = get_base() if callable(get_base) else model
    try:
        params = inspect.signature(base.forward).parameters
    except (TypeError, ValueError):
        return {}
    return {"logits_to_keep": count} if "logits_to_keep" in params else {}


def compute_per_token_logps(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    runtime: DeviceRuntime,
    dtype_name: str,
    score_group_size: int = 1,
    fp32_logps: bool = False,
) -> torch.Tensor:
    """Compute per-token log-probabilities for completion tokens.

    For grouped scoring the caller supplies adjacent completions of each
    identical prompt, as produced by generate_grpo_completions. Recompute
    the prefix on every call so gradients flow into the current policy.

    Uses ``-F.cross_entropy(..., reduction="none")`` directly on the completion
    prediction logits so no ``log_softmax`` buffer or ``torch.gather`` op is
    needed, guaranteeing 0 CPU fallbacks on ``device="aurora"``.
    """
    comp_len = full_ids.shape[1] - prompt_len
    with runtime.autocast_context(dtype_name):
        if score_group_size > 1:
            pred_logits = _grouped_logits(model, full_ids, prompt_len, score_group_size)
        else:
            keep = _logits_kwargs(model, comp_len + 1)
            out = model(input_ids=full_ids, labels=None, use_cache=False, **keep)
            pred_logits = out.logits[:, -(comp_len + 1) : -1, :].contiguous()
    targets = full_ids[:, prompt_len:].contiguous()
    vocab = pred_logits.shape[-1]
    # Near log p = -10, rounding to BF16 quantizes log ratios in steps
    # of 0.0625. A single step can flip PPO clipping at log(1.2).
    # Preserve the loss precision before taking the policy difference.
    if fp32_logps or score_group_size > 1:
        pred_logits = pred_logits.float()
    nll = F.cross_entropy(
        pred_logits.reshape(-1, vocab),
        targets.reshape(-1),
        reduction="none",
    )
    return (-nll).view(full_ids.shape[0], comp_len).to(torch.float32)


def _rollout_cache(output: Any) -> tuple[str, Any]:
    state = getattr(output, "cache", None)
    if state is not None:
        return "cache", state
    state = getattr(output, "past_key_values", None)
    if state is None:
        raise RuntimeError("--rollout-cache requires a model that returns a KV cache")
    return "past_key_values", state


class _PackedAttention(torch.overrides.TorchFunctionMode):
    """Expand branches only for SDPA, where each needs its own causal triangle."""

    def __init__(self, prompt_len: int, group: int, completion: int, mask: torch.Tensor):
        super().__init__()
        self.prompt_len = prompt_len
        self.group = group
        self.completion = completion
        self.mask = mask
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        if len(args) != 3 or kwargs.get("attn_mask") is not self.mask or kwargs.get("dropout_p", 0):
            raise ValueError("Packed scoring requires unmodified SDPA mask and zero dropout")
        q, k, v = args
        p, g, c = self.prompt_len, self.group, self.completion
        b, h, length, d = q.shape
        if length != p + g * c or any(
            t.dim() != 4 or t.size(0) != b or t.shape[-2:] != (length, d) for t in (k, v)
        ):
            raise ValueError("Packed scoring requires full-length attention")
        self.calls += 1

        def expand(x):
            heads = x.size(1)
            tails = x[:, :, p:].reshape(b, heads, g, c, d).transpose(1, 2)
            return torch.cat((
                x[:, :, :p].repeat_interleave(g, dim=0),
                tails.reshape(b * g, heads, c, d),
            ), dim=2)

        out = func(expand(q), expand(k), expand(v), **dict(kwargs, attn_mask=None, is_causal=True))
        # All prefix outputs agree by causality. The shared prefix will
        # receive gradients from every branch at the following layer.
        tails = out[:, :, p:].reshape(b, g, h, c, d).transpose(1, 2)
        return torch.cat((out[::g, :, :p], tails.reshape(b, h, g * c, d)), dim=2)


def _packed_logits(model: nn.Module, ids: torch.Tensor, p: int, g: int) -> torch.Tensor:
    """Keep one prefix and G independent tails through the token-wise layers."""
    if ids.device.type == "aurora" and os.environ.get("AURORA_HIP_GEMM_SPLITK") != "0":
        raise ValueError("Packed scoring requires AURORA_HIP_GEMM_SPLITK=0 for consistent reductions")
    b, c = ids.size(0) // g, ids.size(1) - p
    packed = torch.cat((ids[::g, :p], ids[:, p:].reshape(b, g * c)), dim=1)
    pos = torch.arange(p + c, device=ids.device)
    positions = torch.cat((pos[:p], pos[p:].expand(g, c).contiguous().reshape(-1))).unsqueeze(0)
    # The rank-four sentinel bypasses packed-sequence inference in HF.
    # Refuse models that consume or transform it outside the scoped SDPA.
    mask = torch.ones(1, 1, 1, 1, dtype=torch.bool, device=ids.device)
    with _PackedAttention(p, g, c, mask) as mode:
        out = model(input_ids=packed, position_ids=positions, attention_mask=mask,
                    use_cache=False, **_logits_kwargs(model, g * c + 1))
    if mode.calls != model.config.num_hidden_layers:
        raise ValueError("Packed scoring needs SDPA in every layer")
    logits = out.logits[:, -(g * c + 1):]
    first = logits[:, :1].repeat_interleave(g, dim=0)
    tails = logits[:, 1:].reshape(b * g, c, -1)
    return torch.cat((first, tails[:, :-1]), dim=1)


class _SuffixAttention(torch.overrides.TorchFunctionMode):
    """Keep the grouped suffix on Aurora's causal FlashAttention path.

    Aurora's causal SDPA aligns Q and K at the upper left. Empty query
    rows align the suffix with its absolute positions, preserving the
    original dot-product reduction without repeating any prompt MLPs.
    This mode is scoped to the unpadded, full-attention GRPO suffix.
    """

    def __init__(self, prompt_len: int, mask: torch.Tensor):
        super().__init__()
        self.prompt_len = prompt_len
        self.mask = mask
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention and len(args) == 3:
            q, k, v = args
            mask = kwargs.get("attn_mask")
            # Transformers 4.x takes a full-length slice of the mask. Only
            # accept views of our own storage with identical element mapping.
            same_mask = mask is self.mask or (
                isinstance(mask, torch.Tensor) and mask.device == self.mask.device
                and mask.dtype == self.mask.dtype and mask.shape == self.mask.shape
                and mask.stride() == self.mask.stride() and mask.data_ptr() == self.mask.data_ptr()
            )
            if (
                same_mask
                and q.shape[-2] == self.mask.shape[-2] and k.shape[-2] == self.mask.shape[-1]
                and not kwargs.get("dropout_p", 0)
                and q.shape[-1] in (64, 128, 256)
                and q.dtype in (torch.float16, torch.bfloat16)
            ):
                self.calls += 1
                padding = q.new_zeros((*q.shape[:-2], self.prompt_len, q.size(-1)))
                padded = torch.cat((padding, q), dim=-2)
                out = func(padded, k, v, **dict(kwargs, attn_mask=None, is_causal=True))
                return out[..., self.prompt_len:, :]
        return func(*args, **kwargs)


def _grouped_logits(
    model: nn.Module, full_ids: torch.Tensor, prompt_len: int, group_size: int
) -> torch.Tensor:
    """Score a group with one differentiable prefix and independent suffixes."""
    if full_ids.shape[0] % group_size or prompt_len < 1 or prompt_len >= full_ids.shape[1]:
        raise ValueError("Grouped scoring requires complete groups and nonempty prompts and completions")
    if os.environ.get("AURORA_HIP_GRPO_PACKED") == "1":
        return _packed_logits(model, full_ids, prompt_len, group_size)
    prompts = full_ids[::group_size, :prompt_len].contiguous()
    prefix = model(input_ids=prompts, use_cache=True, **_logits_kwargs(model, 1))
    # The last prompt position predicts the first token in every completion.
    first = prefix.logits[:, -1:, :].repeat_interleave(group_size, dim=0)
    if full_ids.shape[1] == prompt_len + 1:
        return first

    key, cache = _rollout_cache(prefix)
    repeat = getattr(cache, "batch_repeat_interleave", None)
    if not callable(repeat):
        raise ValueError("Grouped scoring requires a cache with batch_repeat_interleave")
    repeat(group_size)
    # Process the complete tail to keep the normal projection tile shape.
    # The last output has no target and is discarded.
    tail_ids = full_ids[:, prompt_len:].contiguous()
    mode = nullcontext()
    options = {}
    if full_ids.device.type == "aurora":
        # Use a unique mask so the mode can only replace this exact causal
        # pattern. Other masks stay on SDPA.
        pos = torch.arange(full_ids.shape[1], device=full_ids.device)
        mask = (pos[prompt_len:, None] >= pos[None, :])[None, None]
        mode = _SuffixAttention(prompt_len, mask)
        options = {"attention_mask": mask}
    with mode:
        tail = model(input_ids=tail_ids, use_cache=True, **{key: cache}, **options)
    if isinstance(mode, _SuffixAttention) and first.dtype in (torch.bfloat16, torch.float16):
        if mode.calls != model.config.num_hidden_layers:
            raise ValueError("Grouped scoring needs causal SDPA in every layer on Aurora")
    return torch.cat((first, tail.logits[:, :-1]), dim=1)


@contextmanager
def _checkpointed_rollout(model: nn.Module):
    # Older Transformers suppress KV caching in checkpointed training
    # even under no_grad. Preserve mixed train/eval states on every exit.
    training = [module for module in model.modules() if module.training]
    try:
        for module in training:
            module.training = False
        yield
    finally:
        for module in training:
            module.training = True


@torch.no_grad()
def generate_grpo_completions(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    group_size: int,
    completion_len: int,
    temperature: float,
    runtime: DeviceRuntime,
    dtype_name: str,
    *,
    rollout_cache: bool = False,
    checkpointed: bool | None = None,
) -> torch.Tensor:
    """Autoregressively generate ``G`` completions per prompt on GPU.

    Uses Gumbel-Max sampling (``argmax(logits / T - log(-log(U)))``) when
    ``temperature > 0``, which is mathematically identical to categorical
    sampling while using only native GPU ops (no ``torch.multinomial``).
    """
    # Expand [B_p, L_p] -> [B_p * G, L_p]
    cur = prompt_ids.unsqueeze(1).expand(-1, group_size, -1).reshape(-1, prompt_ids.shape[1]).contiguous()
    keep = _logits_kwargs(model, 1)
    cache = {}
    # The policy is fixed during generation. Keep autocast's weight casts
    # for the rollout, then release them before scoring and updates.
    if checkpointed is None and rollout_cache:
        checkpointed = getattr(model, "is_gradient_checkpointing", False)
    mode = _checkpointed_rollout(model) if rollout_cache and checkpointed else nullcontext()
    with mode, runtime.autocast_context(dtype_name):
        for step in range(completion_len):
            shared_prompt = rollout_cache and step == 0 and group_size > 1
            inputs = cur[:, -1:].contiguous() if cache else cur
            out = model(
                input_ids=prompt_ids if shared_prompt else inputs,
                labels=None, use_cache=rollout_cache, **keep, **cache,
            )
            if rollout_cache and step + 1 < completion_len:
                # Transformers renamed past_key_values to cache. Pass the
                # returned object back under the matching keyword.
                key, state = _rollout_cache(out)
                if shared_prompt:
                    repeat = getattr(state, "batch_repeat_interleave", None)
                    if callable(repeat):
                        repeat(group_size)
                    else:
                        # Legacy cache layouts are model-specific.
                        shared_prompt = False
                        out = model(input_ids=cur, labels=None, use_cache=True, **keep)
                        key, state = _rollout_cache(out)
                cache = {key: state}
            next_logits = out.logits[:, -1, :].to(torch.float32)
            if shared_prompt:
                next_logits = next_logits.repeat_interleave(group_size, dim=0)
            if temperature > 0.0:
                u = torch.empty_like(next_logits).uniform_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                next_tok = (next_logits / temperature + gumbel).argmax(dim=-1, keepdim=True)
            else:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, next_tok], dim=1)
    return cur


def verifiable_grpo_reward(
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    group_size: int,
    vocab_size: int,
) -> torch.Tensor:
    """Deterministic verifiable RLVR reward function (runs natively on GPU).

    Scores each completion on three verifiable criteria:
    1. Target checksum match: ``(sum(completion_ids) + sum(prompt_ids)) % 7 == 0`` (+1.0)
    2. Even-token ratio alignment with prompt parity (+0.5 * fraction)
    3. Format bonus for ending with an even token < vocab_size // 2 (+0.25)
    """
    b_p = prompt_ids.shape[0]
    prompts_rep = (
        prompt_ids.unsqueeze(1)
        .expand(-1, group_size, -1)
        .reshape(b_p * group_size, -1)
    )
    p_sum = prompts_rep.sum(dim=-1)
    c_sum = completion_ids.sum(dim=-1)
    r_checksum = ((p_sum + c_sum).remainder(7) == 0).to(torch.float32)

    target_parity = p_sum.remainder(2).unsqueeze(-1)
    parity_match = (completion_ids.remainder(2) == target_parity).to(torch.float32).mean(dim=-1)

    last_tok = completion_ids[:, -1]
    r_format = ((last_tok.remainder(2) == 0) & (last_tok < (vocab_size // 2))).to(torch.float32)

    rewards = r_checksum + 0.5 * parity_match + 0.25 * r_format
    return rewards.view(b_p, group_size)


def compute_grpo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Group-relative advantage normalization: ``(r - mean(r)) / (std(r) + 1e-4)``."""
    mean_r = rewards.mean(dim=1, keepdim=True)
    var_r = ((rewards - mean_r) ** 2).mean(dim=1, keepdim=True)
    std_r = var_r.sqrt()
    return ((rewards - mean_r) / (std_r + 1e-4)).reshape(-1, 1)


def compute_reference_logps(
    model: nn.Module,
    ref_model: nn.Module | None,
    full_ids: torch.Tensor,
    prompt_len: int,
    runtime: DeviceRuntime,
    dtype_name: str,
    score_group_size: int = 1,
    fp32_logps: bool = False,
) -> torch.Tensor:
    with torch.no_grad():
        def score(policy):
            return compute_per_token_logps(
                policy, full_ids, prompt_len, runtime, dtype_name, score_group_size, fp32_logps
            )

        if ref_model is not None:
            return score(ref_model)
        # PEFT LoRA: evaluate the frozen base without copying its weights.
        disable_ctx = getattr(model, "disable_adapter", None)
        with disable_ctx() if callable(disable_ctx) else nullcontext():
            return score(model)


def grpo_surrogate_loss(
    per_token_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float,
    kl_beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-R1 / TRL clipped GRPO surrogate + Schulman KL loss."""
    ratio = torch.exp(per_token_logps - old_logps)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)
    log_ratio = ref_logps - per_token_logps
    kl = torch.exp(log_ratio) - log_ratio - 1.0
    loss = (pg_loss + kl_beta * kl).mean()
    return loss, kl.mean().detach()


def _prepare_grpo_policy(
    model: nn.Module, runtime: DeviceRuntime, args: argparse.Namespace
) -> tuple[nn.Module | None, dict[str, Any] | None]:
    if args.share_prompt_scores:
        if not args.rollout_cache or args.group_size < 2:
            raise ValueError("--share-prompt-scores requires --rollout-cache and at least two completions")
        checkpointed = getattr(model, "is_activation_checkpointing", None)
        if checkpointed is None:
            checkpointed = getattr(model, "is_gradient_checkpointing", False)
        if args.grad_checkpoint or checkpointed:
            raise ValueError("--share-prompt-scores requires gradient checkpointing to be off")
        config = getattr(model, "config", None)
        if getattr(config, "model_type", None) not in ("llama", "qwen3"):
            raise ValueError("--share-prompt-scores supports Llama and Qwen3")
        if getattr(config, "use_sliding_window", False) or "sliding_attention" in (
            getattr(config, "layer_types", None) or ()
        ):
            raise ValueError("--share-prompt-scores requires full causal attention")
        # Sequence-dependent RoPE can rotate the same prompt differently
        # when scored alone and when followed by the complete suffix.
        rope = getattr(config, "rope_parameters", None)
        if rope is None:
            rope = getattr(config, "rope_scaling", None)
        if rope and rope.get("rope_type", rope.get("type")) in ("dynamic", "longrope"):
            raise ValueError("--share-prompt-scores requires position scaling independent of sequence length")
    if args.rollout_cache:
        # Reusing first-epoch scores requires a deterministic policy. Also
        # cover loaded checkpoints and programmatic callers without CLI flags.
        config = getattr(model, "config", None)
        if getattr(config, "attention_dropout", 0) or any(
            isinstance(module, nn.Dropout) and module.p > 0 for module in model.modules()
        ):
            raise ValueError("--rollout-cache requires model and adapter dropout to be disabled")
    # The HF patch installs bound methods and module references. Copy the
    # unpatched policy first so the frozen reference owns its own hooks.
    ref_model = None if args.mode == "lora" else copy.deepcopy(model).eval()
    patch_summary = None
    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        patch_summary = aurora_training.patch_hf(model, ce_chunk_size=args.ce_chunk_size)
        if ref_model is not None:
            aurora_training.patch_hf(ref_model, ce_chunk_size=args.ce_chunk_size)
    return ref_model, patch_summary


def run_grpo_parity(
    cpu_model: nn.Module,
    target_model: nn.Module,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
    meta: dict[str, Any],
) -> dict[str, Any]:
    cpu_rt = DeviceRuntime("cpu")
    tols = parity_tolerances(args.dtype)

    cpu_ref = None if args.mode == "lora" else copy.deepcopy(cpu_model).eval()
    tgt_ref, patch_summary = _prepare_grpo_policy(target_model, runtime, args)
    score_group = args.group_size if args.share_prompt_scores else 1
    fp32_logps = args.share_prompt_scores or args.fp32_logps

    cpu_params = [(n, p) for n, p in cpu_model.named_parameters() if p.requires_grad]
    tgt_params = [(n, p) for n, p in target_model.named_parameters() if p.requires_grad]
    cpu_opt = make_optimizer(
        [p for _, p in cpu_params], args.optimizer, args.lr, args.weight_decay, "cpu"
    )
    tgt_opt = make_optimizer(
        [p for _, p in tgt_params], args.optimizer, args.lr, args.weight_decay, runtime.device_name
    )

    if args.strict:
        runtime.set_strict_mode(True)

    worst_loss_abs = 0.0
    worst_grad_abs = 0.0
    worst_grad_cos = 1.0
    worst_kl_abs = 0.0
    failures: list[str] = []

    print(
        f"\n[grpo-parity] Running {args.steps} GRPO step(s) (G={args.group_size}, "
        f"L_p={args.prompt_len}, L_c={args.completion_len}, epochs={args.grpo_epochs}, "
        f"dtype={args.dtype}, patch={patch_summary})"
    )

    for step in range(args.steps):
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 2000 + step)
        prompt_cpu = torch.randint(
            4, meta["vocab_size"], (args.batch_size, args.prompt_len), generator=gen, dtype=torch.long
        )
        # Generate shared completions deterministically so CPU and Aurora compute
        # exact same GRPO policy gradient on identical rollouts, AND also exercise
        # GPU-native Gumbel-Max rollout on Aurora below to verify 0 fallbacks.
        comp_cpu = torch.randint(
            4,
            meta["vocab_size"],
            (args.batch_size * args.group_size, args.completion_len),
            generator=gen,
            dtype=torch.long,
        )
        prompts_rep_cpu = (
            prompt_cpu.unsqueeze(1)
            .expand(-1, args.group_size, -1)
            .reshape(-1, args.prompt_len)
        )
        full_cpu = torch.cat([prompts_rep_cpu, comp_cpu], dim=1).contiguous()
        prompt_tgt = prompt_cpu.to(runtime.device) if runtime.device.type != "cpu" else prompt_cpu.clone()
        full_tgt = full_cpu.to(runtime.device) if runtime.device.type != "cpu" else full_cpu.clone()

        # Verify GPU-native Gumbel-Max generation runs cleanly under strict mode.
        _ = generate_grpo_completions(
            target_model,
            prompt_tgt,
            args.group_size,
            min(4, args.completion_len),
            args.temperature,
            runtime,
            args.dtype,
            rollout_cache=args.rollout_cache,
            checkpointed=args.grad_checkpoint,
        )
        runtime.synchronize()

        r_cpu = verifiable_grpo_reward(prompt_cpu, comp_cpu, args.group_size, meta["vocab_size"])
        r_tgt = verifiable_grpo_reward(
            prompt_tgt, full_tgt[:, args.prompt_len :], args.group_size, meta["vocab_size"]
        )
        adv_cpu = compute_grpo_advantages(r_cpu)
        adv_tgt = compute_grpo_advantages(r_tgt)

        with torch.no_grad():
            old_logps_cpu = compute_per_token_logps(
                cpu_model, full_cpu, args.prompt_len, cpu_rt, args.dtype, fp32_logps=fp32_logps
            )
            # Keep an independent old-policy pass on the CPU oracle.
            old_logps_tgt = None
            if not args.rollout_cache:
                old_logps_tgt = compute_per_token_logps(
                    target_model, full_tgt, args.prompt_len, runtime, args.dtype, fp32_logps=fp32_logps
                )
        ref_logps_cpu = compute_reference_logps(
            cpu_model, cpu_ref, full_cpu, args.prompt_len, cpu_rt, args.dtype, fp32_logps=fp32_logps
        )
        ref_logps_tgt = compute_reference_logps(
            target_model, tgt_ref, full_tgt, args.prompt_len, runtime, args.dtype, score_group, fp32_logps
        )

        for epoch in range(args.grpo_epochs):
            cpu_opt.zero_grad(set_to_none=True)
            tgt_opt.zero_grad(set_to_none=True)

            logps_c = compute_per_token_logps(
                cpu_model, full_cpu, args.prompt_len, cpu_rt, args.dtype, fp32_logps=fp32_logps
            )
            loss_c, kl_c = grpo_surrogate_loss(
                logps_c, old_logps_cpu, ref_logps_cpu, adv_cpu, args.clip_eps, args.kl_beta
            )
            loss_c.backward()

            logps_t = compute_per_token_logps(
                target_model, full_tgt, args.prompt_len, runtime, args.dtype, score_group, fp32_logps
            )
            if old_logps_tgt is None:
                old_logps_tgt = logps_t.detach()
            loss_t, kl_t = grpo_surrogate_loss(
                logps_t, old_logps_tgt, ref_logps_tgt, adv_tgt, args.clip_eps, args.kl_beta
            )
            loss_t.backward()
            runtime.synchronize()

            if args.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    [p for _, p in cpu_params if p.grad is not None], args.max_grad_norm
                )
                torch.nn.utils.clip_grad_norm_(
                    [p for _, p in tgt_params if p.grad is not None], args.max_grad_norm
                )
                runtime.synchronize()

            c_val = float(loss_c.detach().item())
            t_val = float(loss_t.detach().cpu().item())
            kl_c_val = float(kl_c.item())
            kl_t_val = float(kl_t.cpu().item())
            loss_abs = abs(c_val - t_val)
            kl_abs = abs(kl_c_val - kl_t_val)
            worst_loss_abs = max(worst_loss_abs, loss_abs)
            worst_kl_abs = max(worst_kl_abs, kl_abs)

            l_atol, l_rtol = tols["loss"]
            if not (math.isfinite(t_val) and loss_abs <= l_atol + l_rtol * max(abs(c_val), 1.0)):
                failures.append(
                    f"step {step} ep {epoch} loss mismatch: cpu={c_val:.6f} tgt={t_val:.6f} Δ={loss_abs:.3e}"
                )

            step_g_abs = 0.0
            step_g_cos = 1.0
            g_atol, g_rtol = tols["grad"]
            for (name, cp), (_, tp) in zip(cpu_params, tgt_params):
                if cp.grad is None and tp.grad is None:
                    continue
                if cp.grad is None or tp.grad is None:
                    failures.append(f"step {step} ep {epoch} grad None mismatch on {name}")
                    continue
                g_abs, g_cos = tensor_diff_metrics(cp.grad, tp.grad)
                step_g_abs = max(step_g_abs, g_abs)
                step_g_cos = min(step_g_cos, g_cos)
                try:
                    torch.testing.assert_close(
                        tp.grad.detach().cpu().float(),
                        cp.grad.detach().cpu().float(),
                        atol=g_atol,
                        rtol=g_rtol,
                    )
                except AssertionError:
                    failures.append(
                        f"step {step} ep {epoch} grad mismatch on {name}: Δ={g_abs:.3e} cos={g_cos:.6f}"
                    )
            worst_grad_abs = max(worst_grad_abs, step_g_abs)
            worst_grad_cos = min(worst_grad_cos, step_g_cos)

            cpu_opt.step()
            tgt_opt.step()
            runtime.synchronize()

            print(
                f"  step {step + 1}/{args.steps} ep {epoch + 1}/{args.grpo_epochs} | "
                f"loss cpu={c_val:.5f} tgt={t_val:.5f} (Δ={loss_abs:.2e}) | "
                f"KL cpu={kl_c_val:.5f} tgt={kl_t_val:.5f} | "
                f"reward={float(r_tgt.mean().cpu().item()):.3f} | "
                f"grad Δ={step_g_abs:.2e} cos={step_g_cos:.6f}"
            )

    fallbacks = runtime.cpu_fallback_count()
    if args.strict and runtime.device_name == "aurora" and fallbacks != 0:
        failures.append(f"strict zero-fallback violated: cpu_fallback_count={fallbacks}")

    passed = len(failures) == 0
    print(
        f"[grpo-parity] {'PASS' if passed else 'FAIL'}: "
        f"loss_Δ={worst_loss_abs:.3e}, kl_Δ={worst_kl_abs:.3e}, "
        f"grad_Δ={worst_grad_abs:.3e} (min cos={worst_grad_cos:.6f}), fallbacks={fallbacks}"
    )
    for msg in failures[:10]:
        print(f"  ERROR: {msg}", file=sys.stderr)

    return {
        "passed": passed,
        "patch_hf": patch_summary,
        "worst_loss_abs": worst_loss_abs,
        "worst_kl_abs": worst_kl_abs,
        "worst_grad_abs": worst_grad_abs,
        "worst_grad_cos": worst_grad_cos,
        "cpu_fallback_count": fallbacks,
        "failures": failures,
    }


def run_grpo_train(
    model: nn.Module,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
    meta: dict[str, Any],
) -> dict[str, Any]:
    ref_model, patch_summary = _prepare_grpo_policy(model, runtime, args)
    score_group = args.group_size if args.share_prompt_scores else 1
    fp32_logps = args.share_prompt_scores or args.fp32_logps
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(trainable, args.optimizer, args.lr, args.weight_decay, runtime.device_name)

    if args.strict:
        runtime.set_strict_mode(True)

    fb_start = runtime.cpu_fallback_count()
    runtime.reset_peak_memory_stats()

    step_times: list[float] = []
    history: list[dict[str, float]] = []

    print(
        f"\n[grpo] Running {args.steps} RLVR step(s) on {runtime.device_name} "
        f"(model={meta['model_label']}, mode={args.mode}, dtype={args.dtype}, "
        f"B={args.batch_size}, G={args.group_size}, L_p={args.prompt_len}, "
        f"L_c={args.completion_len}, epochs={args.grpo_epochs}, patch={patch_summary})"
    )

    for step in range(args.steps):
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 3000 + step)
        prompts = torch.randint(
            4, meta["vocab_size"], (args.batch_size, args.prompt_len), generator=gen, dtype=torch.long
        )
        if runtime.device.type != "cpu":
            prompts = prompts.to(runtime.device)

        runtime.synchronize()
        t0 = time.perf_counter()

        full_ids = generate_grpo_completions(
            model,
            prompts,
            args.group_size,
            args.completion_len,
            args.temperature,
            runtime,
            args.dtype,
            rollout_cache=args.rollout_cache,
            checkpointed=args.grad_checkpoint,
        )
        comp_ids = full_ids[:, args.prompt_len :]
        rewards = verifiable_grpo_reward(prompts, comp_ids, args.group_size, meta["vocab_size"])
        advantages = compute_grpo_advantages(rewards)

        old_logps = None
        if not args.rollout_cache:
            with torch.no_grad():
                old_logps = compute_per_token_logps(
                    model, full_ids, args.prompt_len, runtime, args.dtype, fp32_logps=fp32_logps
                )
        ref_logps = compute_reference_logps(
            model, ref_model, full_ids, args.prompt_len, runtime, args.dtype, score_group, fp32_logps
        )

        last_loss = 0.0
        last_kl = 0.0
        for epoch in range(args.grpo_epochs):
            optimizer.zero_grad(set_to_none=True)
            logps = compute_per_token_logps(
                model, full_ids, args.prompt_len, runtime, args.dtype, score_group, fp32_logps
            )
            # Cached rollouts require dropout off. Before the first update
            # these are also the old policy's scores. Freeze them once so
            # later epochs still compare against the original policy.
            if old_logps is None:
                old_logps = logps.detach()
            loss, kl = grpo_surrogate_loss(
                logps, old_logps, ref_logps, advantages, args.clip_eps, args.kl_beta
            )
            loss.backward()
            if args.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in trainable if p.grad is not None], args.max_grad_norm
                )
            optimizer.step()
            # Only the final epoch contributes metrics to this rollout.
            if epoch + 1 == args.grpo_epochs:
                last_loss = float(loss.detach().cpu().item())
                last_kl = float(kl.cpu().item())

        runtime.synchronize()
        elapsed = time.perf_counter() - t0
        step_times.append(elapsed)
        mean_r = float(rewards.mean().cpu().item())
        history.append({"loss": last_loss, "kl": last_kl, "reward": mean_r, "step_ms": elapsed * 1e3})
        print(
            f"  step {step + 1:2d}/{args.steps} | loss={last_loss:.5f} | KL={last_kl:.5f} | "
            f"reward={mean_r:.4f} | {elapsed * 1e3:.1f} ms"
        )

    fb_end = runtime.cpu_fallback_count()
    peak_mem = runtime.max_memory_allocated()
    if args.strict and runtime.device_name == "aurora" and fb_end != 0:
        raise AssertionError(f"--strict failed: cpu_fallback_count={fb_end}")

    mean_ms = 1e3 * sum(step_times) / len(step_times)
    peak_gib = (peak_mem / (1024**3)) if peak_mem is not None else float("nan")
    print(
        f"[grpo] Summary: mean_step={mean_ms:.1f} ms | "
        f"reward={history[0]['reward']:.3f} -> {history[-1]['reward']:.3f} | "
        f"KL={history[-1]['kl']:.5f} | peak_vram={peak_gib:.2f} GiB | "
        f"cpu_fallbacks={fb_end} (delta={fb_end - fb_start})"
    )

    return {
        "task": "grpo",
        "share_prompt_scores": args.share_prompt_scores,
        "fp32_logps": fp32_logps,
        "patch_hf": patch_summary,
        "mean_step_ms": mean_ms,
        "history": history,
        "peak_vram_bytes": peak_mem,
        "cpu_fallback_count": fb_end,
        "cpu_fallback_delta": fb_end - fb_start,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HuggingFace SFT & GRPO (RLVR) training showcase on Aurora HIP."
    )
    parser.add_argument("--task", choices=("sft", "grpo"), default="sft", help="Training task.")
    parser.add_argument("--arch", choices=("qwen3", "llama"), default="qwen3", help="HF architecture.")
    parser.add_argument("--size", choices=tuple(SIZE_PRESETS.keys()), default="tiny", help="Size preset.")
    parser.add_argument("--model", type=str, default=None, help="Optional HF model path or Hub ID.")
    parser.add_argument("--mode", choices=("lora", "pretrain"), default="lora", help="LoRA or full pretrain.")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16", help="Compute dtype.")
    parser.add_argument(
        "--patch-hf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable aurora_training.patch_hf(model) acceleration (default: enabled).",
    )
    parser.add_argument(
        "--ab-patch-hf",
        action="store_true",
        help="For --task sft: run an interleaved unpatched vs patch_hf A/B benchmark.",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "adamw8bit"),
        default="adamw",
        help="Optimizer choice (default: adamw).",
    )
    parser.add_argument("--device", choices=("aurora", "cpu", "cuda"), default="aurora", help="Target device.")
    parser.add_argument("--strict", action="store_true", help="Assert zero CPU fallbacks on Aurora.")
    parser.add_argument("--check-parity", action="store_true", help="Verify CPU vs Aurora numerical parity.")
    parser.add_argument("--steps", type=int, default=5, help="Number of training / parity steps.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup steps for benchmarking.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (prompts per step for GRPO).")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length override (SFT).")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (SFT).")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing.")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank r.")
    parser.add_argument("--lora-alpha", type=float, default=32.0, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clip norm (0 disables).")
    parser.add_argument("--ce-chunk-size", type=int, default=1024, help="Chunked CE token chunk size.")
    parser.add_argument(
        "--save-adapter-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify safetensors LoRA adapter save/reload in SFT mode (default: enabled).",
    )
    # GRPO options
    parser.add_argument(
        "--rollout-cache", action="store_true",
        help="Reuse the KV cache within each GRPO rollout. Use with dropout disabled.",
    )
    parser.add_argument(
        "--fp32-logps", action="store_true",
        help="Compute GRPO token log-probabilities in FP32 before PPO clipping. Implied by --share-prompt-scores.",
    )
    parser.add_argument(
        "--share-prompt-scores", action="store_true",
        help="Score the prompt once per group in each policy and reference pass. Requires --rollout-cache.",
    )
    parser.add_argument("--group-size", type=int, default=4, help="GRPO completions per prompt (G).")
    parser.add_argument("--prompt-len", type=int, default=32, help="GRPO prompt length.")
    parser.add_argument("--completion-len", type=int, default=16, help="GRPO completion length.")
    parser.add_argument("--temperature", type=float, default=1.0, help="GRPO sampling temperature (0=greedy).")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="GRPO PPO clip epsilon.")
    parser.add_argument("--kl-beta", type=float, default=0.04, help="GRPO KL penalty weight.")
    parser.add_argument("--grpo-epochs", type=int, default=2, help="GRPO inner update epochs per rollout.")
    parser.add_argument("--peak-tflops", type=float, default=None, help="Hardware peak TFLOP/s for MFU %.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--json", type=str, default=None, help="Write JSON results to path (or '-' for stdout).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if (args.share_prompt_scores or args.fp32_logps) and args.task != "grpo":
        raise ValueError("--share-prompt-scores and --fp32-logps require --task grpo")
    if args.task == "grpo" and args.rollout_cache and args.mode == "lora" and args.lora_dropout:
        raise ValueError("--rollout-cache requires --lora-dropout 0")
    if args.batch_size is None:
        if args.task == "grpo":
            args.batch_size = 2
        else:
            args.batch_size = SIZE_PRESETS[args.size].default_batch_size if args.model is None else 1
    if args.lr is None:
        args.lr = 2e-4 if args.mode == "lora" else 3e-4

    runtime = DeviceRuntime(args.device)

    model, meta = build_hf_model(
        arch=args.arch,
        size_name=args.size,
        model_path=args.model,
        mode=args.mode,
        dtype_name=args.dtype,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        grad_checkpoint=args.grad_checkpoint,
        seed=args.seed,
        seq_len_override=args.seq_len,
    )

    print(
        f"Aurora Post-Training | task={args.task} | model={meta['model_label']} ({meta['arch']}, "
        f"L={meta['n_layers']}, d={meta['d_model']}, H={meta['n_heads']}/{meta['n_kv_heads']}, "
        f"V={meta['vocab_size']}) | mode={args.mode} | dtype={args.dtype} | "
        f"patch_hf={args.patch_hf} | device={runtime.device_name}"
    )

    results: dict[str, Any] = {"task": args.task, "meta": meta}
    exit_code = 0

    if args.task == "sft":
        stats = compute_model_stats(
            model, meta, args.mode, args.batch_size, args.grad_accum, args.lora_rank
        )
        if args.check_parity:
            cpu_twin = copy.deepcopy(model)
            target_model = model.to(runtime.device)
            runtime.synchronize()
            res = run_sft_parity(cpu_twin, target_model, runtime, args, meta)
            results["parity"] = res
            if not res["passed"]:
                exit_code = 1
        elif args.ab_patch_hf:
            # Interleaved A/B: unpatched baseline vs patch_hf on identical initial weights.
            base_state = copy.deepcopy(model.state_dict())
            target_model = model.to(runtime.device)
            runtime.synchronize()
            unpatched = run_sft_benchmark(target_model, runtime, stats, args, meta, enable_patch=False)
            runtime.empty_cache()

            target_model.load_state_dict(base_state)
            target_model = target_model.to(runtime.device)
            runtime.synchronize()
            patched = run_sft_benchmark(target_model, runtime, stats, args, meta, enable_patch=True)

            speedup = patched["tokens_per_sec"] / max(unpatched["tokens_per_sec"], 1e-9)
            vram_u = unpatched["peak_vram_bytes"] or 0
            vram_p = patched["peak_vram_bytes"] or 0
            vram_red = (100.0 * (vram_u - vram_p) / vram_u) if vram_u > 0 else 0.0
            print(
                f"\n[sft-ab] Speedup: {speedup:.2f}x "
                f"({unpatched['tokens_per_sec']:,.1f} -> {patched['tokens_per_sec']:,.1f} tok/s) | "
                f"Peak VRAM: {vram_u / 1024**3:.2f} -> {vram_p / 1024**3:.2f} GiB ({vram_red:+.1f}% saved)"
            )
            results["ab"] = {
                "unpatched": unpatched,
                "patched": patched,
                "speedup": speedup,
                "vram_reduction_pct": vram_red,
            }
        else:
            target_model = model.to(runtime.device)
            runtime.synchronize()
            results["benchmark"] = run_sft_benchmark(
                target_model, runtime, stats, args, meta, enable_patch=args.patch_hf
            )
    else:
        if args.check_parity:
            cpu_twin = copy.deepcopy(model)
            target_model = model.to(runtime.device)
            runtime.synchronize()
            res = run_grpo_parity(cpu_twin, target_model, runtime, args, meta)
            results["parity"] = res
            if not res["passed"]:
                exit_code = 1
        else:
            target_model = model.to(runtime.device)
            runtime.synchronize()
            results["grpo"] = run_grpo_train(target_model, runtime, args, meta)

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
