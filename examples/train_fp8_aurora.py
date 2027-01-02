#!/usr/bin/env python3
"""End-to-end OCP E4M3FN FP8 pretraining & LoRA fine-tuning suite for Aurora HIP.

Demonstrates drop-in FP8 training and fine-tuning of unmodified HuggingFace
``transformers`` causal language models (``Qwen3ForCausalLM`` /
``LlamaForCausalLM``) backed by ``torch_aurora.fp8.FP8Linear``,
``aurora_training.convert_model_fp8``, ``aurora_training.patch_hf`` (fused RMSNorm, RoPE, SwiGLU,
and chunked cross-entropy), and ``AdamW`` / ``AdamW8bit`` on
``device="aurora"`` with **zero CPU fallbacks** and **zero steady-state
``hipMalloc``s**.

Supports two training modes:
- ``--mode pretrain``: full FP8 weight training via ``fp8_linear_train`` (full
  autograd ``dX`` + ``dWeight`` + ``dBias``).
- ``--mode lora``: frozen OCP E4M3FN base weights (-48.4% weight VRAM vs BF16,
  ~1.94x compression, far higher precision than 4-bit NF4) + trainable FP32
  master LoRA adapters via ``fp8_linear``. Uses streaming ``meta``-device
  initialization so a full 70.5B ``Llama-3-70B`` (``70b-fp8-lora``) fits in
  ~73 GiB on a 128 GB Apple M5 Max.

Includes:
- Native Vulkan/Aurora FP8 hardware capability probe (``fp8_capabilities()``).
- ``--check-parity``: compares FP8 training loss, gradients, updated weights,
  and ``to_linear()`` restoration against a seeded BF16/FP16 reference twin.
- ``--compare-bf16``: isolated peak VRAM + interleaved AB/BA throughput
  comparison between dense BF16 and FP8.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import resource
import statistics
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model presets (tiny -> 125m -> 1b -> 7b-fp8-lora -> 32b-fp8-lora -> 70b-fp8-lora)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fp8Preset:
    name: str
    default_arch: str
    default_mode: str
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


FP8_PRESETS: dict[str, Fp8Preset] = {
    "tiny": Fp8Preset(
        name="tiny",
        default_arch="llama",
        default_mode="pretrain",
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
    "125m": Fp8Preset(
        name="125m",
        default_arch="qwen3",
        default_mode="pretrain",
        n_layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        vocab_size=32000,
        seq_len=512,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=False,
        default_batch_size=2,
    ),
    "1b": Fp8Preset(
        name="1b",
        default_arch="llama",
        default_mode="pretrain",
        n_layers=22,
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        d_ff=5632,
        vocab_size=32000,
        seq_len=1024,
        rope_theta=500_000.0,
        rms_norm_eps=1e-5,
        tie_embeddings=True,
        default_batch_size=1,
    ),
    "7b-fp8-lora": Fp8Preset(
        name="7b-fp8-lora",
        default_arch="llama",
        default_mode="lora",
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
    "32b-fp8-lora": Fp8Preset(
        name="32b-fp8-lora",
        default_arch="qwen3",
        default_mode="lora",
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
    "70b-fp8-lora": Fp8Preset(
        name="70b-fp8-lora",
        default_arch="llama",
        default_mode="lora",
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
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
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
                    "Build & install `torch_aurora` or run with --device cpu."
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

    def device_description(self) -> str:
        if self.device_name == "aurora":
            fn = self._aurora_attr("get_device_name")
            if callable(fn):
                try:
                    return str(fn())
                except Exception:
                    pass
            return "Aurora HIP Device"
        return "CPU"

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
# HuggingFace config & model builders (FP8 and dense BF16 reference)
# ---------------------------------------------------------------------------

def _build_hf_config(preset: Fp8Preset, arch: str, seq_len: int, attn_impl: str):
    try:
        import transformers
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "This example requires HuggingFace `transformers`. "
            "Install with: uv pip install transformers"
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


def _enable_grad_checkpointing(model: nn.Module) -> None:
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


class DenseLoraLinear(nn.Module):
    """Frozen dense BF16/FP16 linear + trainable FP32 LoRA adapter (for BF16 comparisons)."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int,
        lora_alpha: float,
        lora_dropout: float = 0.0,
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_A: torch.Tensor | None = None,
        lora_B: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = (float(lora_alpha) / float(r)) if r > 0 else 0.0
        self.lora_dropout_p = float(lora_dropout)
        self.compute_dtype = compute_dtype
        self.lora_dropout: nn.Module = (
            nn.Dropout(p=self.lora_dropout_p) if self.lora_dropout_p > 0.0 else nn.Identity()
        )

        dev = base.weight.device
        self.register_buffer(
            "weight",
            base.weight.detach().to(device=dev, dtype=compute_dtype).clone().contiguous(),
        )
        if base.bias is not None:
            self.register_buffer(
                "bias",
                base.bias.detach().to(device=dev, dtype=compute_dtype).clone().contiguous(),
            )
        else:
            self.register_buffer("bias", None)

        if self.r > 0:
            if lora_A is not None:
                a_init = lora_A.detach().to(device=dev, dtype=torch.float32).clone()
            else:
                a_init = torch.empty((self.r, self.in_features), dtype=torch.float32, device=dev)
                bound = 1.0 / math.sqrt(float(self.in_features))
                a_init.uniform_(-bound, bound)
            if lora_B is not None:
                b_init = lora_B.detach().to(device=dev, dtype=torch.float32).clone()
            else:
                b_init = torch.zeros((self.out_features, self.r), dtype=torch.float32, device=dev)
            self.lora_A = nn.Parameter(a_init)
            self.lora_B = nn.Parameter(b_init)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "aurora" and torch.is_autocast_enabled("aurora"):
            dt = torch.get_autocast_dtype("aurora")
        elif x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
            dt = torch.get_autocast_dtype("cpu")
        else:
            dt = self.compute_dtype
        x_c = x if x.dtype == dt else x.to(dt)
        w_c = self.weight if self.weight.dtype == dt else self.weight.to(dt)
        b_c = None if self.bias is None else (self.bias if self.bias.dtype == dt else self.bias.to(dt))
        base = F.linear(x_c, w_c, b_c)
        if self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return base
        out_dt = base.dtype
        x_lora = x_c if x_c.dtype == out_dt else x_c.to(out_dt)
        if self.lora_dropout_p > 0.0 and self.training:
            x_lora = self.lora_dropout(x_lora)
        a_w = self.lora_A if self.lora_A.dtype == out_dt else self.lora_A.to(out_dt)
        b_w = self.lora_B if self.lora_B.dtype == out_dt else self.lora_B.to(out_dt)
        lora_out = F.linear(F.linear(x_lora, a_w), b_w)
        if self.scaling != 1.0:
            lora_out = lora_out * self.scaling
        return base + lora_out


def _collect_fp8_model_meta(
    model: nn.Module,
    *,
    preset_name: str,
    arch: str,
    mode: str,
    tf_version: str,
    seq_len: int,
    args: argparse.Namespace,
    runtime: DeviceRuntime,
    init_time_s: float,
    patch_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    from torch_aurora.fp8 import FP8Linear  # type: ignore[import-not-found]

    fp8_linear_actual_bytes = 0
    fp8_linear_packed_bytes = 0
    dense_bf16_linear_bytes = 0
    fp8_linear_params = 0
    fp8_layers = 0
    lora_param_bytes = 0
    for mod in model.modules():
        if isinstance(mod, FP8Linear):
            fp8_layers += 1
            fp8_linear_actual_bytes += mod.quantized_weight_bytes()
            fp8_linear_packed_bytes += mod.fp8_storage_bytes()
            dense_bf16_linear_bytes += mod.dense_weight_bytes(torch.bfloat16)
            fp8_linear_params += mod.out_features * mod.in_features
            if mod.lora_A is not None:
                lora_param_bytes += mod.lora_A.numel() * mod.lora_A.element_size()
            if mod.lora_B is not None:
                lora_param_bytes += mod.lora_B.numel() * mod.lora_B.element_size()

    seen_p: set[int] = set()
    non_fp8_base_bytes = 0
    non_fp8_base_params = 0
    trainable_params = 0
    for mod_name, mod in model.named_modules():
        for pname, p in mod._parameters.items():
            if p is None:
                continue
            pid = id(p)
            if pid in seen_p:
                continue
            seen_p.add(pid)
            if p.requires_grad:
                trainable_params += p.numel()
            if isinstance(mod, FP8Linear) and pname in ("weight", "bias", "lora_A", "lora_B"):
                continue
            non_fp8_base_params += p.numel()
            non_fp8_base_bytes += p.numel() * p.element_size()

    total_base_params = fp8_linear_params + non_fp8_base_params
    total_fp8_weight_bytes = fp8_linear_actual_bytes + non_fp8_base_bytes
    total_dense_bf16_bytes = dense_bf16_linear_bytes + non_fp8_base_params * 2
    fp8_compression_ratio = (
        dense_bf16_linear_bytes / fp8_linear_packed_bytes
        if fp8_linear_packed_bytes > 0
        else 1.0
    )
    total_compression_ratio = (
        total_dense_bf16_bytes / total_fp8_weight_bytes
        if total_fp8_weight_bytes > 0
        else 1.0
    )

    return {
        "preset": preset_name,
        "arch": getattr(model.config, "model_type", arch),
        "mode": mode,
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
        "fp8_layers": fp8_layers,
        "block_size": int(args.block_size),
        "lora_rank": int(args.lora_rank) if mode == "lora" else 0,
        "lora_alpha": float(args.lora_alpha) if mode == "lora" else 0.0,
        "init_time_s": init_time_s,
        "init_peak_memory_bytes": runtime.max_memory_allocated(),
        "total_base_params": total_base_params,
        "fp8_linear_params": fp8_linear_params,
        "trainable_params": trainable_params,
        "fp8_linear_actual_bytes": fp8_linear_actual_bytes,
        "fp8_linear_packed_bytes": fp8_linear_packed_bytes,
        "dense_bf16_linear_bytes": dense_bf16_linear_bytes,
        "non_fp8_base_bytes": non_fp8_base_bytes,
        "total_fp8_weight_bytes": total_fp8_weight_bytes,
        "total_dense_bf16_bytes": total_dense_bf16_bytes,
        "lora_param_bytes": lora_param_bytes,
        "linear_compression_ratio": fp8_compression_ratio,
        "total_compression_ratio": total_compression_ratio,
        "patch_hf": patch_summary,
    }


def build_fp8_model(
    preset: Fp8Preset,
    arch: str,
    mode: str,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct a HuggingFace CausalLM on ``meta`` and stream-convert to :class:`FP8Linear`."""
    from aurora_training.fp8 import (  # type: ignore[import-not-found]
        DEFAULT_FP8_TARGET_MODULES,
        convert_model_fp8,
    )

    seq_len = args.seq_len or preset.seq_len
    cfg, model_cls, tf_version = _build_hf_config(preset, arch, seq_len, args.attn_impl)
    compute_dtype = DTYPE_MAP[args.dtype]

    t0 = time.perf_counter()
    with torch.device("meta"):
        model = model_cls(cfg)
    model.config.use_cache = False

    convert_model_fp8(
        model,
        mode=mode,
        target_modules=DEFAULT_FP8_TARGET_MODULES,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        block_size=args.block_size,
        compute_dtype=compute_dtype,
        lora_dtype=torch.float32,
        device=runtime.device,
        from_meta_init=True,
        init_std=0.02,
        seed=args.seed,
        release_temp_cache=True,
    )

    if args.grad_checkpoint:
        _enable_grad_checkpointing(model)

    patch_summary: dict[str, Any] | None = None
    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        patch_summary = aurora_training.patch_hf(
            model,
            ce_chunk_size=args.ce_chunk_size,
            qlora=False,
        )

    runtime.synchronize()
    init_time_s = time.perf_counter() - t0
    meta = _collect_fp8_model_meta(
        model,
        preset_name=preset.name,
        arch=arch,
        mode=mode,
        tf_version=tf_version,
        seq_len=seq_len,
        args=args,
        runtime=runtime,
        init_time_s=init_time_s,
        patch_summary=patch_summary,
    )
    return model, meta


def build_dense_bf16_model(
    preset: Fp8Preset,
    arch: str,
    mode: str,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
) -> tuple[nn.Module, int]:
    """Construct a matching dense BF16/FP16 HuggingFace model (pretrain or dense LoRA)."""
    from aurora_training.fp8 import DEFAULT_FP8_TARGET_MODULES  # type: ignore[import-not-found]

    seq_len = args.seq_len or preset.seq_len
    cfg, model_cls, _ = _build_hf_config(preset, arch, seq_len, args.attn_impl)
    compute_dtype = DTYPE_MAP[args.dtype]

    torch.manual_seed(args.seed)
    model = model_cls(cfg)
    model.config.use_cache = False
    model.to(device=runtime.device, dtype=compute_dtype)

    if mode == "lora":
        target_set = set(DEFAULT_FP8_TARGET_MODULES)
        for p in model.parameters():
            p.requires_grad_(False)
        for parent_name, parent in list(model.named_modules()):
            for child_name, child in list(parent._modules.items()):
                if type(child) is nn.Linear and child_name in target_set:
                    setattr(
                        parent,
                        child_name,
                        DenseLoraLinear(
                            child,
                            r=args.lora_rank,
                            lora_alpha=args.lora_alpha,
                            lora_dropout=args.lora_dropout,
                            compute_dtype=compute_dtype,
                        ),
                    )
    else:
        for p in model.parameters():
            if p.is_floating_point():
                p.requires_grad_(True)

    if args.grad_checkpoint:
        _enable_grad_checkpointing(model)

    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        aurora_training.patch_hf(
            model,
            ce_chunk_size=args.ce_chunk_size,
            qlora=False,
        )

    runtime.synchronize()

    seen: set[int] = set()
    weight_bytes = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in seen:
            continue
        seen.add(id(t))
        weight_bytes += t.numel() * t.element_size()
    return model, weight_bytes


# ---------------------------------------------------------------------------
# Exact FLOP accounting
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


def compute_model_stats(
    meta: dict[str, Any],
    mode: str,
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
    attn_flops = 12 * n_layers * batch_size * grad_accum * n_heads * (seq_len**2) * head_dim

    if mode == "pretrain":
        gemm_flops = 6 * n_active * tokens_per_step
    else:
        lora_params = meta["trainable_params"]
        layer0_qkv_lora_a = 3 * r * d
        n_base_bwd = n_active - (0 if grad_checkpoint else n_layer_qkv)
        gemm_flops = (
            2 * n_active
            + 2 * n_base_bwd
            + 6 * lora_params
            - (0 if grad_checkpoint else 2 * layer0_qkv_lora_a)
        ) * tokens_per_step

    return ModelStats(
        total_base_params=meta["total_base_params"],
        trainable_params=meta["trainable_params"],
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
        from aurora_training import AdamW8bit  # type: ignore[import-not-found]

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


def run_train_step(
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
# Parity verification: FP8 training loss & grads vs BF16 reference
# ---------------------------------------------------------------------------

def tensor_diff_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float]:
    a = ref.detach().cpu().to(torch.float64).reshape(-1)
    b = got.detach().cpu().to(torch.float64).reshape(-1)
    diff = (a - b).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    na = float(a.norm().item())
    nb = float(b.norm().item())
    rel_l2 = float(diff.norm().item() / max(na, 1e-12)) if diff.numel() else 0.0
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = max(-1.0, min(1.0, float(torch.dot(a, b).item() / (na * nb))))
    return max_abs, rel_l2, cos


def run_parity_check(
    preset: Fp8Preset,
    arch: str,
    mode: str,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Compare FP8 training loss, gradients, updated params, and ``to_linear()`` vs BF16 ref."""
    from aurora_training.fp8 import (  # type: ignore[import-not-found]
        DEFAULT_FP8_TARGET_MODULES,
        convert_model_fp8,
    )
    from torch_aurora.fp8 import FP8Linear

    seq_len = args.seq_len or preset.seq_len
    batch_size = args.batch_size or preset.default_batch_size
    compute_dtype = DTYPE_MAP[args.dtype]
    cfg, model_cls, _ = _build_hf_config(preset, arch, seq_len, args.attn_impl)

    # 1. Construct seeded dense BF16/FP16 reference model on CPU.
    torch.manual_seed(args.seed)
    ref_model = model_cls(cfg)
    ref_model.config.use_cache = False
    ref_model.to(dtype=compute_dtype)

    # Deep-copy exact initial dense weights for the FP8 model.
    fp8_model = copy.deepcopy(ref_model)
    convert_model_fp8(
        fp8_model,
        mode=mode,
        target_modules=DEFAULT_FP8_TARGET_MODULES,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        block_size=args.block_size,
        compute_dtype=compute_dtype,
        lora_dtype=torch.float32,
        device=runtime.device,
        from_meta_init=False,
        seed=args.seed + 1000,
        release_temp_cache=True,
    )

    # In LoRA mode, mirror the exact LoRA A/B weights on the dense BF16 ref model.
    if mode == "lora":
        fp8_mods = dict(fp8_model.named_modules())
        for p in ref_model.parameters():
            p.requires_grad_(False)
        for name, ref_mod in list(ref_model.named_modules()):
            src_mod = fp8_mods.get(name)
            if isinstance(src_mod, FP8Linear) and isinstance(ref_mod, nn.Linear):
                parent_name, _, child_name = name.rpartition(".")
                parent = ref_model.get_submodule(parent_name) if parent_name else ref_model
                setattr(
                    parent,
                    child_name,
                    DenseLoraLinear(
                        ref_mod,
                        r=src_mod.r,
                        lora_alpha=src_mod.lora_alpha,
                        lora_dropout=0.0,
                        compute_dtype=compute_dtype,
                        lora_A=src_mod.lora_A,
                        lora_B=src_mod.lora_B,
                    ),
                )

    if args.grad_checkpoint:
        _enable_grad_checkpointing(fp8_model)
        _enable_grad_checkpointing(ref_model)

    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        aurora_training.patch_hf(
            fp8_model,
            ce_chunk_size=args.ce_chunk_size,
            qlora=False,
        )

    runtime.synchronize()

    # Enable strict mode before probing & training so every Aurora op is verified.
    if args.strict:
        runtime.set_strict_mode(True)
    fallbacks_start = runtime.cpu_fallback_count()

    # 2. Verify `to_linear()` forward parity on the first FP8Linear layer.
    first_fp8: FP8Linear | None = None
    for mod in fp8_model.modules():
        if isinstance(mod, FP8Linear):
            first_fp8 = mod
            break

    to_linear_max_abs = 0.0
    to_linear_cos = 1.0
    if first_fp8 is not None:
        with torch.no_grad():
            if mode == "pretrain":
                restored = first_fp8.to_linear(dtype=compute_dtype)
                to_linear_max_abs, _, to_linear_cos = tensor_diff_metrics(
                    first_fp8.weight, restored.weight
                )
            else:
                x_probe = torch.randn(
                    2, 16, first_fp8.in_features, dtype=compute_dtype, device=runtime.device
                )
                y_fp8 = first_fp8(x_probe)
                restored = first_fp8.to_linear(dtype=compute_dtype)
                y_restored = restored(x_probe)
                runtime.synchronize()
                to_linear_max_abs, _, to_linear_cos = tensor_diff_metrics(y_restored, y_fp8)

    ref_params = [(n, p) for n, p in ref_model.named_parameters() if p.requires_grad]
    tgt_params = [(n, p) for n, p in fp8_model.named_parameters() if p.requires_grad]
    assert [n for n, _ in ref_params] == [n for n, _ in tgt_params], (
        "Trainable parameter name mismatch between BF16 reference and FP8 model"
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
    cpu_runtime = DeviceRuntime("cpu")

    steps = max(2, args.steps)  # >= 2 ensures non-zero d(lora_A) in LoRA mode on step 2!
    print(
        f"\n[parity] Running {steps} step(s): dense {args.dtype.upper()} CPU ref vs "
        f"{runtime.device_name} FP8 E4M3FN (mode={mode}, block_size={args.block_size}, "
        f"opt={args.optimizer}, patch_hf={args.patch_hf})"
    )
    print(f"  to_linear() check: max_abs Δ={to_linear_max_abs:.3e}, cos={to_linear_cos:.6f}")

    worst_loss_abs = 0.0
    worst_loss_rel = 0.0
    worst_grad_min_cos = 1.0
    worst_grad_mean_cos = 1.0
    worst_param_min_cos = 1.0
    nonzero_grads_seen = False
    nonzero_da_seen = mode != "lora"
    failures: list[str] = []

    if to_linear_cos < 0.999:
        failures.append(f"to_linear() parity failed: max_abs={to_linear_max_abs:.3e} cos={to_linear_cos:.6f}")

    for step in range(steps):
        cpu_batches: list[torch.Tensor] = []
        tgt_batches: list[torch.Tensor] = []
        for accum in range(args.grad_accum):
            bseed = args.seed + 10_000 + step * args.grad_accum + accum
            x_cpu = make_synthetic_input_ids(
                batch_size, seq_len, preset.vocab_size, bseed, torch.device("cpu")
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
                loss_t = fp8_model(input_ids=x_t, labels=x_t, use_cache=False).loss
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
        loss_rel = loss_abs / max(abs(ref_loss), 1e-6)
        worst_loss_abs = max(worst_loss_abs, loss_abs)
        worst_loss_rel = max(worst_loss_rel, loss_rel)
        if not (math.isfinite(tgt_loss) and loss_rel <= 0.05):
            failures.append(
                f"step {step} loss mismatch vs {args.dtype.upper()} ref: "
                f"ref={ref_loss:.6f} fp8={tgt_loss:.6f} abs={loss_abs:.3e} rel={loss_rel:.3%}"
            )

        grad_cos_list: list[float] = []
        grad_rel_l2_list: list[float] = []
        for (name, rp), (_, tp) in zip(ref_params, tgt_params):
            if rp.grad is None or tp.grad is None:
                if rp.grad is not None or tp.grad is not None:
                    failures.append(f"step {step} grad None mismatch on {name}")
                continue
            if not bool(torch.isfinite(tp.grad).all().item()):
                failures.append(f"step {step} non-finite grad on {name}")
                continue
            ref_norm = float(rp.grad.detach().float().norm().item())
            if ref_norm > 1e-7:
                nonzero_grads_seen = True
                if name.endswith(".lora_A"):
                    nonzero_da_seen = True
                _, g_rel, g_cos = tensor_diff_metrics(rp.grad, tp.grad)
                grad_cos_list.append(g_cos)
                grad_rel_l2_list.append(g_rel)

        step_grad_min_cos = min(grad_cos_list) if grad_cos_list else 1.0
        step_grad_mean_cos = statistics.fmean(grad_cos_list) if grad_cos_list else 1.0
        step_grad_mean_rel = statistics.fmean(grad_rel_l2_list) if grad_rel_l2_list else 0.0
        worst_grad_min_cos = min(worst_grad_min_cos, step_grad_min_cos)
        worst_grad_mean_cos = min(worst_grad_mean_cos, step_grad_mean_cos)

        if step_grad_mean_cos < 0.95 or step_grad_min_cos < 0.85:
            failures.append(
                f"step {step} grad cosine too low vs {args.dtype.upper()} ref: "
                f"mean_cos={step_grad_mean_cos:.6f}, min_cos={step_grad_min_cos:.6f}"
            )

        ref_opt.step()
        tgt_opt.step()
        runtime.synchronize()

        param_cos_list: list[float] = []
        for (name, rp), (_, tp) in zip(ref_params, tgt_params):
            if not bool(torch.isfinite(tp).all().item()):
                failures.append(f"step {step} non-finite param after step on {name}")
                continue
            if float(rp.detach().float().norm().item()) > 1e-7:
                _, _, p_cos = tensor_diff_metrics(rp, tp)
                param_cos_list.append(p_cos)

        step_param_min_cos = min(param_cos_list) if param_cos_list else 1.0
        step_param_mean_cos = statistics.fmean(param_cos_list) if param_cos_list else 1.0
        worst_param_min_cos = min(worst_param_min_cos, step_param_min_cos)
        if step_param_mean_cos < 0.95 or step_param_min_cos < 0.90:
            failures.append(
                f"step {step} updated param cosine too low vs {args.dtype.upper()} ref: "
                f"mean_cos={step_param_mean_cos:.6f}, min_cos={step_param_min_cos:.6f}"
            )

        print(
            f"  step {step + 1:2d}/{steps} | loss ref={ref_loss:.5f} fp8={tgt_loss:.5f} "
            f"(Δ={loss_abs:.2e}, {loss_rel:.2%}) | grad cos mean={step_grad_mean_cos:.5f} "
            f"min={step_grad_min_cos:.5f} (relL2={step_grad_mean_rel:.3f}) | "
            f"param cos mean={step_param_mean_cos:.5f} min={step_param_min_cos:.5f}"
        )

    if not nonzero_grads_seen:
        failures.append("No non-zero gradients observed during parity check")
    if not nonzero_da_seen:
        failures.append("Expected non-zero d(lora_A) gradients in LoRA mode after step 1")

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
    print(
        f"[parity] {'PASS' if passed else 'FAIL'}: worst_loss_Δ={worst_loss_abs:.3e} "
        f"({worst_loss_rel:.2%}), grad_mean_cos>={worst_grad_mean_cos:.5f}, "
        f"grad_min_cos>={worst_grad_min_cos:.5f}, param_min_cos>={worst_param_min_cos:.5f}, "
        f"cpu_fallbacks={fallbacks_end}"
    )
    if failures:
        for msg in failures[:10]:
            print(f"  ERROR: {msg}", file=sys.stderr)

    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        aurora_training.unpatch_hf(fp8_model)
    del fp8_model, ref_model, ref_opt, tgt_opt
    runtime.empty_cache()

    return {
        "passed": passed,
        "mode": mode,
        "steps": steps,
        "to_linear_max_abs": to_linear_max_abs,
        "to_linear_cos": to_linear_cos,
        "worst_loss_abs": worst_loss_abs,
        "worst_loss_rel": worst_loss_rel,
        "worst_grad_mean_cos": worst_grad_mean_cos,
        "worst_grad_min_cos": worst_grad_min_cos,
        "worst_param_min_cos": worst_param_min_cos,
        "cpu_fallback_count": fallbacks_end,
        "cpu_fallback_delta": fallback_delta,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Interleaved BF16 vs FP8 benchmark (--compare-bf16)
# ---------------------------------------------------------------------------

def _fmt_gib(val: int | None) -> str:
    if val is None:
        return "n/a"
    return f"{val / (1024**3):.2f} GiB ({val / (1024**2):.1f} MiB)"


def run_compare_bf16(
    preset: Fp8Preset,
    arch: str,
    mode: str,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Isolated peak VRAM + interleaved AB/BA throughput comparison: dense BF16 vs FP8."""
    seq_len = args.seq_len or preset.seq_len
    batch_size = args.batch_size or preset.default_batch_size
    warmup = max(1, args.warmup)
    steps = max(1, args.steps)

    if args.strict:
        runtime.set_strict_mode(True)

    # Pre-allocate shared synthetic batches on device so batch creation never
    # perturbs timing or steady-state hipMalloc counts.
    step_batches: list[list[torch.Tensor]] = []
    for s in range(warmup + steps):
        step_batches.append(
            [
                make_synthetic_input_ids(
                    batch_size,
                    seq_len,
                    preset.vocab_size,
                    args.seed + 20_000 + s * args.grad_accum + a,
                    runtime.device,
                )
                for a in range(args.grad_accum)
            ]
        )

    # Phase 1: Isolated dense BF16 peak VRAM probe.
    runtime.empty_cache()
    runtime.reset_peak_memory_stats()
    bf16_model, bf16_weight_bytes = build_dense_bf16_model(preset, arch, mode, runtime, args)
    bf16_trainable = [p for p in bf16_model.parameters() if p.requires_grad]
    bf16_opt = make_optimizer(
        bf16_trainable, args.optimizer, args.lr, args.weight_decay, runtime.device_name
    )
    run_train_step(
        bf16_model, bf16_opt, runtime, step_batches[0], args.dtype, args.max_grad_norm
    )
    runtime.synchronize()
    bf16_opt_bytes = optimizer_state_bytes(bf16_opt)
    bf16_peak_vram = runtime.max_memory_allocated()

    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        aurora_training.unpatch_hf(bf16_model)
    del bf16_model, bf16_opt, bf16_trainable
    runtime.empty_cache()

    # Phase 2: Isolated FP8 peak VRAM probe.
    runtime.reset_peak_memory_stats()
    fp8_model, fp8_meta = build_fp8_model(preset, arch, mode, runtime, args)
    fp8_trainable = [p for p in fp8_model.parameters() if p.requires_grad]
    fp8_opt = make_optimizer(
        fp8_trainable, args.optimizer, args.lr, args.weight_decay, runtime.device_name
    )
    run_train_step(
        fp8_model, fp8_opt, runtime, step_batches[0], args.dtype, args.max_grad_norm
    )
    runtime.synchronize()
    fp8_opt_bytes = optimizer_state_bytes(fp8_opt)
    fp8_peak_vram = runtime.max_memory_allocated()
    stats = compute_model_stats(
        fp8_meta, mode, batch_size, args.grad_accum, args.grad_checkpoint
    )

    # Phase 3: Interleaved AB/BA throughput benchmark (both resident when small enough).
    can_interleave = fp8_meta["total_dense_bf16_bytes"] < 4 * (1024**3)
    bf16_times: list[float] = []
    fp8_times: list[float] = []
    bf16_losses: list[float] = []
    fp8_losses: list[float] = []

    if can_interleave:
        bf16_model, _ = build_dense_bf16_model(preset, arch, mode, runtime, args)
        bf16_trainable = [p for p in bf16_model.parameters() if p.requires_grad]
        bf16_opt = make_optimizer(
            bf16_trainable, args.optimizer, args.lr, args.weight_decay, runtime.device_name
        )

        # Warmup both models so every allocator slab & optimizer buffer is warm.
        for w in range(warmup):
            run_train_step(
                bf16_model, bf16_opt, runtime, step_batches[w], args.dtype, args.max_grad_norm
            )
            run_train_step(
                fp8_model, fp8_opt, runtime, step_batches[w], args.dtype, args.max_grad_norm
            )
        runtime.synchronize()

        fallbacks_before = runtime.cpu_fallback_count()
        hip_mallocs_before = runtime.hip_malloc_count()

        for s in range(steps):
            batches = step_batches[warmup + s]
            order = ("bf16", "fp8") if (s % 2 == 0) else ("fp8", "bf16")
            for variant in order:
                runtime.synchronize()
                t0 = time.perf_counter()
                if variant == "bf16":
                    loss_val = run_train_step(
                        bf16_model, bf16_opt, runtime, batches, args.dtype, args.max_grad_norm
                    )
                else:
                    loss_val = run_train_step(
                        fp8_model, fp8_opt, runtime, batches, args.dtype, args.max_grad_norm
                    )
                runtime.synchronize()
                dt = time.perf_counter() - t0
                if variant == "bf16":
                    bf16_times.append(dt)
                    bf16_losses.append(loss_val)
                else:
                    fp8_times.append(dt)
                    fp8_losses.append(loss_val)

        fallbacks_after = runtime.cpu_fallback_count()
        hip_mallocs_after = runtime.hip_malloc_count()

        if args.patch_hf and runtime.device_name == "aurora":
            import aurora_training  # type: ignore[import-not-found]

            aurora_training.unpatch_hf(bf16_model)
        del bf16_model, bf16_opt, bf16_trainable
    else:
        # Large model fallback: sequential measured loops to avoid 2x VRAM OOM.
        for w in range(1, warmup):
            run_train_step(
                fp8_model, fp8_opt, runtime, step_batches[w], args.dtype, args.max_grad_norm
            )
        runtime.synchronize()
        fallbacks_before = runtime.cpu_fallback_count()
        hip_mallocs_before = runtime.hip_malloc_count()
        for s in range(steps):
            runtime.synchronize()
            t0 = time.perf_counter()
            loss_val = run_train_step(
                fp8_model, fp8_opt, runtime, step_batches[warmup + s], args.dtype, args.max_grad_norm
            )
            runtime.synchronize()
            fp8_times.append(time.perf_counter() - t0)
            fp8_losses.append(loss_val)
        fallbacks_after = runtime.cpu_fallback_count()
        hip_mallocs_after = runtime.hip_malloc_count()

    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        aurora_training.unpatch_hf(fp8_model)
    del fp8_model, fp8_opt, fp8_trainable
    runtime.empty_cache()

    steady_hip_mallocs = (
        None
        if hip_mallocs_before is None or hip_mallocs_after is None
        else hip_mallocs_after - hip_mallocs_before
    )

    fp8_median_s = statistics.median(fp8_times)
    fp8_tok_s = stats.tokens_per_step / fp8_median_s
    fp8_tflops = (stats.flops_per_step / fp8_median_s) / 1e12
    fp8_mfu = (fp8_tflops / args.peak_tflops * 100.0) if args.peak_tflops else None

    bf16_median_s = statistics.median(bf16_times) if bf16_times else None
    bf16_tok_s = (stats.tokens_per_step / bf16_median_s) if bf16_median_s else None
    bf16_tflops = ((stats.flops_per_step / bf16_median_s) / 1e12) if bf16_median_s else None
    bf16_mfu = (
        (bf16_tflops / args.peak_tflops * 100.0)
        if (bf16_tflops is not None and args.peak_tflops)
        else None
    )
    speedup = (fp8_tok_s / bf16_tok_s) if bf16_tok_s else None
    vram_ratio = (
        fp8_peak_vram / bf16_peak_vram
        if (fp8_peak_vram and bf16_peak_vram)
        else None
    )

    print(
        f"\n[compare-bf16] {'Interleaved AB/BA' if can_interleave else 'Sequential'} "
        f"({preset.name}, arch={arch}, mode={mode}, dtype={args.dtype}, block_size={args.block_size}, "
        f"B={batch_size}, S={seq_len}, warmup={warmup}, steps={steps})"
    )
    if bf16_median_s is not None and bf16_tok_s is not None and bf16_tflops is not None:
        mfu_str = f" | MFU={bf16_mfu:.1f}%" if bf16_mfu is not None else ""
        print(
            f"  BF16 : {bf16_median_s * 1000:7.2f} ms/step | {bf16_tok_s:9.1f} tok/s | "
            f"{bf16_tflops:6.2f} TFLOP/s{mfu_str} | peak VRAM={_fmt_gib(bf16_peak_vram)} | "
            f"loss={bf16_losses[-1]:.4f}"
        )
    mfu_str = f" | MFU={fp8_mfu:.1f}%" if fp8_mfu is not None else ""
    print(
        f"  FP8  : {fp8_median_s * 1000:7.2f} ms/step | {fp8_tok_s:9.1f} tok/s | "
        f"{fp8_tflops:6.2f} TFLOP/s{mfu_str} | peak VRAM={_fmt_gib(fp8_peak_vram)} | "
        f"loss={fp8_losses[-1]:.4f}"
    )
    print(
        f"  Delta: speedup={f'{speedup:.3f}x' if speedup else 'n/a'} | "
        f"peak VRAM ratio={f'{vram_ratio:.3f}x' if vram_ratio else 'n/a'} | "
        f"FP8 linear compression={fp8_meta['linear_compression_ratio']:.2f}x | "
        f"steady_hipMallocs={steady_hip_mallocs} | cpu_fallbacks={fallbacks_after}"
    )

    if args.strict and runtime.device_name == "aurora":
        if fallbacks_after is None or fallbacks_after != 0:
            raise AssertionError(
                f"Strict zero-fallback violated during --compare-bf16: {fallbacks_after}"
            )
        if steady_hip_mallocs is None or steady_hip_mallocs != 0:
            raise AssertionError(
                f"Strict zero steady-state hipMallocs violated during --compare-bf16: "
                f"{steady_hip_mallocs}"
            )

    return {
        "interleaved": can_interleave,
        "bf16": {
            "median_step_s": bf16_median_s,
            "tok_per_s": bf16_tok_s,
            "tflops": bf16_tflops,
            "mfu_pct": bf16_mfu,
            "weight_bytes": bf16_weight_bytes,
            "optimizer_state_bytes": bf16_opt_bytes,
            "peak_vram_bytes": bf16_peak_vram,
            "losses": bf16_losses,
        },
        "fp8": {
            "median_step_s": fp8_median_s,
            "tok_per_s": fp8_tok_s,
            "tflops": fp8_tflops,
            "mfu_pct": fp8_mfu,
            "weight_bytes": fp8_meta["total_fp8_weight_bytes"],
            "fp8_linear_packed_bytes": fp8_meta["fp8_linear_packed_bytes"],
            "dense_bf16_linear_bytes": fp8_meta["dense_bf16_linear_bytes"],
            "linear_compression_ratio": fp8_meta["linear_compression_ratio"],
            "optimizer_state_bytes": fp8_opt_bytes,
            "peak_vram_bytes": fp8_peak_vram,
            "losses": fp8_losses,
        },
        "speedup": speedup,
        "peak_vram_ratio": vram_ratio,
        "steady_hip_mallocs": steady_hip_mallocs,
        "cpu_fallback_count": fallbacks_after,
        "cpu_fallback_delta": (
            None
            if fallbacks_before is None or fallbacks_after is None
            else fallbacks_after - fallbacks_before
        ),
    }


# ---------------------------------------------------------------------------
# Standalone FP8 training benchmark
# ---------------------------------------------------------------------------

def run_benchmark(
    preset: Fp8Preset,
    arch: str,
    mode: str,
    runtime: DeviceRuntime,
    args: argparse.Namespace,
) -> dict[str, Any]:
    seq_len = args.seq_len or preset.seq_len
    batch_size = args.batch_size or preset.default_batch_size
    warmup = max(1, args.warmup)
    steps = max(1, args.steps)

    runtime.empty_cache()
    runtime.reset_peak_memory_stats()

    if args.strict:
        runtime.set_strict_mode(True)

    model, meta = build_fp8_model(preset, arch, mode, runtime, args)
    stats = compute_model_stats(meta, mode, batch_size, args.grad_accum, args.grad_checkpoint)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(
        trainable, args.optimizer, args.lr, args.weight_decay, runtime.device_name
    )

    step_batches: list[list[torch.Tensor]] = []
    for s in range(warmup + steps):
        step_batches.append(
            [
                make_synthetic_input_ids(
                    batch_size,
                    seq_len,
                    preset.vocab_size,
                    args.seed + 30_000 + s * args.grad_accum + a,
                    runtime.device,
                )
                for a in range(args.grad_accum)
            ]
        )

    print(
        f"\n[model] preset={preset.name} arch={meta['arch']} mode={mode} "
        f"layers={meta['n_layers']} d={meta['d_model']} ff={meta['d_ff']} "
        f"vocab={meta['vocab_size']} seq={seq_len} B={batch_size}x{args.grad_accum}"
    )
    print(
        f"  FP8 layers={meta['fp8_layers']} (block_size={meta['block_size']}, dtype={args.dtype}) | "
        f"params: base={meta['total_base_params'] / 1e6:.2f}M, "
        f"trainable={meta['trainable_params'] / 1e6:.2f}M"
    )
    print(
        f"  weights: FP8 linear={_fmt_gib(meta['fp8_linear_packed_bytes'])} vs "
        f"BF16={_fmt_gib(meta['dense_bf16_linear_bytes'])} "
        f"({meta['linear_compression_ratio']:.2f}x compression) | "
        f"total model={_fmt_gib(meta['total_fp8_weight_bytes'])} | "
        f"init={meta['init_time_s']:.2f}s"
    )

    warmup_losses: list[float] = []
    for w in range(warmup):
        warmup_losses.append(
            run_train_step(
                model, optimizer, runtime, step_batches[w], args.dtype, args.max_grad_norm
            )
        )
    runtime.synchronize()

    opt_bytes = optimizer_state_bytes(optimizer)
    fallbacks_before = runtime.cpu_fallback_count()
    hip_mallocs_before = runtime.hip_malloc_count()

    step_times: list[float] = []
    losses: list[float] = []
    for s in range(steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        loss_val = run_train_step(
            model, optimizer, runtime, step_batches[warmup + s], args.dtype, args.max_grad_norm
        )
        runtime.synchronize()
        dt = time.perf_counter() - t0
        step_times.append(dt)
        losses.append(loss_val)

    fallbacks_after = runtime.cpu_fallback_count()
    hip_mallocs_after = runtime.hip_malloc_count()
    steady_hip_mallocs = (
        None
        if hip_mallocs_before is None or hip_mallocs_after is None
        else hip_mallocs_after - hip_mallocs_before
    )
    peak_vram = runtime.max_memory_allocated()

    median_s = statistics.median(step_times)
    mean_s = statistics.fmean(step_times)
    tok_s = stats.tokens_per_step / median_s
    tflops = (stats.flops_per_step / median_s) / 1e12
    mfu = (tflops / args.peak_tflops * 100.0) if args.peak_tflops else None

    if not all(math.isfinite(x) for x in warmup_losses + losses):
        raise AssertionError(f"Non-finite training loss observed: {warmup_losses + losses}")

    mfu_str = f" | MFU={mfu:.1f}%" if mfu is not None else ""
    print(
        f"[bench] {median_s * 1000:.2f} ms/step (mean {mean_s * 1000:.2f} ms) | "
        f"{tok_s:.1f} tok/s | {tflops:.2f} TFLOP/s{mfu_str}"
    )
    print(
        f"  peak VRAM={_fmt_gib(peak_vram)} | opt state={_fmt_gib(opt_bytes)} | "
        f"loss {warmup_losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"steady_hipMallocs={steady_hip_mallocs} | cpu_fallbacks={fallbacks_after}"
    )

    if args.strict and runtime.device_name == "aurora":
        if fallbacks_after is None or fallbacks_after != 0:
            raise AssertionError(
                f"Strict zero-fallback violated: cpu_fallback_count={fallbacks_after}"
            )
        if steady_hip_mallocs is None or steady_hip_mallocs != 0:
            raise AssertionError(
                f"Strict zero steady-state hipMallocs violated: {steady_hip_mallocs}"
            )

    if args.patch_hf and runtime.device_name == "aurora":
        import aurora_training  # type: ignore[import-not-found]

        aurora_training.unpatch_hf(model)
    del model, optimizer, trainable
    runtime.empty_cache()

    return {
        "model": meta,
        "warmup_losses": warmup_losses,
        "losses": losses,
        "step_times_s": step_times,
        "median_step_s": median_s,
        "mean_step_s": mean_s,
        "tok_per_s": tok_s,
        "tflops": tflops,
        "mfu_pct": mfu,
        "optimizer_state_bytes": opt_bytes,
        "peak_vram_bytes": peak_vram,
        "steady_hip_mallocs": steady_hip_mallocs,
        "cpu_fallback_count": fallbacks_after,
        "cpu_fallback_delta": (
            None
            if fallbacks_before is None or fallbacks_after is None
            else fallbacks_after - fallbacks_before
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aurora HIP OCP E4M3FN FP8 LLM pretraining & LoRA benchmark suite."
    )
    parser.add_argument(
        "--size",
        choices=list(FP8_PRESETS.keys()),
        default="tiny",
        help="Model size preset (default: tiny).",
    )
    parser.add_argument(
        "--arch",
        choices=("llama", "qwen3"),
        default=None,
        help="HuggingFace model architecture (default: preset's default_arch).",
    )
    parser.add_argument(
        "--mode",
        choices=("pretrain", "lora"),
        default=None,
        help="FP8 training mode: 'pretrain' (full FP8 weight training) or 'lora' "
        "(frozen FP8 base + FP32 LoRA). Defaults to preset's default_mode.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Compute / master weight dtype (default: bf16).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        choices=(128, 0),
        default=128,
        help="FP8 E4M3FN quantization block size: 128 (per-128 group) or 0 (per-row).",
    )
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank r (default: 16).")
    parser.add_argument(
        "--lora-alpha", type=float, default=32.0, help="LoRA scaling alpha (default: 32.0)."
    )
    parser.add_argument(
        "--lora-dropout", type=float, default=0.0, help="LoRA dropout probability (default: 0.0)."
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size.")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length.")
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps (default: 1)."
    )
    parser.add_argument("--steps", type=int, default=5, help="Measured training steps (default: 5).")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup steps (default: 1).")
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable activation/gradient checkpointing (use_reentrant=False).",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw8bit", "adamw"),
        default="adamw",
        help="Optimizer: 'adamw' (fused on aurora) or 'adamw8bit' (default: adamw).",
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4).")
    parser.add_argument(
        "--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)."
    )
    parser.add_argument(
        "--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm (default: 1.0)."
    )
    parser.add_argument(
        "--device",
        choices=("aurora", "cpu"),
        default="aurora",
        help="Target accelerator device (default: aurora).",
    )
    patch_group = parser.add_mutually_exclusive_group()
    patch_group.add_argument(
        "--patch-hf",
        dest="patch_hf",
        action="store_true",
        default=True,
        help="Apply aurora_training.patch_hf fused kernels (default: on for aurora).",
    )
    patch_group.add_argument(
        "--no-patch-hf",
        dest="patch_hf",
        action="store_false",
        help="Disable aurora_training.patch_hf fused kernels.",
    )
    parser.add_argument(
        "--ce-chunk-size",
        type=int,
        default=1024,
        help="Token chunk size for fused chunked cross-entropy (default: 1024).",
    )
    parser.add_argument(
        "--attn-impl",
        type=str,
        default="sdpa",
        help="HuggingFace attention implementation (default: sdpa).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict_mode(True) and assert cpu_fallback_count() == 0 "
        "(and 0 steady-state hipMallocs in benchmark mode).",
    )
    parser.add_argument(
        "--check-parity",
        action="store_true",
        help="Compare FP8 training loss + gradients + params against a seeded BF16/FP16 reference.",
    )
    parser.add_argument(
        "--compare-bf16",
        action="store_true",
        help="Run isolated peak VRAM + interleaved BF16 vs FP8 throughput comparison.",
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
        nargs="?",
        const="-",
        default=None,
        help="Write structured JSON results to FILE (or '-' / flag alone for stdout).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    preset = FP8_PRESETS[args.size]
    arch = args.arch or preset.default_arch
    mode = args.mode or preset.default_mode

    runtime = DeviceRuntime(args.device)
    from torch_aurora.fp8 import (  # type: ignore[import-not-found]
        fp8_capabilities,
        has_native_fp8_ops,
    )

    caps = fp8_capabilities()
    native_ops = has_native_fp8_ops()
    print(
        f"[aurora-fp8] device={runtime.device_description()} ({args.device}) | "
        f"native_cpp_ops={native_ops} | "
        f"VK_EXT_shader_float8={caps['has_ext_shader_float8']} | "
        f"CoopMat_E4M3={caps['has_coopmat_fp8_e4m3']} | "
        f"CoopMat_E5M2={caps['has_coopmat_fp8_e5m2']} | "
        f"CoopMat_FP8_modes={caps['coopmat_fp8_count']} | "
        f"native_fp8_gemm={caps['native_fp8_gemm']}"
    )

    report: dict[str, Any] = {
        "device": runtime.device_description(),
        "device_type": args.device,
        "preset": preset.name,
        "arch": arch,
        "mode": mode,
        "dtype": args.dtype,
        "block_size": args.block_size,
        "native_cpp_ops": native_ops,
        "fp8_capabilities": caps,
    }

    exit_code = 0
    if args.check_parity:
        parity = run_parity_check(preset, arch, mode, runtime, args)
        report["parity"] = parity
        if not parity["passed"]:
            exit_code = 1

    if args.compare_bf16:
        report["compare_bf16"] = run_compare_bf16(preset, arch, mode, runtime, args)
    elif not args.check_parity:
        report["benchmark"] = run_benchmark(preset, arch, mode, runtime, args)

    if args.json is not None:
        payload = json.dumps(report, indent=2)
        if args.json == "-":
            print(payload)
        else:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
