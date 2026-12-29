#!/usr/bin/env python3
"""Flagship standard-PyTorch LLM pretraining & LoRA fine-tuning suite for Aurora HIP.

Runs a modern Llama-3 / Qwen-3 decoder-only Transformer (RMSNorm, precomputed
RoPE, Grouped-Query Attention via ``F.scaled_dot_product_attention``, SwiGLU
MLP, and AdamW) using unmodified PyTorch idioms on ``device="aurora"``,
``device="cpu"``, or ``device="cuda"``.

Serves both as:
1. An end-to-end numerical parity oracle (``--check-parity``) comparing loss,
   parameter gradients, and updated weights step-by-step against a seeded CPU
   twin.
2. A throughput, memory, MFU, and zero-fallback benchmark (``--strict``) for
   pretraining (``tiny``, ``125m``, ``1b``) and LoRA fine-tuning (``7b-lora``)
   on Apple Silicon (M5 Max 128 GB / M5 Ultra 512 GB) and Vulkan GPUs.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass
import json
import math
import resource
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ---------------------------------------------------------------------------
# Model presets
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    vocab_size: int
    seq_len: int
    rope_theta: float = 500_000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    default_mode: str = "pretrain"
    default_dtype: str = "bf16"
    default_batch_size: int = 1
    default_lora_rank: int = 16
    default_lora_alpha: float = 32.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(
        name="tiny",
        n_layers=2,
        d_model=256,
        n_heads=4,
        n_kv_heads=2,
        d_ff=768,
        vocab_size=2048,
        seq_len=128,
        tie_embeddings=True,
        default_mode="pretrain",
        default_dtype="fp32",
        default_batch_size=4,
    ),
    "125m": ModelConfig(
        name="125m",
        n_layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ff=2048,
        vocab_size=32000,
        seq_len=1024,
        tie_embeddings=False,
        default_mode="pretrain",
        default_dtype="bf16",
        default_batch_size=2,
    ),
    "1b": ModelConfig(
        name="1b",
        n_layers=22,
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        d_ff=5632,
        vocab_size=32000,
        seq_len=2048,
        tie_embeddings=True,
        default_mode="pretrain",
        default_dtype="bf16",
        default_batch_size=1,
    ),
    "7b-lora": ModelConfig(
        name="7b-lora",
        n_layers=32,
        d_model=4096,
        n_heads=32,
        n_kv_heads=8,
        d_ff=11264,
        vocab_size=151936,
        seq_len=2048,
        rope_theta=1_000_000.0,
        tie_embeddings=False,
        default_mode="lora",
        default_dtype="bf16",
        default_batch_size=1,
        default_lora_rank=16,
        default_lora_alpha=32.0,
    ),
}

LORA_TARGET_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

def _detect_sdpa_enable_gqa() -> bool:
    try:
        q = torch.empty((1, 2, 1, 4), dtype=torch.float32)
        k = torch.empty((1, 1, 1, 4), dtype=torch.float32)
        v = torch.empty((1, 1, 1, 4), dtype=torch.float32)
        F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_ENABLE_GQA: bool = _detect_sdpa_enable_gqa()
_HAS_F_RMS_NORM: bool = hasattr(F, "rms_norm")


# ---------------------------------------------------------------------------
# Architecture (Llama-3 / Qwen-3 decoder-only Transformer + LoRA)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama-3 / Qwen-3 style)."""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype | None = None):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        if _HAS_F_RMS_NORM:
            return F.rms_norm(x, (self.dim,), w, self.eps)
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv_rms).to(x.dtype) * w


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 500_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute real-valued RoPE cos/sin tables of shape (1, 1, seq_len, head_dim)."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)   # (seq_len, head_dim)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_t = cos[:, :, : q.shape[2], :].to(dtype=q.dtype)
    sin_t = sin[:, :, : q.shape[2], :].to(dtype=q.dtype)
    q_rot = (q * cos_t) + (rotate_half(q) * sin_t)
    k_rot = (k * cos_t) + (rotate_half(k) * sin_t)
    return q_rot, k_rot


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads from (B, H_kv, S, D) to (B, H_kv * n_rep, S, D)."""
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * n_rep, seq_len, head_dim)
    )


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper over a frozen ``nn.Linear`` projection.

    Base weights remain frozen (typically in BF16/FP16 to minimize memory on
    unified-memory Apple Silicon), while ``lora_a`` and ``lora_b`` stay in FP32
    master precision and are cast on the fly by ``torch.amp.autocast``.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

        device = base.weight.device
        # Keep LoRA adapter parameters in FP32 master weights for stable AdamW updates.
        self.lora_a = nn.Parameter(
            torch.empty(rank, self.in_features, device=device, dtype=torch.float32)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(self.out_features, rank, device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        h = self.dropout(x) if self.dropout is not None else x
        if torch.is_autocast_enabled():
            lora_out = F.linear(F.linear(h, self.lora_a), self.lora_b)
        else:
            a_w = self.lora_a if self.lora_a.dtype == h.dtype else self.lora_a.to(h.dtype)
            b_w = self.lora_b if self.lora_b.dtype == h.dtype else self.lora_b.to(h.dtype)
            lora_out = F.linear(F.linear(h, a_w), b_w)
        return base_out + lora_out * self.scaling


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        use_enable_gqa: bool = True,
        weight_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.use_enable_gqa = use_enable_gqa and _SDPA_SUPPORTS_ENABLE_GQA

        kv_dim = cfg.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False, dtype=weight_dtype)
        self.k_proj = nn.Linear(cfg.d_model, kv_dim, bias=False, dtype=weight_dtype)
        self.v_proj = nn.Linear(cfg.d_model, kv_dim, bias=False, dtype=weight_dtype)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False, dtype=weight_dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if self.n_rep > 1 and self.use_enable_gqa:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )
        else:
            k_exp = repeat_kv(k, self.n_rep)
            v_exp = repeat_kv(v, self.n_rep)
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(merged)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig, weight_dtype: torch.dtype | None = None):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False, dtype=weight_dtype)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False, dtype=weight_dtype)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False, dtype=weight_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        use_enable_gqa: bool = True,
        weight_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, dtype=weight_dtype)
        self.attn = GroupedQueryAttention(
            cfg, use_enable_gqa=use_enable_gqa, weight_dtype=weight_dtype
        )
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, dtype=weight_dtype)
        self.mlp = SwiGLUMLP(cfg, weight_dtype=weight_dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class AuroraLLM(nn.Module):
    """Llama-3 / Qwen-3 causal language model in pure, idiomatic PyTorch."""

    def __init__(
        self,
        cfg: ModelConfig,
        use_enable_gqa: bool = True,
        grad_checkpoint: bool = False,
        weight_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = grad_checkpoint

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model, dtype=weight_dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(cfg, use_enable_gqa=use_enable_gqa, weight_dtype=weight_dtype)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, dtype=weight_dtype)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False, dtype=weight_dtype)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_rope_cache(cfg.seq_len, cfg.head_dim, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.cfg.n_layers)
        with torch.no_grad():
            nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=std)
            for layer in self.layers:
                nn.init.normal_(layer.attn.q_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.attn.k_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.attn.v_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=residual_std)
                nn.init.normal_(layer.mlp.gate_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.mlp.up_proj.weight, mean=0.0, std=std)
                nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=residual_std)
            if not self.cfg.tie_embeddings:
                nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        cos = self.rope_cos
        sin = self.rope_sin

        for layer in self.layers:
            if self.grad_checkpoint and self.training:
                x = checkpoint(layer, x, cos, sin, use_reentrant=False)
            else:
                x = layer(x, cos, sin)

        x = self.norm(x)
        return self.lm_head(x)


def inject_lora(
    model: AuroraLLM,
    rank: int,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_names: tuple[str, ...] = LORA_TARGET_PROJECTIONS,
) -> int:
    """Freeze all base parameters and replace target projections with ``LoRALinear``."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced = 0
    for layer in model.layers:
        for parent in (layer.attn, layer.mlp):
            for name in target_names:
                if hasattr(parent, name):
                    mod = getattr(parent, name)
                    if isinstance(mod, nn.Linear):
                        setattr(
                            parent,
                            name,
                            LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout),
                        )
                        replaced += 1
    return replaced


# ---------------------------------------------------------------------------
# Backend / device / telemetry helpers
# ---------------------------------------------------------------------------

class DeviceRuntime:
    """Thin abstraction over ``torch.aurora`` / ``torch.cuda`` / CPU telemetry."""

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
                # Some builds register torch.aurora on import; allow explicit init hook if present.
                init_fn = getattr(torch_aurora, "init", None)
                if callable(init_fn):
                    init_fn()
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
            raise RuntimeError(
                "--strict requested, but neither torch.aurora.strict_mode nor "
                "torch_aurora.strict_mode is available."
            )
        fn(bool(enabled))

    def cpu_fallback_count(self) -> int | None:
        if self.device_name != "aurora":
            return 0
        fn = self._aurora_attr("cpu_fallback_count")
        if callable(fn):
            return int(fn())
        stats_fn = self._aurora_attr("fallback_stats") or self._aurora_attr("stats")
        if callable(stats_fn):
            stats = stats_fn()
            if isinstance(stats, dict) and "cpu_fallbacks" in stats:
                return int(stats["cpu_fallbacks"])
        return None

    def hip_malloc_count(self) -> int | None:
        if self.device_name != "aurora":
            return None
        for attr in ("hip_malloc_count", "os_alloc_count"):
            fn = self._aurora_attr(attr)
            if callable(fn):
                return int(fn())
        for stats_attr in ("memory_stats", "allocator_stats"):
            fn = self._aurora_attr(stats_attr)
            if callable(fn):
                stats = fn()
                if isinstance(stats, dict):
                    for key in (
                        "hip_malloc_count",
                        "num_hip_mallocs",
                        "os_alloc_count",
                        "malloc_calls",
                        "segment.all.allocated",
                    ):
                        if key in stats:
                            return int(stats[key])
        return None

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
        # Linux ru_maxrss is in KiB.
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    def reset_peak_memory_stats(self) -> None:
        if self.device_name == "aurora":
            fn = self._aurora_attr("reset_peak_memory_stats")
            if callable(fn):
                fn()
        elif self.device_name == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def autocast_context(self, dtype_name: str):
        if dtype_name == "fp32":
            return nullcontext()
        return torch.amp.autocast(
            device_type=self.device_name,
            dtype=DTYPE_MAP[dtype_name],
            enabled=True,
        )


# ---------------------------------------------------------------------------
# Exact FLOP & parameter accounting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelStats:
    total_params: int
    trainable_params: int
    active_matmul_params: int
    lora_params: int
    flops_per_step: int
    gemm_flops_per_step: int
    attn_flops_per_step: int
    tokens_per_step: int


def compute_model_stats(
    model: AuroraLLM,
    mode: str,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    lora_rank: int,
) -> ModelStats:
    """Compute exact parameter counts and model FLOPs per optimizer step.

    Pretrain FLOPs (PaLM / Megatron-LM convention):
        ``6 * N_active * tokens + 12 * L * B * grad_accum * H * S^2 * D``

    LoRA FLOPs (frozen base weights + trainable rank-r LoRA adapters on
    q/k/v/o/gate/up/down):
        - Base forward GEMMs: ``2 * N_active * tokens``
        - Base backward activation-grad GEMMs (``dx`` only, no ``dW``; layer 0
          q/k/v inputs come from frozen embeddings so autograd skips their ``dx``):
          ``2 * (N_active - N_layer0_qkv) * tokens``
        - LoRA forward + backward (``dW`` + ``dx``):
          ``(6 * N_lora - 2 * N_layer0_qkv_lora_a) * tokens``
        - Attention forward + backward (``QK^T`` + ``PV`` + ``dQ/dK/dV``):
          ``12 * L * B * grad_accum * H * S^2 * D``
    """
    cfg = model.cfg
    d = cfg.d_model
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    n_layer_qkv = d * d + 2 * d * kv_dim
    n_layer_o = d * d
    n_layer_mlp = 3 * d * cfg.d_ff
    n_layer = n_layer_qkv + n_layer_o + n_layer_mlp
    n_head = d * cfg.vocab_size
    n_active = cfg.n_layers * n_layer + n_head

    tokens_per_step = batch_size * grad_accum * seq_len
    attn_flops = (
        12 * cfg.n_layers * batch_size * grad_accum * cfg.n_heads * (seq_len ** 2) * cfg.head_dim
    )

    # Deduplicate tied weights via data_ptr / id.
    seen_total: set[int] = set()
    total_params = 0
    trainable_params = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen_total:
            continue
        seen_total.add(pid)
        total_params += p.numel()
        if p.requires_grad:
            trainable_params += p.numel()

    if mode == "pretrain":
        lora_params = 0
        gemm_flops = 6 * n_active * tokens_per_step
    else:
        # Per-layer LoRA parameters on q/k/v/o/gate/up/down:
        #   q: r*(d + d), k: r*(d + kv_dim), v: r*(d + kv_dim), o: r*(d + d),
        #   gate: r*(d + d_ff), up: r*(d + d_ff), down: r*(d_ff + d)
        lora_layer_a = lora_rank * (6 * d + cfg.d_ff)
        lora_layer_b = lora_rank * (2 * d + 2 * kv_dim + 2 * cfg.d_ff + d)
        lora_params = cfg.n_layers * (lora_layer_a + lora_layer_b)
        layer0_qkv_lora_a = 3 * lora_rank * d
        n_base_bwd = n_active - n_layer_qkv
        gemm_flops = (
            2 * n_active
            + 2 * n_base_bwd
            + 6 * lora_params
            - 2 * layer0_qkv_lora_a
        ) * tokens_per_step

    return ModelStats(
        total_params=total_params,
        trainable_params=trainable_params,
        active_matmul_params=n_active,
        lora_params=lora_params,
        flops_per_step=gemm_flops + attn_flops,
        gemm_flops_per_step=gemm_flops,
        attn_flops_per_step=attn_flops,
        tokens_per_step=tokens_per_step,
    )


# ---------------------------------------------------------------------------
# Deterministic synthetic batch generator & training step
# ---------------------------------------------------------------------------

def make_synthetic_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a deterministic structured token sequence + next-token targets.

    Structured repeating/shifted token patterns let the tiny model measurably
    decrease cross-entropy loss over just a few steps while keeping parity runs
    100% deterministic across devices.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randint(0, vocab_size, (batch_size, 1), generator=gen, dtype=torch.long)
    stride = torch.randint(1, max(2, min(17, vocab_size)), (batch_size, 1), generator=gen)
    noise = torch.randint(0, max(2, min(8, vocab_size)), (batch_size, seq_len + 1), generator=gen)
    pos = torch.arange(seq_len + 1, dtype=torch.long).unsqueeze(0)
    seq = (base + stride * pos + noise) % vocab_size
    x = seq[:, :-1].contiguous()
    y = seq[:, 1:].contiguous()
    if device.type != "cpu":
        x = x.to(device=device, non_blocking=False)
        y = y.to(device=device, non_blocking=False)
    return x, y


def run_train_step(
    model: AuroraLLM,
    optimizer: torch.optim.Optimizer,
    runtime: DeviceRuntime,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    dtype_name: str,
    max_grad_norm: float,
) -> float:
    """Execute one optimizer step (with optional gradient accumulation)."""
    optimizer.zero_grad(set_to_none=True)
    grad_accum = len(batches)
    total_loss = 0.0
    vocab_size = model.cfg.vocab_size

    for input_ids, targets in batches:
        with runtime.autocast_context(dtype_name):
            logits = model(input_ids)
            loss = F.cross_entropy(
                logits.float().reshape(-1, vocab_size),
                targets.reshape(-1),
            )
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
# Numerical parity oracle (CPU twin vs target device)
# ---------------------------------------------------------------------------

def parity_tolerances(dtype_name: str) -> dict[str, tuple[float, float]]:
    """Return (atol, rtol) thresholds for loss, gradients, and updated weights."""
    if dtype_name == "fp32":
        return {
            "loss": (1e-4, 1e-4),
            "grad": (5e-4, 1e-3),
            "param": (2e-4, 1e-3),
        }
    if dtype_name == "fp16":
        return {
            "loss": (1.5e-2, 1.5e-2),
            "grad": (5e-2, 5e-2),
            "param": (1.5e-2, 2e-2),
        }
    # bf16 (7-bit mantissa -> ~0.78% ULP)
    return {
        "loss": (2.5e-2, 2.5e-2),
        "grad": (8e-2, 8e-2),
        "param": (2e-2, 3e-2),
    }


def tensor_diff_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float]:
    """Return (max_abs_diff, max_rel_diff, cosine_similarity) using FP64 norms."""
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


def run_parity_check(
    cpu_model: AuroraLLM,
    target_model: AuroraLLM,
    target_runtime: DeviceRuntime,
    args: argparse.Namespace,
    cfg: ModelConfig,
) -> dict[str, Any]:
    """Run seeded CPU twin vs target device for ``args.steps`` and compare everything."""
    cpu_runtime = DeviceRuntime("cpu")
    tols = parity_tolerances(args.dtype)

    cpu_params = [(n, p) for n, p in cpu_model.named_parameters() if p.requires_grad]
    tgt_params = [(n, p) for n, p in target_model.named_parameters() if p.requires_grad]
    assert [n for n, _ in cpu_params] == [n for n, _ in tgt_params], (
        "Trainable parameter mismatch between CPU twin and target model"
    )

    cpu_opt = torch.optim.AdamW(
        [p for _, p in cpu_params],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    use_fused = target_runtime.device_name in ("aurora", "cuda")
    tgt_opt = torch.optim.AdamW(
        [p for _, p in tgt_params],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
        fused=use_fused,
    )

    if args.strict:
        target_runtime.set_strict_mode(True)
    fallbacks_start = target_runtime.cpu_fallback_count()

    worst_loss_abs = 0.0
    worst_grad_abs = 0.0
    worst_grad_cos = 1.0
    worst_param_abs = 0.0
    worst_param_cos = 1.0
    failures: list[str] = []

    print(
        f"\n[parity] Running {args.steps} step(s): CPU twin vs {target_runtime.device_name} "
        f"(preset={cfg.name}, mode={args.mode}, dtype={args.dtype}, grad_accum={args.grad_accum})"
    )

    for step in range(args.steps):
        cpu_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        tgt_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for accum in range(args.grad_accum):
            bseed = args.seed + 10_000 + step * args.grad_accum + accum
            x_cpu, y_cpu = make_synthetic_batch(
                args.batch_size, cfg.seq_len, cfg.vocab_size, bseed, torch.device("cpu")
            )
            cpu_batches.append((x_cpu, y_cpu))
            if target_runtime.device.type == "cpu":
                tgt_batches.append((x_cpu.clone(), y_cpu.clone()))
            else:
                tgt_batches.append((x_cpu.to(target_runtime.device), y_cpu.to(target_runtime.device)))

        # Forward + backward (capture grads before optimizer.step)
        cpu_opt.zero_grad(set_to_none=True)
        tgt_opt.zero_grad(set_to_none=True)
        cpu_loss = 0.0
        tgt_loss = 0.0

        for (x_c, y_c), (x_t, y_t) in zip(cpu_batches, tgt_batches):
            with cpu_runtime.autocast_context(args.dtype):
                loss_c = F.cross_entropy(
                    cpu_model(x_c).float().reshape(-1, cfg.vocab_size),
                    y_c.reshape(-1),
                )
            (loss_c / args.grad_accum).backward()
            cpu_loss += float(loss_c.detach().item()) / args.grad_accum

            with target_runtime.autocast_context(args.dtype):
                loss_t = F.cross_entropy(
                    target_model(x_t).float().reshape(-1, cfg.vocab_size),
                    y_t.reshape(-1),
                )
            (loss_t / args.grad_accum).backward()
            target_runtime.synchronize()
            tgt_loss += float(loss_t.detach().cpu().item()) / args.grad_accum

        if args.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in cpu_params if p.grad is not None], args.max_grad_norm
            )
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in tgt_params if p.grad is not None], args.max_grad_norm
            )
            target_runtime.synchronize()

        # Check loss parity
        loss_abs = abs(cpu_loss - tgt_loss)
        loss_rel = loss_abs / max(abs(cpu_loss), 1e-6)
        worst_loss_abs = max(worst_loss_abs, loss_abs)
        l_atol, l_rtol = tols["loss"]
        if not (math.isfinite(tgt_loss) and loss_abs <= l_atol + l_rtol * abs(cpu_loss)):
            failures.append(
                f"step {step} loss mismatch: cpu={cpu_loss:.6f} tgt={tgt_loss:.6f} "
                f"abs={loss_abs:.3e} rel={loss_rel:.3e}"
            )

        # Check parameter gradient parity
        step_grad_abs = 0.0
        step_grad_cos = 1.0
        g_atol, g_rtol = tols["grad"]
        for (name, cp), (_, tp) in zip(cpu_params, tgt_params):
            if cp.grad is None and tp.grad is None:
                continue
            if cp.grad is None or tp.grad is None:
                failures.append(f"step {step} grad None mismatch on {name}")
                continue
            g_abs, _, g_cos = tensor_diff_metrics(cp.grad, tp.grad)
            step_grad_abs = max(step_grad_abs, g_abs)
            step_grad_cos = min(step_grad_cos, g_cos)
            try:
                torch.testing.assert_close(
                    tp.grad.detach().cpu().float(),
                    cp.grad.detach().cpu().float(),
                    atol=g_atol,
                    rtol=g_rtol,
                )
            except AssertionError:
                failures.append(
                    f"step {step} grad mismatch on {name}: max_abs={g_abs:.3e} cos={g_cos:.6f}"
                )
        worst_grad_abs = max(worst_grad_abs, step_grad_abs)
        worst_grad_cos = min(worst_grad_cos, step_grad_cos)

        # Optimizer step & updated weight parity
        cpu_opt.step()
        tgt_opt.step()
        target_runtime.synchronize()

        step_param_abs = 0.0
        step_param_cos = 1.0
        p_atol, p_rtol = tols["param"]
        for (name, cp), (_, tp) in zip(cpu_params, tgt_params):
            p_abs, _, p_cos = tensor_diff_metrics(cp, tp)
            step_param_abs = max(step_param_abs, p_abs)
            step_param_cos = min(step_param_cos, p_cos)
            try:
                torch.testing.assert_close(
                    tp.detach().cpu().float(),
                    cp.detach().cpu().float(),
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
            f"  step {step + 1:2d}/{args.steps} | loss cpu={cpu_loss:.5f} "
            f"tgt={tgt_loss:.5f} (Δ={loss_abs:.2e}) | "
            f"grad Δ={step_grad_abs:.2e} cos={step_grad_cos:.6f} | "
            f"param Δ={step_param_abs:.2e} cos={step_param_cos:.6f}"
        )

    fallbacks_end = target_runtime.cpu_fallback_count()
    fallback_delta = (
        None
        if fallbacks_start is None or fallbacks_end is None
        else fallbacks_end - fallbacks_start
    )
    if args.strict and target_runtime.device_name == "aurora":
        if fallbacks_end is None or fallbacks_end != 0:
            failures.append(
                f"strict zero-fallback violated: cpu_fallback_count={fallbacks_end}"
            )

    passed = len(failures) == 0
    summary = {
        "passed": passed,
        "steps": args.steps,
        "worst_loss_abs": worst_loss_abs,
        "worst_grad_abs": worst_grad_abs,
        "worst_grad_cos": worst_grad_cos,
        "worst_param_abs": worst_param_abs,
        "worst_param_cos": worst_param_cos,
        "cpu_fallback_count": fallbacks_end,
        "cpu_fallback_delta": fallback_delta,
        "failures": failures,
    }
    status = "PASS" if passed else "FAIL"
    print(
        f"[parity] {status}: worst_loss_Δ={worst_loss_abs:.3e}, "
        f"worst_grad_Δ={worst_grad_abs:.3e} (min cos={worst_grad_cos:.6f}), "
        f"worst_param_Δ={worst_param_abs:.3e} (min cos={worst_param_cos:.6f}), "
        f"cpu_fallbacks={fallbacks_end}"
    )
    if failures:
        for msg in failures[:10]:
            print(f"  ERROR: {msg}", file=sys.stderr)
        if len(failures) > 10:
            print(f"  ... and {len(failures) - 10} more failure(s)", file=sys.stderr)
    return summary


# ---------------------------------------------------------------------------
# Benchmark loop & telemetry reporting
# ---------------------------------------------------------------------------

def run_benchmark(
    model: AuroraLLM,
    runtime: DeviceRuntime,
    stats: ModelStats,
    args: argparse.Namespace,
    cfg: ModelConfig,
) -> dict[str, Any]:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    use_fused = runtime.device_name in ("aurora", "cuda")
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
        fused=use_fused,
    )

    if args.strict:
        runtime.set_strict_mode(True)

    # Pre-generate synthetic batches on target device so H2D transfer is excluded
    # from steady-state compute timing (matching standard GPU training benchmarks).
    batches = [
        make_synthetic_batch(
            args.batch_size,
            cfg.seq_len,
            cfg.vocab_size,
            args.seed + 100 + idx,
            runtime.device,
        )
        for idx in range(args.grad_accum)
    ]

    # Warmup steps (populate caches, compiled shaders, allocator pools)
    last_loss = float("nan")
    for w in range(args.warmup):
        last_loss = run_train_step(
            model, optimizer, runtime, batches, args.dtype, args.max_grad_norm
        )
    runtime.synchronize()

    # Snapshot steady-state counters after warmup
    fallbacks_before = runtime.cpu_fallback_count()
    hip_mallocs_before = runtime.hip_malloc_count()

    step_times_s: list[float] = []
    losses: list[float] = []
    t_total_start = time.perf_counter()
    for _ in range(args.steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        loss_val = run_train_step(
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
    peak_mem = runtime.max_memory_allocated()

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

    def fmt_mib(val: int | None) -> str:
        if val is None:
            return "n/a"
        return f"{val / (1024 ** 2):.1f} MiB ({val / (1024 ** 3):.2f} GiB)"

    print("\n[benchmark] Summary")
    print(f"  Preset / Mode       : {cfg.name} / {args.mode} (dtype={args.dtype}, device={runtime.device_name})")
    print(f"  Shape               : B={args.batch_size}, grad_accum={args.grad_accum}, S={cfg.seq_len} ({stats.tokens_per_step:,} tok/step)")
    print(f"  Parameters          : total={stats.total_params / 1e6:.2f}M, trainable={stats.trainable_params / 1e6:.2f}M ({100.0 * stats.trainable_params / stats.total_params:.2f}%), active_matmul={stats.active_matmul_params / 1e6:.2f}M")
    print(f"  Grad checkpointing  : {'ON' if args.grad_checkpoint else 'OFF'}")
    print(f"  Loss (start -> end) : {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"  Step time           : mean={mean_step_s * 1e3:.2f} ms, median={median_step_s * 1e3:.2f} ms ({args.steps} steps, total={total_time_s:.2f} s)")
    print(f"  Throughput          : {tokens_per_sec:,.1f} tokens/s")
    print(f"  Model FLOPs / step  : {stats.flops_per_step / 1e12:.4f} TFLOP (GEMM={stats.gemm_flops_per_step / 1e12:.4f}, Attn={stats.attn_flops_per_step / 1e12:.4f})")
    mfu_str = f"  |  MFU = {mfu_pct:.2f}% (peak={args.peak_tflops:.1f} TFLOP/s)" if mfu_pct is not None else ""
    print(f"  Achieved TFLOP/s    : {achieved_tflops:.3f} TFLOP/s{mfu_str}")
    mem_label = "Peak RSS (host)" if runtime.device_name == "cpu" else "Peak GPU memory"
    print(f"  Allocated / Peak    : alloc={fmt_mib(mem_alloc)} | {mem_label}={fmt_mib(peak_mem)}")
    print(f"  CPU fallback count  : total={fallbacks_after} (steady-state={steady_fallbacks})")
    print(f"  Steady hipMallocs   : {steady_hip_mallocs if steady_hip_mallocs is not None else 'n/a'}")

    return {
        "preset": cfg.name,
        "mode": args.mode,
        "device": runtime.device_name,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": cfg.seq_len,
        "grad_checkpoint": args.grad_checkpoint,
        "warmup": args.warmup,
        "steps": args.steps,
        "stats": asdict(stats),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "mean_step_ms": mean_step_s * 1e3,
        "median_step_ms": median_step_s * 1e3,
        "tokens_per_sec": tokens_per_sec,
        "achieved_tflops": achieved_tflops,
        "peak_tflops": args.peak_tflops,
        "mfu_pct": mfu_pct,
        "memory_allocated_bytes": mem_alloc,
        "max_memory_allocated_bytes": peak_mem,
        "cpu_fallback_count": fallbacks_after,
        "steady_cpu_fallbacks": steady_fallbacks,
        "steady_hip_mallocs": steady_hip_mallocs,
    }


# ---------------------------------------------------------------------------
# CLI & main entry point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standard-PyTorch LLM pretraining & LoRA fine-tuning suite for Aurora HIP."
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="tiny",
        help="Model architecture preset (default: tiny).",
    )
    parser.add_argument(
        "--device",
        choices=("aurora", "cpu", "cuda"),
        default="aurora",
        help="Target PyTorch device (default: aurora).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default=None,
        help="Compute precision (uses torch.amp.autocast for bf16/fp16; defaults per preset).",
    )
    parser.add_argument(
        "--mode",
        choices=("pretrain", "lora"),
        default=None,
        help="Training mode: full pretraining or LoRA fine-tuning (defaults per preset).",
    )
    parser.add_argument("--lora-rank", type=int, default=None, help="LoRA rank r (default: 16).")
    parser.add_argument("--lora-alpha", type=float, default=None, help="LoRA scaling alpha (default: 32.0).")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout (default: 0.0).")
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size per accumulation step.")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length override.")
    parser.add_argument("--steps", type=int, default=5, help="Number of timed / checked optimizer steps (default: 5).")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup optimizer steps before timing (default: 2).")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps (default: 1).")
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable activation checkpointing (torch.utils.checkpoint, use_reentrant=False).",
    )
    parser.add_argument("--lr", type=float, default=None, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01).")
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
        help="Run a seeded CPU twin for --steps and check loss, grads, and updated weights.",
    )
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=None,
        help="Hardware peak TFLOP/s for MFU %% calculation (e.g. 60.0 for M5 Max).",
    )
    parser.add_argument(
        "--repeat-kv",
        action="store_true",
        help="Expand GQA KV heads via repeat_kv instead of SDPA enable_gqa=True.",
    )
    tie_group = parser.add_mutually_exclusive_group()
    tie_group.add_argument("--tie-embeddings", dest="tie_embeddings", action="store_true", default=None)
    tie_group.add_argument("--untie-embeddings", dest="tie_embeddings", action="store_false")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path (or '-' for stdout) to write structured JSON results.",
    )
    return parser.parse_args(argv)


def build_model(
    cfg: ModelConfig,
    mode: str,
    dtype_name: str,
    lora_rank: int,
    lora_alpha: float,
    lora_dropout: float,
    use_enable_gqa: bool,
    grad_checkpoint: bool,
    seed: int,
) -> AuroraLLM:
    """Instantiate model deterministically; in LoRA mode freeze base weights in target dtype."""
    torch.manual_seed(seed)
    # In LoRA mode with BF16/FP16, store frozen base weights directly in low
    # precision (halving memory: ~14 GiB for 7B on M5 Max) while LoRA adapters
    # stay FP32 master weights. In full pretraining, master weights are FP32
    # and torch.amp.autocast casts compute to BF16/FP16.
    base_weight_dtype = (
        DTYPE_MAP[dtype_name] if (mode == "lora" and dtype_name in ("bf16", "fp16")) else torch.float32
    )
    model = AuroraLLM(
        cfg,
        use_enable_gqa=use_enable_gqa,
        grad_checkpoint=grad_checkpoint,
        weight_dtype=base_weight_dtype,
    )
    if mode == "lora":
        replaced = inject_lora(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )
        expected = cfg.n_layers * len(LORA_TARGET_PROJECTIONS)
        if replaced != expected:
            raise RuntimeError(f"Expected {expected} LoRA layers, replaced {replaced}")
    return model


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_cfg = PRESETS[args.preset]

    args.mode = args.mode or base_cfg.default_mode
    args.dtype = args.dtype or base_cfg.default_dtype
    args.batch_size = args.batch_size or base_cfg.default_batch_size
    args.lora_rank = args.lora_rank or base_cfg.default_lora_rank
    args.lora_alpha = args.lora_alpha if args.lora_alpha is not None else base_cfg.default_lora_alpha
    args.lr = args.lr if args.lr is not None else (2e-4 if args.mode == "lora" else 3e-4)

    cfg = ModelConfig(
        name=base_cfg.name,
        n_layers=base_cfg.n_layers,
        d_model=base_cfg.d_model,
        n_heads=base_cfg.n_heads,
        n_kv_heads=base_cfg.n_kv_heads,
        d_ff=base_cfg.d_ff,
        vocab_size=base_cfg.vocab_size,
        seq_len=args.seq_len or base_cfg.seq_len,
        rope_theta=base_cfg.rope_theta,
        rms_norm_eps=base_cfg.rms_norm_eps,
        tie_embeddings=(
            base_cfg.tie_embeddings if args.tie_embeddings is None else args.tie_embeddings
        ),
        default_mode=base_cfg.default_mode,
        default_dtype=base_cfg.default_dtype,
        default_batch_size=base_cfg.default_batch_size,
        default_lora_rank=base_cfg.default_lora_rank,
        default_lora_alpha=base_cfg.default_lora_alpha,
    )

    if args.steps <= 0:
        raise ValueError("--steps must be >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.grad_accum <= 0:
        raise ValueError("--grad-accum must be >= 1")

    use_enable_gqa = (not args.repeat_kv) and _SDPA_SUPPORTS_ENABLE_GQA
    runtime = DeviceRuntime(args.device)

    print(
        f"Aurora LLM Suite | preset={cfg.name} (L={cfg.n_layers}, d={cfg.d_model}, "
        f"H={cfg.n_heads}/{cfg.n_kv_heads}, ff={cfg.d_ff}, V={cfg.vocab_size}, S={cfg.seq_len}) | "
        f"mode={args.mode} | dtype={args.dtype} | device={runtime.device_name} | "
        f"sdpa_enable_gqa={use_enable_gqa}"
    )

    model = build_model(
        cfg=cfg,
        mode=args.mode,
        dtype_name=args.dtype,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_enable_gqa=use_enable_gqa,
        grad_checkpoint=args.grad_checkpoint,
        seed=args.seed,
    )
    stats = compute_model_stats(
        model,
        mode=args.mode,
        batch_size=args.batch_size,
        seq_len=cfg.seq_len,
        grad_accum=args.grad_accum,
        lora_rank=args.lora_rank,
    )

    results: dict[str, Any] = {}
    exit_code = 0

    if args.check_parity:
        cpu_twin = copy.deepcopy(model)
        target_model = model.to(runtime.device)
        runtime.synchronize()
        parity_res = run_parity_check(cpu_twin, target_model, runtime, args, cfg)
        results["parity"] = parity_res
        if not parity_res["passed"]:
            exit_code = 1
    else:
        target_model = model.to(runtime.device)
        runtime.synchronize()
        bench_res = run_benchmark(target_model, runtime, stats, args, cfg)
        results["benchmark"] = bench_res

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
