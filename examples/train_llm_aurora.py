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
   pretraining (``tiny``, ``125m``, ``1b``) and LoRA fine-tuning (``7b-lora``,
   ``32b-lora``) on Apple Silicon (M5 Max 128 GB / M5 Ultra 512 GB) and Vulkan
   GPUs, with optional fused kernels (``--fused-ops``), chunked cross-entropy
   (``--chunked-ce``), and ``torch.aurora.Graph`` capture/replay (``--graph``).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict, dataclass
import inspect
import json
import math
import resource
import sys
import time
from typing import Any, Callable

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
    "32b-lora": ModelConfig(
        name="32b-lora",
        n_layers=64,
        d_model=5120,
        n_heads=40,
        n_kv_heads=8,
        d_ff=25600,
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
    seq_len = q.shape[2]
    cos_t = cos if cos.shape[2] == seq_len else cos[:, :, :seq_len, :]
    sin_t = sin if sin.shape[2] == seq_len else sin[:, :, :seq_len, :]
    if cos_t.dtype != q.dtype:
        cos_t = cos_t.to(dtype=q.dtype)
    if sin_t.dtype != q.dtype:
        sin_t = sin_t.to(dtype=q.dtype)
    q_rot = (q * cos_t) + (rotate_half(q) * sin_t)
    k_rot = (k * cos_t) + (rotate_half(k) * sin_t)
    return q_rot, k_rot


class FusedRopeAdapter:
    """Adapter around ``torch_aurora.fused_rope`` with automatic signature resolution.

    Supports both single-tensor ``fused_rope(x, cos_half, sin_half)`` (matching
    ``auroraRopeForward``'s ``[seq, head_dim // 2]`` tables) and paired
    ``fused_rope(q, k, cos, sin)`` signatures, caching the working convention
    after the first call so steady-state and graph-captured runs have zero
    dispatch overhead. Falls back cleanly to standard PyTorch ``apply_rope`` if
    unavailable or incompatible.
    """

    def __init__(self, fn: Callable[..., Any] | None):
        self.fn = fn
        self._mode: str | None = None if fn is not None else "fallback"

    @property
    def active(self) -> bool:
        return self._mode not in (None, "fallback")

    @staticmethod
    def _prep_half(t: torch.Tensor, seq_len: int, dtype: torch.dtype) -> torch.Tensor:
        out = t if t.shape[0] == seq_len else t[:seq_len]
        if out.dtype != dtype:
            out = out.to(dtype=dtype)
        return out

    @staticmethod
    def _prep_full(t: torch.Tensor, seq_len: int, dtype: torch.dtype) -> torch.Tensor:
        out = t if t.shape[2] == seq_len else t[:, :, :seq_len, :]
        if out.dtype != dtype:
            out = out.to(dtype=dtype)
        return out

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.fn is None or self._mode == "fallback" or q.device.type != "aurora":
            return apply_rope(q, k, cos, sin)

        seq_len = q.shape[2]
        if self._mode == "pair_half":
            c = self._prep_half(cos_half, seq_len, q.dtype)
            s = self._prep_half(sin_half, seq_len, q.dtype)
            return self.fn(q, k, c, s)
        if self._mode == "pair_full":
            c = self._prep_full(cos, seq_len, q.dtype)
            s = self._prep_full(sin, seq_len, q.dtype)
            return self.fn(q, k, c, s)
        if self._mode == "single_half":
            c = self._prep_half(cos_half, seq_len, q.dtype)
            s = self._prep_half(sin_half, seq_len, q.dtype)
            return self.fn(q, c, s), self.fn(k, c, s)
        if self._mode == "single_full":
            c = self._prep_full(cos, seq_len, q.dtype)
            s = self._prep_full(sin, seq_len, q.dtype)
            return self.fn(q, c, s), self.fn(k, c, s)

        # First call: probe signature once eagerly.
        c_half = self._prep_half(cos_half, seq_len, q.dtype)
        s_half = self._prep_half(sin_half, seq_len, q.dtype)
        c_full = self._prep_full(cos, seq_len, q.dtype)
        s_full = self._prep_full(sin, seq_len, q.dtype)

        candidates: list[str]
        try:
            sig = inspect.signature(self.fn)
            n_pos = sum(
                1
                for p in sig.parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            )
            candidates = (
                ["pair_half", "pair_full", "single_half", "single_full"]
                if n_pos >= 4
                else ["single_half", "single_full", "pair_half", "pair_full"]
            )
        except (TypeError, ValueError):
            candidates = ["single_half", "pair_half", "pair_full", "single_full"]

        for mode in candidates:
            try:
                if mode == "pair_half":
                    out = self.fn(q, k, c_half, s_half)
                elif mode == "pair_full":
                    out = self.fn(q, k, c_full, s_full)
                elif mode == "single_half":
                    out = (self.fn(q, c_half, s_half), self.fn(k, c_half, s_half))
                else:
                    out = (self.fn(q, c_full, s_full), self.fn(k, c_full, s_full))
                if (
                    isinstance(out, tuple)
                    and len(out) == 2
                    and isinstance(out[0], torch.Tensor)
                    and out[0].shape == q.shape
                    and out[1].shape == k.shape
                ):
                    self._mode = mode
                    return out
            except (TypeError, RuntimeError, ValueError):
                continue

        self._mode = "fallback"
        return apply_rope(q, k, cos, sin)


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


_AURORA_LORA_LINEAR_OP: Any = None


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
        if x.device.type == "aurora" and self.dropout is None:
            global _AURORA_LORA_LINEAR_OP
            op = _AURORA_LORA_LINEAR_OP
            if op is None:
                aurora_ns = getattr(torch.ops, "aurora", None)
                op = getattr(aurora_ns, "lora_linear", None) if aurora_ns is not None else None
                if op is not None:
                    _AURORA_LORA_LINEAR_OP = op
            if op is not None:
                return op(
                    x,
                    self.base.weight,
                    self.base.bias,
                    self.lora_a,
                    self.lora_b,
                    float(self.scaling),
                )

        base_out = self.base(x)
        h = self.dropout(x) if self.dropout is not None else x
        if torch.is_autocast_enabled():
            mid = F.linear(h, self.lora_a)
            if self.scaling != 1.0:
                mid = mid * self.scaling
            lora_out = F.linear(mid, self.lora_b)
        else:
            a_w = self.lora_a if self.lora_a.dtype == h.dtype else self.lora_a.to(h.dtype)
            b_w = self.lora_b if self.lora_b.dtype == h.dtype else self.lora_b.to(h.dtype)
            mid = F.linear(h, a_w)
            if self.scaling != 1.0:
                mid = mid * self.scaling
            lora_out = F.linear(mid, b_w)
        return base_out + lora_out


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        use_enable_gqa: bool = True,
        weight_dtype: torch.dtype | None = None,
        fused_rope: FusedRopeAdapter | None = None,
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
        self.fused_rope = fused_rope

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
        cos_half: torch.Tensor | None = None,
        sin_half: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.fused_rope is not None and cos_half is not None and sin_half is not None:
            q, k = self.fused_rope(q, k, cos, sin, cos_half, sin_half)
        else:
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
    def __init__(
        self,
        cfg: ModelConfig,
        weight_dtype: torch.dtype | None = None,
        fused_swiglu_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False, dtype=weight_dtype)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False, dtype=weight_dtype)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False, dtype=weight_dtype)
        self.fused_swiglu_fn = fused_swiglu_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.fused_swiglu_fn is not None and gate.device.type == "aurora":
            act = self.fused_swiglu_fn(gate, up)
        else:
            act = F.silu(gate) * up
        return self.down_proj(act)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        use_enable_gqa: bool = True,
        weight_dtype: torch.dtype | None = None,
        fused_rope: FusedRopeAdapter | None = None,
        fused_swiglu_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        fused_res_norm_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, dtype=weight_dtype)
        self.attn = GroupedQueryAttention(
            cfg,
            use_enable_gqa=use_enable_gqa,
            weight_dtype=weight_dtype,
            fused_rope=fused_rope,
        )
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, dtype=weight_dtype)
        self.mlp = SwiGLUMLP(
            cfg,
            weight_dtype=weight_dtype,
            fused_swiglu_fn=fused_swiglu_fn,
        )
        self.fused_res_norm_fn = fused_res_norm_fn

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_half: torch.Tensor | None = None,
        sin_half: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        return_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.fused_res_norm_fn is not None and x.device.type == "aurora":
            if residual is not None:
                normed_attn, x = self.fused_res_norm_fn(
                    residual, x, self.attn_norm.weight, self.attn_norm.eps
                )
            else:
                normed_attn = self.attn_norm(x)
            attn_out = self.attn(normed_attn, cos, sin, cos_half, sin_half)
            normed_mlp, x = self.fused_res_norm_fn(
                x, attn_out, self.mlp_norm.weight, self.mlp_norm.eps
            )
            mlp_out = self.mlp(normed_mlp)
            if return_residual:
                return mlp_out, x
            return x + mlp_out
        if residual is not None:
            x = residual + x
        x = x + self.attn(self.attn_norm(x), cos, sin, cos_half, sin_half)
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
        fused_rope: FusedRopeAdapter | None = None,
        fused_swiglu_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        fused_res_norm_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
        checkpoint_every: int | None = None,
    ):
        super().__init__()
        if checkpoint_every is not None and checkpoint_every < 1:
            raise ValueError("--checkpoint-every must be positive")
        self.cfg = cfg
        self.grad_checkpoint = grad_checkpoint or checkpoint_every is not None
        self.checkpoint_every = checkpoint_every or 1
        self.fused_rope = fused_rope
        self.fused_swiglu_fn = fused_swiglu_fn
        self.fused_res_norm_fn = fused_res_norm_fn

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model, dtype=weight_dtype)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    cfg,
                    use_enable_gqa=use_enable_gqa,
                    weight_dtype=weight_dtype,
                    fused_rope=fused_rope,
                    fused_swiglu_fn=fused_swiglu_fn,
                    fused_res_norm_fn=fused_res_norm_fn,
                )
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
        half = cfg.head_dim // 2
        self.register_buffer("rope_cos_half", cos[0, 0, :, :half].contiguous(), persistent=False)
        self.register_buffer("rope_sin_half", sin[0, 0, :, :half].contiguous(), persistent=False)

        self._init_weights()

    def set_fused_ops(
        self,
        fused_rope: FusedRopeAdapter | None,
        fused_swiglu_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
        fused_res_norm_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        self.fused_rope = fused_rope
        self.fused_swiglu_fn = fused_swiglu_fn
        self.fused_res_norm_fn = fused_res_norm_fn
        for layer in self.layers:
            layer.attn.fused_rope = fused_rope
            layer.mlp.fused_swiglu_fn = fused_swiglu_fn
            layer.fused_res_norm_fn = fused_res_norm_fn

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

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        seq_len = input_ids.shape[1]
        rope_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        cos = self.rope_cos if self.rope_cos.shape[2] == seq_len else self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin if self.rope_sin.shape[2] == seq_len else self.rope_sin[:, :, :seq_len, :]
        cos_half = self.rope_cos_half if self.rope_cos_half.shape[0] == seq_len else self.rope_cos_half[:seq_len]
        sin_half = self.rope_sin_half if self.rope_sin_half.shape[0] == seq_len else self.rope_sin_half[:seq_len]
        rope_mode = self.fused_rope._mode if self.fused_rope is not None else "fallback"
        if rope_mode in (None, "fallback", "pair_full", "single_full") and cos.dtype != rope_dtype:
            cos = cos.to(dtype=rope_dtype)
            sin = sin.to(dtype=rope_dtype)
        if rope_mode in (None, "pair_half", "single_half") and cos_half.dtype != rope_dtype:
            cos_half = cos_half.to(dtype=rope_dtype)
            sin_half = sin_half.to(dtype=rope_dtype)

        # Both residual layouts checkpoint the same zero-based layer indices.
        every = self.checkpoint_every if self.training and self.grad_checkpoint else 0
        if (
            self.fused_res_norm_fn is not None
            and x.device.type == "aurora"
            and len(self.layers) > 0
        ):
            residual: torch.Tensor | None = None
            for index, layer in enumerate(self.layers):
                if every and index % every == 0:
                    x, residual = checkpoint(
                        layer, x, cos, sin, cos_half, sin_half, residual, True,
                        use_reentrant=False,
                    )
                else:
                    x, residual = layer(
                        x, cos, sin, cos_half, sin_half,
                        residual=residual, return_residual=True,
                    )
            assert residual is not None
            out, _ = self.fused_res_norm_fn(
                residual, x, self.norm.weight, self.norm.eps
            )
            return out

        for index, layer in enumerate(self.layers):
            if every and index % every == 0:
                x = checkpoint(layer, x, cos, sin, cos_half, sin_half, use_reentrant=False)
            else:
                x = layer(x, cos, sin, cos_half, sin_half)

        return self.norm(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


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


def _chunked_ce_fallback(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Memory-efficient chunked cross-entropy fallback using activation checkpointing.

    Projects and evaluates ``chunk_size`` tokens at a time so the full
    ``[B * S, vocab_size]`` logits tensor (2.5–5 GiB on 7B/32B LoRA) is never
    materialized during forward or backward.
    """
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    n_tokens = flat_t.numel()
    if n_tokens == 0:
        return flat_h.sum() * 0.0

    dev_type = flat_h.device.type
    ac_enabled = torch.is_autocast_enabled(dev_type)
    ac_dtype = torch.get_autocast_dtype(dev_type) if ac_enabled else None

    def _chunk_loss(h_c: torch.Tensor, w: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        ctx = (
            torch.amp.autocast(device_type=dev_type, dtype=ac_dtype, enabled=True)
            if ac_enabled
            else nullcontext()
        )
        with ctx:
            logits_c = F.linear(h_c, w)
            return F.cross_entropy(
                logits_c, t_c, ignore_index=ignore_index, reduction="sum"
            ).to(torch.float32)

    total_loss: torch.Tensor | None = None
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        h_c = flat_h[start:end]
        t_c = flat_t[start:end]
        if torch.is_grad_enabled() and (h_c.requires_grad or weight.requires_grad):
            chunk_loss = checkpoint(_chunk_loss, h_c, weight, t_c, use_reentrant=False)
        else:
            chunk_loss = _chunk_loss(h_c, weight, t_c)
        total_loss = chunk_loss if total_loss is None else (total_loss + chunk_loss)

    assert total_loss is not None
    if ignore_index is not None:
        valid = flat_t.ne(ignore_index).sum().to(total_loss.dtype)
        return total_loss / valid.clamp_min(1.0)
    return total_loss / float(n_tokens)


def compute_chunked_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    runtime: DeviceRuntime,
    chunk_size: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Use ``torch_aurora.chunked_cross_entropy`` when present, else Python fallback."""
    if hidden.device.type == "aurora":
        native_fn = runtime._aurora_attr("chunked_cross_entropy")
        if callable(native_fn):
            # The native op takes token rows. Flatten once instead of
            # throwing and retrying the 3-D case on every microbatch.
            return native_fn(
                hidden.reshape(-1, hidden.shape[-1]),
                lm_head_weight,
                targets.reshape(-1),
                ignore_index,
                0.0,
                chunk_size,
            )
    return _chunked_ce_fallback(
        hidden,
        lm_head_weight,
        targets,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )


def compute_step_loss(
    model: AuroraLLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    runtime: DeviceRuntime,
    chunked_ce: bool = False,
    ce_chunk_size: int = 1024,
) -> torch.Tensor:
    """Compute scalar cross-entropy loss via standard or chunked LM head."""
    if chunked_ce:
        hidden = model.forward_hidden(input_ids)
        return compute_chunked_cross_entropy(
            hidden,
            model.lm_head.weight,
            targets,
            runtime=runtime,
            chunk_size=ce_chunk_size,
        )
    logits = model(input_ids)
    return F.cross_entropy(
        logits.reshape(-1, model.cfg.vocab_size),
        targets.reshape(-1),
    )


def run_train_step(
    model: AuroraLLM,
    optimizer: torch.optim.Optimizer,
    runtime: DeviceRuntime,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    dtype_name: str,
    max_grad_norm: float,
    chunked_ce: bool = False,
    ce_chunk_size: int = 1024,
) -> float:
    """Execute one optimizer step (with optional gradient accumulation) with zero mid-step D2H sync."""
    loss_acc = _fwd_bwd_device_loss(
        model,
        optimizer,
        runtime,
        batches,
        dtype_name,
        chunked_ce=chunked_ce,
        ce_chunk_size=ce_chunk_size,
        set_to_none=True,
    )

    if max_grad_norm > 0.0:
        trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        if trainable:
            torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)

    optimizer.step()
    return float(loss_acc.detach().cpu().item())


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
                loss_c = compute_step_loss(
                    cpu_model,
                    x_c,
                    y_c,
                    runtime=cpu_runtime,
                    chunked_ce=False,
                )
            (loss_c / args.grad_accum).backward()
            cpu_loss += float(loss_c.detach().item()) / args.grad_accum

            with target_runtime.autocast_context(args.dtype):
                loss_t = compute_step_loss(
                    target_model,
                    x_t,
                    y_t,
                    runtime=target_runtime,
                    chunked_ce=args.chunked_ce,
                    ce_chunk_size=args.ce_chunk_size,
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

def _clip_grad_norm_device(
    params: list[torch.nn.Parameter],
    max_norm: float,
) -> None:
    """Zero-sync L2 gradient clipping safe for both eager execution and graph capture."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    norms = torch._foreach_norm(grads, 2.0)
    if len(norms) == 1:
        total_norm = norms[0] if norms[0].dtype == torch.float32 else norms[0].to(torch.float32)
    else:
        norms_f32 = [n if n.dtype == torch.float32 else n.to(torch.float32) for n in norms]
        total_norm = torch.linalg.vector_norm(torch.stack(norms_f32), 2.0)
    clip_coef = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    torch._foreach_mul_(grads, clip_coef)


def _snapshot_training_state(
    params: list[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
) -> tuple[list[torch.Tensor], dict[int, dict[str, Any]]]:
    """Snapshot trainable parameters and optimizer state tensors on CPU for graph parity."""
    saved_params = [p.detach().cpu().clone() for p in params]
    saved_opt: dict[int, dict[str, Any]] = {}
    for idx, p in enumerate(params):
        st = optimizer.state.get(p)
        if st:
            saved_opt[idx] = {
                k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                for k, v in st.items()
            }
    return saved_params, saved_opt


def _restore_training_state_inplace(
    params: list[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    saved_params: list[torch.Tensor],
    saved_opt: dict[int, dict[str, Any]],
) -> None:
    """Restore trainable parameters and optimizer state in-place without changing GPU addresses."""
    with torch.no_grad():
        for p, sp in zip(params, saved_params):
            p.copy_(sp)
        for idx, p in enumerate(params):
            st_saved = saved_opt.get(idx)
            st_live = optimizer.state.get(p)
            if st_saved is not None and st_live is not None:
                for k, sv in st_saved.items():
                    lv = st_live.get(k)
                    if isinstance(lv, torch.Tensor) and isinstance(sv, torch.Tensor):
                        lv.copy_(sv)
                    else:
                        st_live[k] = copy.deepcopy(sv)


def _fwd_bwd_device_loss(
    model: AuroraLLM,
    optimizer: torch.optim.Optimizer,
    runtime: DeviceRuntime,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    dtype_name: str,
    chunked_ce: bool,
    ce_chunk_size: int,
    set_to_none: bool,
) -> torch.Tensor:
    """Run forward + backward with zero host syncs; returns scalar loss tensor on device."""
    optimizer.zero_grad(set_to_none=set_to_none)
    grad_accum = len(batches)
    loss_acc: torch.Tensor | None = None
    for input_ids, targets in batches:
        with runtime.autocast_context(dtype_name):
            loss = compute_step_loss(
                model,
                input_ids,
                targets,
                runtime=runtime,
                chunked_ce=chunked_ce,
                ce_chunk_size=ce_chunk_size,
            )
            scaled_loss = loss / grad_accum
        scaled_loss.backward()
        detached = scaled_loss.detach()
        loss_acc = detached if loss_acc is None else (loss_acc + detached)
    assert loss_acc is not None
    return loss_acc


def run_benchmark(
    model: AuroraLLM,
    runtime: DeviceRuntime,
    stats: ModelStats,
    args: argparse.Namespace,
    cfg: ModelConfig,
) -> dict[str, Any]:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    use_fused = runtime.device_name in ("aurora", "cuda")
    use_capturable = bool(
        args.graph and use_fused and not getattr(args, "no_graph_full_step", False)
    )
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
        fused=use_fused,
        capturable=use_capturable,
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

    # Warmup steps (populate caches, compiled shaders, allocator pools, AdamW states)
    warmup_steps = max(args.warmup, 1 if args.graph else 0)
    for _ in range(warmup_steps):
        run_train_step(
            model,
            optimizer,
            runtime,
            batches,
            args.dtype,
            args.max_grad_norm,
            chunked_ce=args.chunked_ce,
            ce_chunk_size=args.ce_chunk_size,
        )
    runtime.synchronize()

    graph_obj: Any | None = None
    graph_full_step = False
    static_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    static_loss: torch.Tensor | None = None
    static_grads: list[torch.Tensor] = []
    graph_parity: dict[str, Any] | None = None

    if args.graph:
        if runtime.device_name != "aurora":
            raise RuntimeError("--graph capture currently requires --device aurora.")
        graph_cls = runtime._aurora_attr("Graph")
        graph_ctx = runtime._aurora_attr("graph")
        if graph_cls is None or not callable(graph_ctx):
            raise RuntimeError(
                "--graph requested, but torch.aurora.Graph / torch.aurora.graph is unavailable."
            )

        # Static input/target buffers kept alive for the lifetime of the captured graph.
        static_batches = [(x.clone(), y.clone()) for x, y in batches]
        # Ensure every trainable parameter owns a static gradient buffer before capture so
        # zero_grad(set_to_none=False) records in-place zeroes and replays write to the
        # exact same addresses that clip_grad_norm_ and optimizer.step() consume.
        for p in trainable_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        static_grads = [p.grad for p in trainable_params]
        graph_full_step = bool(use_fused and not args.no_graph_full_step)
        runtime.synchronize()

        graph_obj = graph_cls()
        with graph_ctx(graph_obj):
            static_loss = _fwd_bwd_device_loss(
                model,
                optimizer,
                runtime,
                static_batches,
                args.dtype,
                chunked_ce=args.chunked_ce,
                ce_chunk_size=args.ce_chunk_size,
                set_to_none=False,
            )
            if graph_full_step:
                if args.max_grad_norm > 0.0:
                    _clip_grad_norm_device(trainable_params, args.max_grad_norm)
                optimizer.step()
        runtime.synchronize()

        # Verify exact loss, gradient, and (for full-step graphs) updated parameter
        # parity between captured graph replay and eager on a fresh batch.
        verify_batches = [
            make_synthetic_batch(
                args.batch_size,
                cfg.seq_len,
                cfg.vocab_size,
                args.seed + 9999 + idx,
                runtime.device,
            )
            for idx in range(args.grad_accum)
        ]
        for (sx, sy), (vx, vy) in zip(static_batches, verify_batches):
            sx.copy_(vx)
            sy.copy_(vy)
        runtime.synchronize()

        saved_state = (
            _snapshot_training_state(trainable_params, optimizer) if graph_full_step else None
        )

        graph_obj.replay()
        runtime.synchronize()
        assert static_loss is not None
        graph_loss_val = float(static_loss.detach().cpu().item())
        graph_grads_cpu = [g.detach().cpu().clone() for g in static_grads]
        graph_params_cpu = (
            [p.detach().cpu().clone() for p in trainable_params] if graph_full_step else []
        )

        if saved_state is not None:
            _restore_training_state_inplace(
                trainable_params, optimizer, saved_state[0], saved_state[1]
            )
            runtime.synchronize()

        eager_loss_t = _fwd_bwd_device_loss(
            model,
            optimizer,
            runtime,
            static_batches,
            args.dtype,
            chunked_ce=args.chunked_ce,
            ce_chunk_size=args.ce_chunk_size,
            set_to_none=False,
        )
        if graph_full_step:
            if args.max_grad_norm > 0.0:
                _clip_grad_norm_device(trainable_params, args.max_grad_norm)
            optimizer.step()
        runtime.synchronize()
        eager_loss_val = float(eager_loss_t.detach().cpu().item())

        loss_diff = abs(graph_loss_val - eager_loss_val)
        max_grad_diff = 0.0
        for g_ref, p in zip(graph_grads_cpu, trainable_params):
            assert p.grad is not None
            g_cur = p.grad.detach().cpu().float()
            g_ref_f = g_ref.float()
            if not (torch.isfinite(g_ref_f).all() and torch.isfinite(g_cur).all()):
                raise AssertionError(
                    "--graph parity failed: non-finite gradient detected"
                )
            diff = float((g_ref_f - g_cur).abs().max().item())
            if not math.isfinite(diff):
                raise AssertionError(
                    f"--graph parity failed: non-finite grad diff ({diff})"
                )
            max_grad_diff = max(max_grad_diff, diff)

        max_param_diff = 0.0
        if graph_full_step:
            for p_ref, p in zip(graph_params_cpu, trainable_params):
                p_cur = p.detach().cpu().float()
                p_ref_f = p_ref.float()
                if not (torch.isfinite(p_ref_f).all() and torch.isfinite(p_cur).all()):
                    raise AssertionError(
                        "--graph full-step parity failed: non-finite parameter detected"
                    )
                diff = float((p_ref_f - p_cur).abs().max().item())
                if not math.isfinite(diff):
                    raise AssertionError(
                        f"--graph full-step parity failed: non-finite param diff ({diff})"
                    )
                max_param_diff = max(max_param_diff, diff)

        loss_tol = 1e-4 if args.dtype == "fp32" else 1e-2
        grad_tol = 1e-3 if args.dtype == "fp32" else 5e-2
        param_tol = 1e-4 if args.dtype == "fp32" else 1e-3
        if not (
            math.isfinite(graph_loss_val)
            and math.isfinite(eager_loss_val)
            and loss_diff <= loss_tol
        ):
            raise AssertionError(
                f"--graph parity failed: graph_loss={graph_loss_val:.6f} vs "
                f"eager_loss={eager_loss_val:.6f} (diff={loss_diff:.3e} > {loss_tol:.1e})"
            )
        if not (math.isfinite(max_grad_diff) and max_grad_diff <= grad_tol):
            raise AssertionError(
                f"--graph grad parity failed: max_grad_diff={max_grad_diff:.3e} > {grad_tol:.1e}"
            )
        if graph_full_step and not (
            math.isfinite(max_param_diff) and max_param_diff <= param_tol
        ):
            raise AssertionError(
                f"--graph full-step param parity failed: max_param_diff={max_param_diff:.3e} > {param_tol:.1e}"
            )
        graph_parity = {
            "passed": True,
            "full_step": graph_full_step,
            "graph_loss": graph_loss_val,
            "eager_loss": eager_loss_val,
            "loss_abs_diff": loss_diff,
            "max_grad_abs_diff": max_grad_diff,
            "max_param_abs_diff": max_param_diff,
        }
        scope = "full step (fwd+bwd+clip+AdamW)" if graph_full_step else "forward+backward"
        print(
            f"[graph] Captured {scope} & verified parity vs eager: "
            f"graph_loss={graph_loss_val:.6f}, eager_loss={eager_loss_val:.6f} "
            f"(Δ={loss_diff:.2e}, max_grad_Δ={max_grad_diff:.2e}, max_param_Δ={max_param_diff:.2e})"
        )

        # Restore original benchmark batches into static buffers for timed replay.
        for (sx, sy), (bx, by) in zip(static_batches, batches):
            sx.copy_(bx)
            sy.copy_(by)
        runtime.synchronize()

    # Snapshot steady-state counters after warmup (and graph capture)
    fallbacks_before = runtime.cpu_fallback_count()
    hip_mallocs_before = runtime.hip_malloc_count()

    step_times_s: list[float] = []
    losses: list[float] = []
    t_total_start = time.perf_counter()
    for _ in range(args.steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        if graph_obj is not None:
            assert static_loss is not None
            graph_obj.replay()
            if not graph_full_step:
                if args.max_grad_norm > 0.0:
                    _clip_grad_norm_device(trainable_params, args.max_grad_norm)
                optimizer.step()
            runtime.synchronize()
            t1 = time.perf_counter()
            loss_val = float(static_loss.detach().cpu().item())
        else:
            loss_t = _fwd_bwd_device_loss(
                model,
                optimizer,
                runtime,
                batches,
                args.dtype,
                chunked_ce=args.chunked_ce,
                ce_chunk_size=args.ce_chunk_size,
                set_to_none=True,
            )
            if args.max_grad_norm > 0.0:
                trainable = [p for p in trainable_params if p.grad is not None]
                if trainable:
                    torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            runtime.synchronize()
            t1 = time.perf_counter()
            loss_val = float(loss_t.detach().cpu().item())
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

    fused_rope_active = bool(model.fused_rope is not None and model.fused_rope.active)
    fused_swiglu_active = bool(model.fused_swiglu_fn is not None and runtime.device_name == "aurora")
    fused_res_norm_active = bool(
        model.fused_res_norm_fn is not None and runtime.device_name == "aurora"
    )
    chunked_ce_native = bool(
        args.chunked_ce
        and runtime.device_name == "aurora"
        and callable(runtime._aurora_attr("chunked_cross_entropy"))
    )

    print("\n[benchmark] Summary")
    print(f"  Preset / Mode       : {cfg.name} / {args.mode} (dtype={args.dtype}, device={runtime.device_name})")
    print(f"  Shape               : B={args.batch_size}, grad_accum={args.grad_accum}, S={cfg.seq_len} ({stats.tokens_per_step:,} tok/step)")
    print(f"  Parameters          : total={stats.total_params / 1e6:.2f}M, trainable={stats.trainable_params / 1e6:.2f}M ({100.0 * stats.trainable_params / stats.total_params:.2f}%), active_matmul={stats.active_matmul_params / 1e6:.2f}M")
    print(
        f"  Options             : grad_ckpt={'ON' if model.grad_checkpoint else 'OFF'} | "
        f"checkpoint_every={model.checkpoint_every if model.grad_checkpoint else None} | "
        f"chunked_ce={'native' if chunked_ce_native else ('python' if args.chunked_ce else 'OFF')} | "
        f"fused_ops={'ON(rope=' + ('native' if fused_rope_active else 'fallback') + ',swiglu=' + ('native' if fused_swiglu_active else 'fallback') + ',res_norm=' + ('native' if fused_res_norm_active else 'fallback') + ')' if args.fused_ops else 'OFF'} | "
        f"graph={'ON' if args.graph else 'OFF'}"
    )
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
        "grad_checkpoint": model.grad_checkpoint,
        "checkpoint_every": model.checkpoint_every if model.grad_checkpoint else None,
        "chunked_ce": args.chunked_ce,
        "chunked_ce_native": chunked_ce_native,
        "fused_ops": args.fused_ops,
        "fused_rope_active": fused_rope_active,
        "fused_swiglu_active": fused_swiglu_active,
        "fused_res_norm_active": fused_res_norm_active,
        "graph": args.graph,
        "graph_parity": graph_parity,
        "warmup": warmup_steps,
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
    parser.add_argument(
        "--checkpoint-every", type=int, metavar="N",
        help="Checkpoint layers 0, N, 2N, ... during training. Implies --grad-checkpoint.",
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
    parser.add_argument(
        "--fused-ops",
        action="store_true",
        help="Use torch_aurora.fused_rope / torch_aurora.fused_swiglu / torch_aurora.fused_residual_rms_norm when available (fallback to standard PyTorch ops when absent).",
    )
    parser.add_argument(
        "--chunked-ce",
        action="store_true",
        help="Compute chunked cross-entropy (torch_aurora.chunked_cross_entropy or checkpointed Python fallback) to avoid materializing full [B*S, V] logits.",
    )
    parser.add_argument(
        "--ce-chunk-size",
        type=int,
        default=1024,
        help="Token chunk size for --chunked-ce (default: 1024).",
    )
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Capture and replay steady-state training step (fwd+bwd+clip+AdamW) using torch.aurora.Graph with static buffers and verify exact parity vs eager.",
    )
    parser.add_argument(
        "--no-graph-full-step",
        action="store_true",
        help="When --graph is enabled, capture forward+backward only and run grad clipping + optimizer.step() eagerly.",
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
    checkpoint_every: int | None = None,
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
        checkpoint_every=checkpoint_every,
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
    if args.ce_chunk_size <= 0:
        raise ValueError("--ce-chunk-size must be >= 1")

    use_enable_gqa = (not args.repeat_kv) and _SDPA_SUPPORTS_ENABLE_GQA
    runtime = DeviceRuntime(args.device)

    fused_rope_adapter: FusedRopeAdapter | None = None
    fused_swiglu_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    fused_res_norm_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None
    if args.fused_ops and runtime.device_name == "aurora":
        raw_rope = runtime._aurora_attr("fused_rope")
        if callable(raw_rope):
            fused_rope_adapter = FusedRopeAdapter(raw_rope)
        raw_swiglu = runtime._aurora_attr("fused_swiglu")
        if callable(raw_swiglu):
            fused_swiglu_fn = raw_swiglu
        raw_res_norm = runtime._aurora_attr("fused_residual_rms_norm")
        if callable(raw_res_norm):
            fused_res_norm_fn = raw_res_norm

    print(
        f"Aurora LLM Suite | preset={cfg.name} (L={cfg.n_layers}, d={cfg.d_model}, "
        f"H={cfg.n_heads}/{cfg.n_kv_heads}, ff={cfg.d_ff}, V={cfg.vocab_size}, S={cfg.seq_len}) | "
        f"mode={args.mode} | dtype={args.dtype} | device={runtime.device_name} | "
        f"sdpa_enable_gqa={use_enable_gqa} | chunked_ce={args.chunked_ce} | "
        f"fused_ops={args.fused_ops} | graph={args.graph}"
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
        checkpoint_every=args.checkpoint_every,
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
        if args.fused_ops:
            target_model.set_fused_ops(fused_rope_adapter, fused_swiglu_fn, fused_res_norm_fn)
        runtime.synchronize()
        parity_res = run_parity_check(cpu_twin, target_model, runtime, args, cfg)
        results["parity"] = parity_res
        if not parity_res["passed"]:
            exit_code = 1
    else:
        target_model = model.to(runtime.device)
        if args.fused_ops:
            target_model.set_fused_ops(fused_rope_adapter, fused_swiglu_fn, fused_res_norm_fn)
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
