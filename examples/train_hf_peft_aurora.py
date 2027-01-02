#!/usr/bin/env python3
"""Zero-rewrite HuggingFace ``transformers`` + ``peft`` fine-tuning & pretraining on Aurora HIP.

Proves that unmodified upstream ``transformers`` (``Qwen3ForCausalLM``,
``LlamaForCausalLM``, or any ``AutoModelForCausalLM.from_pretrained`` checkpoint)
and ``peft`` (``LoraConfig``, ``get_peft_model``) train and fine-tune natively
on ``device="aurora"`` with CPU numerical parity and zero CPU fallbacks.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import asdict, dataclass
import json
import math
import os
import resource
import sys
import time
from typing import Any

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Model size presets (matching Llama-3 / Qwen-3 architecture families)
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
        seq_len=2048,
        rope_theta=500_000.0,
        tie_embeddings=True,
        default_batch_size=1,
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
# Device / Aurora runtime telemetry helper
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
                "--strict requested, but torch_aurora.strict_mode is unavailable."
            )
        fn(bool(enabled))

    def cpu_fallback_count(self) -> int | None:
        if self.device_name != "aurora":
            return 0
        fn = self._aurora_attr("cpu_fallback_count")
        if callable(fn):
            return int(fn())
        return None

    def hip_malloc_count(self) -> int | None:
        if self.device_name != "aurora":
            return None
        fn = self._aurora_attr("hip_malloc_count")
        if callable(fn):
            return int(fn())
        stats_fn = self._aurora_attr("memory_stats")
        if callable(stats_fn):
            stats = stats_fn()
            if isinstance(stats, dict):
                for key in ("hip_malloc_calls", "hip_malloc_count", "num_hip_mallocs"):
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
# HuggingFace transformers + peft model construction
# ---------------------------------------------------------------------------

def build_hf_model(
    arch: str,
    size_name: str,
    model_path: str | None,
    mode: str,
    dtype_name: str,
    attn_impl: str,
    lora_rank: int,
    lora_alpha: float,
    lora_dropout: float,
    grad_checkpoint: bool,
    seed: int,
    seq_len_override: int | None,
    device_name: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Construct an unmodified HuggingFace ``transformers`` + ``peft`` model."""
    try:
        import transformers
        from transformers import (
            AutoModelForCausalLM,
            LlamaConfig,
            LlamaForCausalLM,
        )
    except ImportError as exc:
        raise RuntimeError(
            "This example requires HuggingFace `transformers`. "
            "Install with: uv pip install transformers peft accelerate"
        ) from exc

    torch.manual_seed(seed)
    base_weight_dtype = (
        DTYPE_MAP[dtype_name]
        if (mode == "lora" and dtype_name in ("bf16", "fp16"))
        else torch.float32
    )

    if model_path is not None:
        load_kwargs: dict[str, Any] = {
            "attn_implementation": attn_impl,
        }
        # Transformers can otherwise install CPU Hub kernels on load, then
        # try to kernelize an unsupported device on the first train/eval switch.
        if device_name == "aurora" and hasattr(transformers.PreTrainedModel, "set_use_kernels"):
            load_kwargs["use_kernels"] = False
        # transformers >=5 prefers `dtype`, older 4.x uses `torch_dtype`.
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=base_weight_dtype, **load_kwargs
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=base_weight_dtype, **load_kwargs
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
                    f"Installed transformers ({transformers.__version__}) does not expose "
                    "Qwen3Config / Qwen3ForCausalLM. Upgrade transformers or pass --arch llama."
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
                attn_implementation=attn_impl,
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
                attn_implementation=attn_impl,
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
                "--mode lora requires HuggingFace `peft`. "
                "Install with: uv pip install peft"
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
        # Keep trainable LoRA adapter weights in FP32 master precision for AdamW stability.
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


def compute_hf_model_stats(
    model: nn.Module,
    meta: dict[str, Any],
    mode: str,
    batch_size: int,
    grad_accum: int,
    lora_rank: int,
) -> ModelStats:
    """Compute parameter counts and model FLOPs per optimizer step for HF CausalLMs."""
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
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        total_params += p.numel()
        if p.requires_grad:
            trainable_params += p.numel()

    if mode == "pretrain":
        lora_params = 0
        gemm_flops = 6 * n_active * tokens_per_step
    else:
        lora_layer_a = lora_rank * (5 * d + q_dim + d_ff)
        lora_layer_b = lora_rank * (q_dim + 2 * kv_dim + d + 2 * d_ff + d)
        lora_params = n_layers * (lora_layer_a + lora_layer_b)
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
# Deterministic synthetic tokens & training step
# ---------------------------------------------------------------------------

def make_synthetic_input_ids(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate deterministic structured token sequences for causal LM training."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randint(0, vocab_size, (batch_size, 1), generator=gen, dtype=torch.long)
    stride = torch.randint(1, max(2, min(17, vocab_size)), (batch_size, 1), generator=gen)
    noise = torch.randint(0, max(2, min(8, vocab_size)), (batch_size, seq_len), generator=gen)
    pos = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    input_ids = ((base + stride * pos + noise) % vocab_size).contiguous()
    if device.type != "cpu":
        input_ids = input_ids.to(device=device, non_blocking=False)
    return input_ids


class _SwigluDown(torch.autograd.Function):
    """Keep the normal down projection and fuse only its input gradient."""

    @staticmethod
    def forward(ctx, gate, up, weight):
        import torch_aurora

        act = torch_aurora.fused_swiglu(gate, up)
        ctx.save_for_backward(gate, up, weight, act)
        return nn.functional.linear(act, weight)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        gate, up, weight, act = ctx.saved_tensors
        k, m = weight.shape
        dy = dy.contiguous().view(-1, k)
        dg, du, _ = torch.ops.torch_aurora._swiglu_down_backward(
            dy, weight, gate.view(-1, m), up.view(-1, m),
        )
        dw = dy.t() @ act.view(-1, m)
        return dg.view_as(gate), du.view_as(up), dw


class _SwigluMLP(nn.Module):
    """Preserve the original parameters and their order for master AdamW."""

    def __init__(self, mlp):
        super().__init__()
        projections = mlp.gate_proj, mlp.up_proj, mlp.down_proj
        if any(type(m) is not nn.Linear or m.bias is not None for m in projections):
            raise ValueError("Fused SwiGLU requires plain, bias-free projections")
        self.gate_proj, self.up_proj, self.down_proj = projections

    def forward(self, x):
        return _SwigluDown.apply(self.gate_proj(x), self.up_proj(x), self.down_proj.weight)


class _PackedQKV(nn.Module):
    """One trainable projection for the dense, cache-free Qwen3 benchmark.

    Pack before constructing the optimizer, so it owns a single FP32 master
    and backward needs only one input gradient. Keep the original norms,
    rotary implementation, SDPA integration and output projection.
    """

    def __init__(self, attn):
        super().__init__()
        projections = (attn.q_proj, attn.k_proj, attn.v_proj)
        if any(type(m) is not nn.Linear or m.bias is not None for m in projections):
            raise ValueError("Packed QKV requires plain, bias-free projections")
        if attn.attention_dropout or not attn.is_causal or attn.sliding_window is not None:
            raise ValueError("Packed QKV requires dropout-free full causal attention")
        self.widths = tuple(m.out_features for m in projections)
        self.weight = nn.Parameter(torch.cat([m.weight.detach() for m in projections]))
        self.q_norm, self.k_norm, self.o_proj = attn.q_norm, attn.k_norm, attn.o_proj
        self.head_dim = attn.head_dim
        self.num_key_value_groups = attn.num_key_value_groups
        self.scaling = attn.scaling
        self.is_causal = True

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.qwen3 import modeling_qwen3

        if attention_mask is not None or any(kwargs.get(k) is not None for k in
                                             ("cache", "past_key_value", "past_key_values")):
            raise ValueError("Packed QKV requires dense input without a KV cache")
        shape = hidden_states.shape[:-1]
        packed = nn.functional.linear(hidden_states, self.weight)
        q, k, v = (x.contiguous().view(*shape, -1, self.head_dim)
                   for x in packed.split(self.widths, dim=-1))
        q, k = modeling_qwen3.apply_rotary_pos_emb(
            self.q_norm(q).transpose(1, 2), self.k_norm(k).transpose(1, 2), *position_embeddings,
        )
        out, weights = sdpa_attention_forward(
            self, q, k, v.transpose(1, 2), None, scaling=self.scaling, is_causal=True,
        )
        return self.o_proj(out.reshape(*shape, -1).contiguous()), weights


class _MasterAdamW:
    """Dense benchmark update with BF16 compute and FP32 AdamW state.

    Own the original FP32 storage before the first forward. Only cast
    parameters, leaving rotary frequencies and other buffers untouched.
    Every parameter must receive one dense gradient on each update.
    """

    def __init__(self, params, lr: float, weight_decay: float):
        self.params = list(params)
        if not self.params or any(
            p.device.type != "aurora" or p.dtype != torch.float32 or not p.is_contiguous()
            for p in self.params
        ):
            raise ValueError("Master AdamW needs contiguous FP32 Aurora parameters")
        self.lr = lr
        self.weight_decay = weight_decay
        self.steps = 0
        self.masters = [p.detach() for p in self.params]
        self.first = [torch.zeros_like(x) for x in self.masters]
        self.second = [torch.zeros_like(x) for x in self.masters]
        for p in self.params:
            p.data = p.data.bfloat16()

    def zero_grad(self, *, set_to_none: bool):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, max_grad_norm: float, *, counter: torch.Tensor | None = None):
        grads = [p.grad for p in self.params]
        if any(g is None for g in grads):
            raise ValueError("Master AdamW requires a gradient for every parameter")
        if counter is not None:
            # Capture this increment once before all descriptor batches.
            counter.add_(1.)
        scale = 1.0
        device_scale = None
        if max_grad_norm > 0.0:
            # Clip in FP32 as AdamW loads its gradients. During capture keep
            # the reduction and scale on device to avoid a host round trip.
            norms = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
            norm = torch.linalg.vector_norm(torch.stack(norms))
            if counter is None:
                scale = min(max_grad_norm / (float(norm.cpu()) + 1e-6), 1.0)
            else:
                device_scale = ((norm + 1e-6).reciprocal() * max_grad_norm).clamp_max(1.)
        torch.ops.torch_aurora._master_adamw_(
            self.params, grads, self.masters, self.first, self.second,
            self.steps + 1, self.lr, self.weight_decay, scale,
            *((counter, device_scale) if counter is not None else ()),
        )
        if counter is None:
            self.steps += 1


class _CapturedBackward:
    """Replay a dense Qwen3 forward and backward into persistent gradients.

    Clear gradients only at capture. With no gradient to accumulate into,
    autograd records writes that replace the entire gradient on each replay.
    With clip set, replay also runs AdamW and increments its device counter.
    """

    def __init__(self, model, optimizer: _MasterAdamW, sample: torch.Tensor, clip=None):
        import torch_aurora

        self.optimizer = optimizer if clip is not None else None
        if self.optimizer is not None:
            self.counter = torch.full((), float(optimizer.steps), device=sample.device, dtype=torch.float32)
        self.input_ids = sample.clone()
        self.graph = torch_aurora.Graph()
        optimizer.zero_grad(set_to_none=True)
        with torch_aurora.graph(self.graph):
            loss = model(
                input_ids=self.input_ids,
                labels=self.input_ids,
                use_cache=False,
                attention_mask={"full_attention": None},
            ).loss
            loss.backward()
            self.loss = loss.detach()
            if self.optimizer is not None:
                optimizer.step(clip, counter=self.counter)

    def replay(self, input_ids):
        self.input_ids.copy_(input_ids)
        self.graph.replay()
        if self.optimizer is not None:
            self.optimizer.steps += 1
        return self.loss


def run_hf_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | _MasterAdamW,
    runtime: DeviceRuntime,
    batches: list[torch.Tensor],
    dtype_name: str,
    max_grad_norm: float,
    dense_causal: bool = False,
) -> float:
    """Run one standard HF CausalLM training step (forward, backward, clip, AdamW)."""
    optimizer.zero_grad(set_to_none=True)
    grad_accum = len(batches)
    losses: list[torch.Tensor] = []

    master = isinstance(optimizer, _MasterAdamW)
    # Unpadded sequences have no segment boundaries. Qwen3 can
    # pass this directly to causal SDPA without examining GPU position IDs.
    mask = {"full_attention": None} if dense_causal else None
    for input_ids in batches:
        with nullcontext() if master else runtime.autocast_context(dtype_name):
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False, attention_mask=mask)
            loss = out.loss
            scaled_loss = loss / grad_accum
        scaled_loss.backward()
        losses.append(loss.detach())

    if master:
        optimizer.step(max_grad_norm)
    else:
        if max_grad_norm > 0.0:
            trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
            if trainable:
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
        optimizer.step()
    # Queue clipping and AdamW before the first device-to-host wait. Keep
    # the original per-microbatch division and summation in Python precision.
    total_loss = 0.0
    for value in losses:
        total_loss += float(value.cpu().item()) / grad_accum
    return total_loss


# ---------------------------------------------------------------------------
# Numerical parity oracle (CPU twin vs Aurora)
# ---------------------------------------------------------------------------

def parity_tolerances(dtype_name: str) -> dict[str, tuple[float, float]]:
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
    return {
        "loss": (2.5e-2, 2.5e-2),
        "grad": (8e-2, 8e-2),
        "param": (2e-2, 3e-2),
    }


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


def run_parity_check(
    cpu_model: nn.Module,
    target_model: nn.Module,
    target_runtime: DeviceRuntime,
    args: argparse.Namespace,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Compare seeded CPU twin vs target device on loss, grads, and updated weights."""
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
    tgt_opt = torch.optim.AdamW(
        [p for _, p in tgt_params],
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=args.weight_decay,
        fused=(target_runtime.device_name == "aurora"),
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
        f"(model={meta['model_label']}, mode={args.mode}, dtype={args.dtype}, "
        f"attn={args.attn_impl}, grad_accum={args.grad_accum})"
    )

    for step in range(args.steps):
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
            if target_runtime.device.type == "cpu":
                tgt_batches.append(x_cpu.clone())
            else:
                tgt_batches.append(x_cpu.to(target_runtime.device))

        cpu_opt.zero_grad(set_to_none=True)
        tgt_opt.zero_grad(set_to_none=True)
        cpu_loss = 0.0
        tgt_loss = 0.0

        for x_c, x_t in zip(cpu_batches, tgt_batches):
            with cpu_runtime.autocast_context(args.dtype):
                loss_c = cpu_model(input_ids=x_c, labels=x_c, use_cache=False).loss
            (loss_c / args.grad_accum).backward()
            cpu_loss += float(loss_c.detach().item()) / args.grad_accum

            with target_runtime.autocast_context(args.dtype):
                loss_t = target_model(input_ids=x_t, labels=x_t, use_cache=False).loss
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

        loss_abs = abs(cpu_loss - tgt_loss)
        loss_rel = loss_abs / max(abs(cpu_loss), 1e-6)
        worst_loss_abs = max(worst_loss_abs, loss_abs)
        l_atol, l_rtol = tols["loss"]
        if not (math.isfinite(tgt_loss) and loss_abs <= l_atol + l_rtol * abs(cpu_loss)):
            failures.append(
                f"step {step} loss mismatch: cpu={cpu_loss:.6f} tgt={tgt_loss:.6f} "
                f"abs={loss_abs:.3e} rel={loss_rel:.3e}"
            )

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

def _dense_qwen3(model, args) -> bool:
    """Bypassing mask construction is valid only for these full, unpadded sequences."""
    cfg = model.config
    return (
        cfg.model_type == "qwen3" and args.attn_impl == "sdpa"
        and getattr(cfg, "_attn_implementation", None) == "sdpa"
        and getattr(cfg, "layer_types", None) == ["full_attention"] * cfg.num_hidden_layers
        and not cfg.attention_dropout and not cfg.attention_bias
        and cfg.hidden_act == "silu" and not getattr(cfg, "quantization_config", None)
    )


def _can_auto_train(args, model, meta, runtime) -> bool:
    # Explicit tuning flags are a manual configuration, including partial
    # configurations used to isolate one optimization in an A/B comparison.
    if (args.no_auto_fast_path or args.check_parity or args.device != "aurora"
            or args.mode != "pretrain" or args.dtype != "bf16" or args.grad_accum != 1
            or args.grad_checkpoint or args.warmup < 2 or args.steps + args.warmup > 2**24
            or args.master_adamw or args.dense_causal or args.graph
            or not _dense_qwen3(model, args)
            or not hasattr(runtime.ta_mod, "patch_hf")):
        return False
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    if (type(model) is not Qwen3ForCausalLM or meta["head_dim"] not in (64, 128)
            or meta["seq_len"] < 2 or meta["seq_len"] > model.config.max_position_embeddings
            or any(not p.requires_grad or p.dtype != torch.float32 or not p.is_contiguous()
                   for p in model.parameters())):
        return False
    ops = torch.ops.torch_aurora
    if not (hasattr(ops, "_master_adamw_") and hasattr(ops, "_swiglu_down_backward")):
        return False
    # Ask the native dispatcher once, outside timing. This also respects
    # disabled cooperative matrices and older GPUs without the BF16 path.
    x = torch.zeros((64, 128), dtype=torch.bfloat16, device=runtime.device)
    w = torch.zeros((128, 128), dtype=x.dtype, device=x.device)
    return ops._swiglu_down_backward(x, w, x, x)[2]


@contextmanager
def _training_settings(auto, meta, runtime, stats):
    # The training library reads these at dispatch. Respect existing overrides
    # and restore the process environment even on capture or validation failure.
    defaults = {}
    if auto:
        free, _ = runtime.ta_mod.mem_get_info()
        # Allow room for masters, moments, gradients and activations before
        # retaining up to 512 MiB of logits on top of the graph.
        if free > 20 * stats.total_params + (2 << 30):
            defaults.update(AURORA_HIP_TRAIN_CE_LOGITS="1", AURORA_HIP_TRAIN_CE_WIDE="1")
        if meta["head_dim"] == 64:
            defaults["AURORA_HIP_HEAD_WIDE"] = "1"
    added = {key: value for key, value in defaults.items() if key not in os.environ}
    try:
        os.environ.update(added)
        yield
    finally:
        for key in added:
            os.environ.pop(key, None)


def _token_rows(path, meta, device):
    """Load consecutive unpadded token rows. Never silently wrap a short corpus."""
    import numpy as np

    rows = np.load(path, allow_pickle=False)
    if (rows.ndim != 2 or rows.shape[1] != meta["seq_len"] or not rows.size
            or rows.dtype.kind not in "iu" or rows.min() < 0 or rows.max() >= meta["vocab_size"]):
        raise ValueError("Expected a nonempty integer matrix of in-vocabulary tokens with --seq-len columns")
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def run_benchmark(
    model: nn.Module,
    runtime: DeviceRuntime,
    stats: ModelStats,
    args: argparse.Namespace,
    meta: dict[str, Any],
) -> dict[str, Any]:
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if args.master_adamw:
        optimizer = _MasterAdamW(trainable_params, args.lr, args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=args.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=args.weight_decay,
            fused=(runtime.device_name == "aurora"),
        )

    if args.strict:
        runtime.set_strict_mode(True)

    validation = []
    if args.validation_tokens:
        validation = _token_rows(args.validation_tokens, meta, runtime.device).split(1)

    validation_losses = []

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        try:
            values = []
            for row in validation:
                with nullcontext() if args.master_adamw else runtime.autocast_context(args.dtype):
                    out = model(input_ids=row, labels=row, use_cache=False,
                                attention_mask={"full_attention": None} if args.dense_causal else None)
                values.append(float(out.loss.cpu()))
            loss = math.fsum(values) / len(values)
            if not math.isfinite(loss):
                raise ValueError("Non-finite validation loss")
            validation_losses.append({"updates": step, "loss": loss})
            print(f"Validation at update {step}: {loss:.7f}", flush=True)
        finally:
            model.train()

    count = args.warmup + args.steps if args.fresh_batches or args.train_tokens else 1
    if args.train_tokens:
        rows = _token_rows(args.train_tokens, meta, runtime.device)
        needed = count * args.grad_accum * args.batch_size
        if len(rows) < needed:
            raise ValueError(f"Training requires at least {needed} rows including warmup")
        batches = rows[:needed].reshape(count, args.grad_accum, args.batch_size, meta["seq_len"])
    else:
        batches = [
            [
                make_synthetic_input_ids(
                    args.batch_size, meta["seq_len"], meta["vocab_size"],
                    args.seed + 100 + step * args.grad_accum + idx, runtime.device,
                )
                for idx in range(args.grad_accum)
            ]
            for step in range(count)
        ]

    if validation:
        evaluate(0)

    captured = None

    def train_step(index):
        if captured is not None:
            loss = captured.replay(batches[index % count][0])
            if not args.graph_step:
                optimizer.step(args.max_grad_norm)
            return float(loss.cpu())
        return run_hf_step(
            model, optimizer, runtime, batches[index % count], args.dtype,
            args.max_grad_norm, args.dense_causal,
        )

    for index in range(args.warmup):
        if index == 1 and args.graph:
            runtime.synchronize()
            captured = _CapturedBackward(
                model, optimizer, batches[0][0], args.max_grad_norm if args.graph_step else None,
            )
        train_step(index)
    runtime.synchronize()

    fallbacks_before = runtime.cpu_fallback_count()
    hip_mallocs_before = runtime.hip_malloc_count()

    step_times_s: list[float] = []
    losses: list[float] = []
    segment_start = time.perf_counter()
    elapsed = 0.0
    for index in range(args.steps):
        runtime.synchronize()
        t0 = time.perf_counter()
        loss_val = train_step(index + args.warmup)
        runtime.synchronize()
        t1 = time.perf_counter()
        step_times_s.append(t1 - t0)
        losses.append(loss_val)
        if not math.isfinite(loss_val):
            raise ValueError(f"Non-finite loss at timed step {index + 1}")
        total_time_s = elapsed + (t1 - segment_start)
        if args.seconds and (index + 1) % 100 == 0:
            print(f"Step {index + 1} at {total_time_s:.2f}s, mean loss {math.fsum(losses[-100:])/100:.5f}",
                  flush=True)
        if args.seconds and total_time_s >= args.seconds:
            break
        if validation and args.validate_every and (index + 1) % args.validate_every == 0 and index + 1 < args.steps:
            elapsed = total_time_s
            evaluate(index + 1 + args.warmup)
            segment_start = time.perf_counter()
    if validation:
        evaluate(len(losses) + args.warmup)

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

    mean_step_s = total_time_s / len(step_times_s)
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
    print(
        f"  Model / Mode        : {meta['model_label']} ({meta['arch']}) / {args.mode} "
        f"(dtype={args.dtype}, attn={args.attn_impl}, device={runtime.device_name})"
    )
    print(
        f"  Stack               : transformers={meta['transformers_version']}"
        + (f", peft={meta['peft_version']}" if meta["peft_version"] else "")
    )
    print(
        f"  Shape               : B={args.batch_size}, grad_accum={args.grad_accum}, "
        f"S={meta['seq_len']} ({stats.tokens_per_step:,} tok/step)"
    )
    print(
        f"  Parameters          : total={stats.total_params / 1e6:.2f}M, "
        f"trainable={stats.trainable_params / 1e6:.2f}M "
        f"({100.0 * stats.trainable_params / stats.total_params:.2f}%)"
    )
    print(f"  Grad checkpointing  : {'ON' if args.grad_checkpoint else 'OFF'}")
    print(f"  Loss (start -> end) : {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(
        f"  Step time           : mean={mean_step_s * 1e3:.2f} ms, "
        f"median={median_step_s * 1e3:.2f} ms ({len(losses)} steps, total={total_time_s:.2f} s)"
    )
    print(f"  Throughput          : {tokens_per_sec:,.1f} tokens/s")
    print(
        f"  Model FLOPs / step  : {stats.flops_per_step / 1e12:.4f} TFLOP "
        f"(GEMM={stats.gemm_flops_per_step / 1e12:.4f}, Attn={stats.attn_flops_per_step / 1e12:.4f})"
    )
    mfu_str = (
        f"  |  MFU = {mfu_pct:.2f}% (peak={args.peak_tflops:.1f} TFLOP/s)"
        if mfu_pct is not None
        else ""
    )
    print(f"  Achieved TFLOP/s    : {achieved_tflops:.3f} TFLOP/s{mfu_str}")
    mem_label = "Peak RSS (host)" if runtime.device_name == "cpu" else "Peak VRAM"
    print(f"  Allocated / Peak    : alloc={fmt_mib(mem_alloc)} | {mem_label}={fmt_mib(peak_mem)}")
    print(f"  CPU fallback count  : total={fallbacks_after} (steady-state={steady_fallbacks})")
    print(f"  Steady hipMallocs   : {steady_hip_mallocs if steady_hip_mallocs is not None else 'n/a'}")

    return {
        "model": meta["model_label"],
        "arch": meta["arch"],
        "mode": args.mode,
        "device": runtime.device_name,
        "dtype": args.dtype,
        "attn_impl": args.attn_impl,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": meta["seq_len"],
        "grad_checkpoint": args.grad_checkpoint,
        "master_adamw": args.master_adamw,
        "graph": args.graph,
        "graph_step": args.graph_step,
        "packed_qkv": args.packed_qkv,
        "fused_swiglu_down": args.fused_swiglu_down,
        "fresh_batches": args.fresh_batches,
        "dense_causal": args.dense_causal,
        "warmup": args.warmup,
        "steps": len(losses),
        "training_seconds": total_time_s,
        "validation": validation_losses,
        "input": "tokens" if args.train_tokens else "synthetic",
        "meta": meta,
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
# CLI & entry point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Zero-rewrite HuggingFace transformers + peft fine-tuning & pretraining "
            "on Aurora HIP (device='aurora')."
        )
    )
    parser.add_argument(
        "--arch",
        choices=("qwen3", "llama"),
        default="qwen3",
        help="Upstream transformers architecture when constructing from config (default: qwen3).",
    )
    parser.add_argument(
        "--size",
        choices=tuple(SIZE_PRESETS.keys()),
        default="tiny",
        help="Model size preset when --model is not provided (default: tiny).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional HuggingFace model ID or local checkpoint directory for AutoModelForCausalLM.from_pretrained.",
    )
    parser.add_argument(
        "--mode",
        choices=("lora", "pretrain"),
        default="lora",
        help="Training mode: peft LoRA fine-tuning or full pretraining (default: lora).",
    )
    parser.add_argument(
        "--patch-hf",
        action="store_true",
        help="Apply Aurora training kernels after PEFT injection (default: stock HF).",
    )
    parser.add_argument("--lora-rank", type=int, default=16, help="PEFT LoRA rank r (default: 16).")
    parser.add_argument("--lora-alpha", type=float, default=32.0, help="PEFT LoRA alpha (default: 32.0).")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="PEFT LoRA dropout (default: 0.0).")
    parser.add_argument(
        "--device",
        choices=("aurora", "cpu", "cuda"),
        default="aurora",
        help="Target PyTorch device (default: aurora).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Compute precision (torch.amp.autocast for bf16/fp16; default: bf16).",
    )
    parser.add_argument(
        "--attn-impl",
        choices=("sdpa", "eager"),
        default="sdpa",
        help="HuggingFace attention implementation (default: sdpa).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size (defaults per --size).")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length override.")
    parser.add_argument("--steps", type=int, default=5, help="Number of timed / parity steps (default: 5).")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup steps before timing (default: 2).")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps (default: 1).")
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable HF gradient checkpointing (use_reentrant=False).",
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
        help="Run a seeded CPU twin for --steps and verify loss, grads, and updated params.",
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
    parser.add_argument("--fused-swiglu-down", action="store_true",
                        help="Fuse the down projection input gradient with SwiGLU backward in --graph.")
    parser.add_argument("--packed-qkv", action="store_true",
                        help="Pack dense Qwen3 query, key and value projections before graph capture.")
    parser.add_argument("--graph-step", action="store_true", help="Capture clipping and AdamW with --graph")
    parser.add_argument("--graph", action="store_true",
                        help="Capture dense Qwen3 forward/backward after one eager warmup.")
    parser.add_argument("--master-adamw", action="store_true",
                        help="Use BF16 parameters and gradients with FP32 master weights and AdamW moments.")
    parser.add_argument("--fresh-batches", action="store_true",
                        help="Prepare a distinct synthetic batch for every warmup and timed update.")
    parser.add_argument("--dense-causal", action="store_true",
                        help="Pass the full-attention mask mapping for unpadded Qwen3 SDPA.")
    parser.add_argument("--no-auto-fast-path", action="store_true",
                        help="Keep the original eager defaults instead of automatic BF16 Qwen3 training.")
    parser.add_argument("--train-tokens", help="Unpadded integer .npy rows of --seq-len tokens, consumed once.")
    parser.add_argument("--validation-tokens", help="Separate .npy rows to score before and after training.")
    parser.add_argument("--validate-every", type=int, default=0, help="Also validate every N timed steps.")
    parser.add_argument("--seconds", type=float, help="Stop after this many training seconds or --steps, whichever comes first.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError("--seconds must be positive and finite")
    if args.validate_every < 0 or (args.validate_every and not args.validation_tokens):
        raise ValueError("--validate-every requires --validation-tokens and a nonnegative interval")
    if args.validation_tokens and not args.train_tokens:
        raise ValueError("--validation-tokens requires --train-tokens")
    if args.train_tokens and args.seq_len is not None and args.seq_len < 2:
        raise ValueError("Next-token training requires at least two tokens per row")
    if args.train_tokens and (args.fresh_batches or args.mode != "pretrain"):
        raise ValueError("--train-tokens requires pretraining without --fresh-batches")
    if args.check_parity and (args.train_tokens or args.seconds):
        raise ValueError("Real tokens and time limits cannot be combined with --check-parity")
    if args.patch_hf and args.device != "aurora":
        raise ValueError("--patch-hf requires --device aurora")
    if args.check_parity and (args.master_adamw or args.fresh_batches or args.dense_causal):
        raise ValueError("Benchmark-only options cannot be combined with --check-parity")
    if args.fused_swiglu_down and not args.graph:
        raise ValueError("--fused-swiglu-down requires --graph")
    if args.packed_qkv and not args.graph:
        raise ValueError("--packed-qkv requires --graph")
    if args.graph_step and args.steps + args.warmup > 2**24:
        raise ValueError("--graph-step requires an exactly representable FP32 step counter")
    if args.graph_step and not args.graph:
        raise ValueError("--graph-step requires --graph")
    if args.graph and (
        not args.master_adamw or not args.dense_causal or not args.patch_hf
        or args.grad_checkpoint or args.warmup < 2
    ):
        raise ValueError("--graph needs --master-adamw --dense-causal --patch-hf, at least two "
                         "warmups and checkpointing off")
    if args.master_adamw and (
        args.device != "aurora" or args.mode != "pretrain" or args.dtype != "bf16"
        or args.grad_accum != 1
    ):
        raise ValueError("--master-adamw needs BF16 Aurora pretraining with --grad-accum 1")
    if args.steps <= 0:
        raise ValueError("--steps must be >= 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0")
    if args.grad_accum <= 0:
        raise ValueError("--grad-accum must be >= 1")

    if args.batch_size is None:
        args.batch_size = SIZE_PRESETS[args.size].default_batch_size if args.model is None else 1
    if args.lr is None:
        args.lr = 2e-4 if args.mode == "lora" else 3e-4

    # Initialize backend first so device="aurora" is registered before any model transfers.
    runtime = DeviceRuntime(args.device)

    model, meta = build_hf_model(
        arch=args.arch,
        size_name=args.size,
        model_path=args.model,
        mode=args.mode,
        dtype_name=args.dtype,
        attn_impl=args.attn_impl,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        grad_checkpoint=args.grad_checkpoint,
        seed=args.seed,
        seq_len_override=args.seq_len,
        device_name=args.device,
    )
    if (args.dense_causal or (args.master_adamw and args.model)) and not _dense_qwen3(model, args):
        raise ValueError("Dense training requires full causal Qwen3 SDPA without bias or dropout")
    auto = _can_auto_train(args, model, meta, runtime)
    if auto:
        args.patch_hf = args.master_adamw = args.dense_causal = True
        args.graph = args.graph_step = args.packed_qkv = args.fused_swiglu_down = True
        print("Automatic BF16 graph training with FP32 master AdamW, packed QKV and fused SwiGLU")
    stats = compute_hf_model_stats(
        model=model,
        meta=meta,
        mode=args.mode,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lora_rank=args.lora_rank,
    )

    print(
        f"Aurora HF+PEFT | model={meta['model_label']} ({meta['arch']}, "
        f"L={meta['n_layers']}, d={meta['d_model']}, H={meta['n_heads']}/{meta['n_kv_heads']}, "
        f"ff={meta['d_ff']}, V={meta['vocab_size']}, S={meta['seq_len']}) | "
        f"mode={args.mode} | dtype={args.dtype} | attn={args.attn_impl} | "
        f"device={runtime.device_name}"
    )

    results: dict[str, Any] = {"auto_fast_path": auto}
    exit_code = 0

    if args.check_parity:
        cpu_twin = copy.deepcopy(model)
    training_checkpoint = args.mode == "pretrain" and args.model and not args.check_parity
    tied = (training_checkpoint and model.get_input_embeddings().weight
            is model.get_output_embeddings().weight)
    target_model = model.to(runtime.device)
    if training_checkpoint:
        # from_pretrained starts in evaluation mode. A device transfer can
        # also split tied embedding and output Parameters on a new backend.
        target_model.train()
        if tied and target_model.get_input_embeddings().weight is not target_model.get_output_embeddings().weight:
            target_model.get_output_embeddings().weight = target_model.get_input_embeddings().weight
    if args.patch_hf:
        import aurora_training

        results["patch_hf"] = aurora_training.patch_hf(target_model)
        print(f"Applied patch_hf {results['patch_hf']}")
        # Let patch_hf discover the upstream attention module for RoPE before
        # replacing its projections. Packing happens before optimizer setup.
        if args.fused_swiglu_down:
            layers = target_model.model.layers
            if results["patch_hf"]["swiglu"] != len(layers):
                raise ValueError("Expected a SwiGLU MLP in every Qwen3 layer")
            for layer in layers:
                layer.mlp = _SwigluMLP(layer.mlp)
            print(f"Enabled SwiGLU down projection backward in {len(layers)} layers")
        if args.packed_qkv:
            for layer in target_model.model.layers:
                layer.self_attn = _PackedQKV(layer.self_attn)
            print(f"Packed QKV in {len(target_model.model.layers)} layers")
    runtime.synchronize()

    if args.check_parity:
        parity_res = run_parity_check(cpu_twin, target_model, runtime, args, meta)
        results["parity"] = parity_res
        if not parity_res["passed"]:
            exit_code = 1
    else:
        with _training_settings(auto, meta, runtime, stats):
            bench_res = run_benchmark(target_model, runtime, stats, args, meta)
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
