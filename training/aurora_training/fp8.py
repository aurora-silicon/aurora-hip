"""Model-level OCP E4M3FN FP8 conversion and LoRA adapter extraction for Aurora Training.

Builds on the low-level FP8 operators and :class:`torch_aurora.fp8.FP8Linear`
class in :mod:`torch_aurora.fp8` to handle target-module selection, streaming
``torch.device("meta")`` initialization, HuggingFace RoPE buffer
materialization, and model-wide trainability/adapter orchestration.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Sequence

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from torch_aurora.fp8 import FP8Linear

DEFAULT_FP8_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _make_generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & ((1 << 63) - 1))
    return gen


def _matches_target(full_name: str, child_name: str, target_set: set[str]) -> bool:
    if child_name in target_set or full_name in target_set:
        return True
    for t in target_set:
        if "." in t and full_name.endswith(f".{t}"):
            return True
    return False


@torch.no_grad()
def _materialize_rotary_embedding(mod: nn.Module, target_device: torch.device) -> bool:
    """Recompute real RoPE ``inv_freq`` buffers when materializing from ``meta``."""
    cls_name = type(mod).__name__
    if "RotaryEmbedding" not in cls_name:
        return False

    rope_init_fn = getattr(mod, "rope_init_fn", None)
    cfg = getattr(mod, "config", None)
    if callable(rope_init_fn) and cfg is not None:
        inv_freq, attn_scale = rope_init_fn(cfg, device="cpu")
        inv_freq_dev = inv_freq.to(device=target_device, dtype=torch.float32).contiguous()
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        mod.register_buffer(
            "inv_freq",
            inv_freq_dev,
            persistent=("inv_freq" not in non_persistent),
        )
        if hasattr(mod, "original_inv_freq"):
            mod.original_inv_freq = inv_freq_dev.clone()
        if hasattr(mod, "attention_scaling"):
            mod.attention_scaling = attn_scale
        return True

    if cfg is not None:
        try:
            fresh = type(mod)(config=cfg)
        except Exception:
            return False
        non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
        for buf_name, buf in fresh.named_buffers(recurse=False):
            if buf is not None:
                mod.register_buffer(
                    buf_name,
                    buf.detach().to(device=target_device).contiguous(),
                    persistent=(buf_name not in non_persistent),
                )
        if hasattr(fresh, "original_inv_freq") and hasattr(mod, "original_inv_freq"):
            mod.original_inv_freq = fresh.original_inv_freq.detach().to(target_device)
        if hasattr(fresh, "attention_scaling") and hasattr(mod, "attention_scaling"):
            mod.attention_scaling = fresh.attention_scaling
        return True
    return False


@torch.no_grad()
def _materialize_meta_module(
    mod: nn.Module,
    target_device: torch.device,
    compute_dtype: torch.dtype,
    init_std: float,
    seed: int | None,
    *,
    requires_grad: bool,
    skip_weight: bool = False,
) -> None:
    """Materialize direct meta parameters and buffers of a non-FP8 module."""
    if _materialize_rotary_embedding(mod, target_device):
        return

    cls_name = type(mod).__name__
    is_norm = "Norm" in cls_name
    gen = _make_generator(target_device, seed)

    for pname, param in list(mod._parameters.items()):
        if param is None or not param.is_meta:
            continue
        if skip_weight and pname == "weight":
            continue
        dt = compute_dtype if param.is_floating_point() else param.dtype
        data = torch.empty(param.shape, dtype=dt, device=target_device)
        if pname == "bias":
            data.zero_()
        elif is_norm and pname == "weight":
            data.fill_(1.0)
        elif data.is_floating_point():
            if gen is not None:
                data.normal_(0.0, float(init_std), generator=gen)
            else:
                data.normal_(0.0, float(init_std))
        else:
            data.zero_()
        mod._parameters[pname] = nn.Parameter(
            data, requires_grad=(requires_grad and data.is_floating_point())
        )

    non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
    for bname, buf in list(mod._buffers.items()):
        if buf is None or not buf.is_meta:
            continue
        data = torch.zeros(buf.shape, dtype=buf.dtype, device=target_device)
        mod.register_buffer(bname, data, persistent=(bname not in non_persistent))


@torch.no_grad()
def _convert_model_fp8_impl(
    model: nn.Module,
    *,
    mode: str = "lora",
    target_modules: Sequence[str] = DEFAULT_FP8_TARGET_MODULES,
    r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    block_size: int = 128,
    compute_dtype: torch.dtype = torch.bfloat16,
    lora_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "aurora",
    from_meta_init: bool = False,
    init_std: float = 0.02,
    seed: int | None = None,
    release_temp_cache: bool = True,
) -> tuple[nn.Module, list[tuple[nn.Module, str, FP8Linear]]]:
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("lora", "pretrain"):
        raise ValueError(f"convert_model_fp8 mode must be 'lora' or 'pretrain', got {mode!r}")
    backend = importlib.import_module("torch_aurora.fp8")
    bs = backend.validate_fp8_block_size(block_size)
    if mode_norm == "lora":
        if r < 0:
            raise ValueError(f"LoRA rank r must be >= 0, got {r}")
        if not 0.0 <= float(lora_dropout) < 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

    fp8_cls = backend.FP8Linear
    target_device = torch.device(device)
    target_set = set(target_modules)

    has_meta = (
        from_meta_init
        or any(p.is_meta for p in model.parameters())
        or any(b.is_meta for b in model.buffers())
    )
    tie_embeddings = bool(
        getattr(getattr(model, "config", None), "tie_word_embeddings", False)
    )

    replaced: list[tuple[nn.Module, str, FP8Linear]] = []
    seed_cursor = 0 if seed is None else int(seed)

    def _next_seed() -> int | None:
        nonlocal seed_cursor
        if seed is None:
            return None
        val = seed_cursor
        seed_cursor += 1
        return val

    def _walk(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent._modules.items()):
            if child is None:
                continue
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if (
                type(child) is nn.Linear
                and _matches_target(full_name, child_name, target_set)
                and (bs == 0 or child.in_features % bs == 0)
            ):
                if child.weight.is_meta:
                    fp8_mod = fp8_cls.from_empty(
                        child.in_features,
                        child.out_features,
                        bias=(child.bias is not None),
                        mode=mode_norm,
                        r=r,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                        block_size=bs,
                        compute_dtype=compute_dtype,
                        lora_dtype=lora_dtype,
                        device=target_device,
                        std=init_std,
                        seed=_next_seed(),
                    )
                else:
                    fp8_mod = fp8_cls.from_linear(
                        child,
                        mode=mode_norm,
                        r=r,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                        block_size=bs,
                        compute_dtype=compute_dtype,
                        lora_dtype=lora_dtype,
                        device=target_device,
                        lora_seed=_next_seed(),
                    )
                    # Immediately release dense weight & bias to keep peak VRAM bounded.
                    child._parameters.clear()
                setattr(parent, child_name, fp8_mod)
                replaced.append((parent, child_name, fp8_mod))
                continue

            if isinstance(child, fp8_cls):
                continue

            if has_meta:
                skip_w = tie_embeddings and child_name == "lm_head"
                _materialize_meta_module(
                    child,
                    target_device,
                    compute_dtype,
                    init_std,
                    _next_seed(),
                    requires_grad=(mode_norm == "pretrain"),
                    skip_weight=skip_w,
                )
            else:
                for pname, param in list(child._parameters.items()):
                    if param is None:
                        continue
                    dt = (
                        compute_dtype
                        if (param.is_floating_point() and compute_dtype is not None)
                        else param.dtype
                    )
                    if param.device != target_device or param.dtype != dt:
                        child._parameters[pname] = nn.Parameter(
                            param.detach().to(device=target_device, dtype=dt),
                            requires_grad=param.requires_grad,
                        )
                non_persistent = getattr(child, "_non_persistent_buffers_set", set())
                for bname, buf in list(child._buffers.items()):
                    if buf is None:
                        continue
                    if buf.device != target_device:
                        child.register_buffer(
                            bname,
                            buf.detach().to(device=target_device),
                            persistent=(bname not in non_persistent),
                        )

            _walk(child, full_name)

    if has_meta:
        _materialize_meta_module(
            model,
            target_device,
            compute_dtype,
            init_std,
            _next_seed(),
            requires_grad=(mode_norm == "pretrain"),
        )
    _walk(model, "")

    if tie_embeddings and hasattr(model, "tie_weights"):
        model.tie_weights()

    if has_meta:
        meta_params = [n for n, p in model.named_parameters() if p.is_meta]
        meta_bufs = [n for n, b in model.named_buffers() if b.is_meta]
        if meta_params or meta_bufs:
            raise RuntimeError(
                f"Unmaterialized meta tensors remain after FP8 init: "
                f"params={meta_params[:5]}, buffers={meta_bufs[:5]}"
            )

    if mode_norm == "lora":
        lora_param_ids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, fp8_cls) and mod.mode == "lora" and mod.r > 0:
                if mod.lora_A is not None:
                    mod.lora_A.requires_grad_(True)
                    lora_param_ids.add(id(mod.lora_A))
                if mod.lora_B is not None:
                    mod.lora_B.requires_grad_(True)
                    lora_param_ids.add(id(mod.lora_B))
        for p in model.parameters():
            if id(p) not in lora_param_ids:
                p.requires_grad_(False)
    else:
        for p in model.parameters():
            if p.is_floating_point():
                p.requires_grad_(True)

    if release_temp_cache and target_device.type == "aurora":
        torch.aurora.empty_cache()

    return model, replaced


def convert_model_fp8(
    model: nn.Module,
    *,
    mode: str = "lora",
    target_modules: Sequence[str] = DEFAULT_FP8_TARGET_MODULES,
    r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    block_size: int = 128,
    compute_dtype: torch.dtype = torch.bfloat16,
    lora_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "aurora",
    from_meta_init: bool = False,
    init_std: float = 0.02,
    seed: int | None = None,
    release_temp_cache: bool = True,
) -> nn.Module:
    """Replace matching ``nn.Linear`` layers in ``model`` with :class:`torch_aurora.fp8.FP8Linear`.

    - Replaces matching ``nn.Linear`` modules whose ``in_features % block_size == 0``
      (when ``block_size > 0``) with :class:`torch_aurora.fp8.FP8Linear`.
    - Supports streaming ``torch.device("meta")`` initialization
      (``from_meta_init=True`` or meta parameters detected automatically),
      recomputing real HuggingFace RoPE ``inv_freq`` buffers and quantizing one
      layer at a time.
    - In ``mode="lora"``, freezes all non-LoRA parameters and leaves only
      ``lora_A`` and ``lora_B`` trainable.
    - In ``mode="pretrain"``, leaves all model parameters trainable.
    """
    model, _ = _convert_model_fp8_impl(
        model,
        mode=mode,
        target_modules=target_modules,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        block_size=block_size,
        compute_dtype=compute_dtype,
        lora_dtype=lora_dtype,
        device=device,
        from_meta_init=from_meta_init,
        init_std=init_std,
        seed=seed,
        release_temp_cache=release_temp_cache,
    )
    return model


def fp8_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract ONLY trainable LoRA adapter tensors from an FP8-LoRA model."""
    fp8_cls = importlib.import_module("torch_aurora.fp8").FP8Linear
    state: dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, fp8_cls) and mod.mode == "lora" and mod.r > 0:
            prefix = f"{mod_name}." if mod_name else ""
            if mod.lora_A is not None:
                state[f"{prefix}lora_A"] = mod.lora_A.detach()
            if mod.lora_B is not None:
                state[f"{prefix}lora_B"] = mod.lora_B.detach()
    return state


__all__ = [
    "DEFAULT_FP8_TARGET_MODULES",
    "convert_model_fp8",
    "fp8_lora_state_dict",
]
