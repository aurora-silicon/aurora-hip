"""Model-level Apple Neural Engine (ANE) selection and patching for Aurora Training.

Builds on the low-level ANE primitives and classes in :mod:`torch_aurora.ane`
(:class:`torch_aurora.ane.AneLinear`, :class:`torch_aurora.ane.AneFrozenLoraLinear`,
:class:`torch_aurora.ane.AneSharedSurface`) to select target ``nn.Linear``
layers, pool reusable external ANE surfaces across inference projections, and
restore patched layers cleanly.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Sequence

import torch.nn as nn

DEFAULT_ANE_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def patch_model_ane(
    model: nn.Module,
    *,
    target_modules: Sequence[str] | None = None,
    mode: str = "auto",
    quant: str = "int8",
    split: str | float = "auto",
    chunk_m: int = 256,
    min_tokens: int = 32,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    keep_gpu_weight: bool = True,
    skip_modules: Sequence[nn.Module] | None = None,
    exclude_predicate: Callable[[nn.Module, str, nn.Module], bool] | None = None,
    shared_surfaces: bool = True,
) -> tuple[dict[str, Any], list[tuple[nn.Module, str, nn.Module]]]:
    """Replace matching ``nn.Linear`` layers with ``AneLinear`` or ``AneFrozenLoraLinear``.

    When ``shared_surfaces=True`` and the device supports external ANE surfaces,
    pools one reusable :class:`torch_aurora.ane.AneSharedSurface` per distinct
    input/output surface byte size across patched ``AneLinear`` layers.

    Returns ``(summary, restores)`` where ``restores`` can be passed directly to
    :func:`unpatch_model_ane`.
    """
    if mode not in ("auto", "inference", "lora"):
        raise ValueError(
            f"Unsupported ANE patch mode {mode!r} (expected auto, inference, or lora)"
        )
    backend = importlib.import_module("torch_aurora.ane")
    quant_norm = backend.parse_ane_quant(quant)
    backend.parse_ane_split(split)
    if mode == "lora" and int(lora_r) <= 0:
        raise ValueError(f"LoRA rank r must be positive, got {lora_r}")

    targets = set(DEFAULT_ANE_TARGET_MODULES if target_modules is None else target_modules)
    skipped_ids: set[int] = set()
    if skip_modules is not None:
        for skipped in skip_modules:
            for sub in skipped.modules():
                skipped_ids.add(id(sub))
    restores: list[tuple[nn.Module, str, nn.Module]] = []
    compiled_count = 0

    shared_avail_fn = getattr(backend, "ane_shared_surfaces_available", None)
    alloc_bytes_fn = getattr(backend, "ane_surface_alloc_bytes", None)
    use_shared_surfaces = (
        bool(shared_surfaces)
        and callable(shared_avail_fn)
        and callable(alloc_bytes_fn)
        and bool(shared_avail_fn())
    )
    input_surface_pool: dict[int, Any] = {}
    output_surface_pool: dict[int, Any] = {}

    def _get_pooled_surface(pool: dict[int, Any], channels: int):
        if not use_shared_surfaces or channels <= 0 or chunk_m <= 0:
            return None
        size_bytes = int(alloc_bytes_fn(int(channels), int(chunk_m)))
        if size_bytes <= 0:
            return None
        surf = pool.get(size_bytes)
        if surf is None:
            try:
                surf = backend.AneSharedSurface(size_bytes)
                pool[size_bytes] = surf
            except RuntimeError:
                return None
        return surf

    for parent in list(model.modules()):
        if id(parent) in skipped_ids:
            continue
        for name, child in list(parent.named_children()):
            if name not in targets or type(child) is not nn.Linear:
                continue
            if id(child) in skipped_ids:
                continue
            if exclude_predicate is not None and exclude_predicate(parent, name, child):
                continue
            use_lora = mode == "lora" or (
                mode == "auto" and (child.training and child.weight.requires_grad)
            )
            if use_lora:
                new_mod: nn.Module = backend.AneFrozenLoraLinear.from_linear(
                    child,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    quant=quant_norm,
                    split=split,
                    chunk_m=chunk_m,
                    min_tokens=min_tokens,
                    keep_gpu_weight=keep_gpu_weight,
                )
            else:
                si = _get_pooled_surface(input_surface_pool, child.in_features)
                so = _get_pooled_surface(output_surface_pool, child.out_features)
                new_mod = backend.AneLinear.from_linear(
                    child,
                    quant=quant_norm,
                    split=split,
                    chunk_m=chunk_m,
                    min_tokens=min_tokens,
                    keep_gpu_weight=keep_gpu_weight,
                    shared_input=si,
                    shared_output=so,
                )
            new_mod.train(child.training)
            setattr(parent, name, new_mod)
            restores.append((parent, name, new_mod))
            if getattr(new_mod, "uses_ane", False):
                compiled_count += 1

    summary = {
        "replaced": len(restores),
        "compiled": compiled_count,
        "quant": quant_norm,
        "ane_available": backend.ane_available(),
        "shared_surfaces": len(input_surface_pool) + len(output_surface_pool),
    }
    return summary, restores


def unpatch_model_ane(restores: Sequence[tuple[nn.Module, str, nn.Module]]) -> int:
    """Restore ``nn.Linear`` layers previously replaced by :func:`patch_model_ane`."""
    if not restores:
        return 0
    backend = importlib.import_module("torch_aurora.ane")
    ane_frozen_lora_cls = backend.AneFrozenLoraLinear
    ane_linear_cls = backend.AneLinear
    restored = 0
    for parent, name, mod in restores:
        if getattr(parent, name, None) is not mod:
            continue
        if isinstance(mod, ane_frozen_lora_cls):
            lin = mod.merge_to_linear().train(mod.training)
            setattr(parent, name, lin)
            restored += 1
        elif isinstance(mod, ane_linear_cls):
            lin = mod.to_linear().train(mod.training)
            setattr(parent, name, lin)
            restored += 1
    return restored


__all__ = [
    "DEFAULT_ANE_TARGET_MODULES",
    "patch_model_ane",
    "unpatch_model_ane",
]
