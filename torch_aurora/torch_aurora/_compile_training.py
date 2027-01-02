"""Lower ordinary training calls during Aurora traces, leaving eager dispatch intact.

Fake/Meta kernels, AOTAutograd backward formulas, and capture eligibility for
``aurora::_rms_*``, ``aurora::_ce_*``, and ``aurora::_sdpa_*`` are consolidated
in :mod:`torch_aurora._compiler_ops`. This module owns only the Dynamo-inlined
PyTorch lowering wrappers and their entrypoint mapping.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
from torch.nn import functional as F

from . import _compiler_ops

_ops = torch.ops.aurora
_floats = _compiler_ops.FP_DTYPES

# Plain module-level booleans keep Dynamo inlining side-effect free (no calls
# into registration helpers while tracing user graphs).
_has_rms: bool = False
_has_ce: bool = False
_has_sdpa: bool = False
_train: bool = False
_flash: bool = False


def refresh_availability() -> None:
    """Register compiler ops idempotently and sync Dynamo-safe availability flags."""
    global _has_rms, _has_ce, _has_sdpa, _train, _flash
    _compiler_ops.register_compiler_ops()
    _has_rms = _compiler_ops.has_compiler_op("rms")
    _has_ce = _compiler_ops.has_compiler_op("ce")
    _has_sdpa = _compiler_ops.has_compiler_op("sdpa")
    _train = _has_rms and _has_ce
    _flash = _has_sdpa


refresh_availability()


@torch.compiler.disable
def _eager(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def rms_norm(input, normalized_shape, weight=None, eps=None):
    x = input
    if (not _has_rms or x.dtype not in _floats or not x.numel() or x.ndim == 0
            or tuple(normalized_shape) != (x.shape[-1],)
            or (weight is not None and weight.shape != x.shape[-1:])):
        return _eager(F.rms_norm, x, normalized_shape, weight, eps)
    w = weight.to(x.dtype).contiguous() if weight is not None else None
    return _ops._rms_forward(x.contiguous(), w, torch.finfo(x.dtype).eps if eps is None else eps)[0]


def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100,
                  reduce=None, reduction="mean", label_smoothing=0.0):
    if size_average is not None or reduce is not None or reduction not in ("mean", "sum", "none"):
        return _eager(F.cross_entropy, input, target, weight, size_average, ignore_index,
                      reduce, reduction, label_smoothing)
    mode = {"none": 0, "mean": 1, "sum": 2}[reduction]
    return cross_entropy_loss(input, target, weight, mode, ignore_index, label_smoothing)


def cross_entropy_loss(self, target, weight=None, reduction=1, ignore_index=-100, label_smoothing=0.0):
    if (not _has_ce or weight is not None or self.ndim != 2 or not self.numel()
            or target.shape != self.shape[:1] or target.dtype != torch.long
            or self.dtype not in _floats or reduction not in (0, 1, 2)):
        return _eager(torch.ops.aten.cross_entropy_loss.default, self, target, weight,
                      reduction, ignore_index, label_smoothing)
    return _ops._ce_forward(self.contiguous(), target.contiguous(), reduction, ignore_index,
                            label_smoothing, torch.is_autocast_enabled("aurora"))[0]


def _native_scale(scale):
    # Zero after FP32 conversion means "use the default" to the kernel.
    return scale is None or _compiler_ops._F32_MIN_POS <= scale <= _compiler_ops._F32_MAX


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                 is_causal=False, *, scale=None, enable_gqa=False):
    q, k, v = query, key, value
    if (dropout_p or (is_causal and attn_mask is not None) or q.ndim != 4 or k.ndim != 4
            or v.ndim != 4 or not q.numel() or not k.numel() or q.shape[0] != k.shape[0]
            or k.shape != v.shape or q.shape[-1] != k.shape[-1]
            or (q.shape[1] != k.shape[1] and (not enable_gqa or q.shape[1] % k.shape[1]))):
        return _eager(F.scaled_dot_product_attention, q, k, v, attn_mask, dropout_p, is_causal,
                      scale=scale, enable_gqa=enable_gqa)
    if torch.is_autocast_enabled("aurora"):
        dtype = torch.get_autocast_dtype("aurora")
        q, k, v = (t.to(dtype) if t.dtype in _floats else t for t in (q, k, v))
        if attn_mask is not None and attn_mask.dtype in _floats:
            attn_mask = attn_mask.to(dtype)
    if (_has_sdpa and attn_mask is None and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float16, torch.bfloat16) and q.shape[-1] in (64, 128, 256)
            and _native_scale(scale)):
        return _ops._sdpa_forward(q.contiguous(), k.contiguous(), v.contiguous(),
                                  0.0 if scale is None else scale, is_causal)[0]
    # Mirror the math path in attention(), including zero gradients for
    # fully masked rows. AOTAutograd differentiates these tensor operations.
    if q.shape[1] != k.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k, v = (t.unsqueeze(2).expand(-1, -1, groups, -1, -1).flatten(1, 2) for t in (k, v))
    scores = (q @ k.transpose(-1, -2)).float() * (1 / math.sqrt(q.shape[-1]) if scale is None else scale)
    if is_causal:
        blocked = torch.ones(q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(blocked, -math.inf)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, -math.inf)
        else:
            scores = scores + attn_mask
        empty = scores.amax(-1, keepdim=True) == -math.inf
        scores = scores.masked_fill(empty, 0)
    p = scores.softmax(-1).to(q.dtype)
    if attn_mask is not None:
        p = p.masked_fill(empty, 0)
    return p @ v


def _causal_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, *, scale=None, enable_gqa=False):
    # Match the input conversions in scaled_dot_product_attention before
    # deciding whether the proven mask can use the native causal kernel.
    if torch.is_autocast_enabled("aurora"):
        supported = (torch.get_autocast_dtype("aurora") in (torch.bfloat16, torch.float16)
                     and query.dtype in _floats and key.dtype in _floats and value.dtype in _floats)
    else:
        supported = query.dtype == key.dtype == value.dtype and query.dtype in (torch.bfloat16, torch.float16)
    if (supported and not is_causal and not dropout_p and query.ndim == key.ndim == value.ndim == 4
            and query.device.type == "aurora" and attn_mask.dtype == torch.bool
            and query.device == key.device == value.device == attn_mask.device
            and query.numel() and key.numel()
            and (query.shape[1] == key.shape[1] or (enable_gqa and query.shape[1] % key.shape[1] == 0))
            and query.shape[0] == key.shape[0] and key.shape == value.shape
            and query.shape[-2:] == key.shape[-2:] and query.shape[-1] in (64, 128, 256)
            and attn_mask.shape == (query.shape[0], 1, query.shape[2], query.shape[2])
            and _native_scale(scale)):
        attn_mask, is_causal = None, True
    return scaled_dot_product_attention(query, key, value, attn_mask, dropout_p,
                                        is_causal, scale=scale, enable_gqa=enable_gqa)


def select_sdpa(mask):
    from ._causal_mask import is_static_causal

    return _causal_sdpa if _has_sdpa and is_static_causal(mask) else scaled_dot_product_attention


TRAINING_LOWERINGS: tuple[tuple[Any, Callable[..., Any]], ...] = (
    (F.cross_entropy, cross_entropy),
    (F.scaled_dot_product_attention, scaled_dot_product_attention),
    (F.rms_norm, rms_norm),
    (torch.rms_norm, rms_norm),
    (torch.ops.aten.rms_norm, rms_norm),
    (torch.ops.aten.cross_entropy_loss, cross_entropy_loss),
    (torch.ops.aten.scaled_dot_product_attention, scaled_dot_product_attention),
)


def get_training_lowerings() -> tuple[tuple[Any, Callable[..., Any]], ...]:
    """Return ``(torch_or_aten_op, lowering_fn)`` bindings for Aurora traces."""
    return TRAINING_LOWERINGS
