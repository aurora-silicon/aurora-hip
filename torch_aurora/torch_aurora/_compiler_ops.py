"""Consolidated compiler-native ``torch.ops.aurora`` operator registry.

This module is the single source of truth for:

1. Compiler-visible stateless ``PrivateUse1`` primitives under
   ``torch.ops.aurora`` together with their Fake/Meta kernels, AOTAutograd-safe
   first-order backward formulas, and optional ``CompositeImplicitAutograd``
   public wrappers:

   - ``aurora::fused_swiglu`` / ``aurora::_fused_swiglu_backward``
   - ``aurora::fused_rope`` / ``aurora::_fused_rope_backward``
   - ``aurora::_split_rotary`` / ``aurora::_split_rotary_grad``
   - ``aurora::flash_attn_window`` -> ``aurora::_flash_attn_window_forward`` /
     ``aurora::_flash_attn_window_backward``
   - ``aurora::_rms_forward`` or ``aurora::_rms_forward_cpu_eps`` / ``aurora::_rms_backward``
   - ``aurora::_ce_forward`` / ``aurora::_ce_backward``
   - ``aurora::_sdpa_forward`` / ``aurora::_sdpa_backward``

2. HIP graph capture eligibility (``CAPTURABLE_AURORA_OPS``), derived directly
   from the operator catalog so capture eligibility cannot drift from operator
   registrations.

3. Dynamo routing metadata for legacy ``torch_aurora::*`` redirects and native
   graph-break boundaries (C++ autograd / PrivateUse1 kernels without FakeTensor
   registrations).

Outside ``torch.compile`` tracing, legacy eager C++ autograd fast paths remain
untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping

import torch

from . import _rotary
from ._dynamo_hooks import NATIVE_BOUNDARY_REASON

FP_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float16, torch.bfloat16)
LOW_PRECISION_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16)

_FP_DTYPES = FP_DTYPES
_WINDOW_DTYPES = LOW_PRECISION_DTYPES
_F32_MIN_POS = 2.0**-149
_F32_MAX = float(torch.finfo(torch.float32).max)
_INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class CompilerOpSpec:
    """Declarative metadata and Python compiler hooks for an ``aurora::`` op family."""

    name: str
    forward_op: str
    backward_op: str
    fake_forward: Callable[..., Any]
    fake_backward: Callable[..., Any]
    setup_context: Callable[[Any, tuple[Any, ...], Any], None]
    backward: Callable[..., Any]
    public_op: str | None = None
    composite_impl: Callable[..., Any] | None = None
    legacy_redirect: tuple[str, str] | None = None
    capturable: bool = True
    non_differentiable_outputs: tuple[int, ...] = ()

    @property
    def entrypoint_op(self) -> str:
        """Unqualified ``aurora`` op name targeted by direct or redirected calls."""
        return self.public_op or self.forward_op

    @property
    def forward_schema(self) -> str:
        return f"aurora::{self.forward_op}"

    @property
    def backward_schema(self) -> str:
        return f"aurora::{self.backward_op}"

    @property
    def public_schema(self) -> str | None:
        return f"aurora::{self.public_op}" if self.public_op is not None else None

    @property
    def required_schemas(self) -> tuple[str, ...]:
        if self.public_op is not None:
            return (self.forward_op, self.backward_op, self.public_op)
        return (self.forward_op, self.backward_op)

    @property
    def capturable_schemas(self) -> tuple[str, ...]:
        if not self.capturable:
            return ()
        return (self.forward_schema, self.backward_schema)


@dataclass(frozen=True)
class NativeBoundaryOpSpec:
    """Native Aurora operator that must graph-break in Dynamo before FakeTensor dispatch."""

    namespace: str
    op_name: str
    reason: str = NATIVE_BOUNDARY_REASON

    @property
    def schema_name(self) -> str:
        return f"{self.namespace}::{self.op_name}"


_KEEP_ALIVE_LIBS: list[torch.library.Library] = []
_REGISTERED_OPS: set[str] = set()


def _get_op_packet(namespace: str, name: str) -> Any | None:
    ns = getattr(torch.ops, namespace, None)
    if ns is None:
        return None
    try:
        op = getattr(ns, name)
    except AttributeError:
        return None
    if isinstance(op, torch._ops.OpOverloadPacket):
        return op
    return None


def _has_aurora_schema(name: str) -> bool:
    return _get_op_packet("aurora", name) is not None


def _is_known_zero(val: Any) -> bool:
    return not isinstance(val, torch.SymInt) and val == 0


# ---------------------------------------------------------------------------
# SwiGLU: aurora::fused_swiglu / aurora::_fused_swiglu_backward
# ---------------------------------------------------------------------------

def _fake_fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    torch._check(
        gate.device == up.device,
        lambda: "Expected matching gate and up devices",
    )
    torch._check(
        gate.dtype == up.dtype,
        lambda: "Expected matching gate and up dtypes",
    )
    torch._check(
        gate.dtype in _FP_DTYPES,
        lambda: f"Aurora fused_swiglu requires float32, float16 or bfloat16, got {gate.dtype}",
    )
    torch._check(
        gate.shape == up.shape,
        lambda: "Expected matching gate and up tensors",
    )
    return torch.empty_like(gate, memory_format=torch.contiguous_format)


def _fake_fused_swiglu_backward(
    grad_out: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    torch._check(
        grad_out.device == gate.device and up.device == gate.device,
        lambda: "Expected matching grad_out, gate and up devices",
    )
    torch._check(
        grad_out.dtype == gate.dtype and up.dtype == gate.dtype,
        lambda: "Expected matching grad_out, gate and up dtypes",
    )
    torch._check(
        gate.dtype in _FP_DTYPES,
        lambda: f"Aurora fused_swiglu requires float32, float16 or bfloat16, got {gate.dtype}",
    )
    torch._check(
        grad_out.shape == gate.shape and up.shape == gate.shape,
        lambda: "Expected matching grad_out, gate and up tensors",
    )
    return (
        torch.empty_like(gate, memory_format=torch.contiguous_format),
        torch.empty_like(up, memory_format=torch.contiguous_format),
    )


def _swiglu_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del output
    gate, up = inputs
    ctx.save_for_backward(gate, up)


def _swiglu_backward(
    ctx: Any, grad_out: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    gate, up = ctx.saved_tensors
    if grad_out is None:
        return None, None
    need_gate, need_up = ctx.needs_input_grad
    if not (need_gate or need_up):
        return None, None
    dg, du = torch.ops.aurora._fused_swiglu_backward.default(grad_out, gate, up)
    return (dg if need_gate else None), (du if need_up else None)


# ---------------------------------------------------------------------------
# RoPE: aurora::fused_rope / aurora::_fused_rope_backward
# ---------------------------------------------------------------------------

def _check_rope_inputs(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, bshd: bool
) -> None:
    torch._check(
        x.ndim == 4,
        lambda: "Expected 4-D input and matching RoPE tables",
    )
    torch._check(
        cos.device == x.device and sin.device == x.device,
        lambda: "Expected 4-D input and matching RoPE tables",
    )
    torch._check(
        cos.shape == sin.shape,
        lambda: "Expected 4-D input and matching RoPE tables",
    )
    torch._check(
        x.dtype in _FP_DTYPES,
        lambda: f"Aurora fused_rope requires float32, float16 or bfloat16, got {x.dtype}",
    )
    seq = x.shape[1 if bshd else 2]
    dim = x.shape[-1]
    if cos.ndim == 4:
        torch._check(
            cos.shape[0] == 1 and cos.shape[1] == 1 and cos.shape[3] == dim and dim % 2 == 0,
            lambda: "Expected [1, 1, seq, head_dim] RoPE table",
        )
        torch._check(
            cos.shape[2] >= seq and dim // 2 > 0,
            lambda: "Invalid [seq, rotary_dim / 2] RoPE table",
        )
    else:
        torch._check(
            cos.ndim == 2 and cos.shape[0] >= seq and cos.shape[1] > 0 and cos.shape[1] <= dim // 2,
            lambda: "Invalid [seq, rotary_dim / 2] RoPE table",
        )


def _fake_fused_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    bshd: bool = False,
) -> torch.Tensor:
    del interleaved
    _check_rope_inputs(x, cos, sin, bshd)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _fake_fused_rope_backward(
    grad_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    bshd: bool = False,
) -> torch.Tensor:
    del interleaved
    _check_rope_inputs(grad_out, cos, sin, bshd)
    return torch.empty_like(grad_out, memory_format=torch.contiguous_format)


def _rope_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    del output
    x, cos, sin, interleaved, bshd = inputs
    # Fixed position tables need no saved primal activation.
    save_x = x if (cos.requires_grad or sin.requires_grad) else None
    ctx.save_for_backward(cos, sin, save_x)
    ctx.interleaved = bool(interleaved)
    ctx.bshd = bool(bshd)


def _restore_rope_table_grad(
    grad: torch.Tensor,
    ref: torch.Tensor,
    x_dtype: torch.dtype,
    seq: Any,
    half: Any,
) -> torch.Tensor:
    # Match Rope::backward + table() autograd rounding and padding without
    # constant_pad_nd so Aurora strict mode never falls back to CPU.
    g = grad.to(x_dtype)
    if g.dtype != ref.dtype:
        g = g.to(ref.dtype)
    if ref.ndim == 4:
        pad_col = ref.shape[3] - half
        if not _is_known_zero(pad_col):
            g = torch.cat((g, g.new_zeros((seq, pad_col))), dim=1)
        pad_seq = ref.shape[2] - seq
        if not _is_known_zero(pad_seq):
            g = torch.cat((g, g.new_zeros((pad_seq, ref.shape[3]))), dim=0)
        return g.unsqueeze(0).unsqueeze(0)
    pad_seq = ref.shape[0] - seq
    if not _is_known_zero(pad_seq):
        g = torch.cat((g, g.new_zeros((pad_seq, half))), dim=0)
    return g


def _rope_backward(
    ctx: Any, grad_out: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
    cos, sin, x = ctx.saved_tensors
    if grad_out is None:
        return None, None, None, None, None
    need_x, need_cos, need_sin = ctx.needs_input_grad[:3]
    dx = (
        torch.ops.aurora._fused_rope_backward.default(
            grad_out, cos, sin, ctx.interleaved, ctx.bshd
        )
        if need_x
        else None
    )
    dc = ds = None
    if (need_cos or need_sin) and x is not None:
        half = cos.shape[-1] // 2 if cos.ndim == 4 else cos.shape[1]
        xf = x.to(torch.float32)
        dyf = grad_out.to(torch.float32)
        if ctx.interleaved:
            a = xf[..., 0 : 2 * half : 2]
            b = xf[..., 1 : 2 * half : 2]
            u = dyf[..., 0 : 2 * half : 2]
            v = dyf[..., 1 : 2 * half : 2]
        else:
            a = xf[..., :half]
            b = xf[..., half : 2 * half]
            u = dyf[..., :half]
            v = dyf[..., half : 2 * half]
        axes = (0, 2) if ctx.bshd else (0, 1)
        seq = x.shape[1 if ctx.bshd else 2]
        if need_cos:
            dc = _restore_rope_table_grad((a * u + b * v).sum(axes), cos, x.dtype, seq, half)
        if need_sin:
            ds = _restore_rope_table_grad((a * v - b * u).sum(axes), sin, x.dtype, seq, half)
    return dx, dc, ds, None, None


# ---------------------------------------------------------------------------
# Sliding-window FlashAttention: aurora::flash_attn_window
# ---------------------------------------------------------------------------

def _check_flash_window_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    radius: int,
    scale: float,
) -> None:
    for t in (q, k, v):
        torch._check(
            t.device == q.device,
            lambda: "Expected nonempty Aurora FP16 or BF16 [B,H,S,64] tensors",
        )
        torch._check(
            t.dtype == q.dtype and t.dtype in _WINDOW_DTYPES,
            lambda: "Expected nonempty Aurora FP16 or BF16 [B,H,S,64] tensors",
        )
        torch._check(
            t.ndim == 4 and t.shape[3] == 64,
            lambda: "Expected nonempty Aurora FP16 or BF16 [B,H,S,64] tensors",
        )
        torch._check(
            t.numel() > 0,
            lambda: "Expected nonempty Aurora FP16 or BF16 [B,H,S,64] tensors",
        )
        torch._check(
            t.numel() <= _INT32_MAX,
            lambda: "Expected nonempty Aurora FP16 or BF16 [B,H,S,64] tensors",
        )
    torch._check(
        k.shape == v.shape and q.shape[0] == k.shape[0] and q.shape[2] == k.shape[2],
        lambda: "Incompatible sliding window attention shapes",
    )
    torch._check(
        q.shape[1] % k.shape[1] == 0,
        lambda: "Incompatible sliding window attention shapes",
    )
    torch._check(
        radius >= 0 and radius <= _INT32_MAX,
        lambda: "Invalid window radius or scale",
    )
    torch._check(
        math.isfinite(scale) and _F32_MIN_POS <= scale <= _F32_MAX,
        lambda: "Invalid window radius or scale",
    )


def _fake_flash_attn_window_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    radius: int,
    causal: bool = False,
    scale: float = 0.125,
) -> tuple[torch.Tensor, torch.Tensor]:
    del causal
    _check_flash_window_inputs(q, k, v, radius, scale)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    return out, lse


def _fake_flash_attn_window_backward(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    radius: int,
    causal: bool = False,
    scale: float = 0.125,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del causal
    _check_flash_window_inputs(q, k, v, radius, scale)
    torch._check(
        grad_out.device == q.device and grad_out.dtype == q.dtype and grad_out.shape == q.shape,
        lambda: "Incompatible sliding window attention backward tensors",
    )
    torch._check(
        out.device == q.device and out.dtype == q.dtype and out.shape == q.shape,
        lambda: "Incompatible sliding window attention backward tensors",
    )
    torch._check(
        lse.device == q.device and lse.dtype == torch.float32 and lse.shape == q.shape[:3],
        lambda: "Incompatible sliding window attention backward tensors",
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


def _flash_attn_window_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    q, k, v, radius, causal, scale = inputs
    out, lse = output
    ctx.mark_non_differentiable(lse)
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.radius = int(radius)
    ctx.causal = bool(causal)
    ctx.scale = float(scale)


def _flash_attn_window_backward(
    ctx: Any, grad_out: torch.Tensor | None, grad_lse: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
    del grad_lse
    q, k, v, out, lse = ctx.saved_tensors
    if grad_out is None:
        return None, None, None, None, None, None
    need_q, need_k, need_v = ctx.needs_input_grad[:3]
    if not (need_q or need_k or need_v):
        return None, None, None, None, None, None
    dq, dk, dv = torch.ops.aurora._flash_attn_window_backward.default(
        grad_out, q, k, v, out, lse, ctx.radius, ctx.causal, ctx.scale
    )
    return (
        dq if need_q else None,
        dk if need_k else None,
        dv if need_v else None,
        None,
        None,
        None,
    )


def _flash_attn_window_composite(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    radius: int,
    causal: bool = False,
    scale: float = 0.125,
) -> torch.Tensor:
    return torch.ops.aurora._flash_attn_window_forward.default(
        q, k, v, radius, causal, scale
    )[0]


# ---------------------------------------------------------------------------
# RMSNorm: aurora::_rms_forward / aurora::_rms_backward
# ---------------------------------------------------------------------------

def _check_rms_inputs(x: torch.Tensor, w: torch.Tensor | None) -> None:
    torch._check(
        x.ndim > 0 and x.numel() > 0 and x.dtype in _FP_DTYPES and x.is_contiguous(),
        lambda: "Expected dense Aurora RMS input",
    )
    if w is not None:
        torch._check(
            w.device == x.device
            and w.dtype == x.dtype
            and w.ndim == 1
            and w.shape == x.shape[-1:]
            and w.is_contiguous(),
            lambda: "Invalid RMS weight",
        )


def _fake_rms_forward(
    x: torch.Tensor, w: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    del eps
    _check_rms_inputs(x, w)
    rows = math.prod(x.shape[:-1])
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty((rows,), device=x.device, dtype=torch.float32),
    )


def _check_rms_epsilon(eps: torch.Tensor) -> None:
    if eps.device.type != "cpu" or eps.ndim or eps.dtype != torch.float64 or eps.requires_grad:
        raise ValueError("Expected a scalar CPU float64 RMS epsilon without gradients")


def _fake_rms_cpu_eps(x: torch.Tensor, w: torch.Tensor | None, eps: torch.Tensor):
    _check_rms_epsilon(eps)
    return _fake_rms_forward(x, w, 0.0)


def _rms_forward_cpu_eps(x: torch.Tensor, w: torch.Tensor | None, eps: torch.Tensor):
    # Reject device scalars before item() so the adapter cannot introduce a GPU sync.
    _check_rms_epsilon(eps)
    return torch.ops.aurora._rms_forward.default(x, w, eps.item())


def _fake_rms_backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor | None,
    inv: torch.Tensor,
    dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _check_rms_inputs(x, w)
    rows = math.prod(x.shape[:-1])
    torch._check(
        dy.device == x.device and dy.dtype == x.dtype and dy.shape == x.shape,
        lambda: "Invalid RMS backward inputs",
    )
    torch._check(
        inv.device == x.device
        and inv.dtype == torch.float32
        and inv.is_contiguous()
        and inv.numel() == rows,
        lambda: "Invalid RMS backward inputs",
    )
    torch._check(
        (not dw) or (w is not None),
        lambda: "Invalid RMS backward inputs",
    )
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(w, memory_format=torch.contiguous_format) if dw else None,
    )


def _rms_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, w, _ = inputs
    _, inv = output
    ctx.mark_non_differentiable(inv)
    ctx.save_for_backward(x, w, inv)


def _rms_backward(
    ctx: Any, dy: torch.Tensor | None, grad_inv: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
    del grad_inv
    x, w, inv = ctx.saved_tensors
    if dy is None:
        return None, None, None
    need_x = ctx.needs_input_grad[0]
    need_w = w is not None and ctx.needs_input_grad[1]
    if not (need_x or need_w):
        return None, None, None
    dx, dw = torch.ops.aurora._rms_backward.default(dy, x, w, inv, need_w)
    return (dx if need_x else None), (dw if need_w else None), None


# ---------------------------------------------------------------------------
# CrossEntropy: aurora::_ce_forward / aurora::_ce_backward
# ---------------------------------------------------------------------------

def _check_ce_inputs(x: torch.Tensor, t: torch.Tensor, reduction: int) -> None:
    torch._check(
        x.ndim == 2 and x.numel() > 0 and x.dtype in _FP_DTYPES and x.is_contiguous(),
        lambda: "Invalid cross entropy inputs",
    )
    torch._check(
        t.device == x.device
        and t.ndim == 1
        and t.shape == x.shape[:1]
        and t.dtype == torch.long
        and t.is_contiguous(),
        lambda: "Invalid cross entropy inputs",
    )
    torch._check(
        0 <= reduction <= 2,
        lambda: "Invalid cross entropy inputs",
    )


def _fake_ce_forward(
    x: torch.Tensor,
    t: torch.Tensor,
    reduction: int,
    ignore: int,
    smoothing: float,
    fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    del ignore, smoothing
    _check_ce_inputs(x, t, reduction)
    out = torch.empty(
        () if reduction else t.shape,
        device=x.device,
        dtype=torch.float32 if fp32 else x.dtype,
    )
    valid = (
        torch.empty((), device=x.device, dtype=torch.float32)
        if reduction == 1
        else None
    )
    return out, valid


def _fake_ce_backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    t: torch.Tensor,
    valid: torch.Tensor | None,
    reduction: int,
    ignore: int,
    smoothing: float,
) -> torch.Tensor:
    del ignore, smoothing
    _check_ce_inputs(x, t, reduction)
    torch._check(
        dy.device == x.device and (dy.ndim == 0 if reduction else dy.shape == t.shape),
        lambda: "Invalid cross entropy backward inputs",
    )
    torch._check(
        reduction != 1
        or (
            valid is not None
            and valid.device == x.device
            and valid.ndim == 0
            and valid.dtype == torch.float32
        ),
        lambda: "Invalid cross entropy backward inputs",
    )
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _ce_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, t, reduction, ignore, smoothing, _ = inputs
    _, valid = output
    if valid is not None:
        ctx.mark_non_differentiable(valid)
    ctx.save_for_backward(x, t, valid)
    ctx.reduction = int(reduction)
    ctx.ignore = int(ignore)
    ctx.smoothing = float(smoothing)


def _ce_backward(
    ctx: Any, dy: torch.Tensor | None, grad_valid: torch.Tensor | None
) -> tuple[torch.Tensor | None, None, None, None, None, None]:
    del grad_valid
    x, t, valid = ctx.saved_tensors
    if dy is None or not ctx.needs_input_grad[0]:
        return None, None, None, None, None, None
    dx = torch.ops.aurora._ce_backward.default(
        dy, x, t, valid, ctx.reduction, ctx.ignore, ctx.smoothing
    )
    return dx, None, None, None, None, None


# ---------------------------------------------------------------------------
# Flash SDPA: aurora::_sdpa_forward / aurora::_sdpa_backward
# ---------------------------------------------------------------------------

def _check_sdpa_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    torch._check(
        q.dtype in _WINDOW_DTYPES,
        lambda: "Expected FP16 or BF16 Aurora query",
    )
    for t in (q, k, v):
        torch._check(
            t.device == q.device
            and t.dtype == q.dtype
            and t.ndim == 4
            and t.numel() > 0
            and t.is_contiguous(),
            lambda: "Invalid flash attention input",
        )
    torch._check(
        k.shape == v.shape
        and q.shape[0] == k.shape[0]
        and q.shape[1] % k.shape[1] == 0
        and q.shape[3] == k.shape[3]
        and q.shape[3] in (64, 128, 256),
        lambda: "Invalid flash attention shapes",
    )


def _fake_sdpa_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del scale, causal
    _check_sdpa_inputs(q, k, v)
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty(q.shape[:3], device=q.device, dtype=torch.float32),
    )


def _fake_sdpa_backward(
    dy: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del scale, causal
    _check_sdpa_inputs(q, k, v)
    torch._check(
        dy.device == q.device and dy.dtype == q.dtype and dy.shape == q.shape,
        lambda: "Invalid flash attention backward inputs",
    )
    torch._check(
        out.device == q.device
        and out.dtype == q.dtype
        and out.shape == q.shape
        and out.is_contiguous(),
        lambda: "Invalid flash attention backward inputs",
    )
    torch._check(
        lse.device == q.device
        and lse.dtype == torch.float32
        and lse.is_contiguous()
        and lse.shape == q.shape[:3],
        lambda: "Invalid flash attention backward inputs",
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


def _sdpa_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    q, k, v, scale, causal = inputs
    out, lse = output
    ctx.mark_non_differentiable(lse)
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.scale = float(scale)
    ctx.causal = bool(causal)


def _sdpa_backward(
    ctx: Any, dy: torch.Tensor | None, grad_lse: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
    del grad_lse
    q, k, v, out, lse = ctx.saved_tensors
    if dy is None:
        return None, None, None, None, None
    need_q, need_k, need_v = ctx.needs_input_grad[:3]
    if not (need_q or need_k or need_v):
        return None, None, None, None, None
    dq, dk, dv = torch.ops.aurora._sdpa_backward.default(
        dy, q, k, v, out, lse, ctx.scale, ctx.causal
    )
    return (
        dq if need_q else None,
        dk if need_k else None,
        dv if need_v else None,
        None,
        None,
    )


# ---------------------------------------------------------------------------
# Declarative operator catalog (single source of truth)
# ---------------------------------------------------------------------------

COMPILER_OP_SPECS: tuple[CompilerOpSpec, ...] = (
    CompilerOpSpec(
        name="fused_swiglu",
        forward_op="fused_swiglu",
        backward_op="_fused_swiglu_backward",
        fake_forward=_fake_fused_swiglu,
        fake_backward=_fake_fused_swiglu_backward,
        setup_context=_swiglu_setup_context,
        backward=_swiglu_backward,
        legacy_redirect=("torch_aurora", "fused_swiglu"),
        capturable=True,
    ),
    CompilerOpSpec(
        name="fused_rope",
        forward_op="fused_rope",
        backward_op="_fused_rope_backward",
        fake_forward=_fake_fused_rope,
        fake_backward=_fake_fused_rope_backward,
        setup_context=_rope_setup_context,
        backward=_rope_backward,
        legacy_redirect=("torch_aurora", "fused_rope"),
        capturable=True,
    ),
    CompilerOpSpec(
        name="split_rotary",
        forward_op="_split_rotary",
        backward_op="_split_rotary_grad",
        fake_forward=_rotary._fake,
        fake_backward=_rotary._fake,
        setup_context=_rotary._save,
        backward=_rotary._backward,
        capturable=True,
    ),
    CompilerOpSpec(
        name="flash_attn_window",
        forward_op="_flash_attn_window_forward",
        backward_op="_flash_attn_window_backward",
        fake_forward=_fake_flash_attn_window_forward,
        fake_backward=_fake_flash_attn_window_backward,
        setup_context=_flash_attn_window_setup_context,
        backward=_flash_attn_window_backward,
        public_op="flash_attn_window",
        composite_impl=_flash_attn_window_composite,
        legacy_redirect=("torch_aurora", "flash_attn_window"),
        capturable=True,
        non_differentiable_outputs=(1,),
    ),
    CompilerOpSpec(
        name="rms",
        forward_op="_rms_forward",
        backward_op="_rms_backward",
        fake_forward=_fake_rms_forward,
        fake_backward=_fake_rms_backward,
        setup_context=_rms_setup_context,
        backward=_rms_backward,
        capturable=True,
        non_differentiable_outputs=(1,),
    ),
    CompilerOpSpec(
        name="ce",
        forward_op="_ce_forward",
        backward_op="_ce_backward",
        fake_forward=_fake_ce_forward,
        fake_backward=_fake_ce_backward,
        setup_context=_ce_setup_context,
        backward=_ce_backward,
        capturable=True,
        non_differentiable_outputs=(1,),
    ),
    CompilerOpSpec(
        name="sdpa",
        forward_op="_sdpa_forward",
        backward_op="_sdpa_backward",
        fake_forward=_fake_sdpa_forward,
        fake_backward=_fake_sdpa_backward,
        setup_context=_sdpa_setup_context,
        backward=_sdpa_backward,
        capturable=True,
        non_differentiable_outputs=(1,),
    ),
)

COMPILER_OPS_BY_NAME: Mapping[str, CompilerOpSpec] = MappingProxyType(
    {spec.name: spec for spec in COMPILER_OP_SPECS}
)

COMPILER_OP_NAMES: tuple[str, ...] = tuple(spec.name for spec in COMPILER_OP_SPECS)

LEGACY_REDIRECT_SPECS: tuple[CompilerOpSpec, ...] = tuple(
    spec for spec in COMPILER_OP_SPECS if spec.legacy_redirect is not None
)

LEGACY_REDIRECT_OP_NAMES: tuple[str, ...] = tuple(
    spec.name for spec in LEGACY_REDIRECT_SPECS
)

# Stateless PrivateUse1 Aurora ops safe for HIP graph capture inside _replay.
# Derived directly from COMPILER_OP_SPECS so capture eligibility never drifts.
CAPTURABLE_AURORA_OPS: frozenset[str] = frozenset(
    schema for spec in COMPILER_OP_SPECS for schema in spec.capturable_schemas
)

# Native C++ autograd / PrivateUse1 operators without FakeTensor kernels.
# Dynamo must graph-break on these before AutogradPrivateUse1 runs on fake storage.
NATIVE_BOUNDARY_OPS: tuple[NativeBoundaryOpSpec, ...] = (
    NativeBoundaryOpSpec("torch_aurora", "chunked_cross_entropy"),
    NativeBoundaryOpSpec("torch_aurora", "fused_residual_rms_norm"),
    NativeBoundaryOpSpec("torch_aurora", "qlora_quantize"),
    NativeBoundaryOpSpec("torch_aurora", "qlora_linear"),
    NativeBoundaryOpSpec("torch_aurora", "flash_attn_varlen"),
    NativeBoundaryOpSpec("torch_aurora", "adamw_8bit_step"),
    NativeBoundaryOpSpec("torch_aurora", "_master_adamw_"),
    NativeBoundaryOpSpec("torch_aurora", "_swiglu_down_backward"),
    NativeBoundaryOpSpec("aurora", "lora_linear"),
    NativeBoundaryOpSpec("aurora", "moe_swiglu"),
    NativeBoundaryOpSpec("aurora", "fp8_quantize_e4m3"),
    NativeBoundaryOpSpec("aurora", "fp8_dequantize_e4m3"),
    NativeBoundaryOpSpec("aurora", "fp8_linear"),
    NativeBoundaryOpSpec("aurora", "fp8_linear_train"),
)


def _register_spec(spec: CompilerOpSpec) -> None:
    if spec.name in _REGISTERED_OPS:
        return
    if spec.name == "split_rotary":
        # The JIT kernels have no C++ schema. Both are stateless device
        # operations and compile during replay's two uncaptured warmups.
        lib = torch.library.Library("aurora", "FRAGMENT")
        for name, impl in ((spec.forward_op, _rotary._rot), (spec.backward_op, _rotary._grad)):
            lib.define(f"{name}(Tensor x, Tensor c, Tensor s) -> Tensor")
            lib.impl(name, impl, "PrivateUse1")
        _KEEP_ALIVE_LIBS.append(lib)
    if not all(_has_aurora_schema(schema) for schema in spec.required_schemas):
        return
    torch.library.register_fake(spec.forward_schema, spec.fake_forward)
    torch.library.register_fake(spec.backward_schema, spec.fake_backward)
    torch.library.register_autograd(
        spec.forward_schema,
        spec.backward,
        setup_context=spec.setup_context,
    )
    if spec.name == "rms":
        # This adapter shares RMS backward but reads a fresh CPU scalar on
        # each call, so it must stay outside the graph capture allowlist.
        lib = torch.library.Library("aurora", "FRAGMENT")
        lib.define("_rms_forward_cpu_eps(Tensor x, Tensor? w, Tensor eps) -> (Tensor, Tensor)")
        lib.impl("_rms_forward_cpu_eps", _rms_forward_cpu_eps, "PrivateUse1")
        name = "aurora::_rms_forward_cpu_eps"
        torch.library.register_fake(name, _fake_rms_cpu_eps)
        torch.library.register_autograd(name, _rms_backward, setup_context=_rms_setup_context)
        _KEEP_ALIVE_LIBS.append(lib)
    if spec.public_op is not None and spec.composite_impl is not None:
        cia_lib = torch.library.Library("aurora", "IMPL", "CompositeImplicitAutograd")
        cia_lib.impl(spec.public_op, spec.composite_impl)
        _KEEP_ALIVE_LIBS.append(cia_lib)
    _REGISTERED_OPS.add(spec.name)


def register_compiler_ops() -> frozenset[str]:
    """Idempotently attach Fake/Meta + AOTAutograd registrations for Aurora ops."""
    for spec in COMPILER_OP_SPECS:
        _register_spec(spec)
    return frozenset(_REGISTERED_OPS)


def has_compiler_op(name: str) -> bool:
    """Return True if compiler-native ``aurora`` registrations for ``name`` are active."""
    if name in _REGISTERED_OPS:
        return True
    register_compiler_ops()
    return name in _REGISTERED_OPS


def active_capturable_aurora_ops() -> frozenset[str]:
    """Return capturable ``aurora::*`` schema names currently registered in this process."""
    active = register_compiler_ops()
    return frozenset(
        schema
        for spec in COMPILER_OP_SPECS
        if spec.name in active
        for schema in spec.capturable_schemas
    )


def is_capturable_aurora_op(op_or_name: Any) -> bool:
    """Return True if an ``OpOverload``, packet, or schema string is capturable."""
    if isinstance(op_or_name, str):
        return op_or_name in CAPTURABLE_AURORA_OPS
    schema = getattr(op_or_name, "_schema", None)
    if schema is not None:
        return schema.name in CAPTURABLE_AURORA_OPS
    if isinstance(op_or_name, torch._ops.OpOverloadPacket):
        default = getattr(op_or_name, "default", None)
        if default is not None:
            return default._schema.name in CAPTURABLE_AURORA_OPS
    return False


def resolve_dynamo_op_routing() -> tuple[
    tuple[tuple[Any, Any], ...],
    tuple[tuple[Any, str], ...],
]:
    """Resolve active legacy redirects and native graph-break boundaries for Dynamo.

    Returns ``(op_redirects, native_boundaries)`` where:

    - ``op_redirects`` maps legacy ``torch_aurora::*`` packets to their
      compiler-native ``torch.ops.aurora.*`` equivalents whenever active.
    - ``native_boundaries`` lists ``(op_packet, reason)`` pairs for C++ ops
      without active Fake/Meta + AOTAutograd registrations (including legacy
      redirect sources whose ``aurora::*`` compiler schemas are unavailable).
    """
    register_compiler_ops()
    redirects: list[tuple[Any, Any]] = []
    boundaries: list[tuple[Any, str]] = []
    seen_ops: set[Any] = set()

    for spec in LEGACY_REDIRECT_SPECS:
        assert spec.legacy_redirect is not None
        legacy_op = _get_op_packet(*spec.legacy_redirect)
        if legacy_op is None or legacy_op in seen_ops:
            continue
        seen_ops.add(legacy_op)
        if has_compiler_op(spec.name):
            target_op = _get_op_packet("aurora", spec.entrypoint_op)
            if target_op is not None:
                redirects.append((legacy_op, target_op))
                continue
        boundaries.append((legacy_op, NATIVE_BOUNDARY_REASON))

    for boundary in NATIVE_BOUNDARY_OPS:
        op = _get_op_packet(boundary.namespace, boundary.op_name)
        if op is None or op in seen_ops:
            continue
        seen_ops.add(op)
        boundaries.append((op, boundary.reason))

    return tuple(redirects), tuple(boundaries)
