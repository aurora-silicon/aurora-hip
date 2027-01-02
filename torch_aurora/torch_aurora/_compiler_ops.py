"""Compiler-native ``torch.ops.aurora`` registrations for Dynamo and AOTAutograd.

Attaches Fake/Meta kernels and AOTAutograd-safe autograd formulas to the
stateless ``PrivateUse1`` primitives registered by ``csrc/ops.cpp`` under
``torch.ops.aurora``:

- ``aurora::fused_swiglu`` / ``aurora::_fused_swiglu_backward``
- ``aurora::fused_rope`` / ``aurora::_fused_rope_backward``
- ``aurora::flash_attn_window`` -> ``aurora::_flash_attn_window_forward`` /
  ``aurora::_flash_attn_window_backward``

The Aurora backend redirects legacy eager calls during tracing. Outside
compilation the original C++ autograd operations remain untouched.
"""

from __future__ import annotations

import math
from typing import Any

import torch

_FP_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_WINDOW_DTYPES = (torch.float16, torch.bfloat16)
_F32_MIN_POS = 2.0**-149
_F32_MAX = float(torch.finfo(torch.float32).max)
_INT32_MAX = (1 << 31) - 1

COMPILER_OP_NAMES: tuple[str, ...] = (
    "fused_swiglu",
    "fused_rope",
    "flash_attn_window",
)

# Stateless PrivateUse1 Aurora ops safe for HIP graph capture inside _replay.
CAPTURABLE_AURORA_OPS: frozenset[str] = frozenset(
    {
        "aurora::fused_swiglu",
        "aurora::_fused_swiglu_backward",
        "aurora::fused_rope",
        "aurora::_fused_rope_backward",
        "aurora::_flash_attn_window_forward",
        "aurora::_flash_attn_window_backward",
        "aurora::_rms_forward",
        "aurora::_rms_backward",
        "aurora::_ce_forward",
        "aurora::_ce_backward",
        "aurora::_sdpa_forward",
        "aurora::_sdpa_backward",
    }
)

_KEEP_ALIVE_LIBS: list[torch.library.Library] = []
_REGISTERED_OPS: set[str] = set()


def _has_aurora_schema(name: str) -> bool:
    ns = getattr(torch.ops, "aurora", None)
    if ns is None:
        return False
    try:
        op = getattr(ns, name)
    except AttributeError:
        return False
    return isinstance(op, torch._ops.OpOverloadPacket)


def has_compiler_op(name: str) -> bool:
    """Return True if ``aurora::<name>`` has active Fake/Meta + autograd capture."""
    if name in _REGISTERED_OPS:
        return True
    register_compiler_ops()
    return name in _REGISTERED_OPS


def _is_known_zero(val: Any) -> bool:
    return not isinstance(val, torch.SymInt) and val == 0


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


def _register_swiglu() -> None:
    if "fused_swiglu" in _REGISTERED_OPS:
        return
    if not (_has_aurora_schema("fused_swiglu") and _has_aurora_schema("_fused_swiglu_backward")):
        return
    torch.library.register_fake("aurora::fused_swiglu", _fake_fused_swiglu)
    torch.library.register_fake("aurora::_fused_swiglu_backward", _fake_fused_swiglu_backward)
    torch.library.register_autograd(
        "aurora::fused_swiglu",
        _swiglu_backward,
        setup_context=_swiglu_setup_context,
    )
    _REGISTERED_OPS.add("fused_swiglu")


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


def _register_rope() -> None:
    if "fused_rope" in _REGISTERED_OPS:
        return
    if not (_has_aurora_schema("fused_rope") and _has_aurora_schema("_fused_rope_backward")):
        return
    torch.library.register_fake("aurora::fused_rope", _fake_fused_rope)
    torch.library.register_fake("aurora::_fused_rope_backward", _fake_fused_rope_backward)
    torch.library.register_autograd(
        "aurora::fused_rope",
        _rope_backward,
        setup_context=_rope_setup_context,
    )
    _REGISTERED_OPS.add("fused_rope")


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


def _register_flash_attn_window() -> None:
    if "flash_attn_window" in _REGISTERED_OPS:
        return
    if not (
        _has_aurora_schema("_flash_attn_window_forward")
        and _has_aurora_schema("_flash_attn_window_backward")
        and _has_aurora_schema("flash_attn_window")
    ):
        return
    torch.library.register_fake(
        "aurora::_flash_attn_window_forward", _fake_flash_attn_window_forward
    )
    torch.library.register_fake(
        "aurora::_flash_attn_window_backward", _fake_flash_attn_window_backward
    )
    torch.library.register_autograd(
        "aurora::_flash_attn_window_forward",
        _flash_attn_window_backward,
        setup_context=_flash_attn_window_setup_context,
    )
    cia_lib = torch.library.Library("aurora", "IMPL", "CompositeImplicitAutograd")
    cia_lib.impl("flash_attn_window", _flash_attn_window_composite)
    _KEEP_ALIVE_LIBS.append(cia_lib)
    _REGISTERED_OPS.add("flash_attn_window")


def register_compiler_ops() -> frozenset[str]:
    """Idempotently attach Fake/Meta + AOTAutograd registrations for Aurora ops."""
    _register_swiglu()
    _register_rope()
    _register_flash_attn_window()
    return frozenset(_REGISTERED_OPS)
