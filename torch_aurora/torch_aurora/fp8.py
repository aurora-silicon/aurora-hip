"""OCP E4M3FN FP8 training & LoRA module for Aurora HIP (``device="aurora"``).

Wraps ``libaurora_fp8`` (native hardware FP8 CoopMat GEMMs on Apple M5 Max
Borealis AND tiled-dequant FP8 GEMMs on RADV) via ``torch.ops.aurora.fp8_*`` in
a drop-in :class:`FP8Linear` ``nn.Module`` supporting two training modes:

1. **Full FP8 pretraining (``mode="pretrain"``):** keeps a trainable master
   ``weight`` (BF16/FP16/FP32) + optional ``bias`` and runs
   ``torch.ops.aurora.fp8_linear_train`` with full autograd (``dX``,
   ``dWeight``, ``dBias``).
2. **FP8 frozen base + LoRA (``mode="lora"``):** stores frozen E4M3FN base
   weights ``weight_fp8`` (``uint8``, ``[out, in]``) + FP32 per-block/per-row
   ``weight_scales`` (~48.4% smaller than BF16, ~1.94x compression, much higher
   precision than 4-bit NF4) alongside FP32 master LoRA adapters (``lora_A``,
   ``lora_B``), calling ``torch.ops.aurora.fp8_linear`` for the frozen base.

Key properties:
- **Zero CPU fallbacks** and **zero steady-state ``hipMalloc``s** on
  ``device="aurora"``.
- **Streaming meta-device initialization** (``FP8Linear.from_empty`` and
  ``convert_model_fp8(..., from_meta_init=True)``): materializes one layer at a
  time on GPU, quantizes immediately to FP8 E4M3FN, and releases the temporary
  dense weight so a 70.5B ``Llama-3-70B`` initializes in ~73 GiB instead of
  140+ GiB (fitting cleanly on a 128 GB M5 Max).
- **Always prefers native C++ ``torch.ops.aurora.fp8_*`` ops** when registered,
  with an exact zero-fallback pure-PyTorch Aurora/CPU fallback when run on CPU
  or before native ops are linked.
"""

from __future__ import annotations

import math
import struct
import sys
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

FP8_E4M3_MAX: float = 448.0
_FP8_MIN_POSITIVE_F32: float = 1.401298464324817e-45  # FLT_TRUE_MIN
_INV_LN2: float = 1.0 / math.log(2.0)

DEFAULT_FP8_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _decode_e4m3_byte(byte: int) -> float:
    """Exact OCP E4M3FN byte -> float32 matching ``decode()`` in ``src/fp8_kernels.cu``."""
    sign = (byte & 0x80) << 24
    mag = byte & 0x7F
    if mag == 127:
        bits = 0x7FC00000 | sign
        return struct.unpack("<f", struct.pack("<I", bits))[0]
    if mag < 8:
        val = float(mag) * (2.0**-9)
        return -val if sign else val
    bits = ((mag + (120 << 3)) << 20) | sign
    return struct.unpack("<f", struct.pack("<I", bits))[0]


_E4M3_DECODE_TABLE: tuple[float, ...] = tuple(_decode_e4m3_byte(i) for i in range(256))
_E4M3_LUT_CACHE: dict[str, torch.Tensor] = {}


def _get_e4m3_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    lut = _E4M3_LUT_CACHE.get(key)
    if lut is None or lut.device != device:
        lut = torch.tensor(_E4M3_DECODE_TABLE, dtype=torch.float32, device=device)
        _E4M3_LUT_CACHE[key] = lut
    return lut


def _get_fp8_op(name: str):
    """Look up a native Aurora FP8 op, always preferring ``torch.ops.aurora.<name>``."""
    ops_ns = getattr(getattr(torch, "ops", None), "aurora", None)
    if ops_ns is not None:
        try:
            op = getattr(ops_ns, name)
            if op is not None:
                return op
        except (AttributeError, RuntimeError):
            pass

    ta = sys.modules.get("torch_aurora")
    if ta is not None and hasattr(ta, name):
        cand = getattr(ta, name)
        if callable(cand):
            return cand
    ta_ns = getattr(torch, "aurora", None)
    if ta_ns is not None and hasattr(ta_ns, name):
        cand = getattr(ta_ns, name)
        if callable(cand):
            return cand
    return None


def _get_torch_aurora_helper(name: str):
    ta = sys.modules.get("torch_aurora")
    if ta is not None and hasattr(ta, name):
        return getattr(ta, name)
    ta_ns = getattr(torch, "aurora", None)
    if ta_ns is not None and hasattr(ta_ns, name):
        return getattr(ta_ns, name)
    return None


def has_native_fp8_ops() -> bool:
    """Return True if all five native ``torch.ops.aurora.fp8_*`` C++ ops are registered."""
    return all(
        _get_fp8_op(op_name) is not None
        for op_name in (
            "fp8_caps",
            "fp8_quantize_e4m3",
            "fp8_dequantize_e4m3",
            "fp8_linear",
            "fp8_linear_train",
        )
    )


def fp8_capabilities() -> dict[str, Any]:
    """Query native Vulkan/Aurora FP8 hardware capabilities on the active device.

    Wraps ``torch.ops.aurora.fp8_caps()`` -> ``[hasExtShaderFloat8,
    hasCoopMatFp8E4M3, hasCoopMatFp8E5M2, coopMatFp8Count]``.
    """
    caps_op = _get_fp8_op("fp8_caps")
    if caps_op is not None:
        try:
            raw = caps_op()
            vals = [int(v) for v in raw]
            if len(vals) >= 4:
                has_ext = bool(vals[0])
                has_e4m3 = bool(vals[1])
                has_e5m2 = bool(vals[2])
                count = int(vals[3])
                return {
                    "has_ext_shader_float8": has_ext,
                    "has_coopmat_fp8_e4m3": has_e4m3,
                    "has_coopmat_fp8_e5m2": has_e5m2,
                    "coopmat_fp8_count": count,
                    "native_fp8_gemm": bool(has_e4m3 and count > 0),
                }
        except RuntimeError:
            pass

    return {
        "has_ext_shader_float8": False,
        "has_coopmat_fp8_e4m3": False,
        "has_coopmat_fp8_e5m2": False,
        "coopmat_fp8_count": 0,
        "native_fp8_gemm": False,
    }


def _validate_fp8_block_size(block_size: int) -> int:
    bs = int(block_size)
    if bs not in (0, 128):
        raise ValueError(
            f"FP8 E4M3 block_size must be 128 (per-128-element group) or 0 (per-row), got {bs}"
        )
    return bs


def _validate_fp8_shape(out_features: int, in_features: int, block_size: int) -> None:
    if out_features <= 0 or in_features <= 0:
        raise ValueError(
            f"FP8Linear requires positive dimensions, got ({out_features}, {in_features})"
        )
    _validate_fp8_block_size(block_size)


def _scales_shape(rows: int, cols: int, block_size: int) -> tuple[int, ...]:
    if block_size == 0:
        return (rows,)
    return (rows, (cols + block_size - 1) // block_size)


def _is_aurora_autocast_enabled() -> bool:
    try:
        return bool(torch.is_autocast_enabled("aurora"))
    except (TypeError, RuntimeError):
        return False


def _get_aurora_autocast_dtype(fallback: torch.dtype) -> torch.dtype:
    try:
        return torch.get_autocast_dtype("aurora")
    except (TypeError, RuntimeError):
        return fallback


def _make_generator(device: torch.device, seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & ((1 << 63) - 1))
    return gen


def _aurora_empty_cache() -> None:
    fn = _get_torch_aurora_helper("empty_cache")
    if callable(fn):
        fn()


def _fp8_quantize_e4m3_reference(
    src: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-fallback pure-PyTorch OCP E4M3FN quantizer matching ``src/fp8_kernels.cu``.

    Uses only aten ops natively registered on ``device="aurora"`` so fallback
    execution never triggers CPU fallbacks even under ``strict_mode(True)``.
    """
    if src.dim() != 2:
        raise ValueError(f"Expected 2D tensor for FP8 quantization, got shape {tuple(src.shape)}")
    bs = _validate_fp8_block_size(block_size)
    rows, cols = int(src.shape[0]), int(src.shape[1])
    x_f = src.detach().to(torch.float32).contiguous()

    if bs == 0:
        x_grp = x_f.unsqueeze(1)  # [rows, 1, cols]
        pad = 0
    else:
        pad = (bs - (cols % bs)) % bs
        if pad > 0:
            zeros = torch.zeros((rows, pad), dtype=torch.float32, device=x_f.device)
            x_padded = torch.cat((x_f, zeros), dim=1)
        else:
            x_padded = x_f
        groups = (cols + bs - 1) // bs
        x_grp = x_padded.reshape(rows, groups, bs)

    finite_abs = torch.where(torch.isfinite(x_grp), x_grp.abs(), torch.zeros_like(x_grp))
    amax = finite_abs.amax(dim=-1)  # [rows, groups]
    scales_2d = torch.where(
        amax > 0.0,
        (amax * (1.0 / FP8_E4M3_MAX)).clamp_min(_FP8_MIN_POSITIVE_F32),
        torch.ones_like(amax),
    )

    val = x_grp / scales_2d.unsqueeze(-1)
    a = val.abs().clamp(0.0, FP8_E4M3_MAX)

    # Subnormal range (a < 2^-6 = 0.015625): quantum = 2^-9 = 1/512.
    # At the upper boundary (7.5 * 2^-9), round-to-even produces code 8 (min normal).
    code_sub = torch.round(a * 512.0)

    # Normal range (a >= 2^-6): exp in [-6, 8], mantissa step = 2^exp / 8.
    # Correct potential 1-ULP log rounding at exact powers of two.
    a_safe = a.clamp_min(0.015625)
    exp_u = torch.floor(torch.log(a_safe) * _INV_LN2).clamp(-6.0, 8.0)
    pow2 = torch.pow(2.0, exp_u)
    exp_u = torch.where(a >= pow2 * 2.0, exp_u + 1.0, exp_u)
    exp_u = torch.where(a < pow2, exp_u - 1.0, exp_u).clamp(-6.0, 8.0)
    pow2 = torch.pow(2.0, exp_u)
    mant = torch.round((a / pow2 - 1.0) * 8.0)
    # Mantissa rounding up to 8 carries cleanly into (exp_u + 1, mant = 0).
    code_norm = (exp_u + 7.0) * 8.0 + mant

    code = torch.where(a < 0.015625, code_sub, code_norm).clamp(0.0, 126.0)
    code = torch.where(torch.isinf(x_grp), torch.full_like(code, 126.0), code)
    code = torch.where(torch.isnan(x_grp), torch.full_like(code, 127.0), code)
    sign = torch.where(x_grp < 0.0, torch.full_like(code, 128.0), torch.zeros_like(code))
    packed = (code + sign).to(torch.uint8).reshape(rows, -1)
    if pad > 0:
        packed = packed[:, :cols]
    packed = packed.contiguous()

    if bs == 0:
        scales = scales_2d.reshape(rows).contiguous()
    else:
        scales = scales_2d.contiguous()
    return packed, scales


def _fp8_dequantize_e4m3_reference(
    packed_u8: torch.Tensor,
    scales_f32: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    block_size: int = 128,
) -> torch.Tensor:
    """Zero-fallback pure-PyTorch OCP E4M3FN dequantizer matching ``src/fp8_kernels.cu``."""
    if packed_u8.dim() != 2:
        raise ValueError(
            f"Expected 2D packed_u8 tensor for FP8 dequantize, got shape {tuple(packed_u8.shape)}"
        )
    bs = _validate_fp8_block_size(block_size)
    rows, cols = int(packed_u8.shape[0]), int(packed_u8.shape[1])

    lut = _get_e4m3_lut(packed_u8.device)
    vals = torch.index_select(lut, 0, packed_u8.reshape(-1).to(torch.long)).reshape(rows, cols)

    if bs == 0:
        out = vals * scales_f32.reshape(rows, 1)
    elif cols % bs == 0:
        groups = cols // bs
        out = (vals.reshape(rows, groups, bs) * scales_f32.reshape(rows, groups, 1)).reshape(
            rows, cols
        )
    else:
        groups = (cols + bs - 1) // bs
        col_grp = torch.floor_divide(
            torch.arange(cols, device=packed_u8.device, dtype=torch.long), bs
        )
        scale_cols = torch.index_select(scales_f32.reshape(rows, groups), 1, col_grp)
        out = vals * scale_cols

    return out.to(out_dtype).contiguous()


def fp8_quantize_e4m3(
    src: torch.Tensor,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D dense tensor to OCP E4M3FN ``(packed_u8, scales_f32)``."""
    if src.dim() != 2:
        raise ValueError(f"Expected 2D tensor for fp8_quantize_e4m3, got shape {tuple(src.shape)}")
    bs = _validate_fp8_block_size(block_size)
    rows, cols = int(src.shape[0]), int(src.shape[1])

    if src.device.type == "aurora":
        native_op = _get_fp8_op("fp8_quantize_e4m3")
        if native_op is not None:
            packed, scales = native_op(src.contiguous(), bs)
            packed = packed.reshape(rows, cols).contiguous()
            scales = scales.reshape(_scales_shape(rows, cols, bs)).contiguous()
            return packed, scales

    return _fp8_quantize_e4m3_reference(src, bs)


def fp8_dequantize_e4m3(
    packed_u8: torch.Tensor,
    scales_f32: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize OCP E4M3FN ``(packed_u8, scales_f32)`` to a 2D ``out_dtype`` tensor."""
    if packed_u8.dim() != 2:
        raise ValueError(
            f"Expected 2D tensor for fp8_dequantize_e4m3, got shape {tuple(packed_u8.shape)}"
        )
    bs = _validate_fp8_block_size(block_size)

    if packed_u8.device.type == "aurora":
        native_op = _get_fp8_op("fp8_dequantize_e4m3")
        if native_op is not None:
            return native_op(packed_u8.contiguous(), scales_f32.contiguous(), out_dtype, bs)

    return _fp8_dequantize_e4m3_reference(packed_u8, scales_f32, out_dtype, bs)


class _Fp8LinearFallbackFn(torch.autograd.Function):
    """Pure-PyTorch autograd fallback for ``torch.ops.aurora.fp8_linear``.

    Saves ONLY the compact FP8 weight and FP32 scales (never the dense
    dequantized matrix) so backward VRAM matches native ``fp8_linear``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scales: torch.Tensor,
        bias: torch.Tensor | None,
        block_size: int,
    ) -> torch.Tensor:
        w_deq = fp8_dequantize_e4m3(w_fp8, w_scales, x_2d.dtype, block_size)
        bias_c = (
            None
            if bias is None
            else (bias if bias.dtype == x_2d.dtype else bias.to(x_2d.dtype))
        )
        y = F.linear(x_2d, w_deq, bias_c)
        ctx.save_for_backward(w_fp8, w_scales)
        ctx.block_size = int(block_size)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        w_fp8, w_scales = ctx.saved_tensors
        go = grad_out.contiguous()
        dx: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_deq = fp8_dequantize_e4m3(w_fp8, w_scales, go.dtype, ctx.block_size)
            dx = go.matmul(w_deq)
        db: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            db = go.sum(dim=0)
            if ctx.bias_dtype is not None and db.dtype != ctx.bias_dtype:
                db = db.to(ctx.bias_dtype)
        return dx, None, None, db, None


class _Fp8LinearTrainFallbackFn(torch.autograd.Function):
    """Pure-PyTorch autograd fallback for ``torch.ops.aurora.fp8_linear_train``.

    Quantizes ``weight`` to OCP E4M3FN for forward and ``dX`` backward, while
    computing ``dWeight = dY^T @ X`` and ``dBias = sum(dY, dim=0)`` for full
    FP8 pretraining / weight training.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        block_size: int,
    ) -> torch.Tensor:
        with torch.no_grad():
            w_fp8, w_scales = fp8_quantize_e4m3(weight, block_size)
            w_q = fp8_dequantize_e4m3(w_fp8, w_scales, x_2d.dtype, block_size)
        bias_c = (
            None
            if bias is None
            else (bias if bias.dtype == x_2d.dtype else bias.to(x_2d.dtype))
        )
        y = F.linear(x_2d, w_q, bias_c)
        ctx.save_for_backward(x_2d, w_fp8, w_scales)
        ctx.block_size = int(block_size)
        ctx.weight_dtype = weight.dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_2d, w_fp8, w_scales = ctx.saved_tensors
        go = grad_out.contiguous()

        dx: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_q = fp8_dequantize_e4m3(w_fp8, w_scales, go.dtype, ctx.block_size)
            dx = go.matmul(w_q)

        dw: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            x_for_dw = x_2d if x_2d.dtype == go.dtype else x_2d.to(go.dtype)
            dw = go.transpose(0, 1).matmul(x_for_dw)
            if dw.dtype != ctx.weight_dtype:
                dw = dw.to(ctx.weight_dtype)

        db: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = go.sum(dim=0)
            if ctx.bias_dtype is not None and db.dtype != ctx.bias_dtype:
                db = db.to(ctx.bias_dtype)

        return dx, dw, db, None


def fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    block_size: int = 128,
) -> torch.Tensor:
    """Functional FP8 frozen-weight linear projection supporting arbitrary ``[..., K]`` inputs."""
    bs = _validate_fp8_block_size(block_size)
    out_features, in_features = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    if x.shape[-1] != in_features:
        raise ValueError(
            f"fp8_linear expected input last dim {in_features}, got shape {tuple(x.shape)}"
        )

    orig_prefix = x.shape[:-1]
    x_2d = x.reshape(-1, in_features).contiguous()
    bias_c = (
        None
        if bias is None
        else (bias if bias.dtype == x_2d.dtype else bias.to(x_2d.dtype)).contiguous()
    )

    if x_2d.device.type == "aurora":
        native_op = _get_fp8_op("fp8_linear")
        if native_op is not None:
            y_2d = native_op(x_2d, w_fp8, w_scales, bias_c, bs)
            return y_2d.reshape(*orig_prefix, out_features)

    y_2d = _Fp8LinearFallbackFn.apply(x_2d, w_fp8, w_scales, bias_c, bs)
    return y_2d.reshape(*orig_prefix, out_features)


def fp8_linear_train(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    block_size: int = 128,
) -> torch.Tensor:
    """Functional full-FP8 trainable linear projection supporting arbitrary ``[..., K]`` inputs."""
    bs = _validate_fp8_block_size(block_size)
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if x.shape[-1] != in_features:
        raise ValueError(
            f"fp8_linear_train expected input last dim {in_features}, got shape {tuple(x.shape)}"
        )

    orig_prefix = x.shape[:-1]
    x_2d = x.reshape(-1, in_features).contiguous()
    # Align weight/bias dtype with x_2d in an autograd-preserving way so native
    # C++ ops always receive matching compute dtypes while FP32 master weights
    # still accumulate exact gradients.
    w_c = weight if weight.dtype == x_2d.dtype else weight.to(x_2d.dtype)
    if not w_c.is_contiguous():
        w_c = w_c.contiguous()
    b_c = None
    if bias is not None:
        b_c = bias if bias.dtype == x_2d.dtype else bias.to(x_2d.dtype)
        if not b_c.is_contiguous():
            b_c = b_c.contiguous()

    if x_2d.device.type == "aurora":
        native_op = _get_fp8_op("fp8_linear_train")
        if native_op is not None:
            y_2d = native_op(x_2d, w_c, b_c, bs)
            return y_2d.reshape(*orig_prefix, out_features)

    y_2d = _Fp8LinearTrainFallbackFn.apply(x_2d, w_c, b_c, bs)
    return y_2d.reshape(*orig_prefix, out_features)


class FP8Linear(nn.Module):
    """Drop-in OCP E4M3FN FP8 linear layer for full pretraining or FP8-LoRA fine-tuning.

    Two modes are supported:
    - ``mode="pretrain"``: holds a trainable master ``weight`` (``nn.Parameter``)
      and optional ``bias``; forward calls ``torch.ops.aurora.fp8_linear_train``
      (full autograd ``dX``, ``dWeight``, ``dBias``).
    - ``mode="lora"``: holds frozen ``weight_fp8`` (``uint8``, ``[out, in]``)
      and ``weight_scales`` (``float32``, ``[out, ceil(in/block_size)]`` or
      ``[out]``), optional frozen ``bias``, plus trainable FP32 master LoRA
      adapters ``lora_A`` (``[r, in]``) and ``lora_B`` (``[out, r]``, zero init)
      with ``scaling = lora_alpha / r`` and optional ``lora_dropout``; forward
      calls ``torch.ops.aurora.fp8_linear`` + the LoRA branch.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        mode: str = "lora",
        weight: torch.Tensor | None = None,
        weight_fp8: torch.Tensor | None = None,
        weight_scales: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        block_size: int = 128,
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
        lora_seed: int | None = None,
    ) -> None:
        super().__init__()
        mode_norm = str(mode).strip().lower()
        if mode_norm not in ("lora", "pretrain"):
            raise ValueError(f"FP8Linear mode must be 'lora' or 'pretrain', got {mode!r}")
        _validate_fp8_shape(out_features, in_features, block_size)

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode_norm
        self.block_size = int(block_size)
        self.compute_dtype = compute_dtype
        self.lora_dtype = lora_dtype

        if self.mode == "pretrain":
            self.r = 0
            self.lora_alpha = 0.0
            self.scaling = 0.0
            self.lora_dropout_p = 0.0
            self.lora_dropout: nn.Module = nn.Identity()

            if weight is not None:
                if tuple(weight.shape) != (self.out_features, self.in_features):
                    raise ValueError(
                        f"Expected weight shape {(self.out_features, self.in_features)}, "
                        f"got {tuple(weight.shape)}"
                    )
                target_device = (
                    torch.device(device) if device is not None else weight.device
                )
                w_dt = weight.dtype if compute_dtype is None else compute_dtype
                w_tensor = weight.detach().to(device=target_device, dtype=w_dt).contiguous()
            else:
                target_device = (
                    torch.device(device) if device is not None else torch.device("cpu")
                )
                w_tensor = torch.empty(
                    (self.out_features, self.in_features),
                    dtype=compute_dtype,
                    device=target_device,
                )
                nn.init.kaiming_uniform_(w_tensor, a=math.sqrt(5.0))

            self.weight = nn.Parameter(w_tensor)
            if bias is not None:
                b_tensor = (
                    bias.detach()
                    .to(device=target_device, dtype=self.weight.dtype)
                    .reshape(self.out_features)
                    .contiguous()
                )
                self.bias = nn.Parameter(b_tensor)
            else:
                self.register_parameter("bias", None)

            self.register_buffer("weight_fp8", None)
            self.register_buffer("weight_scales", None)
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            return

        # mode == "lora"
        if r < 0:
            raise ValueError(f"LoRA rank r must be >= 0, got {r}")
        if not 0.0 <= float(lora_dropout) < 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = (float(lora_alpha) / float(r)) if r > 0 else 0.0
        self.lora_dropout_p = float(lora_dropout)

        expected_fp8_shape = (self.out_features, self.in_features)
        expected_scales_shape = _scales_shape(
            self.out_features, self.in_features, self.block_size
        )
        expected_scales_numel = math.prod(expected_scales_shape)

        if weight_fp8 is not None:
            if weight_scales is None:
                raise ValueError("weight_scales must be provided with weight_fp8")
            if weight_fp8.dtype != torch.uint8:
                raise ValueError(f"weight_fp8 must be uint8, got {weight_fp8.dtype}")
            if weight_scales.dtype != torch.float32:
                raise ValueError(
                    f"weight_scales must be float32, got {weight_scales.dtype}"
                )
            if weight_fp8.numel() != self.out_features * self.in_features:
                raise ValueError(
                    f"weight_fp8 numel mismatch: expected "
                    f"{self.out_features * self.in_features}, got {weight_fp8.numel()}"
                )
            if weight_scales.numel() != expected_scales_numel:
                raise ValueError(
                    f"weight_scales numel mismatch: expected {expected_scales_numel}, "
                    f"got {weight_scales.numel()}"
                )
            target_device = (
                torch.device(device) if device is not None else weight_fp8.device
            )
            fp8_buf = (
                weight_fp8.detach()
                .to(device=target_device)
                .reshape(expected_fp8_shape)
                .contiguous()
            )
            scales_buf = (
                weight_scales.detach()
                .to(device=target_device)
                .reshape(expected_scales_shape)
                .contiguous()
            )
        else:
            target_device = (
                torch.device(device) if device is not None else torch.device("cpu")
            )
            fp8_buf = torch.zeros(
                expected_fp8_shape, dtype=torch.uint8, device=target_device
            )
            scales_buf = torch.ones(
                expected_scales_shape, dtype=torch.float32, device=target_device
            )

        self.register_parameter("weight", None)
        self.register_buffer("weight_fp8", fp8_buf)
        self.register_buffer("weight_scales", scales_buf)

        if bias is not None:
            bias_buf = (
                bias.detach()
                .to(device=target_device, dtype=compute_dtype)
                .reshape(self.out_features)
                .contiguous()
            )
            self.register_buffer("bias", bias_buf)
        else:
            self.register_buffer("bias", None)

        self.lora_dropout = (
            nn.Dropout(p=self.lora_dropout_p)
            if self.lora_dropout_p > 0.0
            else nn.Identity()
        )

        if self.r > 0:
            self.lora_A = nn.Parameter(
                torch.empty(
                    (self.r, self.in_features),
                    dtype=self.lora_dtype,
                    device=target_device,
                )
            )
            self.lora_B = nn.Parameter(
                torch.empty(
                    (self.out_features, self.r),
                    dtype=self.lora_dtype,
                    device=target_device,
                )
            )
            self.reset_lora_parameters(seed=lora_seed)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    @torch.no_grad()
    def reset_lora_parameters(self, seed: int | None = None) -> None:
        """Initialize ``lora_A`` with PEFT Kaiming uniform and ``lora_B`` to zero."""
        if self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return
        bound = 1.0 / math.sqrt(float(self.in_features))
        gen = _make_generator(self.lora_A.device, seed)
        if gen is not None:
            self.lora_A.uniform_(-bound, bound, generator=gen)
        else:
            self.lora_A.uniform_(-bound, bound)
        self.lora_B.zero_()

    def _resolve_compute_dtype(self, x: torch.Tensor) -> torch.dtype:
        if x.device.type == "aurora" and _is_aurora_autocast_enabled():
            return _get_aurora_autocast_dtype(self.compute_dtype)
        if x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
            return torch.get_autocast_dtype("cpu")
        if self.compute_dtype is not None:
            return self.compute_dtype
        return x.dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"FP8Linear expected input last dim {self.in_features}, "
                f"got shape {tuple(x.shape)}"
            )

        compute_dt = self._resolve_compute_dtype(x)
        x_c = x if x.dtype == compute_dt else x.to(compute_dt)

        if self.mode == "pretrain":
            assert self.weight is not None
            return fp8_linear_train(x_c, self.weight, self.bias, self.block_size)

        assert self.weight_fp8 is not None and self.weight_scales is not None
        base = fp8_linear(
            x_c,
            self.weight_fp8,
            self.weight_scales,
            self.bias,
            self.block_size,
        )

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

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        mode: str = "lora",
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        block_size: int = 128,
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = "aurora",
        lora_seed: int | None = None,
    ) -> "FP8Linear":
        """Convert an existing ``nn.Linear`` to ``FP8Linear``.

        In ``mode="lora"``, quantizes via ``fp8_quantize_e4m3`` and immediately
        frees the temporary dense weight tensor.
        """
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
        if linear.weight.is_meta:
            raise ValueError(
                "Cannot convert a meta-device nn.Linear with from_linear(); "
                "use FP8Linear.from_empty() or convert_model_fp8(..., from_meta_init=True)."
            )

        mode_norm = str(mode).strip().lower()
        target_device = (
            torch.device(device) if device is not None else linear.weight.device
        )

        bias_dev: torch.Tensor | None = None
        if linear.bias is not None:
            bias_dev = (
                linear.bias.detach()
                .to(device=target_device, dtype=compute_dtype)
                .clone()
                .contiguous()
            )

        if mode_norm == "pretrain":
            w_dev = (
                linear.weight.detach()
                .to(device=target_device, dtype=compute_dtype)
                .clone()
                .contiguous()
            )
            return cls(
                linear.in_features,
                linear.out_features,
                mode="pretrain",
                weight=w_dev,
                bias=bias_dev,
                block_size=block_size,
                compute_dtype=compute_dtype,
                device=target_device,
            )

        w_dev = linear.weight.detach().to(
            device=target_device, dtype=compute_dtype
        ).contiguous()
        w_fp8, w_scales = fp8_quantize_e4m3(w_dev, block_size)
        del w_dev

        return cls(
            linear.in_features,
            linear.out_features,
            mode="lora",
            weight_fp8=w_fp8,
            weight_scales=w_scales,
            bias=bias_dev,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            block_size=block_size,
            compute_dtype=compute_dtype,
            lora_dtype=lora_dtype,
            device=target_device,
            lora_seed=lora_seed,
        )

    @classmethod
    @torch.no_grad()
    def from_empty(
        cls,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        mode: str = "lora",
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        block_size: int = 128,
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        device: str | torch.device = "aurora",
        std: float = 0.02,
        seed: int | None = None,
    ) -> "FP8Linear":
        """Streaming single-layer initialization directly on ``device``.

        In ``mode="lora"``, materializes one random dense weight on ``device``,
        immediately quantizes to E4M3FN, and frees the dense weight so a 70B
        model initializes in ~73 GiB instead of 140+ GiB.
        """
        _validate_fp8_shape(out_features, in_features, block_size)
        mode_norm = str(mode).strip().lower()
        target_device = torch.device(device)

        gen = _make_generator(target_device, seed)
        w_tmp = torch.empty(
            (out_features, in_features), dtype=compute_dtype, device=target_device
        )
        if gen is not None:
            w_tmp.normal_(0.0, float(std), generator=gen)
        else:
            w_tmp.normal_(0.0, float(std))

        bias_dev: torch.Tensor | None = None
        if bias:
            bias_dev = torch.zeros(
                out_features, dtype=compute_dtype, device=target_device
            )

        if mode_norm == "pretrain":
            return cls(
                in_features,
                out_features,
                mode="pretrain",
                weight=w_tmp,
                bias=bias_dev,
                block_size=block_size,
                compute_dtype=compute_dtype,
                device=target_device,
            )

        w_fp8, w_scales = fp8_quantize_e4m3(w_tmp, block_size)
        del w_tmp

        lora_seed = None if seed is None else (int(seed) + 1_000_003)
        return cls(
            in_features,
            out_features,
            mode="lora",
            weight_fp8=w_fp8,
            weight_scales=w_scales,
            bias=bias_dev,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            block_size=block_size,
            compute_dtype=compute_dtype,
            lora_dtype=lora_dtype,
            device=target_device,
            lora_seed=lora_seed,
        )

    @torch.no_grad()
    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return dense ``[out_features, in_features]`` base weight in ``dtype``.

        In ``mode="lora"``, dequantizes ``(weight_fp8, weight_scales)`` via
        ``fp8_dequantize_e4m3``. In ``mode="pretrain"``, returns the master
        weight cast to ``dtype``.
        """
        out_dtype = self.compute_dtype if dtype is None else dtype
        if self.mode == "pretrain":
            assert self.weight is not None
            return self.weight.detach().to(out_dtype).contiguous()
        assert self.weight_fp8 is not None and self.weight_scales is not None
        return fp8_dequantize_e4m3(
            self.weight_fp8,
            self.weight_scales,
            out_dtype,
            self.block_size,
        )

    @torch.no_grad()
    def to_linear(self, dtype: torch.dtype | None = None) -> nn.Linear:
        """Convert back to a standard ``nn.Linear`` (for exact ``unpatch_hf`` restoration).

        - ``mode="lora"``: dequantizes base FP8 weight and merges
          ``scaling * (lora_B @ lora_A)``.
        - ``mode="pretrain"``: returns a ``nn.Linear`` with the exact master
          weight (and bias).
        """
        if self.mode == "pretrain":
            assert self.weight is not None
            out_dtype = self.weight.dtype if dtype is None else dtype
            linear = nn.Linear(
                self.in_features,
                self.out_features,
                bias=(self.bias is not None),
                device=self.weight.device,
                dtype=out_dtype,
            )
            linear.weight.copy_(self.weight.detach().to(out_dtype))
            if self.bias is not None and linear.bias is not None:
                linear.bias.copy_(self.bias.detach().to(out_dtype))
            return linear

        assert self.weight_fp8 is not None
        out_dtype = self.compute_dtype if dtype is None else dtype
        w = self.dequantize_weight(dtype=torch.float32)
        if self.r > 0 and self.lora_A is not None and self.lora_B is not None:
            delta = (
                self.lora_B.detach().to(torch.float32)
                @ self.lora_A.detach().to(torch.float32)
            )
            if self.scaling != 1.0:
                delta = delta * self.scaling
            w = w + delta

        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            device=self.weight_fp8.device,
            dtype=out_dtype,
        )
        linear.weight.copy_(w.to(out_dtype))
        if self.bias is not None and linear.bias is not None:
            linear.bias.copy_(self.bias.detach().to(out_dtype))
        return linear

    # Alias matching QloraLinear for symmetric unpatch_hf integration.
    merge_to_linear = to_linear

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        """Return trainable LoRA adapter tensors for this layer (empty in pretrain mode)."""
        if self.mode != "lora" or self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return {}
        return {
            "lora_A": self.lora_A.detach(),
            "lora_B": self.lora_B.detach(),
        }

    def quantized_weight_bytes(self) -> int:
        """Return bytes occupied by the layer's base weight storage."""
        if self.mode == "pretrain":
            assert self.weight is not None
            total = self.weight.numel() * self.weight.element_size()
        else:
            assert self.weight_fp8 is not None and self.weight_scales is not None
            total = (
                self.weight_fp8.numel() * self.weight_fp8.element_size()
                + self.weight_scales.numel() * self.weight_scales.element_size()
            )
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def fp8_storage_bytes(self) -> int:
        """Return exact E4M3FN + FP32 scale bytes for this layer's weight shape."""
        scales_numel = math.prod(
            _scales_shape(self.out_features, self.in_features, self.block_size)
        )
        total = self.out_features * self.in_features + scales_numel * 4
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def dense_weight_bytes(self, dtype: torch.dtype | None = None) -> int:
        """Return bytes the dense weight would occupy in ``dtype``."""
        dt = self.compute_dtype if dtype is None else dtype
        elem_size = torch.empty((), dtype=dt).element_size()
        total = self.out_features * self.in_features * elem_size
        if self.bias is not None:
            total += self.out_features * elem_size
        return int(total)

    def extra_repr(self) -> str:
        base = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode={self.mode!r}, "
            f"block_size={self.block_size}, compute_dtype={self.compute_dtype}"
        )
        if self.mode == "lora":
            base += f", r={self.r}, lora_alpha={self.lora_alpha}"
        return base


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
    bs = _validate_fp8_block_size(block_size)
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
                    fp8_mod = FP8Linear.from_empty(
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
                    fp8_mod = FP8Linear.from_linear(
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

            if isinstance(child, FP8Linear):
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
            if isinstance(mod, FP8Linear) and mod.mode == "lora" and mod.r > 0:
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
        _aurora_empty_cache()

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
    """Replace matching ``nn.Linear`` layers in ``model`` with :class:`FP8Linear`.

    - Replaces matching ``nn.Linear`` modules whose ``in_features % block_size == 0``
      (when ``block_size > 0``) with :class:`FP8Linear`.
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
    state: dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, FP8Linear) and mod.mode == "lora" and mod.r > 0:
            prefix = f"{mod_name}." if mod_name else ""
            if mod.lora_A is not None:
                state[f"{prefix}lora_A"] = mod.lora_A.detach()
            if mod.lora_B is not None:
                state[f"{prefix}lora_B"] = mod.lora_B.detach()
    return state


__all__ = [
    "DEFAULT_FP8_TARGET_MODULES",
    "FP8_E4M3_MAX",
    "FP8Linear",
    "convert_model_fp8",
    "fp8_capabilities",
    "fp8_dequantize_e4m3",
    "fp8_linear",
    "fp8_linear_train",
    "fp8_lora_state_dict",
    "fp8_quantize_e4m3",
    "has_native_fp8_ops",
]
