"""Gated DeltaNet (GDN), state codec, LoRA side-branch, and quantized NAX/MoE ops.

Thin Python wrappers around the ``libaurora_gdn`` and ``libaurora_quant`` C++
bindings registered on ``torch_aurora._C``.
"""

from __future__ import annotations

import torch

from . import _C


def _require_op(name: str):
    fn = getattr(_C, name, None)
    if fn is None:
        raise RuntimeError(
            f"torch_aurora was built without required subsystem binding _C.{name}"
        )
    return fn


def gdn_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    state_in: torch.Tensor | None = None,
    state_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Causal depthwise 1D convolution with optional SiLU and rolling state update."""
    return _require_op("gdn_causal_conv1d")(
        x.contiguous(),
        weight.contiguous(),
        bias.contiguous() if bias is not None else None,
        state_in.contiguous() if state_in is not None else None,
        state_out,
        out,
        bool(apply_silu),
    )


def gdn_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused gated RMSNorm: ``RMSNorm(x, weight, eps) * SiLU(z)``."""
    return _require_op("gdn_gated_rmsnorm")(
        x.contiguous(),
        z.contiguous(),
        weight.contiguous(),
        float(eps),
        out,
    )


def gdn_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor | None = None,
    scale: float = 0.0,
    l2_norm_qk: bool = True,
) -> torch.Tensor:
    """Single-step Gated DeltaNet recurrence updating ``state`` in-place."""
    return _require_op("gdn_step")(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        decay.contiguous(),
        beta.contiguous(),
        state,
        out,
        float(scale),
        bool(l2_norm_qk),
    )


def gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor | None = None,
    scale: float = 0.0,
    l2_norm_qk: bool = True,
) -> torch.Tensor:
    """Multi-step Gated DeltaNet recurrence updating ``state`` in-place."""
    return _require_op("gdn_prefill")(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        decay.contiguous(),
        beta.contiguous(),
        state,
        out,
        float(scale),
        bool(l2_norm_qk),
    )


def state_codec_encode(
    src: torch.Tensor,
    codes: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode FP32 ``[rows, cols]`` recurrent state into INT8 block-32 codes + BF16 scales."""
    return _require_op("state_codec_encode")(src.contiguous(), codes, scales)


def state_codec_decode(
    codes: torch.Tensor,
    scales: torch.Tensor,
    dst: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode INT8 block-32 codes + BF16 scales back into FP32 ``[rows, cols]`` state."""
    return _require_op("state_codec_decode")(codes.contiguous(), scales.contiguous(), dst)


def lora_add(
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    y: torch.Tensor,
    y_col_offset: int = 0,
    scale: float = 1.0,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused position-invariant LoRA side-branch accumulation into ``y`` in-place."""
    return _require_op("lora_add")(
        x.contiguous(),
        lora_a.contiguous(),
        lora_b.contiguous(),
        y,
        int(y_col_offset),
        float(scale),
        scratch,
    )


def affine_quantize(
    src: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
    packed_words: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    biases: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight tensor using MLX/Lily unsigned affine Q4 or Q8 packing."""
    return _require_op("affine_quantize")(
        src.contiguous(),
        int(bits),
        int(group_size),
        packed_words,
        scales,
        biases,
    )


def affine_dequantize(
    packed_words: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    dtype: torch.dtype | None = None,
    bits: int = 4,
    group_size: int = 64,
    dst: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize unsigned affine Q4/Q8 packed weights into ``dtype``."""
    return _require_op("affine_dequantize")(
        packed_words.contiguous(),
        scales.contiguous(),
        biases.contiguous(),
        dtype,
        int(bits),
        int(group_size),
        dst,
    )


def linear_affine(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    w_biases: torch.Tensor,
    out_bias: torch.Tensor | None = None,
    bits: int = 4,
    group_size: int = 64,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantized affine linear projection using NAX ``skinny_cmat`` / tiled kernels."""
    return _require_op("linear_affine")(
        x.contiguous(),
        w_packed.contiguous(),
        w_scales.contiguous(),
        w_biases.contiguous(),
        out_bias.contiguous() if out_bias is not None else None,
        int(bits),
        int(group_size),
        out,
    )


def quantize_int8_symmetric(
    src: torch.Tensor,
    group_size: int = 32,
    dst_i8: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT8 quantization returning ``(int8_values, fp32_scales)``."""
    return _require_op("quantize_int8_symmetric")(
        src.contiguous(),
        int(group_size),
        dst_i8,
        scales,
    )


def linear_int8_act(
    x: torch.Tensor,
    w_i8: torch.Tensor,
    w_scales: torch.Tensor,
    out_bias: torch.Tensor | None = None,
    group_size: int = 32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamic INT8-activation x INT8-weight cooperative-matrix GEMM."""
    return _require_op("linear_int8_act")(
        x.contiguous(),
        w_i8.contiguous(),
        w_scales.contiguous(),
        out_bias.contiguous() if out_bias is not None else None,
        int(group_size),
        out,
    )


def moe_sorted_grouped_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    expert_offsets: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.0,
    small_threshold: int = 16,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-bucket indirect sorted grouped MoE forward GEMM."""
    return _require_op("moe_sorted_grouped_gemm")(
        a.contiguous(),
        b.contiguous(),
        expert_offsets.contiguous(),
        float(alpha),
        float(beta),
        int(small_threshold),
        c,
    )


def moe_affine_grouped_gemm(
    a: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    w_biases: torch.Tensor,
    expert_offsets: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantized affine Q4/Q8 grouped MoE forward GEMM."""
    return _require_op("moe_affine_grouped_gemm")(
        a.contiguous(),
        w_packed.contiguous(),
        w_scales.contiguous(),
        w_biases.contiguous(),
        expert_offsets.contiguous(),
        int(bits),
        int(group_size),
        c,
    )


def nvfp4_quantize(
    src: torch.Tensor,
    packed: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor into NVFP4 block-16 (E2M1 packed words + E4M3FN scales)."""
    return _require_op("nvfp4_quantize")(src.contiguous(), packed, scales)


def nvfp4_dequantize(
    packed: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize NVFP4 block-16 packed words + E4M3FN scales into ``dtype``."""
    return _require_op("nvfp4_dequantize")(
        packed.contiguous(), scales.contiguous(), dtype, out
    )


def linear_nvfp4(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """NVFP4 block-16 quantized linear projection ``X @ dequant_nvfp4(W)^T (+ bias)``."""
    return _require_op("linear_nvfp4")(
        x.contiguous(),
        w_packed.contiguous(),
        w_scales.contiguous(),
        bias.contiguous() if bias is not None else None,
        out,
    )


def nvfp4_wht_quantize(
    src: torch.Tensor,
    packed: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 256-point orthonormal WHT followed by NVFP4 block-16 quantization."""
    return _require_op("nvfp4_wht_quantize")(src.contiguous(), packed, scales)


def nvfp4_wht_dequantize(
    packed: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize NVFP4 block-16 and apply inverse 256-point orthonormal WHT."""
    return _require_op("nvfp4_wht_dequantize")(
        packed.contiguous(), scales.contiguous(), dtype, out
    )
