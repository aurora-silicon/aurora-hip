"""4-bit NF4 / INT4 QLoRA module & streaming model quantizer for Aurora HIP.

Wraps ``libaurora_qlora`` (``torch_aurora.qlora_quantize`` and autograd
``torch_aurora.qlora_linear``) in a drop-in :class:`QloraLinear` ``nn.Module``
with frozen 4-bit packed base weights + per-block FP32 scales and trainable
low-rank LoRA adapters (``lora_A``, ``lora_B``).

Key properties:
- **Zero CPU fallbacks** and **zero steady-state ``hipMalloc``s** during
  training on ``device="aurora"``.
- **Streaming meta-device initialization** (``QloraLinear.from_empty`` and
  ``quantize_model_qlora(..., from_meta_init=True)``): materializes one layer
  at a time on GPU, quantizes immediately to 4-bit NF4/INT4, and releases the
  temporary dense weight so a full 70.5B ``Llama-3-70B`` model initializes in
  ~39 GiB instead of 140+ GiB.
- **Exact CPU / Aurora reference dequantization** (``dequantize_weight``,
  ``merge_to_linear``) matching ``src/qlora_kernels.cu`` bit-for-bit, plus
  compact LoRA-only adapter serialization (``lora_state_dict``,
  ``save_lora_adapters``, ``load_lora_adapters``).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

QLORA_FORMAT_NF4: int = 0
QLORA_FORMAT_INT4: int = 1

DEFAULT_QLORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Exact Dettmers et al. / bitsandbytes NF4 quantile table matching
# `src/qlora_kernels.cu` (`kNf4_0` .. `kNf4_15`).
NF4_QUANTILES: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

_NF4_MIDPOINTS: tuple[float, ...] = tuple(
    0.5 * (NF4_QUANTILES[i] + NF4_QUANTILES[i + 1]) for i in range(15)
)

INT4_QUANTILES: tuple[float, ...] = tuple((i - 8) / 7.0 for i in range(16))

_LUT_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def parse_qlora_format(fmt: str | int) -> int:
    """Normalize a QLoRA format name or enum id to ``0`` (NF4) or ``1`` (INT4)."""
    if isinstance(fmt, int) and not isinstance(fmt, bool):
        if fmt in (QLORA_FORMAT_NF4, QLORA_FORMAT_INT4):
            return fmt
        raise ValueError(f"Unsupported QLoRA format id: {fmt} (expected 0 or 1)")
    if isinstance(fmt, str):
        low = fmt.strip().lower()
        if low == "nf4":
            return QLORA_FORMAT_NF4
        if low == "int4":
            return QLORA_FORMAT_INT4
    raise ValueError(f"Unsupported QLoRA format: {fmt!r} (expected 'nf4' or 'int4')")


def format_qlora_name(fmt: int) -> str:
    """Return canonical string name (``'nf4'`` or ``'int4'``) for format id."""
    fmt_id = parse_qlora_format(fmt)
    return "nf4" if fmt_id == QLORA_FORMAT_NF4 else "int4"


def _validate_qlora_shape(
    out_features: int,
    in_features: int,
    block_size: int,
) -> None:
    if out_features <= 0 or in_features <= 0:
        raise ValueError(
            f"QloraLinear requires positive dimensions, got ({out_features}, {in_features})"
        )
    if block_size not in (64, 128):
        raise ValueError(f"QLoRA block_size must be 64 or 128, got {block_size}")
    if in_features % 2 != 0:
        raise ValueError(
            f"QloraLinear requires even in_features, got in_features={in_features}"
        )
    if (out_features * in_features) % block_size != 0:
        raise ValueError(
            f"QloraLinear requires (out_features * in_features) % block_size == 0, "
            f"got ({out_features} * {in_features}) % {block_size} != 0"
        )


def _get_torch_aurora_op(name: str):
    ta = sys.modules.get("torch_aurora")
    if ta is not None and hasattr(ta, name):
        return getattr(ta, name)
    ta_ns = getattr(torch, "aurora", None)
    if ta_ns is not None and hasattr(ta_ns, name):
        return getattr(ta_ns, name)
    ops_ns = getattr(getattr(torch, "ops", None), "torch_aurora", None)
    if ops_ns is not None and hasattr(ops_ns, name):
        return getattr(ops_ns, name)
    return None


def _get_lut_tensor(fmt_id: int, device: torch.device) -> torch.Tensor:
    key = (fmt_id, str(device))
    lut = _LUT_CACHE.get(key)
    if lut is None or lut.device != device:
        table = NF4_QUANTILES if fmt_id == QLORA_FORMAT_NF4 else INT4_QUANTILES
        lut = torch.tensor(table, dtype=torch.float32, device=device)
        _LUT_CACHE[key] = lut
    return lut


def _quantize_reference(
    weight: torch.Tensor,
    block_size: int,
    fmt_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch NF4 / INT4 blockwise quantizer matching ``qlora_kernels.cu``."""
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    w = weight.detach().to(torch.float32).contiguous().reshape(-1, block_size)
    scales = w.abs().amax(dim=1)
    inv = torch.where(
        scales > 0.0,
        1.0 / scales.clamp_min(1e-30),
        torch.zeros_like(scales),
    )
    norm = w * inv.unsqueeze(1)

    if fmt_id == QLORA_FORMAT_NF4:
        mids = torch.tensor(_NF4_MIDPOINTS, dtype=torch.float32, device=w.device)
        # Strict `>` matches `quantizeNF4` binary search in `src/qlora_kernels.cu`.
        q = (norm.unsqueeze(-1) > mids).sum(dim=-1).to(torch.int32)
    else:
        clamped = norm.clamp(-1.0, 1.0)
        q = torch.round(clamped * 7.0).clamp(-7.0, 7.0).to(torch.int32) + 8

    q_pairs = q.reshape(-1, 2)
    packed = (q_pairs[:, 0] + q_pairs[:, 1] * 16).to(torch.uint8)
    packed = packed.reshape(rows, cols // 2).contiguous()
    if cols % block_size == 0:
        scales = scales.reshape(rows, cols // block_size).contiguous()
    else:
        scales = scales.reshape(-1).contiguous()
    return packed, scales


def _quantize_weight(
    weight: torch.Tensor,
    block_size: int,
    fmt_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.dim() != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    _validate_qlora_shape(rows, cols, block_size)

    if weight.device.type == "aurora":
        quant_fn = _get_torch_aurora_op("qlora_quantize")
        if quant_fn is not None:
            packed, scales = quant_fn(weight.contiguous(), int(block_size), int(fmt_id))
            packed = packed.reshape(rows, cols // 2).contiguous()
            if cols % block_size == 0:
                scales = scales.reshape(rows, cols // block_size).contiguous()
            else:
                scales = scales.reshape(-1).contiguous()
            return packed, scales

    return _quantize_reference(weight, block_size, fmt_id)


def _dequantize_weight(
    weight_packed: torch.Tensor,
    weight_scales: torch.Tensor,
    out_features: int,
    in_features: int,
    block_size: int,
    fmt_id: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed 4-bit NF4/INT4 weights to ``[out_features, in_features]``.

    Uses only ops natively registered on ``device="aurora"`` (no bitwise right
    shift) so it executes on GPU with zero CPU fallbacks as well as on CPU.
    """
    lut = _get_lut_tensor(fmt_id, weight_packed.device)
    p_i32 = weight_packed.reshape(-1).to(torch.int32)
    lo = torch.bitwise_and(p_i32, 15)
    # Exact for every uint8 byte in 0..255: (p - lo) is an exact multiple of 16,
    # and 0.0625 == 2**-4 is exact in IEEE-754 float32.
    hi = ((p_i32.to(torch.float32) - lo.to(torch.float32)) * 0.0625).to(torch.int32)
    indices = torch.stack((lo, hi), dim=-1).reshape(-1).to(torch.long)
    vals = torch.index_select(lut, 0, indices)
    vals = vals.reshape(-1, block_size) * weight_scales.reshape(-1, 1)
    return vals.reshape(out_features, in_features).to(dtype).contiguous()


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
    fn = _get_torch_aurora_op("empty_cache")
    if callable(fn):
        fn()


class QloraLinear(nn.Module):
    """Drop-in 4-bit NF4/INT4 quantized linear layer with trainable LoRA adapters.

    Frozen base weights are stored as registered buffers:
    - ``weight_packed``: ``uint8`` of shape ``[out_features, in_features // 2]``
    - ``weight_scales``: ``float32`` of shape ``[out_features, in_features // block_size]``
      (or 1D ``[out_features * in_features // block_size]`` if ``in_features % block_size != 0``)
    - ``bias``: optional frozen tensor of shape ``[out_features]`` in ``compute_dtype``

    When ``r > 0``, trainable LoRA parameters ``lora_A`` (``[r, in_features]``,
    Kaiming uniform init) and ``lora_B`` (``[out_features, r]``, zero init) are
    kept in ``lora_dtype`` (default FP32 master weights) and applied with
    ``scaling = lora_alpha / r`` and optional ``lora_dropout``.

    When ``r == 0``, acts as a frozen 4-bit quantized linear projection without
    adapter parameters.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        weight_packed: torch.Tensor | None = None,
        weight_scales: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        block_size: int = 64,
        fmt: str | int = "nf4",
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = None,
        lora_seed: int | None = None,
    ) -> None:
        super().__init__()
        _validate_qlora_shape(out_features, in_features, block_size)
        if r < 0:
            raise ValueError(f"LoRA rank r must be >= 0, got {r}")
        if not 0.0 <= float(lora_dropout) < 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = (float(lora_alpha) / float(r)) if r > 0 else 0.0
        self.lora_dropout_p = float(lora_dropout)
        self.block_size = int(block_size)
        self.qlora_format = parse_qlora_format(fmt)
        self.qlora_format_name = format_qlora_name(self.qlora_format)
        self.compute_dtype = compute_dtype
        self.lora_dtype = lora_dtype

        expected_packed_shape = (self.out_features, self.in_features // 2)
        if self.in_features % self.block_size == 0:
            expected_scales_shape: tuple[int, ...] = (
                self.out_features,
                self.in_features // self.block_size,
            )
        else:
            expected_scales_shape = (
                (self.out_features * self.in_features) // self.block_size,
            )

        if weight_packed is not None:
            if weight_scales is None:
                raise ValueError("weight_scales must be provided with weight_packed")
            if weight_packed.dtype != torch.uint8:
                raise ValueError(f"weight_packed must be uint8, got {weight_packed.dtype}")
            if weight_scales.dtype != torch.float32:
                raise ValueError(
                    f"weight_scales must be float32, got {weight_scales.dtype}"
                )
            if weight_packed.numel() != self.out_features * (self.in_features // 2):
                raise ValueError(
                    f"weight_packed numel mismatch: expected "
                    f"{self.out_features * (self.in_features // 2)}, got {weight_packed.numel()}"
                )
            if weight_scales.numel() != (self.out_features * self.in_features) // self.block_size:
                raise ValueError(
                    f"weight_scales numel mismatch: expected "
                    f"{(self.out_features * self.in_features) // self.block_size}, "
                    f"got {weight_scales.numel()}"
                )
            target_device = (
                torch.device(device) if device is not None else weight_packed.device
            )
            packed_buf = weight_packed.detach().to(device=target_device).reshape(
                expected_packed_shape
            ).contiguous()
            scales_buf = weight_scales.detach().to(device=target_device).reshape(
                expected_scales_shape
            ).contiguous()
        else:
            target_device = torch.device(device) if device is not None else torch.device("cpu")
            packed_buf = torch.zeros(
                expected_packed_shape, dtype=torch.uint8, device=target_device
            )
            scales_buf = torch.zeros(
                expected_scales_shape, dtype=torch.float32, device=target_device
            )

        self.register_buffer("weight_packed", packed_buf)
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

        self.lora_dropout: nn.Module = (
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
        # Equivalent to `nn.init.kaiming_uniform_(lora_A, a=math.sqrt(5))`:
        # fan_in = in_features, gain = sqrt(2 / (1 + 5)) = 1/sqrt(3),
        # bound = sqrt(3) * gain / sqrt(fan_in) = 1 / sqrt(in_features).
        bound = 1.0 / math.sqrt(float(self.in_features))
        gen = _make_generator(self.lora_A.device, seed)
        if gen is not None:
            self.lora_A.uniform_(-bound, bound, generator=gen)
        else:
            self.lora_A.uniform_(-bound, bound)
        self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"QloraLinear expected input last dim {self.in_features}, "
                f"got shape {tuple(x.shape)}"
            )

        qlora_linear_fn = (
            _get_torch_aurora_op("qlora_linear") if x.device.type == "aurora" else None
        )

        if qlora_linear_fn is not None:
            if _is_aurora_autocast_enabled():
                compute_dt = _get_aurora_autocast_dtype(self.compute_dtype)
            elif self.compute_dtype is not None:
                compute_dt = self.compute_dtype
            else:
                compute_dt = x.dtype

            x_c = x if x.dtype == compute_dt else x.to(compute_dt)
            # `QloraLinearFn` in `torch_aurora/csrc/ops.cpp` natively handles
            # 2D, 3D [B, S, K], and arbitrary ND [..., K] inputs without extra
            # reshapes by computing `tokens = xc.numel() / in_features`.
            base = qlora_linear_fn(
                x_c,
                self.weight_packed,
                self.weight_scales,
                self.bias,
                self.out_features,
                self.in_features,
                self.block_size,
                self.qlora_format,
            )
        else:
            if x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
                compute_dt = torch.get_autocast_dtype("cpu")
            elif self.compute_dtype is not None:
                compute_dt = self.compute_dtype
            else:
                compute_dt = x.dtype
            x_c = x if x.dtype == compute_dt else x.to(compute_dt)
            w_deq = self.dequantize_weight(dtype=compute_dt)
            bias_c = (
                None
                if self.bias is None
                else (self.bias if self.bias.dtype == compute_dt else self.bias.to(compute_dt))
            )
            base = F.linear(x_c, w_deq, bias_c)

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
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        block_size: int = 64,
        fmt: str | int = "nf4",
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = "aurora",
        lora_seed: int | None = None,
    ) -> "QloraLinear":
        """Quantize an existing ``nn.Linear`` into a ``QloraLinear`` and drop dense weight."""
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}")
        if linear.weight.is_meta:
            raise ValueError(
                "Cannot quantize a meta-device nn.Linear with from_linear(); "
                "use QloraLinear.from_empty() or quantize_model_qlora(..., from_meta_init=True)."
            )

        target_device = (
            torch.device(device) if device is not None else linear.weight.device
        )
        fmt_id = parse_qlora_format(fmt)

        w_dev = linear.weight.detach().to(
            device=target_device, dtype=compute_dtype
        ).contiguous()
        packed, scales = _quantize_weight(w_dev, block_size, fmt_id)
        del w_dev

        bias_dev: torch.Tensor | None = None
        if linear.bias is not None:
            bias_dev = (
                linear.bias.detach()
                .to(device=target_device, dtype=compute_dtype)
                .clone()
                .contiguous()
            )

        return cls(
            linear.in_features,
            linear.out_features,
            weight_packed=packed,
            weight_scales=scales,
            bias=bias_dev,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            block_size=block_size,
            fmt=fmt_id,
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
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        block_size: int = 64,
        fmt: str | int = "nf4",
        compute_dtype: torch.dtype = torch.bfloat16,
        lora_dtype: torch.dtype = torch.float32,
        device: str | torch.device = "aurora",
        std: float = 0.02,
        seed: int | None = None,
    ) -> "QloraLinear":
        """Materialize one random weight directly on ``device``, quantize, and free dense tensor.

        Allows initializing a 70.5B-parameter model in ~39 GiB VRAM without ever
        allocating 140+ GiB of dense host or device weights.
        """
        _validate_qlora_shape(out_features, in_features, block_size)
        target_device = torch.device(device)
        fmt_id = parse_qlora_format(fmt)

        gen = _make_generator(target_device, seed)
        w_tmp = torch.empty(
            (out_features, in_features), dtype=compute_dtype, device=target_device
        )
        if gen is not None:
            w_tmp.normal_(0.0, float(std), generator=gen)
        else:
            w_tmp.normal_(0.0, float(std))

        packed, scales = _quantize_weight(w_tmp, block_size, fmt_id)
        del w_tmp

        bias_dev: torch.Tensor | None = None
        if bias:
            bias_dev = torch.zeros(
                out_features, dtype=compute_dtype, device=target_device
            )

        lora_seed = None if seed is None else (int(seed) + 1_000_003)
        return cls(
            in_features,
            out_features,
            weight_packed=packed,
            weight_scales=scales,
            bias=bias_dev,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            block_size=block_size,
            fmt=fmt_id,
            compute_dtype=compute_dtype,
            lora_dtype=lora_dtype,
            device=target_device,
            lora_seed=lora_seed,
        )

    @torch.no_grad()
    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Dequantize the frozen 4-bit base weight to ``[out_features, in_features]``."""
        out_dtype = self.compute_dtype if dtype is None else dtype
        return _dequantize_weight(
            self.weight_packed,
            self.weight_scales,
            self.out_features,
            self.in_features,
            self.block_size,
            self.qlora_format,
            out_dtype,
        )

    @torch.no_grad()
    def merge_to_linear(self, dtype: torch.dtype | None = None) -> nn.Linear:
        """Dequantize base weight, merge ``scaling * lora_B @ lora_A``, return ``nn.Linear``."""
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
            device=self.weight_packed.device,
            dtype=out_dtype,
        )
        linear.weight.copy_(w.to(out_dtype))
        if self.bias is not None and linear.bias is not None:
            linear.bias.copy_(self.bias.to(out_dtype))
        return linear

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        """Return trainable LoRA adapter tensors for this layer."""
        if self.r <= 0 or self.lora_A is None or self.lora_B is None:
            return {}
        return {
            "lora_A": self.lora_A.detach(),
            "lora_B": self.lora_B.detach(),
        }

    def quantized_weight_bytes(self) -> int:
        """Return bytes occupied by the quantized base weight buffers."""
        total = (
            self.weight_packed.numel() * self.weight_packed.element_size()
            + self.weight_scales.numel() * self.weight_scales.element_size()
        )
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def dense_weight_bytes(self, dtype: torch.dtype | None = None) -> int:
        """Return bytes the unquantized base weight would occupy in ``dtype``."""
        dt = self.compute_dtype if dtype is None else dtype
        elem_size = torch.empty((), dtype=dt).element_size()
        total = self.out_features * self.in_features * elem_size
        if self.bias is not None:
            total += self.out_features * elem_size
        return int(total)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}, lora_alpha={self.lora_alpha}, "
            f"block_size={self.block_size}, fmt={self.qlora_format_name!r}, "
            f"compute_dtype={self.compute_dtype}"
        )


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract ONLY the trainable LoRA adapter weights from a QLoRA model."""
    state: dict[str, torch.Tensor] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, QloraLinear) and mod.r > 0:
            prefix = f"{mod_name}." if mod_name else ""
            if mod.lora_A is not None:
                state[f"{prefix}lora_A"] = mod.lora_A.detach()
            if mod.lora_B is not None:
                state[f"{prefix}lora_B"] = mod.lora_B.detach()
    return state


@torch.no_grad()
def load_lora_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load a LoRA adapter state dict into a QLoRA model in-place.

    Returns ``(missing_keys, unexpected_keys)``.
    """
    expected: dict[str, nn.Parameter] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, QloraLinear) and mod.r > 0:
            prefix = f"{mod_name}." if mod_name else ""
            if mod.lora_A is not None:
                expected[f"{prefix}lora_A"] = mod.lora_A
            if mod.lora_B is not None:
                expected[f"{prefix}lora_B"] = mod.lora_B

    missing = [k for k in expected if k not in state_dict]
    unexpected = [k for k in state_dict if k not in expected]
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"LoRA state dict mismatch: missing={missing[:5]} ({len(missing)}), "
            f"unexpected={unexpected[:5]} ({len(unexpected)})"
        )

    for key, param in expected.items():
        if key not in state_dict:
            continue
        src = state_dict[key]
        if tuple(src.shape) != tuple(param.shape):
            raise RuntimeError(
                f"Shape mismatch for {key}: expected {tuple(param.shape)}, "
                f"got {tuple(src.shape)}"
            )
        param.copy_(src.to(device=param.device, dtype=param.dtype))

    return missing, unexpected


def save_lora_adapters(
    model: nn.Module,
    path: str | os.PathLike[str],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save ONLY the trainable LoRA adapter weights via ``safetensors`` or ``torch.save``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = lora_state_dict(model)
    cpu_state = {k: v.detach().to("cpu").contiguous() for k, v in raw.items()}

    if out_path.suffix.lower() in (".pt", ".pth", ".bin"):
        torch.save(cpu_state, out_path)
    else:
        try:
            from safetensors.torch import save_file
        except ImportError:
            torch.save(cpu_state, out_path)
        else:
            save_file(cpu_state, str(out_path), metadata=metadata)
    return out_path


def load_lora_adapters(
    model: nn.Module,
    path: str | os.PathLike[str],
    *,
    strict: bool = True,
) -> dict[str, torch.Tensor]:
    """Load saved LoRA adapter weights from ``safetensors`` or ``torch.load`` into ``model``."""
    in_path = Path(path)
    if in_path.suffix.lower() in (".pt", ".pth", ".bin"):
        loaded = torch.load(in_path, map_location="cpu", weights_only=True)
    else:
        try:
            from safetensors.torch import load_file
        except ImportError:
            loaded = torch.load(in_path, map_location="cpu", weights_only=True)
        else:
            loaded = load_file(str(in_path), device="cpu")
    load_lora_state_dict(model, loaded, strict=strict)
    return loaded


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
        # Run small [head_dim // 2] frequency math on CPU, then move to device
        # in FP32 so it works identically across transformers 4.x and 5.x.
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
    skip_weight: bool = False,
) -> None:
    """Materialize direct meta parameters and buffers of a non-quantized module."""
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
        mod._parameters[pname] = nn.Parameter(data, requires_grad=False)

    non_persistent = getattr(mod, "_non_persistent_buffers_set", set())
    for bname, buf in list(mod._buffers.items()):
        if buf is None or not buf.is_meta:
            continue
        data = torch.zeros(buf.shape, dtype=buf.dtype, device=target_device)
        mod.register_buffer(bname, data, persistent=(bname not in non_persistent))


@torch.no_grad()
def _quantize_model_qlora_impl(
    model: nn.Module,
    *,
    target_modules: Sequence[str] = DEFAULT_QLORA_TARGET_MODULES,
    r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    block_size: int = 64,
    fmt: str | int = "nf4",
    compute_dtype: torch.dtype = torch.bfloat16,
    lora_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "aurora",
    from_meta_init: bool = False,
    init_std: float = 0.02,
    seed: int | None = None,
    freeze_base: bool = True,
    release_temp_cache: bool = True,
) -> tuple[nn.Module, list[tuple[nn.Module, str, QloraLinear]]]:
    target_device = torch.device(device)
    target_set = set(target_modules)
    fmt_id = parse_qlora_format(fmt)

    has_meta = from_meta_init or any(p.is_meta for p in model.parameters()) or any(
        b.is_meta for b in model.buffers()
    )
    tie_embeddings = bool(
        getattr(getattr(model, "config", None), "tie_word_embeddings", False)
    )

    replaced: list[tuple[nn.Module, str, QloraLinear]] = []
    seed_cursor = 0 if seed is None else int(seed)

    def _next_seed() -> int | None:
        nonlocal seed_cursor
        if seed is None:
            return None
        val = seed_cursor
        seed_cursor += 1
        return val

    # Walk the module tree depth-first so each target nn.Linear is quantized and
    # its dense weight is immediately freed before visiting the next layer.
    def _walk(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent._modules.items()):
            if child is None:
                continue
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if (
                type(child) is nn.Linear
                and _matches_target(full_name, child_name, target_set)
                and child.in_features % block_size == 0
                and child.in_features % 2 == 0
            ):
                if child.weight.is_meta:
                    qmod = QloraLinear.from_empty(
                        child.in_features,
                        child.out_features,
                        bias=(child.bias is not None),
                        r=r,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                        block_size=block_size,
                        fmt=fmt_id,
                        compute_dtype=compute_dtype,
                        lora_dtype=lora_dtype,
                        device=target_device,
                        std=init_std,
                        seed=_next_seed(),
                    )
                else:
                    qmod = QloraLinear.from_linear(
                        child,
                        r=r,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                        block_size=block_size,
                        fmt=fmt_id,
                        compute_dtype=compute_dtype,
                        lora_dtype=lora_dtype,
                        device=target_device,
                        lora_seed=_next_seed(),
                    )
                    # Immediately drop references to the dense weight & bias so
                    # peak memory stays bounded to a single layer's slab.
                    child._parameters.clear()
                setattr(parent, child_name, qmod)
                replaced.append((parent, child_name, qmod))
                continue

            if isinstance(child, QloraLinear):
                continue

            if has_meta:
                skip_w = tie_embeddings and child_name == "lm_head"
                _materialize_meta_module(
                    child,
                    target_device,
                    compute_dtype,
                    init_std,
                    _next_seed(),
                    skip_weight=skip_w,
                )
            else:
                # Move non-quantized direct parameters & buffers to target_device.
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
            model, target_device, compute_dtype, init_std, _next_seed()
        )
    _walk(model, "")

    if tie_embeddings and hasattr(model, "tie_weights"):
        model.tie_weights()

    if has_meta:
        meta_params = [n for n, p in model.named_parameters() if p.is_meta]
        meta_bufs = [n for n, b in model.named_buffers() if b.is_meta]
        if meta_params or meta_bufs:
            raise RuntimeError(
                f"Unmaterialized meta tensors remain after QLoRA init: "
                f"params={meta_params[:5]}, buffers={meta_bufs[:5]}"
            )

    if freeze_base:
        lora_param_ids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, QloraLinear) and mod.r > 0:
                if mod.lora_A is not None:
                    mod.lora_A.requires_grad_(True)
                    lora_param_ids.add(id(mod.lora_A))
                if mod.lora_B is not None:
                    mod.lora_B.requires_grad_(True)
                    lora_param_ids.add(id(mod.lora_B))
        for p in model.parameters():
            if id(p) not in lora_param_ids:
                p.requires_grad_(False)

    if release_temp_cache and target_device.type == "aurora":
        _aurora_empty_cache()

    return model, replaced


def quantize_model_qlora(
    model: nn.Module,
    *,
    target_modules: Sequence[str] = DEFAULT_QLORA_TARGET_MODULES,
    r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    block_size: int = 64,
    fmt: str | int = "nf4",
    compute_dtype: torch.dtype = torch.bfloat16,
    lora_dtype: torch.dtype = torch.float32,
    device: str | torch.device = "aurora",
    from_meta_init: bool = False,
    init_std: float = 0.02,
    seed: int | None = None,
    freeze_base: bool = True,
    release_temp_cache: bool = True,
) -> nn.Module:
    """Replace matching ``nn.Linear`` layers in ``model`` with 4-bit :class:`QloraLinear`.

    Supports both:
    - **Existing models** (on CPU or ``device="aurora"``): quantizes each layer
      one-by-one onto ``device`` and immediately frees the dense weight tensor.
    - **Meta-initialized models** (``with torch.device("meta"): model = ...`` or
      ``from_meta_init=True``): streams layer-by-layer random initialization and
      immediate 4-bit quantization on ``device`` so even a 70.5B Llama-3-70B
      model peaks at ~39 GiB instead of 140+ GiB.

    All non-LoRA parameters are frozen (``requires_grad_(False)``) by default,
    leaving only ``QloraLinear.lora_A`` and ``QloraLinear.lora_B`` trainable.
    """
    model, _ = _quantize_model_qlora_impl(
        model,
        target_modules=target_modules,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        block_size=block_size,
        fmt=fmt,
        compute_dtype=compute_dtype,
        lora_dtype=lora_dtype,
        device=device,
        from_meta_init=from_meta_init,
        init_std=init_std,
        seed=seed,
        freeze_base=freeze_base,
        release_temp_cache=release_temp_cache,
    )
    return model
