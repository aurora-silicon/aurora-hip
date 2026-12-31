"""Apple Neural Engine (ANE) modules & Vulkan interop helpers for ``torch_aurora``.

Wraps ``libaurora_ane`` (powered by Aurora Lily's pure-Rust H16/H17 HWX compiler
and Linux ``accel/ane`` ABI v3 DMA-BUF + SYNC_FILE runtime) and ``aurora_hip``'s
external interop capability introspection.

When ``libaurora_ane`` or ``/dev/accel/accel*`` is unavailable, every module
transparently falls back to standard GPU ``F.linear`` execution so model code
stays portable across M4 (H16), M5 (H17), M1–M3, and AMD RADV systems.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _C

DEFAULT_ANE_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_FP_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_VALID_QUANTS = ("fp16", "int8", "int4")
_VALID_SPLIT_POLICIES = ("auto", "full_ane", "gpu_only", "explicit")


def _require_ane_binding(name: str):
    fn = getattr(_C, name, None)
    if fn is None:
        raise RuntimeError(
            f"torch_aurora was built without libaurora_ane (missing _C.{name})"
        )
    return fn


def interop_caps() -> dict[str, Any]:
    """Return Vulkan DMA-BUF, SYNC_FILE, host-memory, and CoopMat capability flags."""
    fn = getattr(_C, "interop_caps", None)
    if fn is None:
        return {}
    return dict(fn())


def ane_available() -> bool:
    """Return ``True`` if ``libaurora_ane`` is linked and an ANE device is usable."""
    fn = getattr(_C, "ane_available", None)
    return bool(fn()) if fn is not None else False


def ane_device_info() -> dict[str, Any]:
    """Return ANE device metadata and ABI v3 capability flags."""
    fn = getattr(_C, "ane_device_info", None)
    if fn is None:
        return {
            "available": False,
            "compiled_with_lily_ane": False,
            "device_path": "",
            "abi_version": 0,
            "chip_family": 0,
            "tile_count": 0,
            "supports_dma_buf_sync": False,
            "supports_external_surfaces": False,
            "drops_replay_snapshot": False,
        }
    return dict(fn())


def ane_default_channel_share(
    chip_family: int = 17, has_gpu_matrix_units: bool = True
) -> float:
    """Return the analytical default ANE channel split share for ``chip_family``."""
    return float(
        _require_ane_binding("ane_default_channel_share")(
            int(chip_family), bool(has_gpu_matrix_units)
        )
    )


def ane_default_token_share(
    chip_family: int = 17, has_gpu_matrix_units: bool = True
) -> float:
    """Return the analytical default ANE token split share for ``chip_family``."""
    return float(
        _require_ane_binding("ane_default_token_share")(
            int(chip_family), bool(has_gpu_matrix_units)
        )
    )


def ane_solve_two_point_split(
    gpu_only_ns: float,
    low_point: dict[str, float],
    high_point: dict[str, float],
    min_gain: float = 0.02,
) -> dict[str, Any]:
    """Solve the two-point GPU+ANE memory-contention split model."""
    return dict(
        _require_ane_binding("ane_solve_two_point_split")(
            float(gpu_only_ns), low_point, high_point, float(min_gain)
        )
    )


def ane_pack_surface(
    src: torch.Tensor,
    dst: torch.Tensor | None = None,
    row_stride_bytes: int = 0,
) -> torch.Tensor:
    """Pack row-major ``[M, C]`` activations into an ANE ``[1, C, 1, chunkM]`` FP16 surface."""
    return _require_ane_binding("ane_pack_surface")(
        src.contiguous(), dst, int(row_stride_bytes)
    )


def ane_unpack_surface(
    src: torch.Tensor,
    dst: torch.Tensor | None = None,
    m: int = 0,
    channels: int = 0,
    row_stride_bytes: int = 0,
    accumulate: bool = False,
) -> torch.Tensor:
    """Unpack an ANE ``[1, C, 1, chunkM]`` FP16 surface into row-major ``[M, C]`` output."""
    return _require_ane_binding("ane_unpack_surface")(
        src.contiguous(), dst, int(m), int(channels), int(row_stride_bytes), bool(accumulate)
    )


def _parse_quant(quant: str) -> str:
    q = quant.strip().lower()
    if q not in _VALID_QUANTS:
        raise ValueError(f"Unsupported ANE quant {quant!r}; expected one of {_VALID_QUANTS}")
    return q


def _parse_split(split: str | float) -> tuple[str, float]:
    if isinstance(split, (int, float)) and not isinstance(split, bool):
        share = float(split)
        if not (0.0 <= share <= 1.0):
            raise ValueError(f"Explicit ANE share must be in [0, 1], got {share}")
        return ("explicit", share)
    p = str(split).strip().lower()
    if p == "ane":
        p = "full_ane"
    elif p == "gpu":
        p = "gpu_only"
    if p not in _VALID_SPLIT_POLICIES:
        raise ValueError(
            f"Unsupported ANE split {split!r}; expected one of {_VALID_SPLIT_POLICIES} or float"
        )
    return (p, 0.0)


def ane_clear_calibration_cache() -> None:
    """Clear all cached live two-point GPU+ANE split calibration decisions."""
    fn = getattr(_C, "ane_clear_calibration_cache", None)
    if fn is not None:
        fn()


class AneSharedSurface:
    """Reusable external ANE surface shared across compiled ANE programs.

    Callers must not execute two programs bound to the same surface
    concurrently. Programs holding a reference to this surface keep it alive
    automatically until destroyed.
    """

    def __init__(self, size_bytes: int) -> None:
        size = int(size_bytes)
        if size <= 0:
            raise ValueError(f"AneSharedSurface size_bytes must be positive, got {size}")
        if not ane_available():
            raise RuntimeError("ANE device is not available for AneSharedSurface allocation")
        cls = _require_ane_binding("AneSharedSurface")
        self._handle = cls(size)

    @property
    def size_bytes(self) -> int:
        return int(self._handle.size_bytes)

    @property
    def handle(self) -> Any:
        return self._handle


def _effective_compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.device.type == "aurora":
        is_ac = getattr(torch, "is_autocast_enabled", None)
        if callable(is_ac):
            try:
                if is_ac("aurora"):
                    return torch.get_autocast_dtype("aurora")
            except TypeError:
                pass
    return x.dtype


def _try_compile_linear(
    chunk_m: int,
    weight_cpu: torch.Tensor,
    bias_cpu: torch.Tensor | None,
    quant: str,
    shared_input: AneSharedSurface | None = None,
    shared_output: AneSharedSurface | None = None,
):
    if not ane_available() or not hasattr(_C, "AneLinear"):
        return None
    try:
        if shared_input is not None or shared_output is not None:
            return _C.AneLinear(
                int(chunk_m),
                weight_cpu,
                bias_cpu,
                quant,
                shared_input._handle if shared_input is not None else None,
                shared_output._handle if shared_output is not None else None,
            )
        return _C.AneLinear(int(chunk_m), weight_cpu, bias_cpu, quant)
    except RuntimeError:
        return None


def _try_compile_multi_linear(
    chunk_m: int,
    in_features: int,
    weights_cpu: Sequence[torch.Tensor],
    biases_cpu: Sequence[torch.Tensor | None] | None,
    shared_input: AneSharedSurface | None = None,
    shared_outputs: Sequence[AneSharedSurface | None] | None = None,
):
    if not ane_available() or not hasattr(_C, "AneMultiLinear"):
        return None
    try:
        in_h = shared_input._handle if shared_input is not None else None
        out_hs = (
            [s._handle if s is not None else None for s in shared_outputs]
            if shared_outputs is not None
            else None
        )
        return _C.AneMultiLinear(
            int(chunk_m),
            int(in_features),
            list(weights_cpu),
            list(biases_cpu) if biases_cpu is not None else None,
            in_h,
            out_hs,
        )
    except RuntimeError:
        return None


def _try_compile_frozen(
    chunk_m: int,
    weight_cpu: torch.Tensor,
    bias_cpu: torch.Tensor | None,
    quant: str,
    compile_backward_transpose: bool,
    min_ane_tokens: int,
):
    if not ane_available() or not hasattr(_C, "AneFrozenLinear"):
        return None
    try:
        return _C.AneFrozenLinear(
            int(chunk_m),
            weight_cpu,
            bias_cpu,
            quant,
            bool(compile_backward_transpose),
            int(min_ane_tokens),
        )
    except RuntimeError:
        return None


def _try_compile_subgraph(
    kind: str,
    chunk_m: int,
    weights_cpu: Sequence[torch.Tensor],
    quant: str,
):
    if not ane_available() or not hasattr(_C, "AneSubgraph"):
        return None
    try:
        factory = getattr(_C.AneSubgraph, kind)
        return factory(int(chunk_m), *weights_cpu, quant)
    except RuntimeError:
        return None


class AneLinear(nn.Module):
    """Frozen linear projection accelerated on ANE with transparent GPU fallback."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        quant: str = "int8",
        split: str | float = "auto",
        chunk_m: int = 512,
        min_tokens: int = 32,
        keep_gpu_weight: bool = True,
        compile_now: bool = True,
        shared_input: AneSharedSurface | None = None,
        shared_output: AneSharedSurface | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.quant = _parse_quant(quant)
        self.split_policy, self.explicit_ane_share = _parse_split(split)
        self.chunk_m = int(chunk_m)
        self.min_tokens = int(min_tokens)
        self.keep_gpu_weight = bool(keep_gpu_weight)
        self._shared_input = shared_input
        self._shared_output = shared_output
        self._handle = None

        w_detach = weight.detach()
        b_detach = bias.detach() if bias is not None else None
        if compile_now:
            w_cpu = w_detach.to(device="cpu").contiguous()
            b_cpu = b_detach.to(device="cpu").contiguous() if b_detach is not None else None
            self._handle = _try_compile_linear(
                self.chunk_m,
                w_cpu,
                b_cpu,
                self.quant,
                shared_input=shared_input,
                shared_output=shared_output,
            )

        if keep_gpu_weight or self._handle is None:
            self.register_buffer("weight", w_detach.clone())
            self.register_buffer("bias", b_detach.clone() if b_detach is not None else None)
        else:
            self.register_buffer("weight", None)
            self.register_buffer("bias", None)

    @property
    def uses_ane(self) -> bool:
        return self._handle is not None

    @property
    def resident_bytes(self) -> int:
        return int(self._handle.resident_bytes) if self._handle is not None else 0

    def cached_split_decision(
        self, m: int, dtype: torch.dtype | None = None
    ) -> dict[str, Any] | None:
        """Return the cached live 2-point split decision for ``(m, dtype)``, or ``None``."""
        if self._handle is None:
            return None
        fn = getattr(self._handle, "cached_split_decision", None)
        if fn is None:
            return None
        res = fn(int(m), dtype)
        return dict(res) if res is not None else None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        quant: str = "int8",
        split: str | float = "auto",
        chunk_m: int = 512,
        min_tokens: int = 32,
        keep_gpu_weight: bool = True,
        shared_input: AneSharedSurface | None = None,
        shared_output: AneSharedSurface | None = None,
    ) -> "AneLinear":
        return cls(
            linear.in_features,
            linear.out_features,
            linear.weight,
            linear.bias,
            quant=quant,
            split=split,
            chunk_m=chunk_m,
            min_tokens=min_tokens,
            keep_gpu_weight=keep_gpu_weight,
            shared_input=shared_input,
            shared_output=shared_output,
        )

    def to_linear(self) -> nn.Linear:
        if self.weight is None:
            raise RuntimeError(
                "Cannot convert AneLinear back to nn.Linear when keep_gpu_weight=False"
            )
        has_bias = self.bias is not None
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            lin.weight.copy_(self.weight)
            if has_bias:
                lin.bias.copy_(self.bias)
        return lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"AneLinear expected input with >=1 dims and last dim {self.in_features}, "
                f"got shape {tuple(x.shape)}"
            )
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        tokens = x2d.shape[0]
        compute_dtype = _effective_compute_dtype(x2d)
        use_ane = (
            self._handle is not None
            and x2d.device.type == "aurora"
            and compute_dtype in _FP_DTYPES
            and tokens > 0
            and (tokens >= self.min_tokens or self.weight is None)
        )
        if not use_ane:
            if self.weight is None:
                raise RuntimeError(
                    "AneLinear requires keep_gpu_weight=True for CPU/non-ANE fallback"
                )
            x_in = (
                x.to(compute_dtype)
                if (compute_dtype != x.dtype and compute_dtype in _FP_DTYPES)
                else x
            )
            w = self.weight.to(x_in.dtype) if self.weight.dtype != x_in.dtype else self.weight
            b = (
                self.bias.to(x_in.dtype)
                if (self.bias is not None and self.bias.dtype != x_in.dtype)
                else self.bias
            )
            return F.linear(x_in, w, b)

        x_in = x2d if x2d.dtype == compute_dtype else x2d.to(compute_dtype)
        gw = None
        gb = None
        if self.weight is not None and self.weight.device == x_in.device:
            gw = self.weight.to(x_in.dtype) if self.weight.dtype != x_in.dtype else self.weight
            if self.bias is not None and self.bias.device == x_in.device:
                gb = self.bias.to(x_in.dtype) if self.bias.dtype != x_in.dtype else self.bias
        out2d = self._handle.forward(
            x_in,
            gpu_weights=gw,
            gpu_bias=gb,
            out=None,
            policy=self.split_policy,
            explicit_ane_share=self.explicit_ane_share,
        )
        return out2d.reshape(*orig_shape[:-1], self.out_features)


class AneMultiLinear(nn.Module):
    """Multi-output FP16 projection sharing one input surface and one ANE kick.

    Useful for fused Q/K/V or Gate+Up projections. Falls back transparently to
    per-output ``F.linear`` when ANE is unavailable or ``tokens < min_tokens``.
    """

    def __init__(
        self,
        in_features: int,
        out_features_list: Sequence[int],
        *,
        bias: bool = False,
        chunk_m: int = 512,
        min_tokens: int = 32,
        shared_input: AneSharedSurface | None = None,
        shared_outputs: Sequence[AneSharedSurface | None] | None = None,
        weights: Sequence[torch.Tensor] | None = None,
        biases: Sequence[torch.Tensor | None] | None = None,
        compile_now: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features_list = [int(o) for o in out_features_list]
        if self.in_features <= 0:
            raise ValueError(f"in_features must be positive, got {self.in_features}")
        if not (1 <= len(self.out_features_list) <= 15):
            raise ValueError(
                f"out_features_list must have 1..15 entries, got {len(self.out_features_list)}"
            )
        for out_f in self.out_features_list:
            if out_f <= 0:
                raise ValueError(f"each out_features must be positive, got {out_f}")
        if shared_outputs is not None and len(shared_outputs) != len(self.out_features_list):
            raise ValueError(
                f"shared_outputs length ({len(shared_outputs)}) must match "
                f"out_features_list length ({len(self.out_features_list)})"
            )
        if weights is not None and len(weights) != len(self.out_features_list):
            raise ValueError(
                f"weights length ({len(weights)}) must match "
                f"out_features_list length ({len(self.out_features_list)})"
            )
        if biases is not None and len(biases) != len(self.out_features_list):
            raise ValueError(
                f"biases length ({len(biases)}) must match "
                f"out_features_list length ({len(self.out_features_list)})"
            )

        self.has_bias = bool(bias)
        self.chunk_m = int(chunk_m)
        self.min_tokens = int(min_tokens)
        self._shared_input = shared_input
        self._shared_outputs = tuple(shared_outputs) if shared_outputs is not None else None
        self._handle = None

        w_params: list[nn.Parameter] = []
        for i, out_f in enumerate(self.out_features_list):
            if weights is not None:
                w = weights[i].detach().clone()
                if tuple(w.shape) != (out_f, self.in_features):
                    raise ValueError(
                        f"weights[{i}] expected shape {(out_f, self.in_features)}, "
                        f"got {tuple(w.shape)}"
                    )
            else:
                w = torch.empty((out_f, self.in_features), dtype=torch.float32)
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            w_params.append(nn.Parameter(w))
        self.weights = nn.ParameterList(w_params)

        if self.has_bias:
            b_params: list[nn.Parameter] = []
            for i, out_f in enumerate(self.out_features_list):
                if biases is not None and biases[i] is not None:
                    b = biases[i].detach().clone()
                    if tuple(b.shape) != (out_f,):
                        raise ValueError(
                            f"biases[{i}] expected shape {(out_f,)}, got {tuple(b.shape)}"
                        )
                else:
                    b = torch.zeros((out_f,), dtype=self.weights[i].dtype)
                b_params.append(nn.Parameter(b))
            self.biases: nn.ParameterList | None = nn.ParameterList(b_params)
        else:
            self.biases = None

        if compile_now:
            self.compile()

    def compile(self) -> bool:
        """Compile (or recompile) the ANE multi-output program from current weights."""
        w_cpu = [w.detach().to(device="cpu").contiguous() for w in self.weights]
        b_cpu = (
            [b.detach().to(device="cpu").contiguous() for b in self.biases]
            if self.biases is not None
            else None
        )
        self._handle = _try_compile_multi_linear(
            self.chunk_m,
            self.in_features,
            w_cpu,
            b_cpu,
            shared_input=self._shared_input,
            shared_outputs=self._shared_outputs,
        )
        return self._handle is not None

    @property
    def uses_ane(self) -> bool:
        return self._handle is not None

    @property
    def output_count(self) -> int:
        return len(self.out_features_list)

    @property
    def resident_bytes(self) -> int:
        return int(self._handle.resident_bytes) if self._handle is not None else 0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if x.dim() < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"AneMultiLinear expected input with >=1 dims and last dim {self.in_features}, "
                f"got shape {tuple(x.shape)}"
            )
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        tokens = x2d.shape[0]
        compute_dtype = _effective_compute_dtype(x2d)
        needs_grad = torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in self.parameters())
        )
        use_ane = (
            self._handle is not None
            and not needs_grad
            and x2d.device.type == "aurora"
            and compute_dtype in _FP_DTYPES
            and tokens > 0
            and tokens >= self.min_tokens
        )
        if use_ane:
            x_in = x2d.to(compute_dtype) if x2d.dtype != compute_dtype else x2d
            if tokens <= self.chunk_m:
                self._handle.kick(x_in)
                outs = self._handle.finish(None, compute_dtype, tokens, accumulate=False)
            else:
                outs = [
                    torch.empty((tokens, out_f), device=x_in.device, dtype=compute_dtype)
                    for out_f in self.out_features_list
                ]
                for row0 in range(0, tokens, self.chunk_m):
                    row1 = min(row0 + self.chunk_m, tokens)
                    self._handle.kick(x_in[row0:row1].contiguous())
                    self._handle.finish(
                        [out[row0:row1] for out in outs],
                        compute_dtype,
                        row1 - row0,
                        accumulate=False,
                    )
            return tuple(
                o.reshape(*orig_shape[:-1], out_f)
                for o, out_f in zip(outs, self.out_features_list)
            )

        x_in = x.to(compute_dtype) if (compute_dtype != x.dtype and compute_dtype in _FP_DTYPES) else x
        results: list[torch.Tensor] = []
        for i, w_param in enumerate(self.weights):
            w = w_param.to(x_in.dtype) if w_param.dtype != x_in.dtype else w_param
            b = None
            if self.biases is not None:
                b_param = self.biases[i]
                b = b_param.to(x_in.dtype) if b_param.dtype != x_in.dtype else b_param
            results.append(F.linear(x_in, w, b))
        return tuple(results)


class _AneSubgraphMLPBase(nn.Module):
    _kind: str = ""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        gate: torch.Tensor | None,
        up: torch.Tensor,
        down: torch.Tensor,
        quant: str = "int8",
        chunk_m: int = 512,
        min_tokens: int = 32,
        keep_gpu_weights: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.quant = _parse_quant(quant)
        self.chunk_m = int(chunk_m)
        self.min_tokens = int(min_tokens)

        tensors = (gate, up, down) if gate is not None else (up, down)
        cpu_tensors = tuple(t.detach().to(device="cpu").contiguous() for t in tensors)
        self._handle = _try_compile_subgraph(self._kind, self.chunk_m, cpu_tensors, self.quant)

        if keep_gpu_weights or self._handle is None:
            self.register_buffer("gate_weight", gate.detach().clone() if gate is not None else None)
            self.register_buffer("up_weight", up.detach().clone())
            self.register_buffer("down_weight", down.detach().clone())
        else:
            self.register_buffer("gate_weight", None)
            self.register_buffer("up_weight", None)
            self.register_buffer("down_weight", None)

    @property
    def uses_ane(self) -> bool:
        return self._handle is not None

    def kick(self, x: torch.Tensor) -> None:
        if self._handle is None:
            raise RuntimeError("ANE subgraph handle is not available")
        if x.dim() < 1 or x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"{type(self).__name__}.kick expected input with >=1 dims and last dim "
                f"{self.hidden_size}, got shape {tuple(x.shape)}"
            )
        x2d = x.reshape(-1, self.hidden_size).contiguous()
        self._handle.kick(x2d)

    def finish(self, y: torch.Tensor, accumulate: bool = False) -> torch.Tensor:
        if self._handle is None:
            raise RuntimeError("ANE subgraph handle is not available")
        if y.dim() < 1 or y.shape[-1] != self.hidden_size:
            raise ValueError(
                f"{type(self).__name__}.finish expected output with >=1 dims and last dim "
                f"{self.hidden_size}, got shape {tuple(y.shape)}"
            )
        y2d = y.reshape(-1, self.hidden_size)
        if not y2d.is_contiguous():
            raise ValueError("finish() requires a contiguous output tensor")
        return self._handle.finish(y2d, accumulate=accumulate).reshape_as(y)

    def _gpu_fallback(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 1 or x.shape[-1] != self.hidden_size:
            raise ValueError(
                f"{type(self).__name__} expected input with >=1 dims and last dim "
                f"{self.hidden_size}, got shape {tuple(x.shape)}"
            )
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_size).contiguous()
        tokens = x2d.shape[0]
        use_ane = (
            self._handle is not None
            and x2d.device.type == "aurora"
            and x2d.dtype in _FP_DTYPES
            and tokens > 0
            and (tokens >= self.min_tokens or self.up_weight is None)
        )
        if not use_ane:
            return self._gpu_fallback(x)
        out2d = torch.empty(
            (tokens, self.hidden_size), device=x2d.device, dtype=x2d.dtype
        )
        self._handle.kick(x2d)
        self._handle.finish(out2d, accumulate=False)
        return out2d.reshape(*orig_shape[:-1], self.hidden_size)


class AneSwiGLU(_AneSubgraphMLPBase):
    """Fused L2-chained ANE SwiGLU MLP: ``silu(x @ W_gate^T) * (x @ W_up^T) @ W_down^T``."""

    _kind = "swiglu"

    def __init__(
        self,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        quant: str = "int8",
        chunk_m: int = 512,
        min_tokens: int = 32,
        keep_gpu_weights: bool = True,
    ) -> None:
        super().__init__(
            hidden_size=gate_weight.shape[1],
            intermediate_size=gate_weight.shape[0],
            gate=gate_weight,
            up=up_weight,
            down=down_weight,
            quant=quant,
            chunk_m=chunk_m,
            min_tokens=min_tokens,
            keep_gpu_weights=keep_gpu_weights,
        )

    def _gpu_fallback(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_weight is None or self.up_weight is None or self.down_weight is None:
            raise RuntimeError("GPU fallback weights were discarded (keep_gpu_weights=False)")
        gw = self.gate_weight.to(x.dtype) if self.gate_weight.dtype != x.dtype else self.gate_weight
        uw = self.up_weight.to(x.dtype) if self.up_weight.dtype != x.dtype else self.up_weight
        dw = self.down_weight.to(x.dtype) if self.down_weight.dtype != x.dtype else self.down_weight
        gate = F.linear(x, gw)
        up = F.linear(x, uw)
        return F.linear(F.silu(gate) * up, dw)


class AneGeGLU(_AneSubgraphMLPBase):
    """Fused L2-chained ANE GeGLU MLP: ``gelu(x @ W_gate^T) * (x @ W_up^T) @ W_down^T``."""

    _kind = "geglu"

    def __init__(
        self,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        quant: str = "int8",
        chunk_m: int = 512,
        min_tokens: int = 32,
        keep_gpu_weights: bool = True,
    ) -> None:
        super().__init__(
            hidden_size=gate_weight.shape[1],
            intermediate_size=gate_weight.shape[0],
            gate=gate_weight,
            up=up_weight,
            down=down_weight,
            quant=quant,
            chunk_m=chunk_m,
            min_tokens=min_tokens,
            keep_gpu_weights=keep_gpu_weights,
        )

    def _gpu_fallback(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_weight is None or self.up_weight is None or self.down_weight is None:
            raise RuntimeError("GPU fallback weights were discarded (keep_gpu_weights=False)")
        gw = self.gate_weight.to(x.dtype) if self.gate_weight.dtype != x.dtype else self.gate_weight
        uw = self.up_weight.to(x.dtype) if self.up_weight.dtype != x.dtype else self.up_weight
        dw = self.down_weight.to(x.dtype) if self.down_weight.dtype != x.dtype else self.down_weight
        gate = F.linear(x, gw)
        up = F.linear(x, uw)
        return F.linear(F.gelu(gate) * up, dw)


class AneGeluMLP(_AneSubgraphMLPBase):
    """Fused L2-chained ANE GELU MLP: ``gelu(x @ W_up^T) @ W_down^T``."""

    _kind = "gelu_mlp"

    def __init__(
        self,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        quant: str = "int8",
        chunk_m: int = 512,
        min_tokens: int = 32,
        keep_gpu_weights: bool = True,
    ) -> None:
        super().__init__(
            hidden_size=up_weight.shape[1],
            intermediate_size=up_weight.shape[0],
            gate=None,
            up=up_weight,
            down=down_weight,
            quant=quant,
            chunk_m=chunk_m,
            min_tokens=min_tokens,
            keep_gpu_weights=keep_gpu_weights,
        )

    def _gpu_fallback(self, x: torch.Tensor) -> torch.Tensor:
        if self.up_weight is None or self.down_weight is None:
            raise RuntimeError("GPU fallback weights were discarded (keep_gpu_weights=False)")
        uw = self.up_weight.to(x.dtype) if self.up_weight.dtype != x.dtype else self.up_weight
        dw = self.down_weight.to(x.dtype) if self.down_weight.dtype != x.dtype else self.down_weight
        return F.linear(F.gelu(F.linear(x, uw)), dw)


class _AneFrozenLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        frozen_handle: Any,
        gpu_weight: torch.Tensor | None,
        gpu_bias: torch.Tensor | None,
        split_policy: str,
        explicit_ane_share: float,
        min_tokens: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        tokens = x2d.shape[0]
        use_ane = (
            frozen_handle is not None
            and x2d.device.type == "aurora"
            and x2d.dtype in _FP_DTYPES
            and tokens > 0
            and (tokens >= min_tokens or gpu_weight is None)
        )
        ctx.frozen_handle = frozen_handle
        ctx.split_policy = split_policy
        ctx.explicit_ane_share = explicit_ane_share
        ctx.min_tokens = min_tokens
        ctx.orig_shape = orig_shape
        ctx.bias_dtype = gpu_bias.dtype if gpu_bias is not None else None
        if gpu_weight is not None:
            ctx.save_for_backward(gpu_weight)
            ctx.has_gpu_weight = True
        else:
            ctx.has_gpu_weight = False

        if use_ane:
            gw = None
            gb = None
            if gpu_weight is not None and gpu_weight.device == x2d.device:
                gw = (
                    gpu_weight.to(x2d.dtype)
                    if gpu_weight.dtype != x2d.dtype
                    else gpu_weight
                )
                if gpu_bias is not None and gpu_bias.device == x2d.device:
                    gb = (
                        gpu_bias.to(x2d.dtype)
                        if gpu_bias.dtype != x2d.dtype
                        else gpu_bias
                    )
            out2d = frozen_handle.forward(
                x2d,
                gpu_weights=gw,
                gpu_bias=gb,
                out=None,
                policy=split_policy,
                explicit_ane_share=explicit_ane_share,
            )
            return out2d.reshape(*orig_shape[:-1], frozen_handle.out_features)

        if gpu_weight is None:
            raise RuntimeError(
                "AneFrozenLoraLinear requires keep_gpu_weight=True for CPU/non-ANE fallback"
            )
        w = gpu_weight.to(x.dtype) if gpu_weight.dtype != x.dtype else gpu_weight
        b = (
            gpu_bias.to(x.dtype)
            if (gpu_bias is not None and gpu_bias.dtype != x.dtype)
            else gpu_bias
        )
        return F.linear(x, w, b)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs_x = ctx.needs_input_grad[0]
        needs_bias = ctx.needs_input_grad[3]
        if not needs_x and not needs_bias:
            return (None, None, None, None, None, None, None)

        dy2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        grad_bias = None
        if needs_bias:
            db = dy2d.sum(dim=0)
            grad_bias = db if db.dtype == ctx.bias_dtype else db.to(ctx.bias_dtype)

        if not needs_x:
            return (None, None, None, grad_bias, None, None, None)

        gpu_weight = ctx.saved_tensors[0] if ctx.has_gpu_weight else None
        tokens = dy2d.shape[0]
        frozen_handle = ctx.frozen_handle
        use_ane = (
            frozen_handle is not None
            and dy2d.device.type == "aurora"
            and dy2d.dtype in _FP_DTYPES
            and tokens > 0
            and (tokens >= ctx.min_tokens or gpu_weight is None)
        )
        if use_ane:
            gw = None
            if gpu_weight is not None and gpu_weight.device == dy2d.device:
                gw = (
                    gpu_weight.to(dy2d.dtype)
                    if gpu_weight.dtype != dy2d.dtype
                    else gpu_weight
                )
            dx2d = frozen_handle.backward_input(
                dy2d,
                gpu_weights=gw,
                out=None,
                policy=ctx.split_policy,
                explicit_ane_share=ctx.explicit_ane_share,
            )
            return (dx2d.reshape(ctx.orig_shape), None, None, grad_bias, None, None, None)

        if gpu_weight is None:
            raise RuntimeError(
                "AneFrozenLoraLinear backward requires keep_gpu_weight=True for fallback"
            )
        dx2d = torch.matmul(dy2d, gpu_weight.to(dy2d.dtype))
        return (dx2d.reshape(ctx.orig_shape), None, None, grad_bias, None, None, None)


class _AneFrozenLoraFn(torch.autograd.Function):
    """True ANE <-> GPU overlapped forward + backward for frozen-base LoRA.

    Forward timeline:
      1. ``kick_forward`` packs ANE rows ``[0..firstChunk)`` and kicks ANE asynchronously.
      2. While ANE runs, GPU computes ``h = lx @ A^T``, folds ``scaling`` onto tiny
         ``[M, r]`` ``h``, and writes ``y = h_scaled @ B^T`` (all ``M`` rows).
      3. ``finish_forward(..., out=y, accumulate=True)`` runs the GPU base slice
         ``[aneRows..M)`` with ``beta=1.0`` while ANE is still in flight, then joins
         ANE output into ``y[0..aneRows)`` with ``accumulate=True`` — eliminating
         separate tensor-addition and ``[M, N]`` scaling kernels.

    Backward timeline:
      1. ``kick_backward_input`` kicks ANE ``dX`` on ``dy[0..firstChunk)`` asynchronously.
      2. While ANE runs, GPU computes all four LoRA backward GEMMs (``dB``, ``dh``,
         ``dA``, ``dx_lora``) and optional ``dbias``, writing ``dx_lora`` into ``dx``.
      3. ``finish_backward_input(..., out=dx, accumulate=True)`` runs the GPU base
         ``dX`` slice ``[aneRows..M)`` with ``beta=1.0``, then joins ANE ``dX`` into
         ``dx[0..aneRows)`` with ``accumulate=True``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        lx: torch.Tensor | None,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        gpu_bias: torch.Tensor | None,
        frozen_handle: Any,
        gpu_weight: torch.Tensor | None,
        scaling: float,
        split_policy: str,
        explicit_ane_share: float,
        min_tokens: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        compute_dtype = _effective_compute_dtype(x2d)
        x_in = x2d if x2d.dtype == compute_dtype else x2d.to(compute_dtype)

        lx_is_separate = lx is not None
        if lx_is_separate:
            lx2d = lx.reshape(-1, orig_shape[-1]).contiguous()
            lx_w = lx2d if lx2d.dtype == compute_dtype else lx2d.to(compute_dtype)
        else:
            lx_w = x_in

        gw = None
        gb = None
        if gpu_weight is not None and gpu_weight.device == x_in.device:
            gw = (
                gpu_weight.to(compute_dtype)
                if gpu_weight.dtype != compute_dtype
                else gpu_weight
            )
            if gpu_bias is not None and gpu_bias.device == x_in.device:
                gb = (
                    gpu_bias.to(compute_dtype)
                    if gpu_bias.dtype != compute_dtype
                    else gpu_bias
                )

        # Phase 1: Kick ANE frozen base asynchronously (non-blocking).
        token = frozen_handle.kick_forward(
            x_in,
            gpu_weights=gw,
            gpu_bias=gb,
            policy=split_policy,
            explicit_ane_share=explicit_ane_share,
        )

        # Phase 2: Run GPU LoRA adapter GEMMs concurrently while ANE executes.
        try:
            a_w = lora_A if lora_A.dtype == compute_dtype else lora_A.to(compute_dtype)
            b_w = lora_B if lora_B.dtype == compute_dtype else lora_B.to(compute_dtype)
            h = F.linear(lx_w, a_w)
            h_scaled = h if scaling == 1.0 else (h * scaling)
            y = F.linear(h_scaled, b_w)
            if not y.is_contiguous():
                y = y.contiguous()
        except BaseException:
            frozen_handle.abort_split(token)
            raise

        # Phase 3: Run GPU base slice (beta=1.0) + unpack ANE output (accumulate=True) onto y.
        try:
            y = frozen_handle.finish_forward(
                token,
                x_in,
                gpu_weights=gw,
                gpu_bias=gb,
                out=y,
                accumulate=True,
            )
        except BaseException:
            frozen_handle.abort_split(token)
            raise

        ctx.frozen_handle = frozen_handle
        ctx.scaling = float(scaling)
        ctx.split_policy = split_policy
        ctx.explicit_ane_share = explicit_ane_share
        ctx.min_tokens = min_tokens
        ctx.orig_shape = orig_shape
        ctx.compute_dtype = compute_dtype
        ctx.x_dtype = x.dtype
        ctx.lx_dtype = lx.dtype if lx is not None else x.dtype
        ctx.a_dtype = lora_A.dtype
        ctx.b_dtype = lora_B.dtype
        ctx.bias_dtype = gpu_bias.dtype if gpu_bias is not None else None
        ctx.lx_is_separate = lx_is_separate
        ctx.save_for_backward(lx_w, h_scaled, lora_A, lora_B, gpu_weight)

        return y.reshape(*orig_shape[:-1], frozen_handle.out_features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs_x, needs_lx, needs_A, needs_B, needs_bias = ctx.needs_input_grad[:5]
        if not (needs_x or needs_lx or needs_A or needs_B or needs_bias):
            return (None,) * 11

        lx_w, h_scaled, lora_A, lora_B, gpu_weight = ctx.saved_tensors
        dy2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        tokens = dy2d.shape[0]
        bwd_dtype = ctx.compute_dtype if ctx.compute_dtype in _FP_DTYPES else dy2d.dtype
        dy_in = dy2d if dy2d.dtype == bwd_dtype else dy2d.to(bwd_dtype)
        frozen_handle = ctx.frozen_handle
        scaling = ctx.scaling
        lx_is_separate = ctx.lx_is_separate

        gw = None
        if gpu_weight is not None and gpu_weight.device == dy_in.device:
            gw = gpu_weight.to(bwd_dtype) if gpu_weight.dtype != bwd_dtype else gpu_weight

        use_ane_bwd = (
            needs_x
            and frozen_handle is not None
            and hasattr(frozen_handle, "kick_backward_input")
            and hasattr(frozen_handle, "finish_backward_input")
            and dy_in.device.type == "aurora"
            and bwd_dtype in _FP_DTYPES
            and tokens > 0
            and (tokens >= ctx.min_tokens or gpu_weight is None)
        )

        # Phase 1: Kick ANE backward-dX asynchronously (non-blocking) when dX is needed.
        token = None
        if use_ane_bwd:
            token = frozen_handle.kick_backward_input(
                dy_in,
                gpu_weights=gw,
                policy=ctx.split_policy,
                explicit_ane_share=ctx.explicit_ane_share,
            )

        # Phase 2: Compute all GPU LoRA backward GEMMs (dB, dh, dA, dx_lora) + dbias
        # concurrently while ANE runs backward-dX. Disable Aurora autocast here so
        # a mismatched outer autocast context during backward cannot downcast the
        # LoRA GEMMs or cause dx_buf.dtype != dy_in.dtype in finish_backward_input.
        grad_x = None
        grad_lx = None
        grad_A = None
        grad_B = None
        grad_bias = None
        with torch.amp.autocast("aurora", enabled=False):
            try:
                if needs_B:
                    h_s = h_scaled if h_scaled.dtype == bwd_dtype else h_scaled.to(bwd_dtype)
                    dB = torch.matmul(dy_in.transpose(0, 1), h_s)
                    grad_B = dB if dB.dtype == ctx.b_dtype else dB.to(ctx.b_dtype)

                need_dh = needs_A or needs_lx or (needs_x and not lx_is_separate)
                if need_dh:
                    b_w = lora_B if lora_B.dtype == bwd_dtype else lora_B.to(bwd_dtype)
                    dh = torch.matmul(dy_in, b_w)
                    dh_scaled = dh if scaling == 1.0 else (dh * scaling)
                    if needs_A:
                        lx_m = lx_w if lx_w.dtype == bwd_dtype else lx_w.to(bwd_dtype)
                        dA = torch.matmul(dh_scaled.transpose(0, 1), lx_m)
                        grad_A = dA if dA.dtype == ctx.a_dtype else dA.to(ctx.a_dtype)
                    if lx_is_separate:
                        if needs_lx:
                            a_w = lora_A if lora_A.dtype == bwd_dtype else lora_A.to(bwd_dtype)
                            dlx = torch.matmul(dh_scaled, a_w)
                            dlx_out = dlx if dlx.dtype == ctx.lx_dtype else dlx.to(ctx.lx_dtype)
                            grad_lx = dlx_out.reshape(ctx.orig_shape)
                    elif needs_x:
                        a_w = lora_A if lora_A.dtype == bwd_dtype else lora_A.to(bwd_dtype)
                        dx_buf = torch.matmul(dh_scaled, a_w)
                        if not dx_buf.is_contiguous():
                            dx_buf = dx_buf.contiguous()
                        grad_x = dx_buf

                if needs_bias:
                    db = dy_in.sum(dim=0)
                    grad_bias = db if db.dtype == ctx.bias_dtype else db.to(ctx.bias_dtype)
            except BaseException:
                if token is not None:
                    frozen_handle.abort_split(token)
                raise

            # Phase 3: Finish ANE + GPU base backward-dX (accumulating onto dx_lora when fused).
            if needs_x:
                if token is not None:
                    try:
                        accumulate_dx = (not lx_is_separate) and (grad_x is not None)
                        dx2d = frozen_handle.finish_backward_input(
                            token,
                            dy_in,
                            gpu_weights=gw,
                            out=grad_x if accumulate_dx else None,
                            accumulate=accumulate_dx,
                        )
                    except BaseException:
                        frozen_handle.abort_split(token)
                        raise
                else:
                    if gpu_weight is None:
                        raise RuntimeError(
                            "AneFrozenLoraLinear backward requires keep_gpu_weight=True for fallback"
                        )
                    w_bwd = (
                        gpu_weight.to(bwd_dtype)
                        if gpu_weight.dtype != bwd_dtype
                        else gpu_weight
                    )
                    dx_base = torch.matmul(dy_in, w_bwd)
                    dx2d = dx_base if grad_x is None else (dx_base + grad_x)
                dx_out = dx2d if dx2d.dtype == ctx.x_dtype else dx2d.to(ctx.x_dtype)
                grad_x = dx_out.reshape(ctx.orig_shape)

        return (grad_x, grad_lx, grad_A, grad_B, grad_bias, None, None, None, None, None, None)


class AneFrozenLoraLinear(nn.Module):
    """Frozen base projection on ANE paired with trainable GPU LoRA adapters.

    Forward runs the frozen base via ANE (with optional concurrent GPU split)
    and adds the trainable GPU ``lora_A`` / ``lora_B`` side branch. Backward
    computes ``dX`` through ANE (when ``compile_backward_transpose=True``)
    while computing ``dA`` / ``dB`` on the GPU.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        quant: str = "int8",
        split: str | float = "auto",
        chunk_m: int = 256,
        min_tokens: int = 32,
        compile_backward_transpose: bool = True,
        keep_gpu_weight: bool = True,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / self.r
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self.quant = _parse_quant(quant)
        self.split_policy, self.explicit_ane_share = _parse_split(split)
        self.chunk_m = int(chunk_m)
        self.min_tokens = int(min_tokens)
        self.compile_backward_transpose = bool(compile_backward_transpose)

        w_detach = weight.detach()
        b_detach = bias.detach() if bias is not None else None
        w_cpu = w_detach.to(device="cpu").contiguous()
        b_cpu = b_detach.to(device="cpu").contiguous() if b_detach is not None else None
        self._handle = _try_compile_frozen(
            self.chunk_m,
            w_cpu,
            b_cpu,
            self.quant,
            self.compile_backward_transpose,
            self.min_tokens,
        )

        if keep_gpu_weight or self._handle is None:
            self.register_buffer("weight", w_detach.clone())
            self.register_buffer("bias", b_detach.clone() if b_detach is not None else None)
        else:
            self.register_buffer("weight", None)
            self.register_buffer("bias", None)

        adapter_dtype = w_detach.dtype if w_detach.dtype in _FP_DTYPES else torch.float32
        self.lora_A = nn.Parameter(
            torch.empty((self.r, self.in_features), device=w_detach.device, dtype=adapter_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.r), device=w_detach.device, dtype=adapter_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def uses_ane(self) -> bool:
        return self._handle is not None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        quant: str = "int8",
        split: str | float = "auto",
        chunk_m: int = 256,
        min_tokens: int = 32,
        compile_backward_transpose: bool = True,
        keep_gpu_weight: bool = True,
    ) -> "AneFrozenLoraLinear":
        return cls(
            linear.in_features,
            linear.out_features,
            linear.weight,
            linear.bias,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            quant=quant,
            split=split,
            chunk_m=chunk_m,
            min_tokens=min_tokens,
            compile_backward_transpose=compile_backward_transpose,
            keep_gpu_weight=keep_gpu_weight,
        )

    def merge_to_linear(self) -> nn.Linear:
        if self.weight is None:
            raise RuntimeError(
                "Cannot merge AneFrozenLoraLinear when keep_gpu_weight=False"
            )
        has_bias = self.bias is not None
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
            lin.weight.copy_((self.weight.float() + delta).to(self.weight.dtype))
            if has_bias:
                lin.bias.copy_(self.bias)
        return lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"AneFrozenLoraLinear expected input with >=1 dims and last dim "
                f"{self.in_features}, got shape {tuple(x.shape)}"
            )
        tokens = x.numel() // self.in_features if self.in_features > 0 else 0
        compute_dtype = _effective_compute_dtype(x)
        # ANE HWX programs bake the initial bias statically. If `self.bias` is
        # trainable and GPU weights are available, force GPU-only execution so
        # ANE rows never serve stale baked bias while GPU rows serve updated
        # `self.bias` after an optimizer step.
        eff_policy = (
            "gpu_only"
            if (self.bias is not None and self.bias.requires_grad and self.weight is not None)
            else self.split_policy
        )
        can_overlap = (
            self._handle is not None
            and hasattr(self._handle, "kick_forward")
            and hasattr(self._handle, "finish_forward")
            and hasattr(self._handle, "abort_split")
            and x.device.type == "aurora"
            and compute_dtype in _FP_DTYPES
            and tokens > 0
            and (tokens >= self.min_tokens or self.weight is None)
        )
        if can_overlap:
            lx = self.lora_dropout(x)
            lx_arg = None if lx is x else lx
            return _AneFrozenLoraFn.apply(
                x,
                lx_arg,
                self.lora_A,
                self.lora_B,
                self.bias,
                self._handle,
                self.weight,
                self.scaling,
                eff_policy,
                self.explicit_ane_share,
                self.min_tokens,
            )

        base = _AneFrozenLinearFn.apply(
            x,
            self._handle,
            self.weight,
            self.bias,
            eff_policy,
            self.explicit_ane_share,
            self.min_tokens,
        )
        lx = self.lora_dropout(x)
        if lx.dtype != self.lora_A.dtype:
            lx = lx.to(self.lora_A.dtype)
        lora_out = F.linear(F.linear(lx, self.lora_A), self.lora_B) * self.scaling
        if lora_out.dtype != base.dtype:
            lora_out = lora_out.to(base.dtype)
        return base + lora_out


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
    pools one reusable :class:`AneSharedSurface` per distinct input/output
    surface byte size across patched ``AneLinear`` layers.

    Returns ``(summary, restores)`` where ``restores`` can be passed directly to
    :func:`unpatch_model_ane`.
    """
    if mode not in ("auto", "inference", "lora"):
        raise ValueError(f"Unsupported ANE patch mode {mode!r} (expected auto, inference, or lora)")
    targets = set(DEFAULT_ANE_TARGET_MODULES if target_modules is None else target_modules)
    skipped_ids: set[int] = set()
    if skip_modules is not None:
        for skipped in skip_modules:
            for sub in skipped.modules():
                skipped_ids.add(id(sub))
    restores: list[tuple[nn.Module, str, nn.Module]] = []
    compiled_count = 0

    alloc_bytes_fn = getattr(_C, "ane_surface_alloc_bytes", None)
    use_shared_surfaces = (
        bool(shared_surfaces)
        and ane_available()
        and bool(ane_device_info().get("supports_external_surfaces", False))
        and hasattr(_C, "AneSharedSurface")
        and callable(alloc_bytes_fn)
    )
    input_surface_pool: dict[int, AneSharedSurface] = {}
    output_surface_pool: dict[int, AneSharedSurface] = {}

    def _get_pooled_surface(pool: dict[int, AneSharedSurface], channels: int) -> AneSharedSurface | None:
        if not use_shared_surfaces or channels <= 0 or chunk_m <= 0:
            return None
        size_bytes = int(alloc_bytes_fn(int(channels), int(chunk_m)))
        if size_bytes <= 0:
            return None
        surf = pool.get(size_bytes)
        if surf is None:
            try:
                surf = AneSharedSurface(size_bytes)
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
                new_mod: nn.Module = AneFrozenLoraLinear.from_linear(
                    child,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    quant=quant,
                    split=split,
                    chunk_m=chunk_m,
                    min_tokens=min_tokens,
                    keep_gpu_weight=keep_gpu_weight,
                )
            else:
                si = _get_pooled_surface(input_surface_pool, child.in_features)
                so = _get_pooled_surface(output_surface_pool, child.out_features)
                new_mod = AneLinear.from_linear(
                    child,
                    quant=quant,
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
        "quant": _parse_quant(quant),
        "ane_available": ane_available(),
        "shared_surfaces": len(input_surface_pool) + len(output_surface_pool),
    }
    return summary, restores


def unpatch_model_ane(restores: Sequence[tuple[nn.Module, str, nn.Module]]) -> int:
    """Restore ``nn.Linear`` layers previously replaced by :func:`patch_model_ane`."""
    restored = 0
    for parent, name, mod in restores:
        if getattr(parent, name, None) is not mod:
            continue
        if isinstance(mod, AneFrozenLoraLinear):
            lin = mod.merge_to_linear().train(mod.training)
            setattr(parent, name, lin)
            restored += 1
        elif isinstance(mod, AneLinear):
            lin = mod.to_linear().train(mod.training)
            setattr(parent, name, lin)
            restored += 1
    return restored
