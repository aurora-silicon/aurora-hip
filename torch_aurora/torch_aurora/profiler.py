"""Low-overhead Vulkan GPU-timestamp Perfetto / Chrome Trace profiler for Aurora HIP.

Provides a PyTorch-ergonomic profiler (``torch_aurora.profiler``) that captures:

- **Real hardware GPU timestamps** via ``torch.aurora.Event(enable_timing=True)``
  (backed by Vulkan ``VK_QUERY_TYPE_TIMESTAMP`` queries) with **zero mid-step
  synchronization** — one stream sync on entry to align the GPU clock anchor
  with the host monotonic clock, and one sync on exit to read back all
  timestamps.
- **Full forward + backward ATen & fused Aurora kernel attribution** by
  combining ``TorchDispatchMode`` (below Autograd, covering all ``PrivateUse1``
  ATen forward/backward ops) with a selective ``TorchFunctionMode`` +
  autograd ``grad_fn`` hooks (capturing ``AutogradPrivateUse1`` and custom
  ``torch_aurora::*`` fused ops such as ``rms_norm``,
  ``scaled_dot_product_attention``, ``fused_rope``, ``fused_swiglu``,
  ``chunked_cross_entropy``, ``qlora_linear``, ``flash_attn_varlen``, and ``flash_attn_window`` across
  both forward and backward passes).
- **Pure metadata/view classification** so zero-kernel ops (``aten::view``,
  ``aten::transpose``, ``aten::slice``, ``aten::empty``, etc.) do not inject
  spurious Vulkan barriers or query pools.
- **Live GPU allocator memory curves** from ``torch.aurora.memory_stats()``.
- **Perfetto / Chrome Trace JSON** export (``export_chrome_trace``) with
  CPU/GPU/User-Scope tracks, CPU-to-GPU asynchronous flow arrows, and
  allocated/reserved VRAM counter timelines.
- **PyTorch-style summary tables** via ``prof.key_averages().table(...)`` and
  step-based ``schedule(wait=..., warmup=..., active=...)`` support.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import functools
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterable, Sequence
import weakref

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

__all__ = [
    "AuroraProfiler",
    "EventList",
    "FunctionEventAvg",
    "ProfileEvent",
    "ProfilerAction",
    "ScopeEvent",
    "profile",
    "record_function",
    "schedule",
]

# ---------------------------------------------------------------------------
# Constants & op classification
# ---------------------------------------------------------------------------

_MIB = 1024.0 * 1024.0
_PID = 0
_TID_CPU = 1
_TID_GPU = 2
_TID_SCOPES = 3
_TID_WORKER_BASE = 4

# Maximum host gap (ns) between consecutive depth-0 GPU ops for safe timestamp
# chaining on the single ordered Vulkan stream (halves query pools & barriers).
_CHAIN_MAX_HOST_GAP_NS = 50_000

# Pure metadata / view ops that never enqueue a Vulkan GPU kernel.
_PURE_VIEW_OPS: frozenset[str] = frozenset(
    {
        "aten::view",
        "aten::_unsafe_view",
        "aten::_reshape_alias",
        "aten::as_strided",
        "aten::alias",
        "aten::detach",
        "aten::t",
        "aten::transpose",
        "aten::permute",
        "aten::expand",
        "aten::slice",
        "aten::select",
        "aten::narrow",
        "aten::unsqueeze",
        "aten::squeeze",
        "aten::split",
        "aten::split_with_sizes",
        "aten::unbind",
        "aten::diagonal",
        "aten::movedim",
        "aten::broadcast_to",
        "aten::view_as_real",
        "aten::view_as_complex",
        "aten::conj",
        "aten::_conj",
        "aten::imag",
        "aten::real",
        "aten::positive",
        "aten::lift_fresh",
        "aten::lift",
        "aten::tensor_split",
        "aten::chunk",
        "aten::flatten",
        "aten::unflatten",
        "aten::swapdims",
        "aten::swapaxes",
    }
)

# Allocator-only ops that manipulate the caching allocator without launching a
# GPU kernel. We still capture their CPU time and memory delta.
_ALLOC_ONLY_OPS: frozenset[str] = frozenset(
    {
        "aten::empty",
        "aten::empty_strided",
        "aten::empty_like",
        "aten::new_empty",
        "aten::new_empty_strided",
        "aten::resize_",
    }
)

# Cache mapping PyTorch OpOverload -> (normalized_name, is_view, is_alloc).
_OP_META_CACHE: dict[Any, tuple[str, bool, bool]] = {}

# Fast dtype -> short string cache to avoid per-tensor string allocations.
_DTYPE_STR_CACHE: dict[Any, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
}

# Active profiler registry (protected by _ACTIVE_LOCK).
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PROFILERS: list[AuroraProfiler] = []


def _build_autograd_func_map() -> dict[Any, str]:
    """Map ``AutogradPrivateUse1`` / custom ``torch_aurora`` callables -> op names.

    These ops register above ``DispatchKey::Python`` (so ``TorchDispatchMode``
    does not see them directly); intercepting them via a selective
    ``TorchFunctionMode`` + ``grad_fn`` hooks captures both forward and backward
    hardware GPU timestamps with zero C++ changes.
    """
    mapping: dict[Any, str] = {}

    def _add(fn: Any, name: str) -> None:
        if fn is None:
            return
        try:
            mapping[fn] = name
        except TypeError:
            pass
        # Also register `.default` overload if fn is an OpOverloadPacket
        default_ov = getattr(fn, "default", None)
        if default_ov is not None:
            try:
                mapping[default_ov] = name
            except TypeError:
                pass

    # AutogradPrivateUse1 ATen ops in torch_aurora/csrc/ops.cpp
    _add(getattr(F, "rms_norm", None), "aten::rms_norm")
    _add(getattr(torch, "rms_norm", None), "aten::rms_norm")
    _add(getattr(getattr(torch._C, "_nn", None), "rms_norm", None), "aten::rms_norm")
    _add(getattr(F, "scaled_dot_product_attention", None), "aten::scaled_dot_product_attention")
    _add(getattr(F, "cross_entropy", None), "aten::cross_entropy_loss")
    aten_ns = getattr(torch.ops, "aten", None)
    if aten_ns is not None:
        _add(getattr(aten_ns, "rms_norm", None), "aten::rms_norm")
        _add(getattr(aten_ns, "scaled_dot_product_attention", None), "aten::scaled_dot_product_attention")
        _add(getattr(aten_ns, "cross_entropy_loss", None), "aten::cross_entropy_loss")
        fused_adamw = getattr(aten_ns, "_fused_adamw_", None)
        _add(fused_adamw, "aten::_fused_adamw_")
        if fused_adamw is not None:
            _add(getattr(fused_adamw, "tensor_lr", None), "aten::_fused_adamw_")

    # Custom torch_aurora fused training / QLoRA / FlashAttention / MoE ops
    ta_ops = getattr(torch.ops, "torch_aurora", None)
    if ta_ops is not None:
        for short_name in (
            "fused_rope",
            "fused_swiglu",
            "chunked_cross_entropy",
            "qlora_linear",
            "qlora_quantize",
            "flash_attn_varlen",
            "flash_attn_window",
            "adamw_8bit_step",
            "moe_forward",
        ):
            op = getattr(ta_ops, short_name, None)
            if op is not None:
                _add(op, f"torch_aurora::{short_name}")

    return mapping


def _normalize_op_name(func: Any) -> tuple[str, bool, bool]:
    cached = _OP_META_CACHE.get(func)
    if cached is not None:
        return cached

    packet = getattr(func, "overloadpacket", None)
    if packet is not None:
        qual = getattr(packet, "_qualified_op_name", None)
        if qual:
            name = str(qual)
        else:
            raw = str(packet)
            name = raw.replace(".", "::", 1) if "." in raw else raw
    else:
        raw = getattr(func, "__qualname__", None) or getattr(func, "__name__", None) or str(func)
        parts = raw.split(".")
        name = f"{parts[0]}::{parts[1]}" if len(parts) >= 2 else raw

    is_view = name in _PURE_VIEW_OPS
    is_alloc = name in _ALLOC_ONLY_OPS
    res = (name, is_view, is_alloc)
    _OP_META_CACHE[func] = res
    return res


def _is_aurora_device(dev: Any) -> bool:
    if dev is None:
        return False
    if isinstance(dev, torch.device):
        return dev.type == "aurora"
    if isinstance(dev, str):
        return dev == "aurora" or dev.startswith("aurora:")
    return False


def _has_aurora_tensor_or_device(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Zero-allocation fast path scan for any Aurora tensor or ``device='aurora'``."""
    # Common 95% fast path: first positional argument is an Aurora tensor
    if args:
        a0 = args[0]
        if isinstance(a0, torch.Tensor):
            if a0.device.type == "aurora":
                return True
        elif isinstance(a0, (list, tuple)) and a0 and isinstance(a0[0], torch.Tensor):
            if a0[0].device.type == "aurora":
                return True

    if kwargs:
        dev = kwargs.get("device")
        if dev is not None and _is_aurora_device(dev):
            return True

    # Scan remaining top-level args without allocating a worklist unless nested
    for a in args:
        if isinstance(a, torch.Tensor):
            if a.device.type == "aurora":
                return True
        elif isinstance(a, (tuple, list)):
            for x in a:
                if isinstance(x, torch.Tensor) and x.device.type == "aurora":
                    return True
                if isinstance(x, (tuple, list, dict)) and _scan_nested_aurora(x):
                    return True
        elif isinstance(a, dict) and _scan_nested_aurora(a):
            return True

    if kwargs:
        for v in kwargs.values():
            if isinstance(v, torch.Tensor):
                if v.device.type == "aurora":
                    return True
            elif isinstance(v, (tuple, list, dict)) and _scan_nested_aurora(v):
                return True
    return False


def _scan_nested_aurora(obj: Any) -> bool:
    stack = [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, torch.Tensor):
            if item.device.type == "aurora":
                return True
        elif isinstance(item, (tuple, list)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
    return False


def _has_aurora_output(out: Any) -> bool:
    if isinstance(out, torch.Tensor):
        return out.device.type == "aurora"
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, torch.Tensor) and item.device.type == "aurora":
                return True
            if isinstance(item, (tuple, list)) and _has_aurora_output(item):
                return True
    return False


def _dtype_str(dt: Any) -> str:
    s = _DTYPE_STR_CACHE.get(dt)
    if s is None:
        s = str(dt).removeprefix("torch.")
        _DTYPE_STR_CACHE[dt] = s
    return s


def _extract_shapes_and_dtypes(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[tuple[int, ...], ...], tuple[str, ...]]:
    """Capture lightweight tensor shapes and dtypes using cached dtype strings."""
    n_args = len(args)
    if not kwargs:
        # Ultra-fast path for 1- and 2-tensor ops (mm, add, mul, view, _to_copy, ...)
        if n_args == 1 and isinstance(args[0], torch.Tensor):
            t0 = args[0]
            return ((tuple(t0.shape),), (_dtype_str(t0.dtype),))
        if n_args == 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            t0, t1 = args[0], args[1]
            return ((tuple(t0.shape), tuple(t1.shape)), (_dtype_str(t0.dtype), _dtype_str(t1.dtype)))

    shapes: list[tuple[int, ...]] = []
    dtypes: list[str] = []

    def _visit(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            shapes.append(tuple(obj.shape))
            dtypes.append(_dtype_str(obj.dtype))
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                if isinstance(x, torch.Tensor):
                    shapes.append(tuple(x.shape))
                    dtypes.append(_dtype_str(x.dtype))
                elif isinstance(x, (tuple, list)):
                    _visit(x)

    _visit(args)
    if kwargs:
        for v in kwargs.values():
            if isinstance(v, (torch.Tensor, tuple, list)):
                _visit(v)
    return tuple(shapes), tuple(dtypes)


def _estimate_flops(
    op_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> int:
    """Estimate multiply-add FLOPs for core matrix, attention, and CE kernels."""
    try:
        if op_name == "aten::mm" and len(args) >= 2:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 2 and b.ndim == 2:
                return int(2 * a.shape[0] * a.shape[1] * b.shape[1])
        elif op_name == "aten::addmm" and len(args) >= 3:
            a, b = args[1], args[2]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 2 and b.ndim == 2:
                return int(2 * a.shape[0] * a.shape[1] * b.shape[1])
        elif op_name == "aten::bmm" and len(args) >= 2:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 3 and b.ndim == 3:
                return int(2 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2])
        elif op_name == "aten::baddbmm" and len(args) >= 3:
            a, b = args[1], args[2]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 3 and b.ndim == 3:
                return int(2 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2])
        elif op_name in ("aten::linear", "torch_aurora::qlora_linear") and len(args) >= 2:
            x, w = args[0], args[1]
            if isinstance(x, torch.Tensor) and isinstance(w, torch.Tensor) and x.ndim >= 1 and w.ndim >= 2:
                k = x.shape[-1]
                m = x.numel() // max(1, k)
                n = w.shape[0]
                return int(2 * m * k * n)
        elif op_name == "aten::matmul" and len(args) >= 2:
            a, b = args[0], args[1]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim >= 2 and b.ndim >= 2:
                m, k = a.shape[-2], a.shape[-1]
                n = b.shape[-1]
                batch = 1
                for dim in a.shape[:-2]:
                    batch *= dim
                return int(2 * batch * m * k * n)
        elif op_name in (
            "aten::_scaled_dot_product_flash_attention",
            "aten::_scaled_dot_product_efficient_attention",
            "aten::scaled_dot_product_attention",
        ) and len(args) >= 3:
            q, k = args[0], args[1]
            if isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and q.ndim == 4 and k.ndim == 4:
                b, h, sq, d = q.shape
                sk = k.shape[2]
                is_causal = bool(kwargs.get("is_causal", False))
                if not is_causal and len(args) >= 6 and isinstance(args[5], bool):
                    is_causal = args[5]
                flops = 4 * b * h * sq * sk * d
                return int(flops // 2 if is_causal else flops)
        elif op_name == "torch_aurora::chunked_cross_entropy" and len(args) >= 2:
            h, w = args[0], args[1]
            if isinstance(h, torch.Tensor) and isinstance(w, torch.Tensor) and h.ndim >= 2 and w.ndim == 2:
                n_tok = h.numel() // max(1, h.shape[-1])
                v, d = w.shape
                return int(2 * n_tok * d * v)
    except Exception:
        return 0
    return 0


def _estimate_backward_flops(op_name: str, fwd_flops: int) -> int:
    if fwd_flops <= 0:
        return 0
    if op_name == "aten::scaled_dot_product_attention":
        # FlashAttention-2 backward performs 5 matmuls (vs 2 in forward).
        return int((fwd_flops * 5) // 2)
    if op_name == "torch_aurora::chunked_cross_entropy":
        # Recomputes logits (H@W^T) + dH (dL@W) + dW (dL^T@H) = 3x forward GEMM.
        return int(fwd_flops * 3)
    if op_name == "torch_aurora::qlora_linear":
        return int(fwd_flops * 2)
    return 0


def _get_aurora_ns() -> Any:
    ns = getattr(torch, "aurora", None)
    if ns is not None:
        return ns
    import torch_aurora  # type: ignore[import-not-found]

    return torch_aurora


def _memory_snapshot(aurora_ns: Any) -> tuple[int, int]:
    """Return ``(allocated_bytes, reserved_bytes)`` in a single C++ round-trip."""
    stats_fn = getattr(aurora_ns, "memory_stats", None)
    if callable(stats_fn):
        st = stats_fn()
        return (int(st.get("allocated_bytes", 0)), int(st.get("reserved_bytes", 0)))
    alloc_fn = getattr(aurora_ns, "memory_allocated", None)
    res_fn = getattr(aurora_ns, "memory_reserved", None)
    alloc = int(alloc_fn()) if callable(alloc_fn) else 0
    res = int(res_fn()) if callable(res_fn) else 0
    return (alloc, res)


def _peak_memory_snapshot(aurora_ns: Any) -> tuple[int, int]:
    stats_fn = getattr(aurora_ns, "memory_stats", None)
    if callable(stats_fn):
        st = stats_fn()
        return (
            int(st.get("max_allocated_bytes", 0)),
            int(st.get("peak_reserved_bytes", 0)),
        )
    max_alloc_fn = getattr(aurora_ns, "max_memory_allocated", None)
    max_res_fn = getattr(aurora_ns, "max_memory_reserved", None)
    return (
        int(max_alloc_fn()) if callable(max_alloc_fn) else 0,
        int(max_res_fn()) if callable(max_res_fn) else 0,
    )


def _cpu_fallback_count(aurora_ns: Any) -> int:
    fn = getattr(aurora_ns, "cpu_fallback_count", None)
    return int(fn()) if callable(fn) else 0


# ---------------------------------------------------------------------------
# Schedule helper (matching torch.profiler.schedule ergonomics)
# ---------------------------------------------------------------------------

class ProfilerAction(Enum):
    """Action returned by a step schedule function."""

    NONE = 0
    WARMUP = 1
    RECORD = 2
    RECORD_AND_SAVE = 3


def schedule(
    wait: int = 1,
    warmup: int = 1,
    active: int = 1,
    repeat: int = 0,
    skip_first: int = 0,
) -> Callable[[int], ProfilerAction]:
    """Return a step-to-:class:`ProfilerAction` schedule function.

    Matches ``torch.profiler.schedule`` semantics:
    1. Ignore the first ``skip_first`` steps (``NONE``).
    2. For each cycle of ``wait + warmup + active`` steps:
       - ``wait`` steps of ``NONE``
       - ``warmup`` steps of ``WARMUP``
       - ``active`` steps of ``RECORD`` (final active step -> ``RECORD_AND_SAVE``)
    3. Repeat up to ``repeat`` cycles (``0`` means repeat forever).
    """
    if wait < 0 or warmup < 0 or active <= 0 or repeat < 0 or skip_first < 0:
        raise ValueError(
            f"Invalid schedule parameters: wait={wait}, warmup={warmup}, "
            f"active={active}, repeat={repeat}, skip_first={skip_first}"
        )

    cycle = wait + warmup + active

    def _schedule_fn(step: int) -> ProfilerAction:
        if step < skip_first:
            return ProfilerAction.NONE
        adj = step - skip_first
        if repeat > 0 and adj >= repeat * cycle:
            return ProfilerAction.NONE
        pos = adj % cycle
        if pos < wait:
            return ProfilerAction.NONE
        if pos < wait + warmup:
            return ProfilerAction.WARMUP
        if pos == cycle - 1:
            return ProfilerAction.RECORD_AND_SAVE
        return ProfilerAction.RECORD

    return _schedule_fn


# ---------------------------------------------------------------------------
# Event & aggregation data structures
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _RawOpRecord:
    """Lightweight slotted record collected in the hot dispatch path (zero sync)."""

    op_name: str
    scope: str
    os_tid: int
    depth: int
    parent_idx: int
    is_view_op: bool
    is_alloc_op: bool
    cpu_start_ns: int
    cpu_end_ns: int
    start_ev: Any
    end_ev: Any
    mem_alloc_before: int
    mem_alloc_after: int
    mem_res_after: int
    input_shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[str, ...]
    flops: int


@dataclass(slots=True)
class _RawScopeRecord:
    """Lightweight slotted record collected by ``record_function(name)``."""

    name: str
    depth: int
    os_tid: int
    cpu_start_ns: int
    cpu_end_ns: int = 0
    start_ev: Any = None
    end_ev: Any = None
    mem_alloc_start: int = 0
    mem_res_start: int = 0
    mem_alloc_end: int = 0
    mem_res_end: int = 0
    op_count: int = 0


@dataclass
class ProfileEvent:
    """Resolved per-op timing, memory, and attribution record."""

    op_name: str
    scope: str
    os_tid: int
    depth: int
    parent_idx: int
    is_view_op: bool
    is_alloc_op: bool
    has_gpu_event: bool
    cpu_start_us: float
    cpu_dur_us: float
    self_cpu_dur_us: float
    gpu_start_us: float
    gpu_dur_us: float
    self_gpu_dur_us: float
    mem_alloc_bytes: int
    mem_res_bytes: int
    mem_delta_bytes: int
    self_mem_delta_bytes: int
    input_shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[str, ...]
    flops: int


@dataclass
class ScopeEvent:
    """Resolved ``record_function`` user scope record."""

    name: str
    depth: int
    os_tid: int
    cpu_start_us: float
    cpu_dur_us: float
    gpu_start_us: float
    gpu_dur_us: float
    mem_alloc_start: int
    mem_alloc_end: int
    mem_res_end: int
    op_count: int


@dataclass
class FunctionEventAvg:
    """Aggregated statistics for one op (or op + input-shape group)."""

    key: str
    input_shapes: tuple[tuple[int, ...], ...] = ()
    count: int = 0
    gpu_count: int = 0
    is_view_op: bool = False
    is_alloc_op: bool = False
    cpu_time_total: float = 0.0
    self_cpu_time_total: float = 0.0
    gpu_time_total: float = 0.0
    self_gpu_time_total: float = 0.0
    memory_delta: int = 0
    self_memory_delta: int = 0
    flops: int = 0

    @property
    def cpu_time_avg(self) -> float:
        return self.cpu_time_total / self.count if self.count else 0.0

    @property
    def self_cpu_time_avg(self) -> float:
        return self.self_cpu_time_total / self.count if self.count else 0.0

    @property
    def gpu_time_avg(self) -> float:
        denom = self.gpu_count if self.gpu_count else self.count
        return self.gpu_time_total / denom if denom else 0.0

    @property
    def self_gpu_time_avg(self) -> float:
        denom = self.gpu_count if self.gpu_count else self.count
        return self.self_gpu_time_total / denom if denom else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.key,
            "input_shapes": [list(s) for s in self.input_shapes],
            "count": self.count,
            "gpu_count": self.gpu_count,
            "is_view_op": self.is_view_op,
            "is_alloc_op": self.is_alloc_op,
            "cpu_time_total_us": self.cpu_time_total,
            "cpu_time_avg_us": self.cpu_time_avg,
            "self_cpu_time_total_us": self.self_cpu_time_total,
            "gpu_time_total_us": self.gpu_time_total,
            "gpu_time_avg_us": self.gpu_time_avg,
            "self_gpu_time_total_us": self.self_gpu_time_total,
            "memory_delta_bytes": self.memory_delta,
            "self_memory_delta_bytes": self.self_memory_delta,
            "flops": self.flops,
        }


def _format_time_us(us: float) -> str:
    abs_us = abs(us)
    if abs_us >= 1_000_000.0:
        return f"{us / 1_000_000.0:.3f}s"
    if abs_us >= 1_000.0:
        return f"{us / 1_000.0:.3f}ms"
    return f"{us:.2f}us"


def _format_bytes(n: int) -> str:
    sign = "-" if n < 0 else ""
    val = float(abs(n))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{sign}{int(val)} B"
            return f"{sign}{val:.2f} {unit}"
        val /= 1024.0
    return f"{n} B"


def _format_shapes(shapes: Sequence[Sequence[int]], max_width: int = 36) -> str:
    if not shapes:
        return "[]"
    text = "[" + ", ".join(str(list(s)) for s in shapes) + "]"
    if len(text) > max_width:
        return text[: max_width - 3] + "..."
    return text


_SORT_KEY_ALIASES: dict[str, str] = {
    "gpu_time_total": "self_gpu_time_total",
    "self_gpu_time_total": "self_gpu_time_total",
    "cuda_time_total": "self_gpu_time_total",
    "self_cuda_time_total": "self_gpu_time_total",
    "gpu_time_inclusive": "gpu_time_total",
    "gpu_time_avg": "self_gpu_time_avg",
    "cpu_time_total": "self_cpu_time_total",
    "self_cpu_time_total": "self_cpu_time_total",
    "cpu_time_inclusive": "cpu_time_total",
    "cpu_time_avg": "self_cpu_time_avg",
    "self_memory_delta": "self_memory_delta",
    "memory_delta": "memory_delta",
    "count": "count",
    "flops": "flops",
}


class EventList(list[FunctionEventAvg]):
    """PyTorch-style aggregated event list with ``.table()`` and ``.to_dict()``."""

    def __init__(
        self,
        iterable: Iterable[FunctionEventAvg] = (),
        *,
        summary: dict[str, Any] | None = None,
        group_by_input_shape: bool = False,
        with_flops: bool = False,
        profile_memory: bool = True,
    ) -> None:
        super().__init__(iterable)
        self._summary: dict[str, Any] = dict(summary) if summary else {}
        self._group_by_input_shape = group_by_input_shape
        self._with_flops = with_flops
        self._profile_memory = profile_memory

    def to_dict(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self]

    def table(
        self,
        sort_by: str = "gpu_time_total",
        row_limit: int = 20,
        max_name_column_width: int = 48,
        header: str | None = None,
    ) -> str:
        """Render a formatted PyTorch-style profiler table."""
        attr = _SORT_KEY_ALIASES.get(sort_by)
        if attr is None:
            valid = ", ".join(sorted(_SORT_KEY_ALIASES))
            raise ValueError(f"Unknown sort_by={sort_by!r}; expected one of: {valid}")

        rows = sorted(
            self,
            key=lambda e: (getattr(e, attr), e.self_gpu_time_total, e.self_cpu_time_total, e.count),
            reverse=True,
        )
        if row_limit is not None and row_limit > 0:
            rows = rows[:row_limit]

        total_self_gpu = sum(e.self_gpu_time_total for e in self)
        total_self_cpu = sum(e.self_cpu_time_total for e in self)

        headers: list[str] = ["Name", "Self CPU", "CPU Avg", "Self GPU", "GPU Avg", "GPU %"]
        if self._profile_memory:
            headers.append("Self Mem")
        if self._with_flops:
            headers.append("GFLOPs")
        headers.append("# Calls")
        if self._group_by_input_shape:
            headers.append("Input Shapes")

        align_right = [False] + [True] * (len(headers) - 1)
        if self._group_by_input_shape:
            align_right[-1] = False

        str_rows: list[list[str]] = []
        for e in rows:
            name = e.key
            if len(name) > max_name_column_width:
                name = name[: max_name_column_width - 3] + "..."
            gpu_pct = (100.0 * e.self_gpu_time_total / total_self_gpu) if total_self_gpu > 0 else 0.0
            row = [
                name,
                _format_time_us(e.self_cpu_time_total),
                _format_time_us(e.self_cpu_time_avg),
                _format_time_us(e.self_gpu_time_total),
                _format_time_us(e.self_gpu_time_avg),
                f"{gpu_pct:.2f}%",
            ]
            if self._profile_memory:
                row.append(_format_bytes(e.self_memory_delta))
            if self._with_flops:
                row.append(f"{e.flops / 1e9:.3f}" if e.flops > 0 else "-")
            row.append(str(e.count))
            if self._group_by_input_shape:
                row.append(_format_shapes(e.input_shapes))
            str_rows.append(row)

        widths = [len(h) for h in headers]
        for row in str_rows:
            for i, cell in enumerate(row):
                if len(cell) > widths[i]:
                    widths[i] = len(cell)

        def _fmt_row(cells: Sequence[str]) -> str:
            parts = []
            for i, cell in enumerate(cells):
                parts.append(cell.rjust(widths[i]) if align_right[i] else cell.ljust(widths[i]))
            return "  ".join(parts)

        sep = "-" * (sum(widths) + 2 * (len(widths) - 1))
        lines: list[str] = []
        if header:
            lines.append(header)
        lines.append(sep)
        lines.append(_fmt_row(headers))
        lines.append(sep)
        if not str_rows:
            lines.append("(no events recorded)")
        else:
            for row in str_rows:
                lines.append(_fmt_row(row))
        lines.append(sep)

        lines.append(f"Self CPU time total: {_format_time_us(total_self_cpu)}")
        lines.append(f"Self GPU time total: {_format_time_us(total_self_gpu)}")
        if self._summary:
            wall_ms = self._summary.get("wall_time_ms")
            busy_ms = self._summary.get("gpu_busy_ms")
            util_pct = self._summary.get("gpu_utilization_pct")
            peak_alloc = self._summary.get("peak_memory_allocated_mib")
            peak_res = self._summary.get("peak_memory_reserved_mib")
            fallbacks = self._summary.get("cpu_fallbacks")
            parts = []
            if wall_ms is not None:
                parts.append(f"Wall: {wall_ms:.3f}ms")
            if busy_ms is not None:
                parts.append(f"GPU busy: {busy_ms:.3f}ms")
            if util_pct is not None:
                parts.append(f"GPU util: {util_pct:.1f}%")
            if peak_alloc is not None and peak_res is not None:
                parts.append(f"Peak VRAM: {peak_alloc:.1f} MiB alloc / {peak_res:.1f} MiB res")
            if fallbacks is not None:
                parts.append(f"CPU fallbacks: {fallbacks}")
            if parts:
                lines.append(" | ".join(parts))

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# User scope annotation: record_function
# ---------------------------------------------------------------------------

class record_function:
    """Annotate a user code region (e.g. ``forward``, ``backward``, ``optimizer``).

    Usable both as a context manager and as a function decorator.
    """

    __slots__ = ("name", "_tokens")

    def __init__(self, name: str) -> None:
        self.name = str(name)
        self._tokens: list[tuple[AuroraProfiler, _RawScopeRecord]] = []

    def __enter__(self) -> record_function:
        if not _ACTIVE_PROFILERS:
            return self
        with _ACTIVE_LOCK:
            profilers = list(_ACTIVE_PROFILERS)
        tokens: list[tuple[AuroraProfiler, _RawScopeRecord]] = []
        for prof in profilers:
            rec = prof._enter_scope(self.name)
            if rec is not None:
                tokens.append((prof, rec))
        self._tokens = tokens
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        tokens = self._tokens
        if not tokens:
            return
        self._tokens = []
        for prof, rec in reversed(tokens):
            prof._exit_scope(rec)

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            with record_function(self.name):
                return fn(*args, **kwargs)

        return _wrapped


# ---------------------------------------------------------------------------
# Internal TorchDispatchMode + selective TorchFunctionMode hooks
# ---------------------------------------------------------------------------

class _AuroraDispatchMode(TorchDispatchMode):
    """Lightweight PyTorch dispatcher hook for ``PrivateUse1`` ATen ops."""

    def __init__(self, profiler: AuroraProfiler) -> None:
        super().__init__()
        self._profiler = profiler

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kw = kwargs if kwargs is not None else {}
        return self._profiler._dispatch(func, args, kw)


class _AuroraFunctionMode(TorchFunctionMode):
    """Ultra-selective hook for ``AutogradPrivateUse1`` and ``torch_aurora::*`` ops.

    For all standard ATen ops (which flow to ``TorchDispatchMode``), performs a
    single dict lookup returning ``None`` and delegates immediately.
    """

    def __init__(self, profiler: AuroraProfiler, func_map: dict[Any, str]) -> None:
        super().__init__()
        self._profiler = profiler
        self._func_map = func_map

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        op_name = self._func_map.get(func)
        if op_name is None:
            return func(*args) if kwargs is None else func(*args, **kwargs)
        kw = kwargs if kwargs is not None else {}
        return self._profiler._dispatch_autograd_op(op_name, func, args, kw)


# ---------------------------------------------------------------------------
# Interval union helper for exact GPU busy time
# ---------------------------------------------------------------------------

def _union_interval_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


# ---------------------------------------------------------------------------
# Main Profiler implementation
# ---------------------------------------------------------------------------

class AuroraProfiler:
    """Vulkan GPU-timestamp Perfetto / Chrome Trace profiler for ``device='aurora'``.

    Prefer constructing via :func:`torch_aurora.profiler.profile`.
    """

    def __init__(
        self,
        *,
        record_shapes: bool = True,
        profile_memory: bool = True,
        with_gpu_timestamps: bool = True,
        with_flops: bool = False,
        record_view_ops: bool = True,
        chain_gpu_events: bool = True,
        schedule: Callable[[int], ProfilerAction] | None = None,
        on_trace_ready: Callable[[AuroraProfiler], Any] | None = None,
        device: Any = None,
        enabled: bool = True,
    ) -> None:
        self.record_shapes = bool(record_shapes)
        self.profile_memory = bool(profile_memory)
        self.with_gpu_timestamps = bool(with_gpu_timestamps)
        self.with_flops = bool(with_flops)
        self.record_view_ops = bool(record_view_ops)
        self.chain_gpu_events = bool(chain_gpu_events)
        self._schedule = schedule
        self._on_trace_ready = on_trace_ready
        self._device = device
        self.enabled = bool(enabled)

        self._aurora_ns: Any = None
        self._event_cls: Any = None
        self._gpu_timing_active: bool = False

        self._entered: bool = False
        self._recording: bool = False
        self._step_num: int = 0
        self._current_action: ProfilerAction = ProfilerAction.NONE

        self._dispatch_mode: _AuroraDispatchMode | None = None
        self._func_mode: _AuroraFunctionMode | None = None
        self._tls = threading.local()
        self._main_tid: int = threading.get_ident()
        self._main_scope_stack: list[_RawScopeRecord] = []
        self._record_lock = threading.Lock()
        self._hooked_grad_fns: set[int] = set()

        # Stream timestamp chaining state (halves Vulkan barriers & query pools)
        self._last_gpu_end_ev: Any = None
        self._last_gpu_end_ns: int = 0
        self._last_gpu_scope: str = ""
        self._last_gpu_tid: int = 0

        # Raw (unresolved) per-window state
        self._anchor_ev: Any = None
        self._t0_ns: int = 0
        self._t1_ns: int = 0
        self._raw_ops: list[_RawOpRecord] = []
        self._raw_scopes: list[_RawScopeRecord] = []
        self._mem_samples: list[tuple[int, int, int]] = []
        self._start_mem_alloc: int = 0
        self._start_mem_res: int = 0
        self._end_mem_alloc: int = 0
        self._end_mem_res: int = 0
        self._peak_mem_alloc: int = 0
        self._peak_mem_res: int = 0
        self._start_fallbacks: int = 0
        self._end_fallbacks: int = 0

        # Resolved state
        self._resolved_ops: list[ProfileEvent] = []
        self._resolved_scopes: list[ScopeEvent] = []
        self._resolved_mem_samples: list[tuple[float, int, int]] = []
        self._summary_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Context manager & manual lifecycle
    # ------------------------------------------------------------------

    def __enter__(self) -> AuroraProfiler:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def start(self) -> None:
        """Enter profiling context (or start step schedule at step 0)."""
        if self._entered:
            raise RuntimeError("AuroraProfiler is already active.")
        self._entered = True
        self._step_num = 0
        if not self.enabled:
            return

        self._aurora_ns = _get_aurora_ns()
        self._event_cls = getattr(self._aurora_ns, "Event", None)
        avail_fn = getattr(self._aurora_ns, "is_available", None)
        has_gpu = bool(avail_fn()) if callable(avail_fn) else True
        self._gpu_timing_active = bool(
            self.with_gpu_timestamps and has_gpu and callable(self._event_cls)
        )

        with _ACTIVE_LOCK:
            _ACTIVE_PROFILERS.append(self)

        if self._schedule is None:
            self._current_action = ProfilerAction.RECORD
            self._begin_window()
        else:
            self._current_action = self._schedule(self._step_num)
            if self._current_action in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE):
                self._begin_window()

    def stop(self) -> None:
        """Exit profiling context, perform the single exit sync, and resolve GPU timestamps."""
        if not self._entered:
            return
        self._entered = False
        try:
            if self._recording:
                self._end_window(invoke_callback=(self._schedule is None))
        finally:
            with _ACTIVE_LOCK:
                if self in _ACTIVE_PROFILERS:
                    _ACTIVE_PROFILERS.remove(self)
            self._detach_modes()

    def step(self) -> None:
        """Advance step counter when using ``schedule(...)``."""
        if not self._entered or not self.enabled:
            return
        if self._schedule is None:
            self._step_num += 1
            return

        prev_action = self._current_action
        if prev_action == ProfilerAction.RECORD_AND_SAVE and self._recording:
            self._end_window(invoke_callback=True)

        self._step_num += 1
        next_action = self._schedule(self._step_num)
        self._current_action = next_action

        if next_action in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE):
            if not self._recording:
                self._begin_window()
        else:
            if self._recording:
                self._end_window(invoke_callback=False)

    # ------------------------------------------------------------------
    # Window start / finish (exactly ONE sync at start, ONE sync at end)
    # ------------------------------------------------------------------

    def _reset_chain(self) -> None:
        self._last_gpu_end_ev = None
        self._last_gpu_end_ns = 0
        self._last_gpu_scope = ""
        self._last_gpu_tid = 0

    def _begin_window(self) -> None:
        self._raw_ops.clear()
        self._raw_scopes.clear()
        self._mem_samples.clear()
        self._resolved_ops.clear()
        self._resolved_scopes.clear()
        self._resolved_mem_samples.clear()
        self._summary_cache.clear()
        self._hooked_grad_fns.clear()
        self._reset_chain()
        self._main_tid = threading.get_ident()
        self._main_scope_stack = []
        self._tls.scope_stack = []
        self._tls.dispatch_stack = []
        self._tls.bwd_hook_stack = []
        self._tls.in_hook = False

        aurora_ns = self._aurora_ns
        self._start_fallbacks = _cpu_fallback_count(aurora_ns)

        # Single entry sync + hardware timestamp anchor:
        # Synchronizing anchor_ev immediately after recording flushes the
        # anchor timestamp onto the GPU right at t0_ns so deferred Vulkan
        # command-buffer batching never skews GPU events relative to CPU.
        sync_fn = getattr(aurora_ns, "synchronize", None)
        if callable(sync_fn):
            sync_fn(self._device)

        if self._gpu_timing_active:
            anchor = self._event_cls(enable_timing=True)
            anchor.record()
            anchor.synchronize()
            self._anchor_ev = anchor
        else:
            self._anchor_ev = None

        self._t0_ns = time.perf_counter_ns()

        if self.profile_memory:
            alloc, res = _memory_snapshot(aurora_ns)
            self._start_mem_alloc = alloc
            self._start_mem_res = res
            self._mem_samples.append((self._t0_ns, alloc, res))

        self._recording = True
        self._attach_modes()

    def _end_window(self, *, invoke_callback: bool) -> None:
        self._recording = False
        self._detach_modes()
        self._reset_chain()
        self._hooked_grad_fns.clear()

        aurora_ns = self._aurora_ns
        sync_fn = getattr(aurora_ns, "synchronize", None)
        if callable(sync_fn):
            sync_fn(self._device)

        self._t1_ns = time.perf_counter_ns()
        self._end_fallbacks = _cpu_fallback_count(aurora_ns)

        if self.profile_memory:
            alloc, res = _memory_snapshot(aurora_ns)
            self._end_mem_alloc = alloc
            self._end_mem_res = res
            self._mem_samples.append((self._t1_ns, alloc, res))
            peak_alloc, peak_res = _peak_memory_snapshot(aurora_ns)
            self._peak_mem_alloc = max(peak_alloc, alloc, self._start_mem_alloc)
            self._peak_mem_res = max(peak_res, res, self._start_mem_res)

        self._resolve_events()

        if invoke_callback and self._on_trace_ready is not None:
            self._on_trace_ready(self)

    def _attach_modes(self) -> None:
        if self._dispatch_mode is None:
            dmode = _AuroraDispatchMode(self)
            dmode.__enter__()
            self._dispatch_mode = dmode
        if self._func_mode is None:
            fmap = _build_autograd_func_map()
            if fmap:
                fmode = _AuroraFunctionMode(self, fmap)
                fmode.__enter__()
                self._func_mode = fmode

    def _detach_modes(self) -> None:
        fmode = self._func_mode
        if fmode is not None:
            self._func_mode = None
            fmode.__exit__(None, None, None)
        dmode = self._dispatch_mode
        if dmode is not None:
            self._dispatch_mode = None
            dmode.__exit__(None, None, None)

    # ------------------------------------------------------------------
    # Hot path: scope tracking, __torch_dispatch__, & Autograd op hooks
    # (ZERO synchronization!)
    # ------------------------------------------------------------------

    def _get_scope_stack(self) -> list[_RawScopeRecord]:
        stack = getattr(self._tls, "scope_stack", None)
        if stack is None:
            stack = []
            self._tls.scope_stack = stack
        return stack

    def _get_dispatch_stack(self) -> list[int]:
        stack = getattr(self._tls, "dispatch_stack", None)
        if stack is None:
            stack = []
            self._tls.dispatch_stack = stack
        return stack

    def _get_bwd_hook_stack(self) -> list[tuple[int, _RawOpRecord, bool]]:
        stack = getattr(self._tls, "bwd_hook_stack", None)
        if stack is None:
            stack = []
            self._tls.bwd_hook_stack = stack
        return stack

    def _current_scope_path(self) -> str:
        stack = self._get_scope_stack()
        if stack:
            return stack[0].name if len(stack) == 1 else "/".join(s.name for s in stack)
        # Autograd backward worker threads inherit the owning thread's scope
        # (e.g. "backward") so C++ backward kernels are attributed accurately.
        ms = self._main_scope_stack
        if ms:
            return ms[0].name if len(ms) == 1 else "/".join(s.name for s in ms)
        return ""

    def _enter_scope(self, name: str) -> _RawScopeRecord | None:
        if not self._recording:
            return None
        tid = threading.get_ident()
        stack = self._get_scope_stack()
        depth = len(stack)

        prev_hook = getattr(self._tls, "in_hook", False)
        self._tls.in_hook = True
        try:
            start_ev = None
            if self._gpu_timing_active:
                start_ev = self._event_cls(enable_timing=True)
                start_ev.record()
            now_ns = time.perf_counter_ns()
            self._reset_chain()
            if start_ev is not None:
                # Chain the very first op inside this scope directly off start_ev!
                self._last_gpu_end_ev = start_ev
                self._last_gpu_end_ns = now_ns
                self._last_gpu_tid = tid
            alloc = res = 0
            if self.profile_memory:
                alloc, res = _memory_snapshot(self._aurora_ns)
            rec = _RawScopeRecord(
                name=name,
                depth=depth,
                os_tid=tid,
                cpu_start_ns=now_ns,
                start_ev=start_ev,
                mem_alloc_start=alloc,
                mem_res_start=res,
            )
            stack.append(rec)
            if tid == self._main_tid:
                self._main_scope_stack.append(rec)
            self._last_gpu_scope = self._current_scope_path()
            with self._record_lock:
                self._raw_scopes.append(rec)
                if self.profile_memory:
                    self._mem_samples.append((now_ns, alloc, res))
            return rec
        finally:
            self._tls.in_hook = prev_hook

    def _exit_scope(self, rec: _RawScopeRecord) -> None:
        tid = threading.get_ident()
        prev_hook = getattr(self._tls, "in_hook", False)
        self._tls.in_hook = True
        try:
            if self._recording:
                end_ev = None
                if self._gpu_timing_active:
                    end_ev = self._event_cls(enable_timing=True)
                    end_ev.record()
                now_ns = time.perf_counter_ns()
                rec.cpu_end_ns = now_ns
                rec.end_ev = end_ev
                self._reset_chain()
                if self.profile_memory:
                    alloc, res = _memory_snapshot(self._aurora_ns)
                    rec.mem_alloc_end = alloc
                    rec.mem_res_end = res
                    with self._record_lock:
                        self._mem_samples.append((now_ns, alloc, res))
            else:
                if rec.cpu_end_ns == 0:
                    rec.cpu_end_ns = time.perf_counter_ns()

            stack = self._get_scope_stack()
            if stack and stack[-1] is rec:
                stack.pop()
            elif rec in stack:
                stack.remove(rec)
            if tid == self._main_tid:
                if self._main_scope_stack and self._main_scope_stack[-1] is rec:
                    self._main_scope_stack.pop()
                elif rec in self._main_scope_stack:
                    self._main_scope_stack.remove(rec)
        finally:
            self._tls.in_hook = prev_hook

    def _acquire_start_event(self, depth: int, scope: str, tid: int, now_ns: int) -> Any:
        """Reuse previous end_ev on tight back-to-back depth-0 ops (halves barriers)."""
        if (
            self.chain_gpu_events
            and depth == 0
            and self._last_gpu_end_ev is not None
            and tid == self._last_gpu_tid
            and scope == self._last_gpu_scope
            and (now_ns - self._last_gpu_end_ns) <= _CHAIN_MAX_HOST_GAP_NS
        ):
            ev = self._last_gpu_end_ev
            self._last_gpu_end_ev = None
            return ev
        ev = self._event_cls(enable_timing=True)
        ev.record()
        return ev

    def _record_end_event(self, depth: int, scope: str, tid: int) -> tuple[Any, int]:
        ev = self._event_cls(enable_timing=True)
        ev.record()
        now_ns = time.perf_counter_ns()
        if self.chain_gpu_events and depth == 0:
            self._last_gpu_end_ev = ev
            self._last_gpu_end_ns = now_ns
            self._last_gpu_scope = scope
            self._last_gpu_tid = tid
        else:
            self._last_gpu_end_ev = None
        return ev, now_ns

    def _attach_grad_fn_hooks(
        self,
        op_name: str,
        out: Any,
        shapes: tuple[tuple[int, ...], ...],
        dtypes: tuple[str, ...],
        bwd_flops: int,
    ) -> None:
        """Attach prehook/hook on C++ autograd ``Node`` to time custom backward kernels."""
        grad_fn = None
        if isinstance(out, torch.Tensor):
            grad_fn = out.grad_fn
        elif isinstance(out, (tuple, list)):
            for item in out:
                if isinstance(item, torch.Tensor) and item.grad_fn is not None:
                    grad_fn = item.grad_fn
                    break
        if grad_fn is None:
            return
        gfid = id(grad_fn)
        if gfid in self._hooked_grad_fns:
            return
        self._hooked_grad_fns.add(gfid)

        prof_ref = weakref.ref(self)
        bwd_name = f"{op_name}_backward"

        def _prehook(grad_outputs: Any) -> None:
            prof = prof_ref()
            if prof is None or not prof._recording or getattr(prof._tls, "in_hook", False):
                return
            prof._tls.in_hook = True
            try:
                dstack = prof._get_dispatch_stack()
                parent_idx = dstack[-1] if dstack else -1
                depth = len(dstack)
                scope = prof._current_scope_path()
                tid = threading.get_ident()
                mem_before = 0
                if prof.profile_memory:
                    mem_before, _ = _memory_snapshot(prof._aurora_ns)
                rec = _RawOpRecord(
                    op_name=bwd_name,
                    scope=scope,
                    os_tid=tid,
                    depth=depth,
                    parent_idx=parent_idx,
                    is_view_op=False,
                    is_alloc_op=False,
                    cpu_start_ns=0,
                    cpu_end_ns=0,
                    start_ev=None,
                    end_ev=None,
                    mem_alloc_before=mem_before,
                    mem_alloc_after=mem_before,
                    mem_res_after=0,
                    input_shapes=shapes,
                    dtypes=dtypes,
                    flops=bwd_flops,
                )
                with prof._record_lock:
                    my_idx = len(prof._raw_ops)
                    prof._raw_ops.append(rec)
                sstack = prof._get_scope_stack()
                if sstack:
                    sstack[-1].op_count += 1
                elif prof._main_scope_stack:
                    prof._main_scope_stack[-1].op_count += 1

                now_ns = time.perf_counter_ns()
                time_gpu = prof._gpu_timing_active
                if time_gpu:
                    rec.start_ev = prof._acquire_start_event(depth, scope, tid, now_ns)
                dstack.append(my_idx)
                prof._get_bwd_hook_stack().append((my_idx, rec, time_gpu))
                rec.cpu_start_ns = time.perf_counter_ns()
            finally:
                prof._tls.in_hook = False

        def _posthook(grad_inputs: Any, grad_outputs: Any) -> None:
            prof = prof_ref()
            if prof is None:
                return
            hstack = prof._get_bwd_hook_stack()
            if not hstack:
                return
            prof._tls.in_hook = True
            try:
                my_idx, rec, time_gpu = hstack.pop()
                if time_gpu and prof._recording:
                    end_ev, end_ns = prof._record_end_event(rec.depth, rec.scope, rec.os_tid)
                    rec.end_ev = end_ev
                else:
                    end_ns = time.perf_counter_ns()
                rec.cpu_end_ns = end_ns
                if prof.profile_memory and prof._recording:
                    alloc_after, res_after = _memory_snapshot(prof._aurora_ns)
                    rec.mem_alloc_after = alloc_after
                    rec.mem_res_after = res_after
                    with prof._record_lock:
                        prof._mem_samples.append((end_ns, alloc_after, res_after))
                dstack = prof._get_dispatch_stack()
                if dstack and dstack[-1] == my_idx:
                    dstack.pop()
            finally:
                prof._tls.in_hook = False

        try:
            grad_fn.register_prehook(_prehook)
            grad_fn.register_hook(_posthook)
        except Exception:
            pass

    def _dispatch_autograd_op(
        self,
        op_name: str,
        func: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Intercept ``AutogradPrivateUse1`` and custom ``torch_aurora::*`` ops."""
        if not self._recording or getattr(self._tls, "in_hook", False):
            return func(*args, **kwargs)
        dstack = self._get_dispatch_stack()
        if dstack and self._raw_ops[dstack[-1]].op_name == op_name:
            return func(*args, **kwargs)
        if not _has_aurora_tensor_or_device(args, kwargs):
            return func(*args, **kwargs)

        self._tls.in_hook = True
        shapes: tuple[tuple[int, ...], ...] = ()
        dtypes: tuple[str, ...] = ()
        flops = 0
        mem_before = 0
        time_gpu = self._gpu_timing_active

        try:
            if self.record_shapes:
                shapes, dtypes = _extract_shapes_and_dtypes(args, kwargs)
            if self.with_flops:
                flops = _estimate_flops(op_name, args, kwargs)
            if self.profile_memory:
                mem_before, _ = _memory_snapshot(self._aurora_ns)

            dstack = self._get_dispatch_stack()
            parent_idx = dstack[-1] if dstack else -1
            depth = len(dstack)
            scope = self._current_scope_path()
            tid = threading.get_ident()

            rec = _RawOpRecord(
                op_name=op_name,
                scope=scope,
                os_tid=tid,
                depth=depth,
                parent_idx=parent_idx,
                is_view_op=False,
                is_alloc_op=False,
                cpu_start_ns=0,
                cpu_end_ns=0,
                start_ev=None,
                end_ev=None,
                mem_alloc_before=mem_before,
                mem_alloc_after=mem_before,
                mem_res_after=0,
                input_shapes=shapes,
                dtypes=dtypes,
                flops=flops,
            )
            with self._record_lock:
                my_idx = len(self._raw_ops)
                self._raw_ops.append(rec)

            sstack = self._get_scope_stack()
            if sstack:
                sstack[-1].op_count += 1
            elif self._main_scope_stack:
                self._main_scope_stack[-1].op_count += 1

            now_ns = time.perf_counter_ns()
            if time_gpu:
                rec.start_ev = self._acquire_start_event(depth, scope, tid, now_ns)
            dstack.append(my_idx)
            rec.cpu_start_ns = time.perf_counter_ns()
        finally:
            self._tls.in_hook = False

        out = None
        try:
            out = func(*args, **kwargs)
        finally:
            self._tls.in_hook = True
            try:
                if time_gpu:
                    end_ev, end_ns = self._record_end_event(depth, scope, tid)
                    rec.end_ev = end_ev
                else:
                    end_ns = time.perf_counter_ns()
                rec.cpu_end_ns = end_ns
                if self.profile_memory:
                    alloc_after, res_after = _memory_snapshot(self._aurora_ns)
                    rec.mem_alloc_after = alloc_after
                    rec.mem_res_after = res_after
                    with self._record_lock:
                        self._mem_samples.append((end_ns, alloc_after, res_after))
                if dstack and dstack[-1] == my_idx:
                    dstack.pop()
                if out is not None and torch.is_grad_enabled():
                    bwd_flops = _estimate_backward_flops(op_name, flops) if self.with_flops else 0
                    self._attach_grad_fn_hooks(op_name, out, shapes, dtypes, bwd_flops)
            finally:
                self._tls.in_hook = False

        return out

    def _dispatch(self, func: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if not self._recording or getattr(self._tls, "in_hook", False):
            return func(*args, **kwargs)

        has_aurora_in = _has_aurora_tensor_or_device(args, kwargs)
        if not has_aurora_in:
            # Fast path for pure-CPU ops: execute directly, only capture if a
            # factory op unexpectedly returned an Aurora tensor.
            t_start = time.perf_counter_ns()
            out = func(*args, **kwargs)
            if not _has_aurora_output(out):
                return out
            t_end = time.perf_counter_ns()
            self._tls.in_hook = True
            try:
                op_name, is_view, is_alloc = _normalize_op_name(func)
                if is_view and not self.record_view_ops:
                    return out
                shapes, dtypes = (
                    _extract_shapes_and_dtypes(args, kwargs) if self.record_shapes else ((), ())
                )
                alloc = res = 0
                if self.profile_memory and not is_view:
                    alloc, res = _memory_snapshot(self._aurora_ns)
                dstack = self._get_dispatch_stack()
                parent_idx = dstack[-1] if dstack else -1
                rec = _RawOpRecord(
                    op_name=op_name,
                    scope=self._current_scope_path(),
                    os_tid=threading.get_ident(),
                    depth=len(dstack),
                    parent_idx=parent_idx,
                    is_view_op=is_view,
                    is_alloc_op=is_alloc,
                    cpu_start_ns=t_start,
                    cpu_end_ns=t_end,
                    start_ev=None,
                    end_ev=None,
                    mem_alloc_before=alloc,
                    mem_alloc_after=alloc,
                    mem_res_after=res,
                    input_shapes=shapes,
                    dtypes=dtypes,
                    flops=_estimate_flops(op_name, args, kwargs) if self.with_flops else 0,
                )
                with self._record_lock:
                    self._raw_ops.append(rec)
                    if self.profile_memory and not is_view:
                        self._mem_samples.append((t_end, alloc, res))
            finally:
                self._tls.in_hook = False
            return out

        # Aurora op path — ZERO synchronization!
        self._tls.in_hook = True
        op_name, is_view, is_alloc = _normalize_op_name(func)
        if is_view and not self.record_view_ops:
            self._tls.in_hook = False
            return func(*args, **kwargs)

        time_gpu = self._gpu_timing_active and (not is_view) and (not is_alloc)
        track_mem = self.profile_memory and (not is_view)
        shapes: tuple[tuple[int, ...], ...] = ()
        dtypes: tuple[str, ...] = ()
        flops = 0
        mem_before = 0

        try:
            if self.record_shapes:
                shapes, dtypes = _extract_shapes_and_dtypes(args, kwargs)
            if self.with_flops and time_gpu:
                flops = _estimate_flops(op_name, args, kwargs)
            if track_mem:
                mem_before, _ = _memory_snapshot(self._aurora_ns)

            dstack = self._get_dispatch_stack()
            parent_idx = dstack[-1] if dstack else -1
            depth = len(dstack)
            scope = self._current_scope_path()
            tid = threading.get_ident()

            rec = _RawOpRecord(
                op_name=op_name,
                scope=scope,
                os_tid=tid,
                depth=depth,
                parent_idx=parent_idx,
                is_view_op=is_view,
                is_alloc_op=is_alloc,
                cpu_start_ns=0,
                cpu_end_ns=0,
                start_ev=None,
                end_ev=None,
                mem_alloc_before=mem_before,
                mem_alloc_after=mem_before,
                mem_res_after=0,
                input_shapes=shapes,
                dtypes=dtypes,
                flops=flops,
            )
            with self._record_lock:
                my_idx = len(self._raw_ops)
                self._raw_ops.append(rec)

            sstack = self._get_scope_stack()
            if sstack:
                sstack[-1].op_count += 1
            elif self._main_scope_stack:
                self._main_scope_stack[-1].op_count += 1

            now_ns = time.perf_counter_ns()
            if time_gpu:
                rec.start_ev = self._acquire_start_event(depth, scope, tid, now_ns)

            dstack.append(my_idx)
            rec.cpu_start_ns = time.perf_counter_ns()
        finally:
            self._tls.in_hook = False

        try:
            out = func(*args, **kwargs)
        finally:
            self._tls.in_hook = True
            try:
                if time_gpu:
                    end_ev, end_ns = self._record_end_event(depth, scope, tid)
                    rec.end_ev = end_ev
                else:
                    end_ns = time.perf_counter_ns()
                rec.cpu_end_ns = end_ns
                if track_mem:
                    alloc_after, res_after = _memory_snapshot(self._aurora_ns)
                    rec.mem_alloc_after = alloc_after
                    rec.mem_res_after = res_after
                    with self._record_lock:
                        self._mem_samples.append((end_ns, alloc_after, res_after))
                if dstack and dstack[-1] == my_idx:
                    dstack.pop()
            finally:
                self._tls.in_hook = False

        return out

    # ------------------------------------------------------------------
    # Post-sync event resolution (runs once after single __exit__ sync)
    # ------------------------------------------------------------------

    def _safe_elapsed_us(self, start_ev: Any, end_ev: Any) -> float:
        if start_ev is None or end_ev is None:
            return 0.0
        try:
            ms = float(start_ev.elapsed_time(end_ev))
        except Exception:
            return 0.0
        if ms != ms:  # NaN guard
            return 0.0
        return max(0.0, ms * 1000.0)

    def _resolve_events(self) -> None:
        t0 = self._t0_ns
        anchor = self._anchor_ev
        n_ops = len(self._raw_ops)

        # Cache anchor->ev elapsed_time by event id (chained events share handles)
        anchor_cache: dict[int, float] = {}

        def _from_anchor(ev: Any) -> float:
            if anchor is None or ev is None:
                return 0.0
            eid = id(ev)
            cached = anchor_cache.get(eid)
            if cached is not None:
                return cached
            val = self._safe_elapsed_us(anchor, ev)
            anchor_cache[eid] = val
            return val

        resolved: list[ProfileEvent] = []
        child_cpu = [0.0] * n_ops
        child_gpu = [0.0] * n_ops
        child_mem = [0] * n_ops
        gpu_intervals: list[tuple[float, float]] = []

        for idx, raw in enumerate(self._raw_ops):
            cpu_start_us = max(0.0, (raw.cpu_start_ns - t0) / 1000.0)
            cpu_dur_us = max(0.0, (raw.cpu_end_ns - raw.cpu_start_ns) / 1000.0)
            has_gpu = (
                anchor is not None and raw.start_ev is not None and raw.end_ev is not None
            )
            if has_gpu:
                gpu_start_us = _from_anchor(raw.start_ev)
                gpu_dur_us = self._safe_elapsed_us(raw.start_ev, raw.end_ev)
            else:
                gpu_start_us = 0.0
                gpu_dur_us = 0.0

            mem_delta = raw.mem_alloc_after - raw.mem_alloc_before

            ev = ProfileEvent(
                op_name=raw.op_name,
                scope=raw.scope,
                os_tid=raw.os_tid,
                depth=raw.depth,
                parent_idx=raw.parent_idx,
                is_view_op=raw.is_view_op,
                is_alloc_op=raw.is_alloc_op,
                has_gpu_event=has_gpu,
                cpu_start_us=cpu_start_us,
                cpu_dur_us=cpu_dur_us,
                self_cpu_dur_us=cpu_dur_us,
                gpu_start_us=gpu_start_us,
                gpu_dur_us=gpu_dur_us,
                self_gpu_dur_us=gpu_dur_us,
                mem_alloc_bytes=raw.mem_alloc_after,
                mem_res_bytes=raw.mem_res_after,
                mem_delta_bytes=mem_delta,
                self_mem_delta_bytes=mem_delta,
                input_shapes=raw.input_shapes,
                dtypes=raw.dtypes,
                flops=raw.flops,
            )
            resolved.append(ev)

            if 0 <= raw.parent_idx < n_ops:
                child_cpu[raw.parent_idx] += cpu_dur_us
                child_gpu[raw.parent_idx] += gpu_dur_us
                child_mem[raw.parent_idx] += mem_delta

            if has_gpu and gpu_dur_us > 0.0:
                gpu_intervals.append((gpu_start_us, gpu_start_us + gpu_dur_us))

        for idx, ev in enumerate(resolved):
            ev.self_cpu_dur_us = max(0.0, ev.cpu_dur_us - child_cpu[idx])
            ev.self_gpu_dur_us = max(0.0, ev.gpu_dur_us - child_gpu[idx])
            ev.self_mem_delta_bytes = ev.mem_delta_bytes - child_mem[idx]

        # Resolve user record_function scopes
        resolved_scopes: list[ScopeEvent] = []
        for sraw in self._raw_scopes:
            end_ns = sraw.cpu_end_ns if sraw.cpu_end_ns >= sraw.cpu_start_ns else self._t1_ns
            s_cpu_start = max(0.0, (sraw.cpu_start_ns - t0) / 1000.0)
            s_cpu_dur = max(0.0, (end_ns - sraw.cpu_start_ns) / 1000.0)
            if anchor is not None and sraw.start_ev is not None and sraw.end_ev is not None:
                s_gpu_start = _from_anchor(sraw.start_ev)
                s_gpu_dur = self._safe_elapsed_us(sraw.start_ev, sraw.end_ev)
            else:
                s_gpu_start = 0.0
                s_gpu_dur = 0.0
            resolved_scopes.append(
                ScopeEvent(
                    name=sraw.name,
                    depth=sraw.depth,
                    os_tid=sraw.os_tid,
                    cpu_start_us=s_cpu_start,
                    cpu_dur_us=s_cpu_dur,
                    gpu_start_us=s_gpu_start,
                    gpu_dur_us=s_gpu_dur,
                    mem_alloc_start=sraw.mem_alloc_start,
                    mem_alloc_end=sraw.mem_alloc_end,
                    mem_res_end=sraw.mem_res_end,
                    op_count=sraw.op_count,
                )
            )

        # Deduplicate consecutive unchanged memory samples while preserving endpoints
        resolved_mem: list[tuple[float, int, int]] = []
        if self._mem_samples:
            sorted_samples = sorted(self._mem_samples, key=lambda x: x[0])
            last_pair: tuple[int, int] | None = None
            total_n = len(sorted_samples)
            for i, (ts_ns, alloc, res) in enumerate(sorted_samples):
                pair = (alloc, res)
                if i == 0 or i == total_n - 1 or pair != last_pair:
                    resolved_mem.append((max(0.0, (ts_ns - t0) / 1000.0), alloc, res))
                    last_pair = pair

        # Release ALL Vulkan event handles immediately so query pools are freed
        self._anchor_ev = None
        self._reset_chain()
        self._raw_ops.clear()
        self._raw_scopes.clear()
        self._mem_samples.clear()

        self._resolved_ops = resolved
        self._resolved_scopes = resolved_scopes
        self._resolved_mem_samples = resolved_mem

        # Compute summary metrics
        wall_ms = max(0.0, (self._t1_ns - self._t0_ns) / 1e6)
        gpu_busy_us = _union_interval_duration(gpu_intervals)
        gpu_busy_ms = gpu_busy_us / 1000.0
        if gpu_intervals:
            gpu_span_us = max(e for _, e in gpu_intervals) - min(s for s, _ in gpu_intervals)
            gpu_span_ms = max(0.0, gpu_span_us / 1000.0)
        else:
            gpu_span_ms = 0.0
        gpu_util_pct = min(100.0, (100.0 * gpu_busy_ms / wall_ms)) if wall_ms > 0.0 else 0.0

        gpu_ops = sum(1 for e in resolved if e.has_gpu_event)
        view_ops = sum(1 for e in resolved if e.is_view_op)
        alloc_ops = sum(1 for e in resolved if e.is_alloc_op)

        self._summary_cache = {
            "wall_time_ms": wall_ms,
            "gpu_busy_ms": gpu_busy_ms,
            "gpu_span_ms": gpu_span_ms,
            "gpu_utilization_pct": gpu_util_pct,
            "self_gpu_time_total_ms": sum(e.self_gpu_dur_us for e in resolved) / 1000.0,
            "self_cpu_time_total_ms": sum(e.self_cpu_dur_us for e in resolved) / 1000.0,
            "total_ops": len(resolved),
            "gpu_ops": gpu_ops,
            "view_ops": view_ops,
            "alloc_ops": alloc_ops,
            "scope_count": len(resolved_scopes),
            "cpu_fallbacks": max(0, self._end_fallbacks - self._start_fallbacks),
            "start_memory_allocated_mib": self._start_mem_alloc / _MIB,
            "end_memory_allocated_mib": self._end_mem_alloc / _MIB,
            "peak_memory_allocated_mib": self._peak_mem_alloc / _MIB,
            "peak_memory_reserved_mib": self._peak_mem_res / _MIB,
            "peak_memory_allocated_bytes": self._peak_mem_alloc,
            "peak_memory_reserved_bytes": self._peak_mem_res,
            "scopes": [
                {
                    "name": s.name,
                    "cpu_time_ms": s.cpu_dur_us / 1000.0,
                    "gpu_time_ms": s.gpu_dur_us / 1000.0,
                    "op_count": s.op_count,
                }
                for s in resolved_scopes
            ],
        }

    # ------------------------------------------------------------------
    # Querying, Aggregation & Reporting
    # ------------------------------------------------------------------

    def events(self) -> list[ProfileEvent]:
        """Return resolved per-op :class:`ProfileEvent` records."""
        return list(self._resolved_ops)

    def user_scopes(self) -> list[ScopeEvent]:
        """Return resolved ``record_function`` :class:`ScopeEvent` records."""
        return list(self._resolved_scopes)

    def key_averages(self, group_by_input_shape: bool = False) -> EventList:
        """Aggregate per-op metrics into a PyTorch-style :class:`EventList`."""
        grouped: dict[Any, FunctionEventAvg] = {}
        for ev in self._resolved_ops:
            gkey: Any = (ev.op_name, ev.input_shapes) if group_by_input_shape else ev.op_name
            agg = grouped.get(gkey)
            if agg is None:
                agg = FunctionEventAvg(
                    key=ev.op_name,
                    input_shapes=ev.input_shapes if group_by_input_shape else (),
                    is_view_op=ev.is_view_op,
                    is_alloc_op=ev.is_alloc_op,
                )
                grouped[gkey] = agg
            agg.count += 1
            if ev.has_gpu_event:
                agg.gpu_count += 1
            agg.cpu_time_total += ev.cpu_dur_us
            agg.self_cpu_time_total += ev.self_cpu_dur_us
            agg.gpu_time_total += ev.gpu_dur_us
            agg.self_gpu_time_total += ev.self_gpu_dur_us
            agg.memory_delta += ev.mem_delta_bytes
            agg.self_memory_delta += ev.self_mem_delta_bytes
            agg.flops += ev.flops

        return EventList(
            grouped.values(),
            summary=self._summary_cache,
            group_by_input_shape=group_by_input_shape,
            with_flops=self.with_flops,
            profile_memory=self.profile_memory,
        )

    def summary(self, top_n: int = 10) -> dict[str, Any]:
        """Return a structured summary dictionary including top GPU-time ops."""
        out = dict(self._summary_cache)
        avgs = sorted(
            self.key_averages(),
            key=lambda e: (e.self_gpu_time_total, e.self_cpu_time_total),
            reverse=True,
        )
        out["top_ops"] = [e.to_dict() for e in avgs[:top_n]]
        return out

    # ------------------------------------------------------------------
    # Perfetto / Chrome Trace JSON Export
    # ------------------------------------------------------------------

    def build_chrome_trace(self) -> dict[str, Any]:
        """Build a Chrome Trace Event Format dictionary compatible with Perfetto."""
        trace_events: list[dict[str, Any]] = []

        # 1. Process & thread metadata events (ph: "M")
        trace_events.extend(
            [
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": _PID,
                    "args": {"name": "Aurora PyTorch Profiler"},
                },
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": _PID,
                    "tid": _TID_SCOPES,
                    "args": {"name": "User Scopes"},
                },
                {
                    "name": "thread_sort_index",
                    "ph": "M",
                    "pid": _PID,
                    "tid": _TID_SCOPES,
                    "args": {"sort_index": 1},
                },
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": _PID,
                    "tid": _TID_CPU,
                    "args": {"name": "CPU (Python/ATen)"},
                },
                {
                    "name": "thread_sort_index",
                    "ph": "M",
                    "pid": _PID,
                    "tid": _TID_CPU,
                    "args": {"sort_index": 2},
                },
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": _PID,
                    "tid": _TID_GPU,
                    "args": {"name": "GPU (Aurora Vulkan Stream)"},
                },
                {
                    "name": "thread_sort_index",
                    "ph": "M",
                    "pid": _PID,
                    "tid": _TID_GPU,
                    "args": {"sort_index": 3},
                },
            ]
        )

        # Map any distinct worker OS threads onto dedicated CPU tracks.
        worker_tid_map: dict[int, int] = {}
        next_worker_tid = _TID_WORKER_BASE
        for ev in self._resolved_ops:
            if ev.os_tid != self._main_tid and ev.os_tid not in worker_tid_map:
                worker_tid_map[ev.os_tid] = next_worker_tid
                trace_events.append(
                    {
                        "name": "thread_name",
                        "ph": "M",
                        "pid": _PID,
                        "tid": next_worker_tid,
                        "args": {"name": f"CPU (Autograd Worker {next_worker_tid - _TID_WORKER_BASE + 1})"},
                    }
                )
                trace_events.append(
                    {
                        "name": "thread_sort_index",
                        "ph": "M",
                        "pid": _PID,
                        "tid": next_worker_tid,
                        "args": {"sort_index": 2 + (next_worker_tid - _TID_WORKER_BASE + 1)},
                    }
                )
                next_worker_tid += 1

        # 2. User record_function scopes (tid = _TID_SCOPES)
        for s in self._resolved_scopes:
            s_args: dict[str, Any] = {
                "op_count": s.op_count,
                "gpu_start_us": round(s.gpu_start_us, 3),
                "gpu_time_us": round(s.gpu_dur_us, 3),
            }
            if self.profile_memory:
                s_args["mem_allocated_start_mib"] = round(s.mem_alloc_start / _MIB, 3)
                s_args["mem_allocated_end_mib"] = round(s.mem_alloc_end / _MIB, 3)
                s_args["mem_delta_bytes"] = s.mem_alloc_end - s.mem_alloc_start
            trace_events.append(
                {
                    "name": s.name,
                    "cat": "user_annotation",
                    "ph": "X",
                    "pid": _PID,
                    "tid": _TID_SCOPES,
                    "ts": round(s.cpu_start_us, 3),
                    "dur": round(s.cpu_dur_us, 3),
                    "args": s_args,
                }
            )

        # 3. CPU ops, GPU hardware-timed ops, and CPU->GPU flow arrows
        flow_id = 1
        last_top_gpu_end = 0.0

        for ev in self._resolved_ops:
            cpu_tid = _TID_CPU if ev.os_tid == self._main_tid else worker_tid_map[ev.os_tid]
            shapes_list = [list(s) for s in ev.input_shapes]
            dtypes_list = list(ev.dtypes)

            base_args: dict[str, Any] = {
                "op_name": ev.op_name,
                "scope": ev.scope,
                "input_shapes": shapes_list,
                "dtypes": dtypes_list,
                "mem_delta_bytes": ev.mem_delta_bytes,
                "is_view_op": ev.is_view_op,
            }
            if self.with_flops and ev.flops > 0:
                base_args["flops"] = ev.flops

            cpu_args = dict(base_args)
            cpu_args["gpu_time_us"] = round(ev.gpu_dur_us, 3)
            trace_events.append(
                {
                    "name": ev.op_name,
                    "cat": "cpu_op",
                    "ph": "X",
                    "pid": _PID,
                    "tid": cpu_tid,
                    "ts": round(ev.cpu_start_us, 3),
                    "dur": round(ev.cpu_dur_us, 3),
                    "args": cpu_args,
                }
            )

            if ev.has_gpu_event:
                gpu_ts = ev.gpu_start_us
                gpu_dur = ev.gpu_dur_us
                if ev.parent_idx < 0 and gpu_ts < last_top_gpu_end:
                    shift = last_top_gpu_end - gpu_ts
                    gpu_ts = last_top_gpu_end
                    gpu_dur = max(0.0, gpu_dur - shift)
                if ev.parent_idx < 0:
                    last_top_gpu_end = gpu_ts + gpu_dur

                gpu_args = dict(base_args)
                gpu_args["cpu_time_us"] = round(ev.cpu_dur_us, 3)
                gpu_args["queue_delay_us"] = round(gpu_ts - ev.cpu_start_us, 3)

                trace_events.append(
                    {
                        "name": ev.op_name,
                        "cat": "kernel",
                        "ph": "X",
                        "pid": _PID,
                        "tid": _TID_GPU,
                        "ts": round(gpu_ts, 3),
                        "dur": round(gpu_dur, 3),
                        "args": gpu_args,
                    }
                )

                # Flow arrow linking CPU dispatch -> asynchronous GPU execution
                trace_events.append(
                    {
                        "name": "cpu_to_gpu",
                        "cat": "ac2g",
                        "ph": "s",
                        "id": flow_id,
                        "pid": _PID,
                        "tid": cpu_tid,
                        "ts": round(ev.cpu_start_us, 3),
                    }
                )
                trace_events.append(
                    {
                        "name": "cpu_to_gpu",
                        "cat": "ac2g",
                        "ph": "f",
                        "bp": "e",
                        "id": flow_id,
                        "pid": _PID,
                        "tid": _TID_GPU,
                        "ts": round(gpu_ts, 3),
                    }
                )
                flow_id += 1

        # 4. Live GPU allocator memory counter timeline (ph: "C")
        if self.profile_memory:
            for ts_us, alloc, res in self._resolved_mem_samples:
                trace_events.append(
                    {
                        "name": "Aurora GPU Memory",
                        "cat": "memory",
                        "ph": "C",
                        "pid": _PID,
                        "ts": round(ts_us, 3),
                        "args": {
                            "Allocated (MiB)": round(alloc / _MIB, 3),
                            "Reserved (MiB)": round(res / _MIB, 3),
                        },
                    }
                )

        device_name = "Aurora HIP Device"
        if self._aurora_ns is not None:
            name_fn = getattr(self._aurora_ns, "get_device_name", None)
            if callable(name_fn):
                try:
                    device_name = str(name_fn())
                except Exception:
                    pass

        metadata = {
            "profiler": "torch_aurora.profiler",
            "device": "aurora:0" if self._device is None else str(self._device),
            "device_name": device_name,
            **{k: v for k, v in self._summary_cache.items() if k != "top_ops"},
        }

        return {
            "traceEvents": trace_events,
            "displayTimeUnit": "ms",
            "metadata": metadata,
        }

    def export_chrome_trace(self, path: str | os.PathLike[str]) -> Path:
        """Write a Perfetto / Chrome Trace JSON file and return its :class:`Path`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.build_chrome_trace()
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        return out_path


# Ergonomic alias matching `torch.profiler.profile(...)`
profile = AuroraProfiler
