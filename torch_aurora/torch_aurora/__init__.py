"""Aurora HIP as a PyTorch PrivateUse1 accelerator.

Once installed via ``pyproject.toml``, PyTorch autoloads this backend via the
``torch.backends`` entry point so ``device="aurora"`` works automatically
without an explicit ``import torch_aurora``. Explicit imports remain fully
idempotent.

With ``libaurora_train``, ``fused_rope`` accepts BHSD or BSHD activations and
``[S, R/2]`` or ``[1, 1, S, D]`` tables, ``fused_swiglu`` computes
``silu(gate) * up``, ``fused_residual_rms_norm`` computes
``(rms_norm(residual + addend, weight, eps), residual + addend)`` in a single
pass, and ``chunked_cross_entropy`` computes mean FP32 cross-entropy from
``[N, D]`` hidden states and ``[V, D]`` LM-head weights. By default, only
one chunk of logits is allocated.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys
from typing import Any


def _autoload() -> None:
    """Loading this module registers the device."""
    # A direct import can trigger PyTorch's entry point loader while this
    # module is only partly initialized. Registration below runs exactly once.


import torch  # noqa: E402


def _extend_package_path() -> None:
    """Support both CMake out-of-tree builds and editable pip installs.

    ``torch_aurora/CMakeLists.txt`` copies ``__init__.py`` next to ``_C.*.so``
    in ``build-torch-aurora/torch_aurora/`` while sibling Python modules
    (``fp8.py``, ``compile.py``) live in ``torch_aurora/torch_aurora/``.
    Conversely, an editable install points at ``torch_aurora/torch_aurora/``
    while ``_C.*.so`` may live in ``build-torch-aurora/torch_aurora/``.
    """
    pkg_dir = Path(__file__).resolve().parent
    candidates: list[Path] = []

    env_src = os.environ.get("TORCH_AURORA_SRC")
    if env_src:
        candidates.append(Path(env_src))
    env_build = os.environ.get("TORCH_AURORA_BUILD_DIR")
    if env_build:
        candidates.append(Path(env_build) / "torch_aurora")
        candidates.append(Path(env_build))

    # Relative layout when imported from <repo>/build-torch-aurora/torch_aurora
    # or <repo>/torch_aurora/torch_aurora.
    repo_root = pkg_dir.parent.parent
    candidates.append(repo_root / "torch_aurora" / "torch_aurora")
    candidates.append(repo_root / "build-torch-aurora" / "torch_aurora")

    for cand in candidates:
        cand_str = str(cand)
        if cand.is_dir() and cand_str not in __path__:
            __path__.append(cand_str)


_extend_package_path()


def _get_privateuse1_backend_name() -> str | None:
    getter = getattr(torch._C, "_get_privateuse1_backend_name", None)
    if callable(getter):
        try:
            return str(getter())
        except Exception:
            return None
    return None


def _register_backend() -> None:
    """Idempotently register the Aurora PrivateUse1 backend with PyTorch."""
    cur_name = _get_privateuse1_backend_name()
    if cur_name != "aurora":
        try:
            torch.utils.rename_privateuse1_backend("aurora")
        except RuntimeError:
            if _get_privateuse1_backend_name() != "aurora":
                raise


_register_backend()
from . import _C  # noqa: E402

if getattr(torch, "aurora", None) is not sys.modules[__name__]:
    try:
        torch._register_device_module("aurora", sys.modules[__name__])
    except RuntimeError:
        pass

if not hasattr(torch.Tensor, "aurora"):
    torch.utils.generate_methods_for_privateuse1_backend()


device_count = _C.device_count
strict_mode = _C.strict_mode
cpu_fallback_count = _C.cpu_fallback_count
Graph = _C.Graph
empty_cache = _C.empty_cache
initial_seed = _C.initial_seed

if hasattr(_C, "fused_rope"):
    fused_rope = _C.fused_rope
    fused_swiglu = _C.fused_swiglu
    chunked_cross_entropy = _C.chunked_cross_entropy
    if hasattr(torch.ops, "torch_aurora") and hasattr(
        torch.ops.torch_aurora, "fused_residual_rms_norm"
    ):
        fused_residual_rms_norm = torch.ops.torch_aurora.fused_residual_rms_norm


@dataclass(frozen=True)
class DeviceProperties:
    """Properties of an Aurora HIP accelerator device."""

    name: str
    total_memory: int
    multi_processor_count: int
    major: int
    minor: int
    warp_size: int
    gcnArchName: str


def is_available() -> bool:
    return bool(device_count() > 0)


def is_initialized() -> bool:
    return is_available()


def current_device() -> int:
    return 0


def _check(device: Any) -> None:
    if device is not None and device != 0 and torch.device(device) not in (
        torch.device("aurora"),
        torch.device("aurora:0"),
    ):
        raise ValueError(f"Invalid Aurora device {device}")


def set_device(device: Any) -> None:
    _check(device)


def synchronize(device: Any = None) -> None:
    _check(device)
    _C.synchronize()


def memory_stats(device: Any = None) -> dict[str, int]:
    _check(device)
    return _C.memory_stats()


def hip_malloc_count() -> int:
    return int(memory_stats()["hip_malloc_calls"])


def memory_allocated(device: Any = None) -> int:
    return int(memory_stats(device)["allocated_bytes"])


def max_memory_allocated(device: Any = None) -> int:
    return int(memory_stats(device)["max_allocated_bytes"])


def memory_reserved(device: Any = None) -> int:
    return int(memory_stats(device)["reserved_bytes"])


def max_memory_reserved(device: Any = None) -> int:
    return int(memory_stats(device)["peak_reserved_bytes"])


def reset_peak_memory_stats(device: Any = None) -> None:
    _check(device)
    _C.reset_peak()


def _fallback_total_memory() -> int:
    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                return page_size * phys_pages
        except (ValueError, OSError):
            pass
    return int(memory_reserved())


def mem_get_info(device: Any = None) -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` of global memory on the Aurora device."""
    _check(device)
    if hasattr(_C, "mem_get_info"):
        try:
            free, total = _C.mem_get_info()
        except TypeError:
            free, total = _C.mem_get_info(0)
        return (int(free), int(total))
    total = _fallback_total_memory()
    used = memory_allocated(device)
    free = max(0, total - used)
    return (int(free), int(total))


def _prop_get(obj: Any, names: tuple[str, ...], default: Any) -> Any:
    if isinstance(obj, dict):
        for k in names:
            if k in obj and obj[k] is not None:
                return obj[k]
        return default
    for k in names:
        if hasattr(obj, k):
            val = getattr(obj, k)
            if val is not None:
                return val
    return default


def get_device_properties(device: Any = None) -> DeviceProperties:
    """Return :class:`DeviceProperties` for the specified Aurora device."""
    _check(device)
    if hasattr(_C, "device_properties"):
        try:
            raw = _C.device_properties()
        except TypeError:
            raw = _C.device_properties(0)
        return DeviceProperties(
            name=str(_prop_get(raw, ("name",), "Aurora HIP Device")),
            total_memory=int(
                _prop_get(raw, ("total_memory", "totalGlobalMem"), mem_get_info(device)[1])
            ),
            multi_processor_count=int(
                _prop_get(raw, ("multi_processor_count", "multiProcessorCount"), 1)
            ),
            major=int(_prop_get(raw, ("major",), 9)),
            minor=int(_prop_get(raw, ("minor",), 0)),
            warp_size=int(_prop_get(raw, ("warp_size", "warpSize"), 32)),
            gcnArchName=str(_prop_get(raw, ("gcnArchName", "gcn_arch_name"), "aurora")),
        )
    _, total = mem_get_info(device)
    return DeviceProperties(
        name="Aurora HIP Device",
        total_memory=total,
        multi_processor_count=1,
        major=9,
        minor=0,
        warp_size=32,
        gcnArchName="aurora",
    )


def get_device_name(device: Any = None) -> str:
    return get_device_properties(device).name


def get_device_capability(device: Any = None) -> tuple[int, int]:
    props = get_device_properties(device)
    return (props.major, props.minor)


def is_bf16_supported(including_emulation: bool = True) -> bool:
    del including_emulation
    if hasattr(_C, "is_bf16_supported"):
        return bool(_C.is_bf16_supported())
    return is_available()


def _is_in_bad_fork() -> bool:
    return False


def manual_seed(seed: int) -> None:
    _C.manual_seed(int(seed) & ((1 << 64) - 1))


manual_seed_all = manual_seed


def get_rng_state(device: Any = None) -> torch.Tensor:
    _check(device)
    return torch.frombuffer(bytearray(_C.rng()), dtype=torch.uint8)


def set_rng_state(state: torch.Tensor, device: Any = None) -> None:
    _check(device)
    _C.set_rng(bytes(state.tolist()))


def get_amp_supported_dtype() -> list[torch.dtype]:
    return [torch.float16, torch.bfloat16]


class amp:
    @staticmethod
    def autocast(
        enabled: bool = True,
        dtype: torch.dtype = torch.float16,
        cache_enabled: bool = True,
    ):
        return torch.amp.autocast(
            "aurora",
            dtype=dtype,
            enabled=enabled,
            cache_enabled=cache_enabled,
        )

    class GradScaler(torch.amp.GradScaler):
        """Mixed-precision gradient scaler bound to ``device="aurora"``."""

        def __init__(
            self,
            init_scale: float = 2.0**16,
            growth_factor: float = 2.0,
            backoff_factor: float = 0.5,
            growth_interval: int = 2000,
            enabled: bool = True,
        ) -> None:
            super().__init__(
                "aurora",
                init_scale=init_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor,
                growth_interval=growth_interval,
                enabled=enabled,
            )


def Stream(device: Any = None, priority: int = 0):
    _check(device)
    return torch.Stream(device="aurora", priority=priority)


def Event(enable_timing: bool = False):
    return torch.Event(device="aurora", enable_timing=enable_timing)


def current_stream(device: Any = None):
    _check(device)
    return torch.accelerator.current_stream()


def default_stream(device: Any = None):
    _check(device)
    return torch.Stream(stream_id=0, device_index=0, device_type=current_stream().device_type)


def set_stream(s) -> None:
    _check(s.device)
    torch.accelerator.set_stream(s)


@contextlib.contextmanager
def stream(s):
    old = current_stream()
    set_stream(s)
    try:
        yield s
    finally:
        set_stream(old)


@contextlib.contextmanager
def graph(g):
    """Capture on the current stream. Keep static inputs alive for every replay."""
    g.capture_begin()
    try:
        yield g
    finally:
        g.capture_end()


for _op_name in ("adamw_8bit_step", "qlora_quantize", "qlora_linear", "flash_attn_varlen", "flash_attn_window", "moe_swiglu"):
    if hasattr(_C, _op_name):
        globals()[_op_name] = getattr(_C, _op_name)

_LAZY_NATIVE_SUBMODULES: frozenset[str] = frozenset(
    {
        "ane",
        "fp8",
        "gdn",
        "profiler",
    }
)

_LAZY_NATIVE_EXPORTS: dict[str, str] = {
    "FP8Linear": "fp8",
    "fp8_capabilities": "fp8",
    "fp8_dequantize_e4m3": "fp8",
    "fp8_linear": "fp8",
    "fp8_linear_train": "fp8",
    "fp8_quantize_e4m3": "fp8",
    "AneFrozenLoraLinear": "ane",
    "AneGeGLU": "ane",
    "AneGeluMLP": "ane",
    "AneLinear": "ane",
    "AneMultiLinear": "ane",
    "AneSharedSurface": "ane",
    "AneSwiGLU": "ane",
    "ane_available": "ane",
    "ane_clear_calibration_cache": "ane",
    "ane_device_info": "ane",
    "interop_caps": "ane",
    "affine_dequantize": "gdn",
    "affine_quantize": "gdn",
    "gdn_causal_conv1d": "gdn",
    "gdn_gated_rmsnorm": "gdn",
    "gdn_prefill": "gdn",
    "gdn_step": "gdn",
    "linear_affine": "gdn",
    "linear_int8_act": "gdn",
    "linear_nvfp4": "gdn",
    "lora_add": "gdn",
    "moe_affine_grouped_gemm": "gdn",
    "moe_sorted_grouped_gemm": "gdn",
    "nvfp4_dequantize": "gdn",
    "nvfp4_quantize": "gdn",
    "nvfp4_wht_dequantize": "gdn",
    "nvfp4_wht_quantize": "gdn",
    "quantize_int8_symmetric": "gdn",
    "state_codec_decode": "gdn",
    "state_codec_encode": "gdn",
}

try:
    from .compile import compile, compile_stats, register_compile_backend
    register_compile_backend()
except ImportError:
    pass


_distributed_library = None


def register_distributed_backend() -> None:
    """Enable pinned-host Gloo collectives for Aurora tensors.

    Call once in each rank before using a CPU Gloo group. The c10d dispatch
    point also covers collectives issued directly by the C++ DDP reducer.
    """
    global _distributed_library
    if _distributed_library is not None:
        return
    from concurrent.futures import ThreadPoolExecutor

    import torch.distributed as dist
    from torch.utils._pytree import tree_leaves, tree_map

    if not dist.is_gloo_available():
        raise RuntimeError("Aurora distributed training requires PyTorch with Gloo")

    # Gloo reduce-scatter does not implement Work.get_future(). Keep the
    # wait and device copy off the caller thread for async_op=True.
    completions = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aurora-gloo")

    def pinned(t):
        return torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)

    def stage(name, outputs, *args):
        # Only all-reduce and broadcast have a single in/out tensor list.
        inplace = name in ("allreduce_", "broadcast_")
        inputs, options = (outputs, args) if inplace else (args[0], args[1:])
        if name == "allreduce_" and len(options) > 2 and options[2] is not None:
            raise NotImplementedError("Aurora Gloo supports dense all-reduce only")
        owner = current_stream()
        host_in = tree_map(pinned, inputs)
        host_out = host_in if inplace else tree_map(pinned, outputs)
        with torch.no_grad():
            for host, tensor in zip(tree_leaves(host_in), tree_leaves(inputs), strict=True):
                host.copy_(tensor, non_blocking=True)
        # Gloo may read the host buffers immediately upon submission. Keep
        # submissions in rank order and wait only for the producer stream.
        ready = Event()
        ready.record(owner)
        ready.synchronize()
        buffers = (host_out,) if inplace else (host_out, host_in)
        _, boxed = getattr(torch.ops.c10d, name)(*buffers, *options)
        work = dist.Work.unbox(boxed)
        result = tree_leaves(outputs)
        completion = torch.futures.Future()

        def finish():
            try:
                work.wait()
                with torch.no_grad(), stream(owner):
                    for dst, src in zip(result, tree_leaves(host_out), strict=True):
                        dst.copy_(src, non_blocking=True)
                    done = Event()
                    done.record(owner)
                    done.synchronize()
                completion.set_result(result)
            except Exception as exc:
                completion.set_exception(exc)

        completions.submit(finish)
        return outputs, torch._C._distributed_c10d._create_work_from_future(completion).boxed()

    library = torch.library.Library("c10d", "IMPL", "PrivateUse1")
    for name in ("allreduce_", "broadcast_", "allgather_", "reduce_scatter_",
                 "_allgather_base_", "_reduce_scatter_base_"):
        library.impl(name, lambda *args, op=name: stage(op, *args))
    _distributed_library = library


from . import _extensions  # noqa: E402

_extension_registry = _extensions.ExtensionRegistry(sys.modules[__name__])


# The backend owns compatibility aliases. A policy package can provide old
# import paths only within the backend's scoped allowlist, without changing
# native device operations or registering another PyTorch backend.
def register_training_api(
    package: Any,
    *,
    modules: Any = (),
    extensions: Any = (),
    compiler_init: Any = None,
    exports: Any = None,
) -> None:
    """Publish scoped legacy training names, keeping native submodules intact."""
    _extension_registry.register_training_api(
        package,
        modules=modules,
        extensions=extensions,
        compiler_init=compiler_init,
        exports=exports,
    )


def extension_load_errors() -> tuple[_extensions.ExtensionLoadError, ...]:
    """Return diagnostic records for optional extensions that failed to load."""
    return _extension_registry.load_errors


def loaded_extensions() -> tuple[str, ...]:
    """Return entry-point names of optional extensions that loaded cleanly."""
    return _extension_registry.loaded_extensions


def __getattr__(name: str) -> Any:
    if name in _LAZY_NATIVE_SUBMODULES:
        try:
            mod = importlib.import_module(f"{__name__}.{name}")
        except ImportError as exc:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        globals()[name] = mod
        return mod

    native_submod = _LAZY_NATIVE_EXPORTS.get(name)
    if native_submod is not None:
        try:
            mod = importlib.import_module(f"{__name__}.{native_submod}")
            value = getattr(mod, name)
        except (ImportError, AttributeError) as exc:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        globals()[name] = value
        return value

    found, value = _extension_registry.resolve_attr(name)
    if found:
        return value

    if name in _extensions.LEGACY_TRAINING_EXPORTS:
        raise AttributeError(
            f"{__name__}.{name} requires aurora-training. Install both matching "
            "wheels or torch-aurora[hf], then restart Python."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | _LAZY_NATIVE_SUBMODULES
        | set(_LAZY_NATIVE_EXPORTS)
        | _extension_registry.export_names
    )


def _load_extensions() -> tuple[str, ...]:
    return _extension_registry.load_extensions()


_load_extensions()
