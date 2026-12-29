"""Aurora HIP as a PyTorch PrivateUse1 accelerator. Import before creating tensors.

With libaurora_train, fused_rope accepts BHSD or BSHD activations and [S, R/2]
or [1, 1, S, D] tables. fused_swiglu computes silu(gate) * up. For an [N, D]
hidden state, [V, D] output weight and [N] int64 targets, chunked_cross_entropy
returns a mean FP32 loss and recomputes each chunk during backward.
"""

import contextlib
import sys

import torch

torch.utils.rename_privateuse1_backend("aurora")
from . import _C  # noqa: E402

torch._register_device_module("aurora", sys.modules[__name__])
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


def is_available():
    return device_count() > 0


def current_device():
    return 0


def _check(device):
    if device is not None and device != 0 and torch.device(device) not in (
        torch.device("aurora"), torch.device("aurora:0")
    ):
        raise ValueError(f"Invalid Aurora device {device}")


def synchronize(device=None):
    _check(device)
    _C.synchronize()


def memory_stats(device=None):
    _check(device)
    return _C.memory_stats()


def hip_malloc_count():
    return memory_stats()["hip_malloc_calls"]


def memory_allocated(device=None):
    return memory_stats(device)["allocated_bytes"]


def max_memory_allocated(device=None):
    return memory_stats(device)["max_allocated_bytes"]


def memory_reserved(device=None):
    return memory_stats(device)["reserved_bytes"]


def reset_peak_memory_stats(device=None):
    _check(device)
    _C.reset_peak()


def _is_in_bad_fork():
    return False


def manual_seed(seed):
    _C.manual_seed(int(seed) & ((1 << 64) - 1))


manual_seed_all = manual_seed


def get_rng_state(device=None):
    _check(device)
    return torch.frombuffer(bytearray(_C.rng()), dtype=torch.uint8)


def set_rng_state(state, device=None):
    _check(device)
    _C.set_rng(bytes(state.tolist()))


def get_amp_supported_dtype():
    return [torch.float16, torch.bfloat16]


class amp:
    @staticmethod
    def autocast(enabled=True, dtype=torch.float16, cache_enabled=True):
        return torch.amp.autocast("aurora", dtype=dtype, enabled=enabled,
                                  cache_enabled=cache_enabled)


def Stream(device=None, priority=0):
    _check(device)
    return torch.Stream(device="aurora", priority=priority)


def Event(enable_timing=False):
    return torch.Event(device="aurora", enable_timing=enable_timing)


def current_stream(device=None):
    _check(device)
    return torch.accelerator.current_stream()


def default_stream(device=None):
    _check(device)
    return torch.Stream(stream_id=0, device_index=0, device_type=current_stream().device_type)


def set_stream(s):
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
