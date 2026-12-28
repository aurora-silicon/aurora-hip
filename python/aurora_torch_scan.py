"""Differentiable prefix sums via rocPRIM segmented addition."""
from contextlib import ExitStack
import ctypes as c

import torch
from aurora_scan import _call
from aurora_torch import P, _backend


def _check(keys, x):
    if (keys.ndim != 1 or x.shape != keys.shape or not 0 < x.numel() < 2**30
            or keys.dtype != torch.int32 or x.dtype not in (torch.int32, torch.float32)
            or any(t.device.type != 'cpu' or t.layout != torch.strided or t.is_nested
                   for t in (keys, x))):
        raise ValueError('expected nonempty CPU int32 keys and matching int32 or float32 vector')


@torch.library.custom_op('aurora_hip::scan_by_key', mutates_args=())
def scan_by_key(keys: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Inclusive sums reset at adjacent key changes, even for previously seen keys."""
    _check(keys, x)
    rt = _backend()
    result = x.new_empty(x.shape)
    with ExitStack() as scope:
        def allocate(size):
            p = P()
            rt.malloc(c.byref(p), max(size, 4))
            scope.callback(rt.free, p)
            return p

        labels, src, dst = (allocate(x.nbytes) for _ in range(3))
        for buf, t in ((labels, keys), (src, x)):
            contiguous = t.resolve_neg().contiguous()
            rt.copy(buf, contiguous.data_ptr(), t.nbytes, 1)
        _call(rt.directory, allocate, labels, src, dst, x.numel(),
              2 if x.dtype == torch.float32 else 0, None, None)
        rt.copy(result.data_ptr(), dst, x.nbytes, 2)
    return result


@scan_by_key.register_fake
def _fake(keys, x):
    _check(keys, x)
    return x.new_empty(x.shape)


def _save(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _grad(ctx, grad):
    # The transpose of each lower-triangular prefix matrix is a suffix sum.
    keys, = ctx.saved_tensors
    return None, scan_by_key(keys.flip(0), grad.flip(0)).flip(0)


scan_by_key.register_autograd(_grad, setup_context=_save)


def cumsum(input, dim, *, dtype=None):
    if (isinstance(dim, int) and -input.ndim <= dim < input.ndim
            and input.layout == torch.strided and input.device.type == 'cpu'
            and not input.is_nested and 0 < input.numel() < 2**30
            and ((input.dtype == torch.float32 and dtype in (None, torch.float32))
                 or input.dtype == dtype == torch.int32)
            and not torch.is_autocast_enabled('cpu')):
        # Flatten independent rows into a single scan across consecutive keys.
        rows = input.movedim(dim, -1)
        keys = torch.arange(input.numel(), device=input.device, dtype=torch.int32) // rows.size(-1)
        values = scan_by_key(keys, rows.reshape(-1))
        return values.view(rows.shape).movedim(-1, dim).contiguous()
    return torch.cumsum(input, dim=dim, dtype=dtype)
