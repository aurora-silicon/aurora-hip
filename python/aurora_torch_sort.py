"""Stable one-dimensional sort with a differentiable permutation of values."""
from contextlib import ExitStack
import ctypes as c

import torch

from aurora_sort import _call
from aurora_torch import _backend, P


@torch.library.custom_op('aurora_hip::sort', mutates_args=())
def stable_sort(x: torch.Tensor, descending: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if (x.ndim != 1 or x.layout != torch.strided or x.device.type != 'cpu'
            or x.dtype not in (torch.int32, torch.float32) or not 0 < x.numel() < 2**30):
        raise ValueError('expected nonempty CPU int32 or float32 vector')
    if x.dtype == torch.float32 and x.isnan().any():
        # rocPRIM assigns NaNs a bitwise order. PyTorch groups them at one end.
        return tuple(torch.sort(x, stable=True, descending=descending))
    rt = _backend()
    keys = x.resolve_neg().contiguous()
    indices = torch.arange(x.numel(), dtype=torch.int32, device=x.device)
    values, order = torch.empty_like(keys), torch.empty_like(indices)
    with ExitStack() as scope:
        def allocate(n):
            p = P()
            rt.malloc(c.byref(p), n)
            scope.callback(rt.free, p)
            return p

        a, b, src, dst = (allocate(x.nbytes) for _ in range(4))
        rt.copy(a, keys.data_ptr(), keys.nbytes, 1)
        rt.copy(src, indices.data_ptr(), indices.nbytes, 1)
        _call(rt.directory, allocate, x.numel(), 2 if x.dtype == torch.float32 else 0,
              descending, 0, 32, None, a, b, src, dst)
        rt.copy(values.data_ptr(), b, values.nbytes, 2)
        rt.copy(order.data_ptr(), dst, order.nbytes, 2)
    return values, order.long()


@stable_sort.register_fake
def _fake(x, descending):
    return x.new_empty(x.shape), x.new_empty(x.shape, dtype=torch.long)


def _save(ctx, inputs, output):
    ctx.save_for_backward(output[1])


def _backward(ctx, grad, unused):
    order, = ctx.saved_tensors
    return torch.zeros_like(grad).scatter(0, order, grad), None


stable_sort.register_autograd(_backward, setup_context=_save)


def sort(input, dim=-1, descending=False, *, stable=False):
    if (stable and dim in (0, -1) and input.ndim == 1 and input.layout == torch.strided
            and input.device.type == 'cpu' and input.dtype in (torch.int32, torch.float32)
            and not input.is_nested and 0 < input.numel() < 2**30):
        return torch.return_types.sort(stable_sort(input, descending))
    return torch.sort(input, dim=dim, descending=descending, stable=stable)


def argsort(input, dim=-1, descending=False, *, stable=False):
    if stable and input.ndim == 1 and dim in (0, -1):
        return sort(input, dim=dim, descending=descending, stable=True).indices
    return torch.argsort(input, dim=dim, descending=descending, stable=stable)
