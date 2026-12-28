"""MIOpen pointwise activations for the Aurora PyTorch graph backend."""
import ctypes as c

import torch

from aurora_conv import _miopen
from aurora_torch import F, P


def _check(x, mode):
    if (x.device.type != 'cpu' or x.dtype != torch.float32 or x.layout != torch.strided
            or x.is_nested or not x.is_contiguous() or not 0 < x.numel() <= 2**31 - 1):
        raise ValueError('expected a nonempty contiguous CPU FP32 tensor')
    if mode not in (1, 2, 3, 1001, 1002, 1003):
        raise ValueError('unknown activation mode')


def _run(x, mode, y=None, grad=None):
    _check(x, mode)
    gpu = _miopen()
    result = x.new_empty(x.shape)
    one, zero = c.byref(F(1)), c.byref(F(0))
    shape = (1, 1, 1, x.numel())
    with gpu.session() as (handle, _, tensor):
        desc = P()
        gpu.create_activation(c.byref(desc))
        try:
            gpu.set_activation(desc, mode, 1., 1., 0.)
            src = tensor(x.reshape(shape))
            dst = tensor(result.reshape(shape), False)
            if grad is None:
                gpu.activate(handle, desc, one, *src, zero, *dst)
            else:
                saved, dy = tensor(y.reshape(shape)), tensor(grad.reshape(shape))
                gpu.dactivate(handle, desc, one, *saved, *dy, *src, zero, *dst)
            gpu.runtime.copy(result.data_ptr(), dst[1], result.nbytes, 2)
        finally:
            gpu.free_activation(desc)
    return result


@torch.library.custom_op('aurora_hip::activation', mutates_args=())
def activation(x: torch.Tensor, mode: int) -> torch.Tensor:
    return _run(x, mode)


@activation.register_fake
def _fake(x, mode):
    _check(x, mode)
    return x.new_empty(x.shape)


def _save(ctx, inputs, output):
    x, ctx.mode = inputs
    ctx.save_for_backward(x, output)


def _backward(ctx, grad):
    x, y = ctx.saved_tensors
    if not torch.is_grad_enabled():
        dx = _run(x, ctx.mode, y, grad)
    elif ctx.mode == 1001:
        gate = x.sigmoid()
        dx = grad * gate * (1 + x * (1 - gate))
    elif ctx.mode == 1002:
        gate = .5 * torch.erfc(-x * .7071067811865476)
        dx = grad * (gate + x * .3989422804014327 * torch.exp(-.5 * x.square()))
    elif ctx.mode == 1003:
        gate = torch.sigmoid(1.595769121605731 * x * (1 + .044715 * x.square()))
        slope = 1.595769121605731 * (1 + .134145 * x.square())
        dx = grad * (gate + x * gate * (1 - gate) * slope)
    elif ctx.mode == 1:
        dx = grad * y * (1 - y)
    elif ctx.mode == 2:
        dx = grad * (1 - y.square())
    else:
        dx = torch.where(y <= 0, 0., grad)
    return dx, None


activation.register_autograd(_backward, setup_context=_save)
