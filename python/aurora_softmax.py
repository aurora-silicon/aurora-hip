"""FP32 PyTorch softmax over arbitrary axes via MIOpen's channel mode."""
import ctypes as c
import math

import torch

from aurora_conv import _miopen
from aurora_torch import F


def _shape(x, dim):
    if x.dtype != torch.float32 or x.device.type != 'cpu' or x.layout != torch.strided or x.is_nested:
        raise TypeError('expected a dense CPU float32 tensor')
    if not x.ndim or not -x.ndim <= dim < x.ndim:
        raise IndexError('invalid softmax axis')
    if not 0 < x.numel() <= 2**31 - 1:
        raise ValueError('expected 1 to 2**31-1 elements')
    axis = dim % x.ndim
    # Collapse dimensions on either side of the axis into N and H.
    # MIOpen steps over H values between channels, avoiding a transpose.
    return math.prod(x.shape[:axis]), x.shape[axis], math.prod(x.shape[axis+1:]), 1


def _run(x, dim, log, grad=None):
    shape = _shape(x, dim)
    gpu = _miopen()
    output = x.new_empty(x.shape)
    one, zero = F(1), F(0)
    algorithm = 2 if log else 1
    with gpu.session() as (handle, _, tensor):
        src = tensor(x.reshape(shape))
        dst = tensor(output.reshape(shape), False)
        if grad is None:
            gpu.softmax(handle, c.byref(one), *src, c.byref(zero), *dst, algorithm, 1)
        else:
            dy = tensor(grad.reshape(shape))
            gpu.dsoftmax(handle, c.byref(one), *src, *dy, c.byref(zero), *dst, algorithm, 1)
        gpu.runtime.copy(output.data_ptr(), dst[1], output.nbytes, 2)
    return output


@torch.library.custom_op('aurora_hip::softmax', mutates_args=())
def softmax(x: torch.Tensor, dim: int, log: bool = False) -> torch.Tensor:
    """Normalize a nonempty CPU float32 tensor, optionally in log space."""
    return _run(x, dim, log)


@softmax.register_fake
def _fake(x, dim, log=False):
    _shape(x, dim)
    return x.new_empty(x.shape)


def _save(ctx, inputs, output):
    _, ctx.dim, ctx.log = inputs
    ctx.save_for_backward(output)


def _backward(ctx, grad):
    y, = ctx.saved_tensors
    if not torch.is_grad_enabled():
        dx = _run(y, ctx.dim, ctx.log, grad)
    elif ctx.log:
        dx = grad - y.exp() * grad.sum(ctx.dim, keepdim=True)
    else:
        dx = y * (grad - (grad * y).sum(ctx.dim, keepdim=True))
    return dx, None, None


softmax.register_autograd(_backward, setup_context=_save)
