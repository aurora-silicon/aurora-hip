"""NCHW PyTorch pooling with MIOpen image-plane indices for max gradients."""
import ctypes as c
from contextlib import ExitStack
import math

import torch

from aurora_conv import _miopen
from aurora_torch import P, F, S


def _shape(x, kernel, stride, padding, mode):
    if (x.layout != torch.strided or x.is_nested or x.device.type != 'cpu'
            or x.dtype != torch.float32 or x.ndim != 4 or not x.is_contiguous()
            or not 0 < x.numel() <= 2**31 - 1):
        raise ValueError('expected a nonempty contiguous NCHW CPU FP32 tensor')
    if (mode not in (0, 1, 2) or any(len(pair) != 2 for pair in (kernel, stride, padding))
            or min(*kernel, *stride) <= 0 or max(*kernel, *stride) > 2**31 - 1
            or math.prod(kernel) > 2**31 - 1
            or any(p < 0 or p > k // 2 for p, k in zip(padding, kernel))):
        raise ValueError('invalid pooling parameters')
    shape = (*x.shape[:2], *((n + 2 * p - k) // s + 1 for n, p, k, s in
                             zip(x.shape[2:], padding, kernel, stride)))
    if min(shape) <= 0 or math.prod(shape) > 2**31 - 1:
        raise ValueError('invalid pooling output shape')
    return shape


def _run(x, kernel, stride, padding, mode, saved=None):
    shape = _shape(x, kernel, stride, padding, mode)
    gpu = _miopen()
    rt = gpu.runtime
    one, zero = c.byref(F(1)), c.byref(F(0))
    with ExitStack() as stack:
        handle, _, tensor = stack.enter_context(gpu.session())
        desc = P()
        gpu.pool(c.byref(desc))
        stack.callback(gpu.free_pool, desc)
        gpu.set_pool(desc, mode, *kernel, *padding, *stride)
        if mode == 0:
            gpu.pool_type(desc, 2)
            gpu.pool_mode(desc, 1)
        if saved is None:
            y = x.new_empty(shape)
            indices = x.new_empty(shape if mode == 0 else (0,), dtype=torch.int32)
        else:
            y, indices, grad = saved
        src, dst = tensor(x), tensor(y, saved is not None)
        size, workspace = S(), P()
        gpu.pool_size(desc, dst[0], c.byref(size))
        if size.value != indices.nbytes:
            raise RuntimeError('unexpected pooling workspace size')
        if size.value:
            rt.malloc(c.byref(workspace), size)
            stack.callback(rt.free, workspace)
        if saved is None:
            gpu.pool_forward(handle, desc, one, *src, zero, *dst, True, workspace, size)
            rt.copy(y.data_ptr(), dst[1], y.nbytes, 2)
            if size.value:
                rt.copy(indices.data_ptr(), workspace, size, 2)
            return y, indices
        if size.value:
            rt.copy(workspace, indices.data_ptr(), size, 1)
        dx = x.new_empty(x.shape)
        dy, result = tensor(grad), tensor(dx, False)
        gpu.pool_backward(handle, desc, one, *dst, *dy, *src, zero, *result, workspace)
        rt.copy(dx.data_ptr(), result[1], dx.nbytes, 2)
        return dx


@torch.library.custom_op('aurora_hip::pool2d', mutates_args=())
def pool2d(x: torch.Tensor, kernel: list[int], stride: list[int], padding: list[int],
           mode: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _run(x, kernel, stride, padding, mode)


@pool2d.register_fake
def _fake(x, kernel, stride, padding, mode):
    shape = _shape(x, kernel, stride, padding, mode)
    return x.new_empty(shape), x.new_empty(shape if mode == 0 else (0,), dtype=torch.int32)


def _save(ctx, inputs, output):
    x, *ctx.params = inputs
    y, indices = output
    ctx.mark_non_differentiable(indices)
    ctx.save_for_backward(x, y, indices)


def _backward(ctx, grad, _):
    x, y, indices = ctx.saved_tensors
    kernel, stride, padding, mode = ctx.params
    if not torch.is_grad_enabled():
        dx = _run(x, *ctx.params, saved=(y, indices, grad))
    elif mode == 0:
        dx = torch.ops.aten.max_pool2d_with_indices_backward.default(
            grad, x, kernel, stride, padding, [1, 1], False, indices.long())
    else:
        dx = torch.ops.aten.avg_pool2d_backward.default(
            grad, x, kernel, stride, padding, False, mode == 2, None)
    return dx, None, None, None, None


pool2d.register_autograd(_backward, setup_context=_save)
