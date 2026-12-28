"""Spatial batch normalization for CPU tensor graphs using MIOpen."""
import ctypes as c
import math

import torch
from torch.nn import functional as F

from aurora_conv import _miopen
from aurora_torch import F as Float


def _eligible(x, mean, var, weight, bias, training, momentum, eps):
    if (torch.is_autocast_enabled('cpu') or x.ndim not in (2, 3, 4, 5)
            or x.layout != torch.strided or x.is_nested or not x.is_contiguous()
            or x.device.type != 'cpu' or x.dtype != torch.float32
            or not 0 < x.numel() <= 2**31 - 1 or not 0 < eps < float('inf')
            or not 0 <= momentum <= 1):
        return False
    if ((mean is None) != (var is None) or (not training and mean is None)
            or (training and x.numel() == x.size(1))):
        return False
    for param in (mean, var, weight, bias):
        if param is not None and (param.device != x.device or param.dtype != x.dtype
                                  or param.layout != torch.strided or param.is_nested
                                  or param.shape != (x.size(1),) or not param.is_contiguous()):
            return False
    return mean is None or not (mean.requires_grad or var.requires_grad)


def _shape(x):
    return x.size(0), x.size(1), math.prod(x.shape[2:]), 1


def _download(gpu, t, device):
    gpu.runtime.copy(t.data_ptr(), device, t.nbytes, 2)


@torch.library.custom_op('aurora_hip::batch_norm', mutates_args=())
def _normalize(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
               mean: torch.Tensor, var: torch.Tensor, training: bool,
               momentum: float, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                      torch.Tensor, torch.Tensor]:
    if not _eligible(x, mean, var, weight, bias, training, momentum, eps):
        raise ValueError('unsupported batch normalization inputs')
    gpu = _miopen()
    shape = _shape(x)
    channel = (1, x.size(1), 1, 1)
    y = torch.empty_like(x)
    updated_mean, updated_var = mean.clone(), var.clone()
    one, zero = c.byref(Float(1)), c.byref(Float(0))
    with gpu.session() as (handle, _, tensor):
        src, dst = tensor(x.view(shape)), tensor(y.view(shape), False)
        desc, scale = tensor(weight.view(channel))
        offset = tensor(bias.view(channel))[1]
        mu, variance = tensor(mean.view(channel))[1], tensor(var.view(channel))[1]
        args = (handle, 1, one, zero, *src, *dst, desc, scale, offset)
        if training:
            saved, inv = torch.empty_like(mean), torch.empty_like(var)
            m = tensor(saved.view(channel), False)[1]
            r = tensor(inv.view(channel), False)[1]
            gpu.bn_train(*args, momentum, mu, variance, eps, m, r)
            for output, ptr in ((updated_mean, mu), (updated_var, variance), (saved, m), (inv, r)):
                _download(gpu, output, ptr)
        else:
            gpu.bn_eval(*args, mu, variance, eps)
            saved, inv = mean.clone(), (var + eps).rsqrt()
        _download(gpu, y, dst[1])
    return y, saved, inv, updated_mean, updated_var


@_normalize.register_fake
def _fake(x, weight, bias, mean, var, training, momentum, eps):
    return (torch.empty_like(x), *(torch.empty_like(mean) for _ in range(4)))


def _save(ctx, inputs, output):
    x, weight, _, _, _, ctx.training, _, ctx.eps = inputs
    _, mean, inv, new_mean, new_var = output
    ctx.mark_non_differentiable(mean, inv, new_mean, new_var)
    ctx.save_for_backward(x, weight, mean, inv)


def _backward(ctx, grad, *unused):
    x, weight, mean, inv = ctx.saved_tensors
    if ctx.training and not torch.is_grad_enabled():
        gpu = _miopen()
        shape, channel = _shape(x), (1, x.size(1), 1, 1)
        dx, dw, db = (torch.empty_like(t) for t in (x, weight, weight))
        one, zero = c.byref(Float(1)), c.byref(Float(0))
        with gpu.session() as (handle, _, tensor):
            src, dy = tensor(x.view(shape)), tensor(grad.reshape(shape))
            dst = tensor(dx.view(shape), False)
            desc, scale = tensor(weight.view(channel))
            dscale, dbias = (tensor(t.view(channel), False)[1] for t in (dw, db))
            mu, r = (tensor(t.view(channel))[1] for t in (mean, inv))
            gpu.bn_grad(handle, 1, one, zero, one, zero, *src, *dy, *dst, desc,
                        scale, dscale, dbias, ctx.eps, mu, r)
            for output, ptr in ((dx, dst[1]), (dw, dscale), (db, dbias)):
                _download(gpu, output, ptr)
    else:
        # Training double backward needs the dependence of both statistics
        # on X. Evaluation uses constant statistics, even with grad enabled.
        axes = (0, *range(2, x.ndim))
        view = (1, -1) + (1,) * (x.ndim - 2)
        if ctx.training:
            variance, mean = torch.var_mean(x, dim=axes, correction=0)
            inv = (variance + ctx.eps).rsqrt()
        normalized = (x - mean.view(view)) * inv.view(view)
        db = grad.sum(axes)
        dw = (grad * normalized).sum(axes)
        if ctx.training:
            count = x.numel() // x.size(1)
            grad = grad - (db.view(view) + normalized * dw.view(view)) / count
        dx = grad * (weight * inv).view(view)
    return dx, dw, db, None, None, None, None, None


_normalize.register_autograd(_backward, setup_context=_save)


def batch_norm(input, running_mean, running_var, weight=None, bias=None,
               training=False, momentum=.1, eps=1.e-5):
    """Replace functional batch_norm while preserving running buffers."""
    x = input
    if not _eligible(x, running_mean, running_var, weight, bias, training, momentum, eps):
        return F.batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)
    channels = x.size(1)
    weight = x.new_ones(channels) if weight is None else weight
    bias = x.new_zeros(channels) if bias is None else bias
    mean = x.new_zeros(channels) if running_mean is None else running_mean
    var = x.new_ones(channels) if running_var is None else running_var
    y, _, _, new_mean, new_var = _normalize(x, weight, bias, mean, var, training, momentum, eps)
    if training and running_mean is not None:
        with torch.no_grad():
            running_mean.copy_(new_mean)
            running_var.copy_(new_var)
    return y
