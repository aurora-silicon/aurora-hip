"""Lower layer normalization over a packed suffix to MIOpen."""

import torch

from aurora_conv import _miopen


def _eligible(x, shape, weight, bias, eps):
    if (torch.is_autocast_enabled('cpu') or x.device.type != 'cpu' or x.dtype != torch.float32
            or x.layout != torch.strided or x.is_nested or not 0 < x.numel() <= 2**31 - 1
            or not 0 < eps < float('inf') or not shape or x.shape[-len(shape):] != shape):
        return False
    return all(t is None or (t.layout == torch.strided and not t.is_nested
                              and t.device == x.device and t.dtype == x.dtype and t.shape == shape)
               for t in (weight, bias))


def _views(x, w):
    # The first normalized axis is 3 after flattening the logical suffix.
    width = w.numel()
    rows = x.numel() // width
    return (1, 1, rows, width), (1, 1, 1, width), (1, 1, rows, 1)


def _download(gpu, host, descriptor):
    gpu.runtime.copy(host.data_ptr(), descriptor[1], host.nbytes, 2)


@torch.library.custom_op('aurora_hip::layer_norm', mutates_args=())
def _normalize(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
               eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _eligible(x, weight.shape, weight, bias, eps):
        raise ValueError('unsupported layer normalization inputs')
    gpu = _miopen()
    shape, params, stats = _views(x, weight)
    y, mean, inv = x.new_empty(x.shape), x.new_empty(stats), x.new_empty(stats)
    with gpu.session() as (handle, _, tensor):
        src = tensor(x.reshape(shape))
        w, b = tensor(weight.reshape(params)), tensor(bias.reshape(params))
        out, mu, r = (tensor(t, False) for t in (y.view(shape), mean, inv))
        gpu.ln_forward(handle, 1, *src, *w, *b, eps, 3, *out, *mu, *r)
        for host, desc in ((y, out), (mean, mu), (inv, r)):
            _download(gpu, host, desc)
    return y, mean, inv


@_normalize.register_fake
def _fake(x, weight, bias, eps):
    stats = _views(x, weight)[2]
    return x.new_empty(x.shape), x.new_empty(stats), x.new_empty(stats)


def _save(ctx, inputs, output):
    x, weight, _, ctx.eps = inputs
    _, mean, inv = output
    ctx.mark_non_differentiable(mean, inv)
    ctx.save_for_backward(x, weight, mean, inv)


def _backward(ctx, grad, *unused):
    x, weight, mean, inv = ctx.saved_tensors
    shape, params, stats = _views(x, weight)
    if torch.is_grad_enabled():
        # Differentiate both statistics when constructing higher derivatives.
        rows = x.reshape(shape)
        variance, mu = torch.var_mean(rows, dim=-1, correction=0, keepdim=True)
        r = (variance + ctx.eps).rsqrt()
        z = (rows - mu) * r
        dy = grad.reshape(shape)
        g = dy * weight.reshape(params)
        dx = (g - g.mean(-1, keepdim=True) - z * (z * g).mean(-1, keepdim=True)) * r
        return (dx.reshape_as(x), (dy * z).sum(2).reshape_as(weight),
                dy.sum(2).reshape_as(weight), None)
    gpu = _miopen()
    dx, dw, db = x.new_empty(x.shape), weight.new_empty(weight.shape), weight.new_empty(weight.shape)
    with gpu.session() as (handle, _, tensor):
        dy, src, w = tensor(grad.reshape(shape)), tensor(x.reshape(shape)), tensor(weight.reshape(params))
        mu, r = tensor(mean.view(stats)), tensor(inv.view(stats))
        dst, scale, offset = (tensor(t, False) for t in (dx.view(shape), dw.view(params), db.view(params)))
        gpu.ln_backward(handle, 1, None, 0, *dy, *src, *w, *mu, *r, 3, *dst, *scale, *offset)
        for host, desc in ((dx, dst), (dw, scale), (db, offset)):
            _download(gpu, host, desc)
    return dx, dw, db, None


_normalize.register_autograd(_backward, setup_context=_save)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1.e-5, cudnn_enable=True):
    shape = tuple(normalized_shape)
    if not _eligible(input, shape, weight, bias, eps):
        return torch.layer_norm(input, shape, weight, bias, eps, cudnn_enable)
    if weight is None:
        weight = input.new_ones(shape)
    if bias is None:
        bias = input.new_zeros(shape)
    return _normalize(input, weight, bias, eps)[0]


@torch.library.custom_op('aurora_hip::rms_norm', mutates_args=())
def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if not _eligible(x, weight.shape, weight, None, eps):
        raise ValueError('unsupported RMS normalization inputs')
    gpu = _miopen()
    shape, params, stats = _views(x, weight)
    y, inv = x.new_empty(x.shape), x.new_empty(stats)
    with gpu.session() as (handle, _, tensor):
        src, w = tensor(x.reshape(shape)), tensor(weight.reshape(params))
        out, r = tensor(y.view(shape), False), tensor(inv, False)
        gpu.rms_forward(handle, 5, *src, *w, eps, *out, *r)
        _download(gpu, y, out)
        _download(gpu, inv, r)
    return y, inv


@_rms.register_fake
def _rms_fake(x, weight, eps):
    return x.new_empty(x.shape), x.new_empty(_views(x, weight)[2])


def _rms_save(ctx, inputs, output):
    x, weight, ctx.eps = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(x, weight, output[1])


def _rms_backward(ctx, grad, unused):
    x, weight, inv = ctx.saved_tensors
    shape, params, stats = _views(x, weight)
    if torch.is_grad_enabled():
        rows = x.reshape(shape)
        r = (rows.square().mean(-1, keepdim=True) + ctx.eps).rsqrt()
        z = rows * r
        dy = grad.reshape(shape)
        g = dy * weight.reshape(params)
        dx = (g - z * (z * g).mean(-1, keepdim=True)) * r
        return dx.reshape_as(x), (dy * z).sum(2).reshape_as(weight), None
    gpu = _miopen()
    dx, dw = x.new_empty(x.shape), weight.new_empty(weight.shape)
    with gpu.session() as (handle, _, tensor):
        dy, src = tensor(grad.reshape(shape)), tensor(x.reshape(shape))
        w, r = tensor(weight.reshape(params)), tensor(inv.view(stats))
        dst, scale = tensor(dx.view(shape), False), tensor(dw.view(params), False)
        gpu.rms_backward(handle, 5, None, 0, *dy, *src, *w, *r, *dst, *scale)
        _download(gpu, dx, dst)
        _download(gpu, dw, scale)
    return dx, dw, None


_rms.register_autograd(_rms_backward, setup_context=_rms_save)


def rms_norm(input, normalized_shape, weight=None, eps=None):
    shape = tuple(normalized_shape)
    actual_eps = torch.finfo(torch.float32).eps if eps is None else eps
    if not _eligible(input, shape, weight, None, actual_eps):
        return torch.rms_norm(input, shape, weight, eps)
    weight = input.new_ones(shape) if weight is None else weight
    return _rms(input, weight, actual_eps)[0]
