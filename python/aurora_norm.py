"""MIOpen normalization and activations on caller-owned mapped arrays."""
import ctypes as c
from contextlib import ExitStack, contextmanager
import math
import operator

import numpy as np

from aurora_array import _bind, _context, _storage, _P, _F, _I


class _Norm:
    def __init__(self, directory):
        lib = c.CDLL(str(directory / 'libaurora_miopen.so'))
        ref = c.POINTER(_P)
        self.create = _bind(lib, 'miopenCreate', ref)
        self.destroy = _bind(lib, 'miopenDestroy', _P)
        self.stream = _bind(lib, 'miopenSetStream', _P, _P)
        self.tensor = _bind(lib, 'miopenCreateTensorDescriptor', ref)
        self.free = _bind(lib, 'miopenDestroyTensorDescriptor', _P)
        self.shape = _bind(lib, 'miopenSet4dTensorDescriptor', _P, _I, _I, _I, _I, _I)
        self.layer = _bind(lib, 'miopenLayerNormForward', _P, _I, *([_P] * 6), _F, _I, *([_P] * 6))
        self.rms = _bind(lib, 'miopenT5LayerNormForward', _P, _I, *([_P] * 4), _F, *([_P] * 4))

        backward = (_P, _I, _P, c.c_size_t)
        self.layer_grad = _bind(lib, 'miopenLayerNormBackward', *backward, *([_P] * 10),
                                _I, *([_P] * 6))
        self.rms_grad = _bind(lib, 'miopenT5LayerNormBackward', *backward, *([_P] * 12))
        self.lrn_create = _bind(lib, 'miopenCreateLRNDescriptor', ref)
        self.lrn_free = _bind(lib, 'miopenDestroyLRNDescriptor', _P)
        self.lrn_set = _bind(lib, 'miopenSetLRNDescriptor', _P, _I, c.c_uint, *([c.c_double] * 3))
        self.lrn = _bind(lib, 'miopenLRNForward', *([_P] * 8), c.c_bool, _P)
        self.lrn_grad = _bind(lib, 'miopenLRNBackward', *([_P] * 13))
        self.act_create = _bind(lib, 'miopenCreateActivationDescriptor', ref)
        self.act_free = _bind(lib, 'miopenDestroyActivationDescriptor', _P)
        self.act_set = _bind(lib, 'miopenSetActivationDescriptor', _P, _I, *([c.c_double] * 3))
        self.act = _bind(lib, 'miopenActivationForward', *([_P] * 8))
        self.act_grad = _bind(lib, 'miopenActivationBackward', *([_P] * 12))


@contextmanager
def _session():
    ctx = _context()
    if not hasattr(ctx, 'norm'):
        ctx.norm = _Norm(ctx.directory)
    api = ctx.norm
    with ExitStack() as stack:
        def resource(create, destroy):
            ptr = _P()
            create(c.byref(ptr))
            stack.callback(destroy, ptr)
            return ptr

        def desc(height, width):
            ptr = resource(api.tensor, api.free)
            api.shape(ptr, 1, 1, 1, height, width)
            return ptr

        handle = resource(api.create, api.destroy)
        if ctx.capture is not None:
            api.stream(handle, ctx.capture._stream)
        yield api, handle, desc, resource


def _buffers(*arrays):
    buffers = tuple(map(_storage, arrays))
    if any(buf.dtype != np.float32 for buf in buffers):
        raise TypeError('expected FP32 arrays')
    return buffers


def _disjoint(inputs, outputs):
    if len(set(outputs)) != len(outputs) or set(inputs).intersection(outputs):
        raise ValueError('outputs must be disjoint from inputs and one another')


def _rows(src, scale, inv):
    if src.shape[-len(scale.shape):] != scale.shape:
        raise ValueError('weight shape must match an input suffix')
    rows = src.size // scale.size
    if inv.shape != (rows,):
        raise ValueError('expected one saved statistic per row')
    return rows


def normalize(x, weight, out, rstd, *, bias=None, mean=None, eps=1.e-5):
    """Queue RMSNorm, or LayerNorm when both bias and mean are supplied."""
    if (bias is None) != (mean is None):
        raise ValueError('supply both bias and mean for LayerNorm')
    src, scale, dst, inv = _buffers(x, weight, out, rstd)
    rows = _rows(src, scale, inv)
    if src.shape != dst.shape:
        raise ValueError('output must match input')
    eps = _F(eps).value
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('expected positive finite FP32 epsilon')
    if bias is None:
        _disjoint((src, scale), (dst, inv))
    else:
        shift, center = _buffers(bias, mean)
        if shift.shape != scale.shape or center.shape != inv.shape:
            raise ValueError('invalid parameter or statistics shape')
        _disjoint((src, scale, shift), (dst, inv, center))
    with _session() as (api, handle, desc, _):
        data, param, stats = desc(rows, scale.size), desc(1, scale.size), desc(rows, 1)
        if bias is None:
            api.rms(handle, 5, data, src.ptr, param, scale.ptr, eps, data, dst.ptr, stats, inv.ptr)
        else:
            api.layer(handle, 1, data, src.ptr, param, scale.ptr, param, shift.ptr, eps, 3,
                      data, dst.ptr, stats, center.ptr, stats, inv.ptr)
    return out


def normalize_backward(dy, x, weight, rstd, dx, dw, *, mean=None, db=None):
    """Queue RMSNorm or LayerNorm gradients using the forward pass statistics."""
    if (mean is None) != (db is None):
        raise ValueError('supply both mean and db for LayerNorm')
    grad, src, scale, inv, dst, gain_grad = _buffers(dy, x, weight, rstd, dx, dw)
    rows = _rows(src, scale, inv)
    if grad.shape != src.shape or dst.shape != src.shape or gain_grad.shape != scale.shape:
        raise ValueError('dy and dx must match x, and dw must match weight')
    inputs = (grad, src, scale, inv)
    if mean is None:
        _disjoint(inputs, (dst, gain_grad))
    else:
        center, bias_grad = _buffers(mean, db)
        if center.shape != inv.shape or bias_grad.shape != scale.shape:
            raise ValueError('mean must match rstd and db must match weight')
        _disjoint((*inputs, center), (dst, gain_grad, bias_grad))
    with _session() as (api, handle, desc, _):
        data, param, stats = desc(rows, scale.size), desc(1, scale.size), desc(rows, 1)
        # Both native backward kernels use zero workspace.
        args = (None, 0, data, grad.ptr, data, src.ptr, param, scale.ptr)
        outputs = (data, dst.ptr, param, gain_grad.ptr)
        if mean is None:
            api.rms_grad(handle, 5, *args, stats, inv.ptr, *outputs)
        else:
            api.layer_grad(handle, 1, *args, stats, center.ptr, stats, inv.ptr, 3,
                           *outputs, param, bias_grad.ptr)
    return (dx, dw) if mean is None else (dx, dw, db)


@contextmanager
def _lrn_session(buffers, window, alpha, beta, k):
    shape = buffers[0].shape
    if len(shape) != 4 or any(buf.shape != shape for buf in buffers[1:]):
        raise ValueError('expected matching NCHW shapes for all LRN arrays')
    window = operator.index(window)
    if not 0 < window < 2**32 or window % 2 == 0:
        raise ValueError('expected a positive odd uint32 window')
    alpha, beta, k = float(alpha), float(beta), float(k)
    if (not all(math.isfinite(_F(v).value) for v in (alpha, beta, k))
            or alpha < 0 or beta < 0 or _F(k).value <= 0):
        raise ValueError('expected finite FP32 parameters, nonnegative alpha and beta, positive k')
    with _session() as (api, handle, _, resource):
        data = resource(api.tensor, api.free)
        api.shape(data, 1, *shape)
        norm = resource(api.lrn_create, api.lrn_free)
        api.lrn_set(norm, 1, window, alpha, beta, k)  # miopenLRNCrossChannel
        yield api, handle, norm, data


def lrn(x, out, workspace=None, *, window=5, alpha=1.e-4, beta=.75, k=1.):
    """Normalize across nearby NCHW channels, optionally saving denominators for backward."""
    buffers = _buffers(x, out) if workspace is None else _buffers(x, out, workspace)
    _disjoint(buffers[:1], buffers[1:])
    with _lrn_session(buffers, window, alpha, beta, k) as (api, handle, norm, data):
        saved = None if workspace is None else buffers[2].ptr
        api.lrn(handle, norm, c.byref(_F(1)), data, buffers[0].ptr, c.byref(_F(0)),
                data, buffers[1].ptr, workspace is not None, saved)
    return out


def lrn_backward(dy, x, y, dx, workspace, *, window=5, alpha=1.e-4, beta=.75, k=1.):
    """Queue the input gradient using the matching forward workspace and settings."""
    buffers = _buffers(dy, x, y, dx, workspace)
    _disjoint(buffers[:3], buffers[3:])
    grad, src, result, dst, saved = buffers
    with _lrn_session(buffers, window, alpha, beta, k) as (api, handle, norm, data):
        api.lrn_grad(handle, norm, c.byref(_F(1)), data, result.ptr, data, grad.ptr,
                     data, src.ptr, c.byref(_F(0)), data, dst.ptr, saved.ptr)
    return dx


_MODES = {'relu': 3, 'silu': 1001, 'gelu': 1002, 'gelu_tanh': 1003}


def _activation(mode, x, out, *saved):
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError('expected silu, gelu, gelu_tanh or relu')
    src, dst, *extra = _buffers(x, out, *saved)
    if any(buf.shape != src.shape for buf in (dst, *extra)):
        raise ValueError('activation tensors must have equal shapes')
    with _session() as (api, handle, desc, resource):
        act = resource(api.act_create, api.act_free)
        api.act_set(act, _MODES[mode], 1., 1., 0.)
        data = desc(1, src.size)
        one, zero = c.byref(_F(1)), c.byref(_F(0))
        if extra:
            grad, result = extra
            api.act_grad(handle, act, one, data, result.ptr, data, grad.ptr, data, src.ptr,
                         zero, data, dst.ptr)
        else:
            api.act(handle, act, one, data, src.ptr, zero, data, dst.ptr)
    return out


def activate(x, out, mode='silu'):
    """Queue an elementwise activation and return out."""
    return _activation(mode, x, out)


def activate_backward(dy, x, y, dx, mode='silu'):
    """Queue dx = dy * f'(x) given the forward output y."""
    return _activation(mode, x, dx, dy, y)
