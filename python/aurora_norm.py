"""MIOpen normalization on caller-owned mapped arrays."""
import ctypes as c
from contextlib import ExitStack
import math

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


def normalize(x, weight, out, rstd, *, bias=None, mean=None, eps=1.e-5):
    """Queue RMSNorm, or LayerNorm when both bias and mean are supplied."""
    if (bias is None) != (mean is None):
        raise ValueError('supply both bias and mean for LayerNorm')
    rms = bias is None
    arrays = (x, weight, out, rstd) if rms else (x, weight, out, rstd, bias, mean)
    buffers = list(map(_storage, arrays))
    src, scale, dst, inv = buffers[:4]
    if any(buf.dtype != np.float32 for buf in buffers):
        raise TypeError('expected FP32 arrays')
    if src.shape != dst.shape or src.shape[-len(scale.shape):] != scale.shape:
        raise ValueError('weight shape must match an input suffix and output must match input')
    rows = src.size // scale.size
    if inv.shape != (rows,) or (not rms and (buffers[4].shape != scale.shape or buffers[5].shape != inv.shape)):
        raise ValueError('invalid parameter or statistics shape')
    eps = _F(eps).value
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('expected positive finite FP32 epsilon')
    for i in ((2, 3) if rms else (2, 3, 5)):
        if any(buffers[i] is buf for j, buf in enumerate(buffers) if i != j):
            raise ValueError('outputs must be disjoint')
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
        data, param, stats = desc(rows, scale.size), desc(1, scale.size), desc(rows, 1)
        if rms:
            api.rms(handle, 5, data, src.ptr, param, scale.ptr, eps, data, dst.ptr, stats, inv.ptr)
        else:
            api.layer(handle, 1, data, src.ptr, param, scale.ptr, param, buffers[4].ptr, eps, 3,
                      data, dst.ptr, stats, buffers[5].ptr, stats, inv.ptr)
    return out
