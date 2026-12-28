"""Unnormalized FFTs on persistent mapped arrays using hipFFT."""
import ctypes as c
import math

import numpy as np

from aurora_array import _bind, _context, _storage, _P, _I


class _FFT:
    def __init__(self, directory):
        lib = c.CDLL(str(directory / 'libaurora_hipfft.so'))
        ref = c.POINTER(_P)
        self.plan1 = _bind(lib, 'hipfftPlan1d', ref, _I, _I, _I)
        self.plan2 = _bind(lib, 'hipfftPlan2d', ref, _I, _I, _I)
        self.plan3 = _bind(lib, 'hipfftPlan3d', ref, _I, _I, _I, _I)
        self.many = _bind(lib, 'hipfftPlanMany', ref, _I, c.POINTER(_I), _P, _I, _I,
                          _P, _I, _I, _I, _I)
        self.stream = _bind(lib, 'hipfftSetStream', _P, _P)
        self.destroy = _bind(lib, 'hipfftDestroy', _P)
        self.c2c = _bind(lib, 'hipfftExecC2C', _P, _P, _P, _I)
        self.r2c = _bind(lib, 'hipfftExecR2C', _P, _P, _P)
        self.c2r = _bind(lib, 'hipfftExecC2R', _P, _P, _P)


def fft(x, out, *, inverse=False, dimensions=1):
    """Queue a batch of 1D, 2D or 3D transforms. Inverse output is unnormalized."""
    src, dst = _storage(x), _storage(out)
    if dimensions not in (1, 2, 3) or len(src.shape) < dimensions:
        raise ValueError('expected a batch of 1D signals, 2D matrices or 3D volumes')
    if src.dtype == dst.dtype == np.complex64:
        kind, shape = 0x29, src.shape
        expected = shape
    elif src.dtype == np.float32 and dst.dtype == np.complex64 and not inverse:
        kind, shape = 0x2a, src.shape
        expected = (*shape[:-1], shape[-1] // 2 + 1)
    elif src.dtype == np.complex64 and dst.dtype == np.float32 and inverse:
        kind, shape = 0x2c, dst.shape
        expected = (*shape[:-1], shape[-1] // 2 + 1)
    else:
        raise TypeError('incompatible FFT direction or dtype')
    if expected != (src.shape if kind == 0x2c else dst.shape):
        raise ValueError('incompatible FFT shapes')
    if any(n & (n - 1) for n in shape[-dimensions:]):
        raise ValueError('FFT dimensions must be powers of two')
    ctx = _context()
    if not hasattr(ctx, 'fft'):
        ctx.fft = _FFT(ctx.directory)
    api = ctx.fft
    plan = _P()
    if dimensions == 1:
        api.plan1(c.byref(plan), shape[-1], kind, math.prod(shape[:-1]))
    elif len(shape) == 2:
        api.plan2(c.byref(plan), *shape, kind)
    elif dimensions == len(shape) == 3:
        api.plan3(c.byref(plan), *shape, kind)
    else:
        sizes = (_I * dimensions)(*shape[-dimensions:])
        api.many(c.byref(plan), dimensions, sizes, None, 1, 0, None, 1, 0,
                 kind, math.prod(shape[:-dimensions]))
    try:
        if ctx.capture is not None:
            api.stream(plan, ctx.capture._stream)
        if kind == 0x29:
            api.c2c(plan, src.ptr, dst.ptr, 1 if inverse else -1)
        elif kind == 0x2a:
            api.r2c(plan, src.ptr, dst.ptr)
        else:
            api.c2r(plan, src.ptr, dst.ptr)
    finally:
        api.destroy(plan)
    return out
