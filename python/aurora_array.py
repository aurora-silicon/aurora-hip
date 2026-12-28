"""Persistent mapped NumPy storage and explicit Aurora hipBLAS operations.

Call synchronize() before accessing a NumPy view after a GPU operation.
All writes target caller-owned arrays. No array is uploaded or downloaded.
"""
import ctypes as c
import math
import operator
import os
from pathlib import Path
import threading
import weakref

import numpy as np


_P, _I, _F, _H = c.c_void_p, c.c_int, c.c_float, c.c_uint16
_FP = c.POINTER(_F)
_local = threading.local()


def _bind(lib, symbol, *types):
    fn = getattr(lib, symbol)
    fn.argtypes = types
    fn.restype = _I

    def checked(*args):
        status = fn(*args)
        if status:
            raise RuntimeError(f'{symbol} failed with status {status}')

    return checked


class _Context:
    """One BLAS handle per calling thread, including its reduction workspace."""

    def __init__(self):
        default = Path(__file__).resolve().parents[1] / 'build-shared'
        directory = Path(os.environ.get('AURORA_HIP_BUILD_DIR', default)).resolve()
        runtime = c.CDLL(str(directory / 'libaurora_hip.so'))
        blas = c.CDLL(str(directory / 'libaurora_hipblas.so'))
        self.malloc = _bind(runtime, 'hipMallocManaged', c.POINTER(_P), c.c_size_t, c.c_uint)
        self.free = _bind(runtime, 'hipFree', _P)
        self.sync = _bind(runtime, 'hipDeviceSynchronize')
        runtime.auroraHasHalf.argtypes = ()
        runtime.auroraHasHalf.restype = _I
        self.half = runtime.auroraHasHalf() == 1
        self.copy = _bind(blas, 'hipblasScopy', _P, _I, _P, _I, _P, _I)
        self.swap = _bind(blas, 'hipblasSswap', _P, _I, _P, _I, _P, _I)
        self.scal = _bind(blas, 'hipblasSscal', _P, _I, _FP, _P, _I)
        self.axpy = _bind(blas, 'hipblasSaxpy', _P, _I, _FP, _P, _I, _P, _I)
        self.dot = _bind(blas, 'hipblasSdot', _P, _I, _P, _I, _P, _I, _FP)
        self.asum = _bind(blas, 'hipblasSasum', _P, _I, _P, _I, _FP)
        self.nrm2 = _bind(blas, 'hipblasSnrm2', _P, _I, _P, _I, _FP)

        def product(name, scalar):
            ref = c.POINTER(scalar)
            return _bind(blas, name, _P, _I, _I, _I, _I, _I, ref, _P, _I, _P, _I, ref, _P, _I)

        self.sgemm = product('hipblasSgemm', _F)
        self.hgemm = product('hipblasHgemm', _H)
        create = _bind(blas, 'hipblasCreate', c.POINTER(_P))
        destroy = _bind(blas, 'hipblasDestroy', _P)
        self.handle = _P()
        create(c.byref(self.handle))
        weakref.finalize(self, destroy, self.handle)


def _context():
    if not hasattr(_local, 'context'):
        _local.context = _Context()
    return _local.context


def has_half():
    """Return whether the selected Vulkan device supports HGEMM."""
    return _context().half


def synchronize():
    """Complete queued GPU work before accessing mapped storage from the CPU."""
    _context().sync()


class _Storage:
    # NumPy retains this object as ndarray.base. A slice or memoryview thus
    # keeps the allocation alive independently of the closable Array wrapper.
    def __init__(self, shape, dtype):
        ctx = _context()
        self.shape, self.dtype = shape, dtype
        self.size = math.prod(shape)
        self.ptr = _P()
        ctx.malloc(c.byref(self.ptr), self.size * dtype.itemsize, 1)
        weakref.finalize(self, ctx.free, self.ptr)
        self.__array_interface__ = {
            'version': 3, 'shape': shape, 'typestr': dtype.str, 'data': (self.ptr.value, False)
        }


class Array:
    """An uninitialized, dense row-major Vulkan allocation with a NumPy view."""

    def __init__(self, shape, dtype=np.float32):
        shape = (shape,) if isinstance(shape, (int, np.integer)) else shape
        shape = tuple(map(operator.index, shape))
        if not shape or any(d <= 0 for d in shape) or math.prod(shape) > 2**31 - 1:
            raise ValueError('expected positive dimensions and at most 2**31-1 elements')
        dtype = np.dtype(dtype)
        if dtype not in (np.float32, np.float16):
            raise TypeError('expected float32 or float16')
        self._storage = _Storage(shape, dtype)

    def _get(self):
        if self._storage is None:
            raise RuntimeError('array is closed')
        return self._storage

    @property
    def shape(self):
        return self._get().shape

    @property
    def dtype(self):
        return self._get().dtype

    def numpy(self):
        """Return a writable, shared CPU view. No implicit synchronization."""
        return np.asarray(self._get())

    def close(self):
        """Wait for GPU work, then release this reference. Existing views stay valid."""
        if self._storage is not None:
            synchronize()
            self._storage = None

    def __enter__(self):
        self._get()
        return self

    def __exit__(self, *exc):
        self.close()


def _storage(array):
    if not isinstance(array, Array):
        raise TypeError('expected an Aurora Array')
    return array._get()


def _vectors(*arrays):
    buffers = tuple(map(_storage, arrays))
    if any(x.dtype != np.float32 for x in buffers):
        raise TypeError('level 1 operations require float32 arrays')
    if any(x.shape != buffers[0].shape for x in buffers):
        raise ValueError('expected equal shapes')
    return buffers


def copy(x, y):
    """Copy x to y on the GPU."""
    a, b = _vectors(x, y)
    ctx = _context()
    if a is not b:
        ctx.copy(ctx.handle, a.size, a.ptr, 1, b.ptr, 1)
    return y


def swap(x, y):
    """Exchange the contents of x and y on the GPU."""
    a, b = _vectors(x, y)
    ctx = _context()
    if a is not b:
        ctx.swap(ctx.handle, a.size, a.ptr, 1, b.ptr, 1)


def scal(alpha, x):
    """Scale x in place."""
    a, = _vectors(x)
    ctx = _context()
    ctx.scal(ctx.handle, a.size, c.byref(_F(alpha)), a.ptr, 1)
    return x


def axpy(alpha, x, y):
    """Accumulate alpha * x into y."""
    a, b = _vectors(x, y)
    ctx = _context()
    ctx.axpy(ctx.handle, a.size, c.byref(_F(alpha)), a.ptr, 1, b.ptr, 1)
    return y


def dot(x, y):
    """Return the dot product of the flattened arrays as a host scalar."""
    a, b = _vectors(x, y)
    ctx = _context()
    result = _F()
    ctx.dot(ctx.handle, a.size, a.ptr, 1, b.ptr, 1, c.byref(result))
    return result.value


def _reduce(fn, x):
    a, = _vectors(x)
    result = _F()
    fn(_context().handle, a.size, a.ptr, 1, c.byref(result))
    return result.value


def asum(x):
    """Return the sum of absolute values as a host scalar."""
    return _reduce(_context().asum, x)


def nrm2(x):
    """Return the Euclidean norm as a host scalar."""
    return _reduce(_context().nrm2, x)


def _half(value):
    return _H(np.float16(value).view(np.uint16).item())


def gemm(a, b, out, *, alpha=1, beta=0, transpose_a=False, transpose_b=False):
    """Queue out = alpha * op(a) @ op(b) + beta * out and return out."""
    x, y, z = map(_storage, (a, b, out))
    if not x.dtype == y.dtype == z.dtype:
        raise TypeError('matrix dtypes must match')
    if z is x or z is y:
        raise ValueError('GEMM output must be distinct from inputs')
    if any(len(buf.shape) != 2 for buf in (x, y, z)):
        raise ValueError('expected rank-two matrices')
    m, k = reversed(x.shape) if transpose_a else x.shape
    inner, n = reversed(y.shape) if transpose_b else y.shape
    if k != inner or z.shape != (m, n):
        raise ValueError('incompatible matrix shapes')
    ctx = _context()
    if x.dtype == np.float16:
        if not ctx.half:
            raise RuntimeError('Aurora Vulkan FP16 matrix multiplication is unavailable')
        product, scalar = ctx.hgemm, _half
    else:
        product, scalar = ctx.sgemm, _F
    # Row-major C = op(A) op(B) is column-major C^T = op(B^T) op(A^T).
    product(ctx.handle, 112 if transpose_b else 111, 112 if transpose_a else 111,
            n, m, k, c.byref(scalar(alpha)), y.ptr, y.shape[1], x.ptr, x.shape[1],
            c.byref(scalar(beta)), z.ptr, n)
    return out
