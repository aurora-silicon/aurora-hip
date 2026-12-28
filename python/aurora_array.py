"""Persistent mapped NumPy storage and explicit Aurora hipBLAS operations.

Call synchronize() before accessing a NumPy view after a GPU operation.
All writes target caller-owned arrays. No array is uploaded or downloaded.
"""
from contextlib import contextmanager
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


class _Complex(c.Structure):
    _fields_ = [('x', _F), ('y', _F)]

    def __init__(self, value):
        z = complex(value)
        super().__init__(z.real, z.imag)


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
        self.directory = directory
        runtime = c.CDLL(str(directory / 'libaurora_hip.so'))
        blas = c.CDLL(str(directory / 'libaurora_hipblas.so'))
        ref = c.POINTER(_P)
        self.stream_create = _bind(runtime, 'hipStreamCreate', ref)
        self.stream_destroy = _bind(runtime, 'hipStreamDestroy', _P)
        self.set_stream = _bind(blas, 'hipblasSetStream', _P, _P)
        self.begin = _bind(runtime, 'hipStreamBeginCapture', _P, _I)
        self.end = _bind(runtime, 'hipStreamEndCapture', _P, ref)
        self.instantiate = _bind(runtime, 'hipGraphInstantiate', ref, _P, ref, _P, c.c_size_t)
        self.graph_create = _bind(runtime, 'hipGraphCreate', ref, c.c_uint)
        self.add_child = _bind(runtime, 'hipGraphAddChildGraphNode', ref, _P, ref, c.c_size_t, _P)
        self.graph_dot = _bind(runtime, 'hipGraphDebugDotPrint', _P, c.c_char_p, c.c_uint)
        self.graph_clone = _bind(runtime, 'hipGraphClone', ref, _P)
        self.node_count = _bind(runtime, 'auroraCaptureCount', _P, c.POINTER(c.c_size_t))
        self.nodes = _bind(runtime, 'hipGraphGetNodes', _P, ref, c.POINTER(c.c_size_t))
        self.node_type = _bind(runtime, 'hipGraphNodeGetType', _P, c.POINTER(_I))
        self.set_enabled = _bind(runtime, 'hipGraphNodeSetEnabled', _P, _P, c.c_uint)
        self.get_enabled = _bind(runtime, 'hipGraphNodeGetEnabled', _P, _P, c.POINTER(c.c_uint))
        self.graph_free = _bind(runtime, 'hipGraphDestroy', _P)
        self.exec_free = _bind(runtime, 'hipGraphExecDestroy', _P)
        self.launch = _bind(runtime, 'hipGraphLaunch', _P, _P)
        self.capture = None
        self.malloc = _bind(runtime, 'hipMallocManaged', c.POINTER(_P), c.c_size_t, c.c_uint)
        self.mem_info = _bind(runtime, 'hipMemGetInfo', c.POINTER(c.c_size_t), c.POINTER(c.c_size_t))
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
        cp = c.POINTER(_Complex)
        self.cscal = _bind(blas, 'hipblasCscal', _P, _I, cp, _P, _I)
        self.caxpy = _bind(blas, 'hipblasCaxpy', _P, _I, cp, _P, _I, _P, _I)
        self.cdotu = _bind(blas, 'hipblasCdotu', _P, _I, _P, _I, _P, _I, cp)
        self.cdotc = _bind(blas, 'hipblasCdotc', _P, _I, _P, _I, _P, _I, cp)
        self.cnrm2 = _bind(blas, 'hipblasScnrm2', _P, _I, _P, _I, _FP)
        self.asum = _bind(blas, 'hipblasSasum', _P, _I, _P, _I, _FP)
        self.nrm2 = _bind(blas, 'hipblasSnrm2', _P, _I, _P, _I, _FP)

        def product(name, scalar):
            ref = c.POINTER(scalar)
            return _bind(blas, name, _P, _I, _I, _I, _I, _I, ref, _P, _I, _P, _I, ref, _P, _I)

        self.sgemm = product('hipblasSgemm', _F)
        self.cgemm = product('hipblasCgemm', _Complex)
        self.hgemm = product('hipblasHgemm', _H)

        def batched(name, scalar):
            ref = c.POINTER(scalar)
            matrix = (_P, _I, c.c_longlong)
            return _bind(blas, name, _P, _I, _I, _I, _I, _I, ref, *matrix, *matrix, ref, *matrix, _I)

        mv = (_FP, _P, _I, _P, _I, _FP, _P, _I)
        self.gemv = _bind(blas, 'hipblasSgemv', _P, _I, _I, _I, *mv)
        self.cgemv = _bind(blas, 'hipblasCgemv', _P, _I, _I, _I, cp, _P, _I,
                           _P, _I, cp, _P, _I)
        self.gbmv = _bind(blas, 'hipblasSgbmv', _P, _I, _I, _I, _I, _I, *mv)
        self.dgmm = _bind(blas, 'hipblasSdgmm', _P, _I, _I, _I, _P, _I, _P, _I, _P, _I)
        self.symm = _bind(blas, 'hipblasSsymm', _P, _I, _I, _I, _I, _FP,
                          _P, _I, _P, _I, _FP, _P, _I)
        self.symv = _bind(blas, 'hipblasSsymv', _P, _I, _I, *mv)
        self.spmv = _bind(blas, 'hipblasSspmv', _P, _I, _I, _FP, _P, _P, _I, _FP, _P, _I)
        self.spr2 = _bind(blas, 'hipblasSspr2', _P, _I, _I, _FP, _P, _I, _P, _I, _P)
        self.spr = _bind(blas, 'hipblasSspr', _P, _I, _I, _FP, _P, _I, _P)
        self.sbmv = _bind(blas, 'hipblasSsbmv', _P, _I, _I, _I, *mv)
        stride = c.c_longlong
        self.gemv_batch = _bind(blas, 'hipblasSgemvStridedBatched', _P, _I, _I, _I,
                                _FP, _P, _I, stride, _P, _I, stride, _FP, _P, _I, stride, _I)
        self.cgemv_batch = _bind(blas, 'hipblasCgemvStridedBatched', _P, _I, _I, _I,
                                 cp, _P, _I, stride, _P, _I, stride, cp, _P, _I, stride, _I)
        triangular_vector = (_P, _I, _I, _I, _I, _P, _I, _P, _I)
        triangular_packed = (_P, _I, _I, _I, _I, _P, _P, _I)
        self.tpmv = _bind(blas, 'hipblasStpmv', *triangular_packed)
        self.tpsv = _bind(blas, 'hipblasStpsv', *triangular_packed)
        triangular_band = (_P, _I, _I, _I, _I, _I, _P, _I, _P, _I)
        self.tbmv = _bind(blas, 'hipblasStbmv', *triangular_band)
        self.tbsv = _bind(blas, 'hipblasStbsv', *triangular_band)
        self.trmv = _bind(blas, 'hipblasStrmv', *triangular_vector)
        self.trsv = _bind(blas, 'hipblasStrsv', *triangular_vector)
        triangular = (_P, _I, _I, _I, _I, _I, _I, _FP, _P, _I, _P, _I)
        self.trsm = _bind(blas, 'hipblasStrsm', *triangular)
        self.trmm = _bind(blas, 'hipblasStrmm', *triangular, _P, _I)
        self.geam = _bind(blas, 'hipblasSgeam', _P, _I, _I, _I, _I,
                          _FP, _P, _I, _FP, _P, _I, _P, _I)
        self.ger = _bind(blas, 'hipblasSger', _P, _I, _I, _FP, _P, _I, _P, _I, _P, _I)
        self.cgeru = _bind(blas, 'hipblasCgeru', _P, _I, _I, cp, _P, _I, _P, _I, _P, _I)
        self.cgerc = _bind(blas, 'hipblasCgerc', _P, _I, _I, cp, _P, _I, _P, _I, _P, _I)
        self.hemv = _bind(blas, 'auroraChemvRowMajor', _P, _I, _I, cp, _P, _I,
                          _P, _I, cp, _P, _I)
        self.hemv_batch = _bind(blas, 'auroraChemvRowMajorStridedBatched', _P, _I, _I,
                                cp, _P, _I, stride, _P, _I, stride, cp, _P, _I, stride, _I)
        self.her = _bind(blas, 'hipblasCher', _P, _I, _I, _FP, _P, _I, _P, _I)
        self.syr = _bind(blas, 'hipblasSsyr', _P, _I, _I, _FP, _P, _I, _P, _I)
        self.syr2 = _bind(blas, 'hipblasSsyr2', _P, _I, _I, _FP, _P, _I, _P, _I, _P, _I)
        self.syr2k = _bind(blas, 'hipblasSsyr2kStridedBatched', _P, _I, _I, _I, _I,
                           _FP, _P, _I, c.c_longlong, _P, _I, c.c_longlong,
                           _FP, _P, _I, c.c_longlong, _I)
        self.syrk = _bind(blas, 'hipblasSsyrkStridedBatched', _P, _I, _I, _I, _I,
                          _FP, _P, _I, c.c_longlong, _FP, _P, _I, c.c_longlong, _I)
        self.sbatch = batched('hipblasSgemmStridedBatched', _F)
        self.cbatch = batched('hipblasCgemmStridedBatched', _Complex)
        self.hbatch = batched('hipblasHgemmStridedBatched', _H)
        create = _bind(blas, 'hipblasCreate', c.POINTER(_P))
        destroy = _bind(blas, 'hipblasDestroy', _P)
        self.handle = _P()
        create(c.byref(self.handle))
        weakref.finalize(self, destroy, self.handle)


def _context():
    if not hasattr(_local, 'context'):
        _local.context = _Context()
    return _local.context


def mem_get_info():
    """Return estimated available bytes and total coherent heap capacity."""
    available, total = c.c_size_t(), c.c_size_t()
    _context().mem_info(c.byref(available), c.byref(total))
    return available.value, total.value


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
        if dtype not in (np.float32, np.float16, np.int32, np.uint32, np.complex64):
            raise TypeError('expected float32, float16, int32, uint32 or complex64')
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

    def __dlpack_device__(self):
        # A coherent host address is a CPU allocation for DLPack consumers.
        return self.numpy().__dlpack_device__()

    def __dlpack__(self, stream=None, **kwargs):
        """Finish outstanding work before handing a CPU view to a consumer."""
        view = self.numpy()
        synchronize()
        return view.__dlpack__(stream=stream, **kwargs)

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
    storage = array._get()
    graph = _context().capture
    if graph is not None:
        graph._refs.add(storage)
    return storage


def _vectors(*arrays, allow_complex=False):
    buffers = tuple(map(_storage, arrays))
    allowed = (np.float32, np.complex64) if allow_complex else (np.float32,)
    if buffers[0].dtype not in allowed or any(x.dtype != buffers[0].dtype for x in buffers):
        raise TypeError('unsupported or mismatched vector dtypes')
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
    a, = _vectors(x, allow_complex=True)
    ctx = _context()
    fn, scalar = (ctx.cscal, _Complex) if a.dtype == np.complex64 else (ctx.scal, _F)
    fn(ctx.handle, a.size, c.byref(scalar(alpha)), a.ptr, 1)
    return x


def axpy(alpha, x, y):
    """Accumulate alpha * x into y."""
    a, b = _vectors(x, y, allow_complex=True)
    ctx = _context()
    fn, scalar = (ctx.caxpy, _Complex) if a.dtype == np.complex64 else (ctx.axpy, _F)
    fn(ctx.handle, a.size, c.byref(scalar(alpha)), a.ptr, 1, b.ptr, 1)
    return y


def dot(x, y, *, conjugate=False):
    """Return a flattened dot product, optionally conjugating the first input."""
    a, b = _vectors(x, y, allow_complex=True)
    ctx = _context()
    if a.dtype == np.complex64:
        result = _Complex(0)
        fn = ctx.cdotc if conjugate else ctx.cdotu
        fn(ctx.handle, a.size, a.ptr, 1, b.ptr, 1, c.byref(result))
        return complex(result.x, result.y)
    result = _F()
    ctx.dot(ctx.handle, a.size, a.ptr, 1, b.ptr, 1, c.byref(result))
    return result.value


def row_dot(x, y, out, *, conjugate=False):
    """Queue a dot product per row, keeping the result vector on the device."""
    a, b = _vectors(x, y, allow_complex=True)
    dst = _storage(out)
    if dst.dtype != a.dtype:
        raise TypeError('row_dot output must match input dtype')
    if len(a.shape) != 2 or dst.shape != a.shape[:1] or dst is a or dst is b:
        raise ValueError('expected two matrices and a distinct result vector')
    rows, n = a.shape
    ctx = _context()
    # Each contiguous row is a column of length n in the BLAS view.
    complex_input = a.dtype == np.complex64
    product, scalar = (ctx.cbatch, _Complex) if complex_input else (ctx.sbatch, _F)
    product(ctx.handle, 113 if complex_input and conjugate else 112, 111, 1, 1, n,
            c.byref(scalar(1)), a.ptr, n, n, b.ptr, n, n, c.byref(scalar(0)),
            dst.ptr, 1, 1, rows)
    return out


def _reduce(fn, a):
    result = _F()
    fn(_context().handle, a.size, a.ptr, 1, c.byref(result))
    return result.value


def asum(x):
    """Return the sum of absolute values as a host scalar."""
    a, = _vectors(x)
    return _reduce(_context().asum, a)


def nrm2(x):
    """Return the Euclidean norm as a host scalar."""
    a, = _vectors(x, allow_complex=True)
    ctx = _context()
    return _reduce(ctx.cnrm2 if a.dtype == np.complex64 else ctx.nrm2, a)


def _half(value):
    return _H(np.float16(value).view(np.uint16).item())


def gemm(a, b, out, *, alpha=1, beta=0, transpose_a=False, transpose_b=False,
         adjoint_a=False, adjoint_b=False):
    """Queue out = alpha * op(a) @ op(b) + beta * out and return out."""
    x, y, z = map(_storage, (a, b, out))
    if (transpose_a and adjoint_a) or (transpose_b and adjoint_b):
        raise ValueError('choose either transpose or adjoint per input')
    op_a = 113 if adjoint_a else 112 if transpose_a else 111
    op_b = 113 if adjoint_b else 112 if transpose_b else 111
    if x.dtype not in (np.float16, np.float32, np.complex64):
        raise TypeError('matrix products require float16, float32 or complex64')
    if not x.dtype == y.dtype == z.dtype:
        raise TypeError('matrix dtypes must match')
    if z is x or z is y:
        raise ValueError('GEMM output must be distinct from inputs')
    if len(x.shape) not in (2, 3) or any(len(buf.shape) != len(x.shape) for buf in (y, z)):
        raise ValueError('expected all rank-two or all rank-three matrices')
    batch = x.shape[:-2]
    m, k = x.shape[-2:][::-1] if transpose_a or adjoint_a else x.shape[-2:]
    inner, n = y.shape[-2:][::-1] if transpose_b or adjoint_b else y.shape[-2:]
    if k != inner or y.shape[:-2] != batch or z.shape != batch + (m, n):
        raise ValueError('incompatible matrix shapes')
    ctx = _context()
    if x.dtype == np.complex64:
        product, scalar = (ctx.cbatch if batch else ctx.cgemm), _Complex
    elif x.dtype == np.float16:
        if not ctx.half:
            raise RuntimeError('Aurora Vulkan FP16 matrix multiplication is unavailable')
        product, scalar = (ctx.hbatch if batch else ctx.hgemm), _half
    else:
        product, scalar = (ctx.sbatch if batch else ctx.sgemm), _F
    # Row-major C = op(A) op(B) is column-major C^T = op(B^T) op(A^T).
    def matrix(buf):
        rows, cols = buf.shape[-2:]
        return (buf.ptr, cols, rows * cols) if batch else (buf.ptr, cols)

    product(ctx.handle, op_b, op_a,
            n, m, k, c.byref(scalar(alpha)), *matrix(y), *matrix(x),
            c.byref(scalar(beta)), *matrix(z), *batch)
    return out


def _matvec(a, x, out, *, allow_complex=False):
    matrix, src, dst = map(_storage, (a, x, out))
    allowed = (np.float32, np.complex64) if allow_complex else (np.float32,)
    if matrix.dtype not in allowed or not matrix.dtype == src.dtype == dst.dtype:
        raise TypeError('unsupported or mismatched matrix-vector dtypes')
    if dst is matrix or dst is src:
        raise ValueError('matrix-vector output must be distinct from inputs')
    return matrix, src, dst


def gemv(a, x, out, *, transpose=False, adjoint=False, alpha=1, beta=0):
    """Queue out = alpha * op(a) @ x + beta * out. Either input can be shared across a batch."""
    matrix, src, dst = _matvec(a, x, out, allow_complex=True)
    if transpose and adjoint:
        raise ValueError('choose either transpose or adjoint')
    if len(matrix.shape) not in (2, 3):
        raise ValueError('expected a matrix or a batch of matrices')
    if len(src.shape) not in (1, 2):
        raise ValueError('expected a vector or a batch of vectors')
    matrices, vectors = matrix.shape[:-2], src.shape[:-1]
    batch = matrices or vectors
    m, n = matrix.shape[-2:]
    rows, inner = (n, m) if transpose or adjoint else (m, n)
    if ((matrices and vectors and matrices != vectors) or src.shape[-1] != inner
            or dst.shape != batch + (rows,)):
        raise ValueError('incompatible gemv shapes')
    stride_a = m * n if matrices else 0
    stride_x = inner if vectors else 0
    ctx = _context()
    is_complex = matrix.dtype == np.complex64
    scalar = _Complex if is_complex else _F
    scale, prior = c.byref(scalar(alpha)), c.byref(scalar(beta))
    if is_complex and adjoint and batch:
        ctx.cbatch(ctx.handle, 111, 113, 1, rows, inner, scale, src.ptr, 1, stride_x,
                   matrix.ptr, n, stride_a, prior, dst.ptr, 1, rows, batch[0])
        return out
    if is_complex and adjoint:
        # BLAS sees B = A.T. GEMV cannot conjugate B without transposing it.
        # Compute the row result (A.H @ x).T = x.T @ B.H instead.
        ctx.cgemm(ctx.handle, 111, 113, 1, n, m, scale, src.ptr, 1, matrix.ptr, n,
                  prior, dst.ptr, 1)
        return out
    args = (ctx.handle, 111 if transpose or adjoint else 112, n, m, scale, matrix.ptr, n)
    if batch:
        product = ctx.cgemv_batch if is_complex else ctx.gemv_batch
        product(*args, stride_a, src.ptr, 1, stride_x, prior, dst.ptr, 1, rows, batch[0])
    else:
        product = ctx.cgemv if is_complex else ctx.gemv
        product(*args, src.ptr, 1, prior, dst.ptr, 1)
    return out


def gbmv(bands, x, out, *, rows, lower, upper, transpose=False, alpha=1, beta=0):
    """Queue a banded matrix-vector product with A[i,j] at bands[j, upper+i-j]."""
    matrix, src, dst = _matvec(bands, x, out)
    rows, lower, upper = map(operator.index, (rows, lower, upper))
    if len(matrix.shape) != 2:
        raise ValueError('expected band storage of shape (cols, lda)')
    cols, lda = matrix.shape
    if rows <= 0 or lower < 0 or upper < 0 or lda < lower + upper + 1:
        raise ValueError('expected positive rows, nonnegative bands and lda >= lower + upper + 1')
    inner, length = (rows, cols) if transpose else (cols, rows)
    if src.shape != (inner,) or dst.shape != (length,):
        raise ValueError('incompatible gbmv vector shapes')
    ctx = _context()
    # Each mapped row is one BLAS band column, so the operation flag and
    # the lower and upper bandwidths already refer to the logical matrix.
    ctx.gbmv(ctx.handle, 112 if transpose else 111, rows, cols, lower, upper,
             c.byref(_F(alpha)), matrix.ptr, lda, src.ptr, 1, c.byref(_F(beta)), dst.ptr, 1)
    return out


def _band_shape(matrix, bandwidth):
    bandwidth = operator.index(bandwidth)
    if len(matrix.shape) != 2:
        raise ValueError('expected band storage of shape (n, lda)')
    n, lda = matrix.shape
    if not 0 <= bandwidth < lda:
        raise ValueError('expected nonnegative bandwidth and lda >= bandwidth + 1')
    return n, lda, bandwidth


def sbmv(bands, x, out, *, bandwidth, upper=False, alpha=1, beta=0):
    """Queue out = alpha * A @ x + beta * out from one symmetric band triangle."""
    matrix, src, dst = _matvec(bands, x, out)
    n, lda, bandwidth = _band_shape(matrix, bandwidth)
    if src.shape != (n,) or dst.shape != (n,):
        raise ValueError('incompatible sbmv vector shapes')
    # Each mapped row already stores one BLAS column. Keep the triangle
    # flag unchanged, unlike the full row-major storage used by symv.
    ctx = _context()
    ctx.sbmv(ctx.handle, 121 if upper else 122, n, bandwidth, c.byref(_F(alpha)),
             matrix.ptr, lda, src.ptr, 1, c.byref(_F(beta)), dst.ptr, 1)
    return out


def _packed_order(matrix, vec):
    n = vec.size
    if vec.shape != (n,) or matrix.shape != (n * (n + 1) // 2,):
        raise ValueError('expected a vector of length n and n*(n+1)/2 packed entries')
    return n


def spmv(packed, x, out, *, upper=False, alpha=1, beta=0):
    """Queue out = alpha * A @ x + beta * out from a column-packed symmetric triangle."""
    matrix, src, dst = _matvec(packed, x, out)
    n = _packed_order(matrix, src)
    if dst.shape != (n,):
        raise ValueError('expected matching input and output vectors')
    ctx = _context()
    ctx.spmv(ctx.handle, 121 if upper else 122, n, c.byref(_F(alpha)), matrix.ptr,
             src.ptr, 1, c.byref(_F(beta)), dst.ptr, 1)
    return out


def spr(x, out, *, upper=False, alpha=1):
    """Add alpha * outer(x, x) to a column-packed symmetric triangle."""
    src, matrix = map(_storage, (x, out))
    if src.dtype != np.float32 or matrix.dtype != np.float32:
        raise TypeError('expected float32 vector and packed output')
    if src is matrix:
        raise ValueError('packed output must be distinct from input')
    n = _packed_order(matrix, src)
    ctx = _context()
    ctx.spr(ctx.handle, 121 if upper else 122, n, c.byref(_F(alpha)), src.ptr, 1, matrix.ptr)
    return out


def spr2(x, y, out, *, upper=False, alpha=1):
    """Add alpha * (outer(x, y) + outer(y, x)) to a column-packed symmetric triangle."""
    a, b = _vectors(x, y)
    matrix = _storage(out)
    if matrix.dtype != np.float32:
        raise TypeError('expected float32 packed output')
    if matrix is a or matrix is b:
        raise ValueError('packed output must be distinct from inputs')
    n = _packed_order(matrix, a)
    ctx = _context()
    ctx.spr2(ctx.handle, 121 if upper else 122, n, c.byref(_F(alpha)),
             a.ptr, 1, b.ptr, 1, matrix.ptr)
    return out


def symv(a, x, out, *, upper=False, alpha=1, beta=0):
    """Multiply a symmetric FP32 matrix by x using only its selected triangle."""
    matrix, src, dst = _matvec(a, x, out)
    n = src.size
    if matrix.shape != (n, n) or src.shape != (n,) or dst.shape != (n,):
        raise ValueError('expected a square matrix and two matching vectors')
    ctx = _context()
    # Row-major upper is column-major lower, and vice versa.
    ctx.symv(ctx.handle, 122 if upper else 121, n, c.byref(_F(alpha)), matrix.ptr, n,
             src.ptr, 1, c.byref(_F(beta)), dst.ptr, 1)
    return out


def dgmm(a, x, out, *, left=True):
    """Scale FP32 rows by x, or columns when left=False. out may be a."""
    mat, vec, dst = map(_storage, (a, x, out))
    if any(t.dtype != np.float32 for t in (mat, vec, dst)):
        raise TypeError('dgmm requires float32 arrays')
    if len(mat.shape) != 2 or mat.shape != dst.shape:
        raise ValueError('expected matching input and output matrices')
    rows, cols = mat.shape
    length = rows if left else cols
    if vec.shape not in ((length,), (1,)):
        raise ValueError(f'expected a scale vector of length {length} or 1')
    inc = 0 if vec.size == 1 and length > 1 else 1
    ctx = _context()
    # Transposing the row-major product moves the diagonal to the other side.
    ctx.dgmm(ctx.handle, 142 if left else 141, cols, rows, mat.ptr, cols, vec.ptr, inc,
             dst.ptr, cols)
    return out


def _side_product(a, b, out, left, upper, *, inplace=False):
    mat, src, dst = map(_storage, (a, b, out))
    if any(t.dtype != np.float32 for t in (mat, src, dst)):
        raise TypeError('expected float32 matrices')
    if len(src.shape) != 2 or src.shape != dst.shape:
        raise ValueError('expected matching input and output matrices')
    m, n = src.shape
    order = m if left else n
    if mat.shape != (order, order):
        raise ValueError('incompatible square matrix shape')
    if dst is mat or (dst is src and not inplace):
        raise ValueError('output must be distinct from A and any read-only operand')
    # Transpose the row-major equation, reversing both side and triangle.
    return mat, src, dst, 142 if left else 141, 122 if upper else 121


def symm(a, b, out, *, left=True, upper=False, alpha=1, beta=0):
    """Multiply b by the symmetric matrix a using its selected triangle."""
    mat, src, dst, side, triangle = _side_product(a, b, out, left, upper)
    m, n = src.shape
    ctx = _context()
    ctx.symm(ctx.handle, side, triangle, n, m, c.byref(_F(alpha)), mat.ptr, mat.shape[0],
             src.ptr, n, c.byref(_F(beta)), dst.ptr, n)
    return out


def _triangular_packed(packed, x, upper, transpose, unit, *, solve):
    matrix, vec = map(_storage, (packed, x))
    if matrix.dtype != np.float32 or vec.dtype != np.float32:
        raise TypeError('expected float32 packed triangle and vector')
    if matrix is vec:
        raise ValueError('vector must be distinct from packed triangle')
    n = _packed_order(matrix, vec)
    ctx = _context()
    op = ctx.tpsv if solve else ctx.tpmv
    op(ctx.handle, 121 if upper else 122, 112 if transpose else 111, 132 if unit else 131,
       n, matrix.ptr, vec.ptr, 1)
    return x


def tpmv(packed, x, *, upper=False, transpose=False, unit=False):
    """Overwrite x with op(A) @ x for a column-packed triangular matrix."""
    return _triangular_packed(packed, x, upper, transpose, unit, solve=False)


def tpsv(packed, x, *, upper=False, transpose=False, unit=False):
    """Solve op(A) @ result = x in place for a column-packed triangular matrix."""
    return _triangular_packed(packed, x, upper, transpose, unit, solve=True)


def _triangular_band(bands, x, bandwidth, upper, transpose, unit, *, solve):
    matrix, vec = map(_storage, (bands, x))
    if matrix.dtype != np.float32 or vec.dtype != np.float32:
        raise TypeError('expected float32 bands and vector')
    n, lda, bandwidth = _band_shape(matrix, bandwidth)
    if vec.shape != (n,):
        raise ValueError('expected one vector entry per band column')
    ctx = _context()
    op = ctx.tbsv if solve else ctx.tbmv
    # Packed rows are already BLAS columns, so neither flag is reversed.
    op(ctx.handle, 121 if upper else 122, 112 if transpose else 111, 132 if unit else 131,
       n, bandwidth, matrix.ptr, lda, vec.ptr, 1)
    return x


def tbmv(bands, x, *, bandwidth, upper=False, transpose=False, unit=False):
    """Overwrite x with op(A) @ x for a packed triangular band matrix A."""
    return _triangular_band(bands, x, bandwidth, upper, transpose, unit, solve=False)


def tbsv(bands, x, *, bandwidth, upper=False, transpose=False, unit=False):
    """Overwrite x with the solution of op(A) @ result = x for packed triangular bands."""
    return _triangular_band(bands, x, bandwidth, upper, transpose, unit, solve=True)


def _triangular_vector(a, x, upper, transpose, unit, *, solve):
    mat, vec = map(_storage, (a, x))
    if mat.dtype != np.float32 or vec.dtype != np.float32:
        raise TypeError('expected float32 matrix and vector')
    n = vec.size
    if vec.shape != (n,) or mat.shape != (n, n):
        raise ValueError('expected a square matrix and a matching vector')
    ctx = _context()
    op = ctx.trsv if solve else ctx.trmv
    # Column-major BLAS sees A.T. Flip both the stored triangle and the
    # transpose flag to apply the requested operator to a column vector.
    op(ctx.handle, 122 if upper else 121, 111 if transpose else 112, 132 if unit else 131,
       n, mat.ptr, n, vec.ptr, 1)
    return x


def trmv(a, x, *, upper=False, transpose=False, unit=False):
    """Overwrite x with op(a) @ x using the selected triangle of a."""
    return _triangular_vector(a, x, upper, transpose, unit, solve=False)


def trsv(a, x, *, upper=False, transpose=False, unit=False):
    """Overwrite x with the solution of op(a) @ result = x."""
    return _triangular_vector(a, x, upper, transpose, unit, solve=True)


def trmm(a, b, out, *, upper=False, left=True, transpose=False, unit=False, alpha=1):
    """Queue out = alpha * op(a) @ b or alpha * b @ op(a) using triangular a."""
    mat, src, dst, side, triangle = _side_product(a, b, out, left, upper, inplace=True)
    m, n = src.shape
    ctx = _context()
    ctx.trmm(ctx.handle, side, triangle, 112 if transpose else 111, 132 if unit else 131,
             n, m, c.byref(_F(alpha)), mat.ptr, mat.shape[0], src.ptr, n, dst.ptr, n)
    return out


def trsm(a, b, *, upper=False, left=True, transpose=False, unit=False, alpha=1):
    """Solve op(a) @ X = alpha * b or X @ op(a) = alpha * b, overwriting b."""
    mat, rhs = map(_storage, (a, b))
    if mat.dtype != np.float32 or rhs.dtype != np.float32:
        raise TypeError('expected float32 matrix and right-hand side')
    if len(mat.shape) != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError('expected square matrix')
    if mat is rhs or len(rhs.shape) not in (1, 2):
        raise ValueError('expected a distinct vector or matrix')
    n = mat.shape[0]
    if rhs.shape[0 if left else -1] != n:
        raise ValueError('incompatible right-hand side')
    rows, cols = rhs.shape if len(rhs.shape) == 2 else ((n, 1) if left else (1, n))
    # Column-major BLAS sees A.T and B.T. Transposing the equation swaps
    # sides and reverses the stored triangle while preserving the op flag.
    ctx = _context()
    ctx.trsm(ctx.handle, 142 if left else 141, 122 if upper else 121,
             112 if transpose else 111, 132 if unit else 131, cols, rows,
             c.byref(_F(alpha)), mat.ptr, n, rhs.ptr, cols)
    return b


def geam(a, b, out, *, transpose_a=False, transpose_b=False, alpha=1, beta=1):
    """Queue a weighted sum of two optionally transposed FP32 matrices."""
    x, y, z = map(_storage, (a, b, out))
    if any(t.dtype != np.float32 for t in (x, y, z)):
        raise TypeError('geam requires float32 matrices')
    if (transpose_a and x is z) or (transpose_b and y is z):
        raise ValueError('cannot transpose an operand in place')
    if (len(z.shape) != 2 or (x.shape[::-1] if transpose_a else x.shape) != z.shape
            or (y.shape[::-1] if transpose_b else y.shape) != z.shape):
        raise ValueError('incompatible geam matrix shapes')
    ctx = _context()
    m, n = z.shape
    ctx.geam(ctx.handle, 112 if transpose_a else 111, 112 if transpose_b else 111,
             n, m, c.byref(_F(alpha)), x.ptr, x.shape[1], c.byref(_F(beta)),
             y.ptr, y.shape[1], z.ptr, n)
    return out


def ger(x, y, out, *, alpha=1, conjugate=False):
    """Accumulate alpha * outer(x, y) in out, optionally conjugating x."""
    a, b, matrix = map(_storage, (x, y, out))
    if a.dtype not in (np.float32, np.complex64) or not a.dtype == b.dtype == matrix.dtype:
        raise TypeError('ger requires matching float32 or complex64 arrays')
    if matrix is a or matrix is b:
        raise ValueError('ger output must be distinct from inputs')
    m, n = a.size, b.size
    if a.shape != (m,) or b.shape != (n,) or matrix.shape != (m, n):
        raise ValueError('expected two vectors and a matching outer product matrix')
    ctx = _context()
    if a.dtype == np.complex64:
        update, scalar = (ctx.cgerc if conjugate else ctx.cgeru), _Complex
    else:
        update, scalar = ctx.ger, _F
    # BLAS updates out.T, so its second operand (conjugated by Cgerc) is x.
    update(ctx.handle, n, m, c.byref(scalar(alpha)), b.ptr, 1, a.ptr, 1, matrix.ptr, n)
    return out


def hemv(a, x, out, *, upper=False, alpha=1, beta=0):
    """Apply one triangle of a row-major Hermitian matrix to a complex64 vector."""
    matrix, src, dst = map(_storage, (a, x, out))
    if any(buf.dtype != np.complex64 for buf in (matrix, src, dst)):
        raise TypeError('hemv requires complex64 arrays')
    if dst is src or dst is matrix:
        raise ValueError('hemv output must be distinct from inputs')
    if len(matrix.shape) not in (2, 3) or len(src.shape) not in (1, 2):
        raise ValueError('expected a matrix and a vector with optional batch dimensions')
    n = src.shape[-1]
    matrices, vectors = matrix.shape[:-2], src.shape[:-1]
    batch = matrices or vectors
    if ((matrices and vectors and matrices != vectors) or matrix.shape[-2:] != (n, n)
            or dst.shape != batch + (n,)):
        raise ValueError('incompatible hemv shapes')
    ctx = _context()
    args = (ctx.handle, 121 if upper else 122, n, c.byref(_Complex(alpha)), matrix.ptr, n)
    prior = c.byref(_Complex(beta))
    if batch:
        ctx.hemv_batch(*args, n * n if matrices else 0, src.ptr, 1, n if vectors else 0,
                       prior, dst.ptr, 1, n, batch[0])
    else:
        ctx.hemv(*args, src.ptr, 1, prior, dst.ptr, 1)
    return out


def her(x, out, *, upper=False, alpha=1):
    """Add real alpha * outer(conj(x), x) to one triangle of a complex64 matrix."""
    vec, matrix = map(_storage, (x, out))
    if vec.dtype != np.complex64 or matrix.dtype != np.complex64:
        raise TypeError('her requires complex64 inputs')
    if np.iscomplexobj(alpha):
        raise TypeError('her requires a real alpha')
    n = vec.size
    if vec.shape != (n,) or matrix.shape != (n, n):
        raise ValueError('expected a vector and a matching square matrix')
    ctx = _context()
    # Cher adds x @ x.H to the column-major view out.T. In row-major
    # coordinates this conjugates the first index and swaps triangles.
    ctx.her(ctx.handle, 122 if upper else 121, n, c.byref(_F(alpha)),
            vec.ptr, 1, matrix.ptr, n)
    return out


def _symmetric_update(vectors, out, upper, alpha):
    inputs = _vectors(*vectors)
    z = _storage(out)
    if z.dtype != np.float32:
        raise TypeError('expected float32 output')
    n = inputs[0].size
    if inputs[0].shape != (n,) or z.shape != (n, n):
        raise ValueError('expected vectors and a matching square matrix')
    ctx = _context()
    # Row-major output reverses the BLAS triangle.
    args = (ctx.handle, 122 if upper else 121, n, c.byref(_F(alpha)))
    if len(inputs) == 1:
        ctx.syr(*args, inputs[0].ptr, 1, z.ptr, n)
    else:
        ctx.syr2(*args, inputs[0].ptr, 1, inputs[1].ptr, 1, z.ptr, n)
    return out


def syr(x, out, *, upper=False, alpha=1):
    """Add alpha * outer(x, x) to one triangle of out."""
    return _symmetric_update((x,), out, upper, alpha)


def syr2(x, y, out, *, upper=False, alpha=1):
    """Add alpha * (outer(x, y) + outer(y, x)) to one triangle of out."""
    return _symmetric_update((x, y), out, upper, alpha)


def _rank_k(matrices, out, upper, transpose, alpha, beta):
    inputs = _vectors(*matrices)
    x, z = inputs[0], _storage(out)
    if z.dtype != np.float32:
        raise TypeError('expected float32 output')
    if z in inputs:
        raise ValueError('output must be distinct from inputs')
    if len(x.shape) not in (2, 3):
        raise ValueError('expected a matrix or a batch of matrices')
    n, k = x.shape[-2:][::-1] if transpose else x.shape[-2:]
    if z.shape != x.shape[:-2] + (n, n):
        raise ValueError('incompatible symmetric output shape')
    # Column-major BLAS sees the transposed inputs and opposite triangle.
    ctx = _context()
    fn = ctx.syrk if len(inputs) == 1 else ctx.syr2k
    operands = [arg for t in inputs for arg in (t.ptr, t.shape[-1], n * k)]
    fn(ctx.handle, 122 if upper else 121, 111 if transpose else 112,
       n, k, c.byref(_F(alpha)), *operands, c.byref(_F(beta)),
       z.ptr, n, n * n, x.shape[0] if len(x.shape) == 3 else 1)
    return out


def syrk(a, out, *, upper=False, transpose=False, alpha=1, beta=0):
    """Update one triangle of out with alpha * op(a) @ op(a).T + beta * out."""
    return _rank_k((a,), out, upper, transpose, alpha, beta)


def syr2k(a, b, out, *, upper=False, transpose=False, alpha=1, beta=0):
    """Update one triangle with the scaled sum of op(a) @ op(b).T and its transpose."""
    return _rank_k((a, b), out, upper, transpose, alpha, beta)


class Graph:
    """An executable sequence captured by capture(). Release it with close()."""

    def __init__(self):
        self._refs = set()
        self._exec = _P()
        self._stream = _P()
        self._release = None
        self._nodes = None
        self._composite = False
        self._raw = _P()

    @staticmethod
    def _destroy(ctx, executable, raw):
        try:
            ctx.exec_free(executable)
        finally:
            ctx.graph_free(raw)

    def _instantiate(self, ctx, raw):
        ctx.instantiate(c.byref(self._exec), raw, None, None, 0)
        self._raw = raw
        self._release = weakref.finalize(self, Graph._destroy, ctx, self._exec, raw)

    def _handles(self):
        if self._release is None or not self._release.alive:
            raise RuntimeError('graph is not executable')
        if self._nodes is None:
            count = c.c_size_t()
            ctx = _context()
            ctx.nodes(self._raw, None, c.byref(count))
            handles = (_P * count.value)()
            ctx.nodes(self._raw, handles, c.byref(count))
            self._nodes = tuple(handles)
        return self._nodes

    def position(self):
        """Return the next command index while recording this graph."""
        ctx = _context()
        if ctx.capture is not self:
            raise RuntimeError('position requires active capture')
        count = c.c_size_t()
        ctx.node_count(self._stream, c.byref(count))
        return count.value

    @property
    def node_types(self):
        """Command kinds in capture order. One operation can record several."""
        ctx = _context()
        result = []
        kind = _I()
        for handle in self._handles():
            ctx.node_type(handle, c.byref(kind))
            result.append({0: 'kernel', 1: 'memcpy', 2: 'memset', 4: 'graph', 5: 'empty'}[kind.value])
        return tuple(result)

    def enabled(self, index):
        handle = self._handles()[operator.index(index)]
        if self._composite:
            return True
        flag = c.c_uint()
        _context().get_enabled(self._exec, handle, c.byref(flag))
        return bool(flag.value)

    def set_enabled(self, index, enabled):
        """Enable or skip an index or slice on subsequent replays."""
        handles = self._handles()
        if self._composite:
            raise ValueError('child graph nodes cannot be disabled')
        selected = handles[index] if isinstance(index, slice) else (handles[operator.index(index)],)
        ctx = _context()
        for handle in selected:
            ctx.set_enabled(self._exec, handle, bool(enabled))

    def write_dot(self, path, *, parameters=False, handles=False):
        """Write the original capture topology, independent of replay enablement."""
        if self._release is None or not self._release.alive:
            raise RuntimeError('graph is not executable')
        path = os.fsencode(path)
        if not path or b'\0' in path:
            raise ValueError('expected a nonempty path without NUL')
        # Only request launch, copy and fill metadata by default when
        # parameters are enabled. Handles can expose process addresses.
        flags = (4 | 8 | 16) if parameters else 0
        if handles:
            flags |= 1 << 10
        _context().graph_dot(self._raw, path, flags)

    def clone(self):
        """Copy the current enable state while sharing all backing arrays."""
        handles = self._handles()
        ctx = _context()
        other = Graph()
        raw = _P()
        ctx.graph_clone(c.byref(raw), self._raw)
        try:
            other._instantiate(ctx, raw)
            other._refs.update(self._refs)
            other._composite = self._composite
            for i in range(len(handles)):
                if not self.enabled(i):
                    other.set_enabled(i, False)
            return other
        except BaseException:
            if other._release is None:
                ctx.graph_free(raw)
            else:
                other.close()
            raise

    def replay(self):
        """Queue the recorded operations on the default stream."""
        if self._release is None or not self._release.alive:
            raise RuntimeError('graph is not executable')
        _context().launch(self._exec, None)

    def close(self):
        if self._release is not None and self._release.alive:
            self._release()
            self._refs.clear()


def sequence(*graphs):
    """Snapshot enabled graphs in order. Children can close after composition."""
    if not graphs or not all(isinstance(g, Graph) for g in graphs):
        raise ValueError('expected one or more graphs')
    ctx = _context()
    if ctx.capture is not None:
        raise RuntimeError('compose graphs outside capture')
    for graph in set(graphs):
        if any(not graph.enabled(i) for i in range(len(graph._handles()))):
            raise ValueError('cannot compose a graph with disabled nodes')
    result = Graph()
    result._composite = True
    raw = _P()
    ctx.graph_create(c.byref(raw), 0)
    try:
        previous = None
        for graph in graphs:
            current = _P()
            ctx.add_child(c.byref(current), raw, c.byref(previous) if previous else None,
                          int(previous is not None), graph._raw)
            result._refs.update(graph._refs)
            previous = current
        result._instantiate(ctx, raw)
        return result
    except BaseException:
        ctx.graph_free(raw)
        raise


@contextmanager
def capture():
    """Record mapped-array launches, retaining their storage until graph.close()."""
    ctx = _context()
    if ctx.capture is not None:
        raise RuntimeError('cannot nest graph captures')
    graph = Graph()
    raw = _P()
    ctx.stream_create(c.byref(graph._stream))
    try:
        ctx.set_stream(ctx.handle, graph._stream)
        try:
            ctx.begin(graph._stream, 0)
            ctx.capture = graph
            try:
                yield graph
            except BaseException:
                # Always end global capture even when the Python body fails.
                # An invalidated native capture can return an error here.
                try:
                    ctx.end(graph._stream, c.byref(raw))
                except RuntimeError:
                    pass
                raise
            else:
                ctx.end(graph._stream, c.byref(raw))
                graph._instantiate(ctx, raw)
                raw = _P()  # ownership moved to the executable wrapper
            finally:
                ctx.capture = None
        finally:
            ctx.set_stream(ctx.handle, None)
    finally:
        try:
            if raw:
                ctx.graph_free(raw)
        finally:
            ctx.stream_destroy(graph._stream)
            if graph._release is None:
                graph._refs.clear()
