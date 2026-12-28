"""Asynchronous CSR operations on mapped Aurora arrays."""
import ctypes as c
from contextlib import ExitStack, contextmanager
import operator

import numpy as np

from aurora_array import _bind, _context, _storage, _P, _F, _I


class _Sparse:
    def __init__(self, directory):
        lib = c.CDLL(str(directory / 'libaurora_hipsparse.so'))
        ref, dim = c.POINTER(_P), c.c_int64
        self.create = _bind(lib, 'hipsparseCreate', ref)
        self.destroy = _bind(lib, 'hipsparseDestroy', _P)
        self.stream = _bind(lib, 'hipsparseSetStream', _P, _P)
        self.csr = _bind(lib, 'hipsparseCreateCsr', ref, dim, dim, dim, _P, _P, _P, _I, _I, _I, _I)
        self.free_csr = _bind(lib, 'hipsparseDestroySpMat', _P)
        self.vec = _bind(lib, 'hipsparseCreateDnVec', ref, dim, _P, _I)
        self.free_vec = _bind(lib, 'hipsparseDestroyDnVec', _P)
        self.mat = _bind(lib, 'hipsparseCreateDnMat', ref, dim, dim, dim, _P, _I, _I)
        self.free_mat = _bind(lib, 'hipsparseDestroyDnMat', _P)
        self.mv = _bind(lib, 'hipsparseSpMV', _P, _I, _P, _P, _P, _P, _P, _I, _I, _P)
        self.mm = _bind(lib, 'hipsparseSpMM', _P, _I, _I, _P, _P, _P, _P, _P, _I, _I, _P)
        self.sddmm = _bind(lib, 'hipsparseSDDMM', _P, _I, _I, _P, _P, _P, _P, _P, _I, _I, _P)


def _dense(a, b):
    left, right = map(_storage, (a, b))
    if left.dtype != np.float32 or right.dtype != np.float32:
        raise TypeError('expected float32 dense operands')
    return left, right


@contextmanager
def _descriptors(offsets, columns, values, base, rows, cols, a, b):
    row = _storage(offsets)
    base = operator.index(base)
    if base not in (0, 1):
        raise ValueError('expected index base zero or one')
    if row.dtype != np.int32 or len(row.shape) != 1:
        raise TypeError('expected a flat int32 row offset array')
    if row.size != rows + 1:
        raise ValueError('incompatible CSR and dense shapes')
    if columns is None and values is None:
        count, indices, data = 0, None, None
    else:
        col, val = map(_storage, (columns, values))
        if col.dtype != np.int32 or val.dtype != np.float32:
            raise TypeError('expected int32 column indices and float32 values')
        if col.shape != val.shape or len(col.shape) != 1:
            raise ValueError('expected equal length column and value vectors')
        if val is b:
            raise ValueError('output overlaps CSR values')
        count, indices, data = val.size, col.ptr, val.ptr

    ctx = _context()
    if not hasattr(ctx, 'sparse'):
        ctx.sparse = _Sparse(ctx.directory)
    api = ctx.sparse
    with ExitStack() as stack:
        def make(create, destroy, *args):
            desc = _P()
            create(c.byref(desc), *args)
            stack.callback(destroy, desc)
            return desc

        def dense(buf):
            if len(buf.shape) == 1:
                return make(api.vec, api.free_vec, buf.size, buf.ptr, 0)
            return make(api.mat, api.free_mat, *buf.shape, buf.shape[1], buf.ptr, 0, 2)

        handle = make(api.create, api.destroy)
        if ctx.capture is not None:
            api.stream(handle, ctx.capture._stream)
        mat = make(api.csr, api.free_csr, rows, cols, count, row.ptr,
                   indices, data, 2, 2, base, 0)
        yield api, handle, mat, dense(a), dense(b)


def csr(offsets, columns, values, x, out, *, alpha=1, beta=0, base=0, transpose_x=False):
    """Queue out = alpha * A @ op(x) + beta * out. Supply valid CSR indices."""
    src, dst = _dense(x, out)
    if len(src.shape) not in (1, 2) or len(src.shape) != len(dst.shape):
        raise ValueError('expected two vectors or two matrices')
    vector = len(src.shape) == 1
    if transpose_x and vector:
        raise ValueError('cannot transpose a vector')
    shape = src.shape[::-1] if transpose_x else src.shape
    if shape[1:] != dst.shape[1:]:
        raise ValueError('incompatible CSR and dense shapes')
    if src is dst:
        raise ValueError('output overlaps dense input')
    with _descriptors(offsets, columns, values, base, dst.shape[0], shape[0], src, dst) as desc:
        api, handle, mat, a, b = desc
        args = (c.byref(_F(alpha)), mat, a, c.byref(_F(beta)), b, 0, 0, None)
        if vector:
            api.mv(handle, 0, *args)
        else:
            api.mm(handle, 0, int(bool(transpose_x)), *args)
    return out


def sampled(offsets, columns, values, left, right, *, alpha=1, beta=0, base=0):
    """Queue an in-place update of CSR values sampled from left @ right.T."""
    a, b = _dense(left, right)
    if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[1]:
        raise ValueError('expected two matrices with the same number of columns')
    with _descriptors(offsets, columns, values, base, a.shape[0], b.shape[0], a, b) as desc:
        api, handle, mat, lhs, rhs = desc
        api.sddmm(handle, 0, 1, c.byref(_F(alpha)), lhs, rhs, c.byref(_F(beta)), mat, 0, 0, None)
    return values
