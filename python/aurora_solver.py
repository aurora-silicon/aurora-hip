"""In-place dense linear algebra for persistent row-major mapped storage."""
import ctypes as c
import weakref

import numpy as np

from aurora_array import _bind, _context, _storage, _P, _F, _I, copy, gemm


class _Solver:
    def __init__(self, directory):
        solver = c.CDLL(str(directory / 'libaurora_hipsolver.so'))
        blas = c.CDLL(str(directory / 'libaurora_hipblas.so'))
        self.trsm = _bind(blas, 'hipblasStrsm', _P, _I, _I, _I, _I, _I, _I,
                          c.POINTER(_F), _P, _I, _P, _I)
        self.geqrf = _bind(solver, "hipsolverDnSgeqrf", _P, _I, _I, _P, _I, _P, _P, _I, _P)
        self.orgqr = _bind(solver, "hipsolverDnSorgqr", _P, _I, _I, _I, _P, _I, _P, _P, _I, _P)
        self.getrf = _bind(solver, 'hipsolverDnSgetrf', _P, _I, _I, _P, _I, _P, _P, _P)
        self.getrs = _bind(solver, 'hipsolverDnSgetrs', _P, _I, _I, _I, _P, _I, _P, _P, _I, _P)
        self.factor = _bind(solver, 'hipsolverSpotrf', _P, _I, _I, _P, _I, _P, _I, _P)
        self.stream = _bind(solver, 'hipsolverSetStream', _P, _P)
        create = _bind(solver, 'hipsolverCreate', c.POINTER(_P))
        destroy = _bind(solver, 'hipsolverDestroy', _P)
        self.handle = _P()
        create(c.byref(self.handle))
        weakref.finalize(self, destroy, self.handle)


def _matrix(a, *, square=True):
    buf = _storage(a)
    if buf.dtype != np.float32:
        raise TypeError('expected float32 matrix')
    if len(buf.shape) != 2 or (square and buf.shape[0] != buf.shape[1]):
        raise ValueError('expected square matrix' if square else 'expected matrix')
    ctx = _context()
    if not hasattr(ctx, 'solver'):
        ctx.solver = _Solver(ctx.directory)
    return ctx, buf


def cholesky(a, info, *, upper=False):
    """Queue factorization in the selected triangle. Check info after synchronization."""
    ctx, mat = _matrix(a)
    status = _storage(info)
    n = mat.shape[0]
    if n > 256 or status.dtype != np.int32 or status.shape != (1,):
        raise ValueError('expected order <= 256 and a single int32 status element')
    api = ctx.solver
    api.stream(api.handle, ctx.capture._stream if ctx.capture else None)
    # The column-major view is transposed, so the triangle is reversed.
    api.factor(api.handle, 122 if upper else 121, n, mat.ptr, n, None, 0, status.ptr)
    return a


def triangular(a, b, *, upper=False, left=True, transpose=False, unit=False, alpha=1):
    """Queue an in-place left or right solve for alpha * B."""
    ctx, mat = _matrix(a)
    rhs = _storage(b)
    if rhs.dtype != np.float32:
        raise TypeError('expected float32 right-hand side')
    if len(rhs.shape) not in (1, 2) or mat is rhs:
        raise ValueError('expected a distinct vector or matrix')
    n = mat.shape[0]
    rows, cols = rhs.shape if len(rhs.shape) == 2 else ((n, 1) if left else (1, n))
    if rows * cols != rhs.size or (rows if left else cols) != n:
        raise ValueError('incompatible right-hand side')
    # Transposing the equation exchanges sides while retaining op(A).
    ctx.solver.trsm(ctx.handle, 142 if left else 141, 122 if upper else 121,
                    112 if transpose else 111, 132 if unit else 131, cols, rows,
                    c.byref(_F(alpha)), mat.ptr, n, rhs.ptr, cols)
    return b


def cholesky_solve(factor, b, *, upper=False):
    """Solve using two triangular operations without transposing the RHS in memory."""
    triangular(factor, b, upper=upper, transpose=upper)
    return triangular(factor, b, upper=upper, transpose=not upper)


def _lu_args(a, pivots, info):
    ctx, mat = _matrix(a)
    ipiv, status = _storage(pivots), _storage(info)
    n = mat.shape[0]
    if n > 256 or ipiv.dtype != np.int32 or ipiv.shape != (n,):
        raise ValueError('expected order <= 256 and one int32 pivot per row')
    if status.dtype != np.int32 or status.shape != (1,) or status is ipiv:
        raise ValueError('expected a separate single int32 status element')
    api = ctx.solver
    api.stream(api.handle, ctx.capture._stream if ctx.capture else None)
    return api, n, mat, ipiv, status


def lu_factor(a, pivots, info):
    """Overwrite row-major A with the transposed packed LU of A.T."""
    api, n, mat, ipiv, status = _lu_args(a, pivots, info)
    api.getrf(api.handle, n, n, mat.ptr, n, None, ipiv.ptr, status.ptr)
    return a


def lu_solve(factor, pivots, b, info, *, transpose=False):
    """Solve one system per row of B in place, using lu_factor output."""
    api, n, mat, ipiv, status = _lu_args(factor, pivots, info)
    rhs = _storage(b)
    if rhs.dtype != np.float32:
        raise TypeError('expected float32 right-hand side')
    if len(rhs.shape) not in (1, 2) or rhs.shape[-1] != n or mat is rhs:
        raise ValueError('expected a separate vector or matrix with one RHS per row')
    # Row-major A is the column-major view of A.T. Transpose on solve to
    # apply the original coefficient matrix without moving the factors.
    api.getrs(api.handle, 111 if transpose else 112, n, rhs.size // n, mat.ptr, n,
              ipiv.ptr, rhs.ptr, n, status.ptr)
    return b


def lstsq(at, b, out, qt, tau, info):
    """Solve min ||A X - B|| for full column rank A. Overwrites at with packed QR."""
    ctx, packed = _matrix(at, square=False)
    n, m = packed.shape
    rhs, x, basis, factors, status = map(_storage, (b, out, qt, tau, info))
    if len({packed, rhs, x, basis, factors, status}) != 6:
        raise ValueError('least squares requires distinct buffers')
    if any(t.dtype != np.float32 for t in (rhs, x, basis, factors)):
        raise TypeError('expected float32 matrices and tau')
    if not n <= m <= 256 or len(rhs.shape) != 2 or rhs.shape[0] != m:
        raise ValueError('expected A.T of shape (n, m) and B of shape (m, p), n <= m <= 256')
    p = rhs.shape[1]
    if x.shape != (n, p) or basis.shape != (n, m) or factors.shape != (n,):
        raise ValueError('expected X, Q.T and tau of shapes (n, p), (n, m) and (n,)')
    if status.shape != (2,) or status.dtype != np.int32:
        raise ValueError('expected two int32 status elements')
    api = ctx.solver
    api.stream(api.handle, ctx.capture._stream if ctx.capture else None)
    api.geqrf(api.handle, m, n, packed.ptr, m, factors.ptr, None, 0, status.ptr)
    copy(at, qt)
    api.orgqr(api.handle, m, n, n, basis.ptr, m, factors.ptr, None, 0,
              status.ptr.value + c.sizeof(_I))
    gemm(qt, b, out)
    # The physical layout is column-major X.T. Solve X.T R.T = B.T Q
    # using the upper triangle of the original packed matrix with lda=m.
    api.trsm(ctx.handle, 142, 121, 112, 131, p, n, c.byref(_F(1)),
             packed.ptr, m, x.ptr, p)
    return out
