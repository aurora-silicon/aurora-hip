"""Differentiable FP32 dense solves using Aurora's hipSOLVER and hipBLAS."""
from contextlib import ExitStack
import ctypes as c
from functools import lru_cache

import torch

from aurora_torch import _backend, _bind, mm, P, I, F


class _Buffers:
    def __init__(self, rt, scope):
        self.rt = rt
        self.scope = scope

    def allocate(self, size):
        ptr = P()
        self.rt.malloc(c.byref(ptr), size)
        self.scope.callback(self.rt.free, ptr)
        return ptr

    def upload(self, t):
        data = (t.T if t.ndim == 2 else t).resolve_neg().contiguous()
        ptr = self.allocate(data.nbytes)
        self.rt.copy(ptr, data.data_ptr(), data.nbytes, 1)
        return ptr


class _Solver:
    def __init__(self):
        self.rt = rt = _backend()
        lib = c.CDLL(str(rt.directory / 'libaurora_hipsolver.so'))
        self.create = _bind(lib, 'hipsolverCreate', c.POINTER(P))
        self.destroy = _bind(lib, 'hipsolverDestroy', P)
        self.geqrf = _bind(lib, 'hipsolverDnSgeqrf', P, I, I, P, I, P, P, I, P)
        self.orgqr = _bind(lib, 'hipsolverDnSorgqr', P, I, I, I, P, I, P, P, I, P)
        self.getrf = _bind(lib, 'hipsolverDnSgetrf', P, I, I, P, I, P, P, P)
        self.getrs = _bind(lib, 'hipsolverDnSgetrs', P, I, I, I, P, I, P, P, I, P)
        self.factor = _bind(lib, 'hipsolverSpotrf', P, I, I, P, I, P, I, P)
        self.solve = _bind(lib, 'hipsolverDnSpotrs', P, I, I, I, P, I, P, I, P)
        self.trsv = _bind(rt.blas, 'hipblasStrsv', P, I, I, I, I, P, I, P, I)
        self.trsm = _bind(rt.blas, 'hipblasStrsm', P, I, I, I, I, I, I,
                          c.POINTER(F), P, I, P, I)

    def qr(self, a, mode):
        m, n = a.shape
        k = min(m, n)
        q, r = _qr_outputs(a, mode)
        with ExitStack() as scope:
            buffers = _Buffers(self.rt, scope)
            h = P()
            self.create(c.byref(h))
            scope.callback(self.destroy, h)
            info = buffers.allocate(c.sizeof(I))
            tau = buffers.allocate(k * a.element_size())
            matrix = buffers.allocate(max(a.nbytes, q.nbytes))
            data = a.T.resolve_neg().contiguous()
            self.rt.copy(matrix, data.data_ptr(), data.nbytes, 1)

            def check():
                status = I()
                self.rt.copy(c.byref(status), info, c.sizeof(I), 2)
                if status.value:
                    raise torch.linalg.LinAlgError(f'QR returned info {status.value}')

            self.geqrf(h, m, n, matrix, m, tau, None, 0, info)
            check()
            # ORGQR overwrites both the triangular factor and the reflectors.
            packed = _output(a)
            self.rt.copy(packed.data_ptr(), matrix, packed.nbytes, 2)
            r.copy_(packed[:r.size(0)]).triu_()
            if mode != 'r':
                self.orgqr(h, m, q.size(1), k, matrix, m, tau, None, 0, info)
                check()
                self.rt.copy(q.data_ptr(), matrix, q.nbytes, 2)
        return q, r

    def linear(self, a, b, pivots=None, transpose=False):
        """Use a new factorization or reuse the one saved by autograd."""
        n, nrhs = b.shape
        result = _output(b)
        with ExitStack() as scope:
            buffers = _Buffers(self.rt, scope)
            h = P()
            self.create(c.byref(h))
            scope.callback(self.destroy, h)
            x, y = buffers.upload(a), buffers.upload(b)
            info = buffers.allocate(c.sizeof(I))
            code = I()
            if pivots is None:
                lu = _output(a)
                piv = a.new_empty(n, dtype=torch.int32)
                ipiv = buffers.allocate(piv.nbytes)
                self.getrf(h, n, n, x, n, None, ipiv, info)
                self.rt.copy(c.byref(code), info, c.sizeof(I), 2)
                if code.value:
                    raise torch.linalg.LinAlgError(f'Singular matrix at pivot {code.value}')
            else:
                ipiv = buffers.upload(pivots)
            self.getrs(h, 112 if transpose else 111, n, nrhs, x, n, ipiv, y, n, info)
            self.rt.copy(c.byref(code), info, c.sizeof(I), 2)
            if code.value:
                raise RuntimeError(f'LU solve returned info {code.value}')
            self.rt.copy(result.data_ptr(), y, result.nbytes, 2)
            if pivots is not None:
                return result
            self.rt.copy(lu.data_ptr(), x, lu.nbytes, 2)
            self.rt.copy(piv.data_ptr(), ipiv, piv.nbytes, 2)
            return result, lu, piv

    def run(self, a, upper, b=None, left=None, unit=False):
        rt = self.rt
        n = a.size(0)
        result = _output(a if b is None else b)
        if not result.numel():
            return result
        with ExitStack() as scope:
            buffers = _Buffers(rt, scope)
            h = P()
            uplo = 121 if upper else 122
            x = buffers.upload(a)
            y = x if b is None else buffers.upload(b)
            if left is not None:
                rt.create(c.byref(h))
                scope.callback(rt.destroy, h)
                if b.size(1 if left else 0) == 1:
                    # A single row on the right solves A.T @ x.T = b.T.
                    # Both uploaded vector layouts have unit stride.
                    self.trsv(h, uplo, 111 if left else 112, 132 if unit else 131,
                              n, x, n, y, 1)
                else:
                    self.trsm(h, 141 if left else 142, uplo, 111, 132 if unit else 131,
                              *b.shape, c.byref(F(1)), x, n, y, b.size(0))
            else:
                self.create(c.byref(h))
                scope.callback(self.destroy, h)
                info = buffers.allocate(c.sizeof(I))
                if b is None:
                    self.factor(h, uplo, n, x, n, None, 0, info)
                else:
                    self.solve(h, uplo, n, b.size(1), x, n, y, n, info)
                code = I()
                rt.copy(c.byref(code), info, c.sizeof(I), 2)
                if code.value:
                    raise torch.linalg.LinAlgError(
                        f'Cholesky failed at leading minor {code.value}')
            rt.copy(result.data_ptr(), y, result.nbytes, 2)
            if b is None:
                result.triu_() if upper else result.tril_()
            return result


_solver = lru_cache(maxsize=1)(_Solver)


def _output(t):
    # Match PyTorch's column-major output, including fake tensor tracing.
    return t.new_empty((t.size(1), t.size(0))).T


def _check(a, b=None, left=True):
    for t in (a,) if b is None else (a, b):
        if (t.ndim != 2 or t.device.type != 'cpu' or t.layout != torch.strided
                or t.dtype != torch.float32 or t.is_nested):
            raise ValueError('expected dense CPU FP32 matrices')
    if a.size(0) != a.size(1) or a.size(0) > 256:
        raise ValueError('expected a square matrix of order at most 256')
    if b is not None and b.size(0 if left else 1) != a.size(0):
        raise ValueError('incompatible right-hand side')


@torch.library.custom_op('aurora_hip::triangular', mutates_args=())
def triangular(a: torch.Tensor, b: torch.Tensor, upper: bool, left: bool,
               unit: bool) -> torch.Tensor:
    _check(a, b, left)
    return _solver().run(a, upper, b, left, unit)


@triangular.register_fake
def _fake_triangular(a, b, upper, left, unit):
    _check(a, b, left)
    return _output(b)


def _save_triangular(ctx, inputs, output):
    a, _, ctx.upper, ctx.left, ctx.unit = inputs
    ctx.save_for_backward(a, output)


def _grad_triangular(ctx, grad):
    a, x = ctx.saved_tensors
    db = triangular(a.T, grad, not ctx.upper, ctx.left, ctx.unit)
    da = -mm(db, x.T) if ctx.left else -mm(x.T, db)
    da = da.triu(int(ctx.unit)) if ctx.upper else da.tril(-int(ctx.unit))
    return da, db, None, None, None


triangular.register_autograd(_grad_triangular, setup_context=_save_triangular)


@torch.library.custom_op('aurora_hip::cholesky', mutates_args=())
def cholesky(a: torch.Tensor, upper: bool) -> torch.Tensor:
    _check(a)
    return _solver().run(a, upper)


@cholesky.register_fake
def _fake_factor(a, upper):
    _check(a)
    return _output(a)


def _save_factor(ctx, inputs, output):
    ctx.upper = inputs[1]
    ctx.save_for_backward(output)


def _grad_factor(ctx, grad):
    (factor,) = ctx.saved_tensors
    lower, delta = (factor.T, grad.T) if ctx.upper else (factor, grad)
    # Symmetrize the lower triangle of L^T dL, counting the diagonal once.
    p = mm(lower.T, delta).tril()
    s = (p + p.tril(-1).T) * .5
    t = triangular(lower.T, s, True, True, False)
    return triangular(lower, t, False, False, False), None


cholesky.register_autograd(_grad_factor, setup_context=_save_factor)


@torch.library.custom_op('aurora_hip::cholesky_solve', mutates_args=())
def cholesky_solve(b: torch.Tensor, factor: torch.Tensor, upper: bool) -> torch.Tensor:
    _check(factor, b)
    return _solver().run(factor, upper, b)


@cholesky_solve.register_fake
def _fake_solve(b, factor, upper):
    _check(factor, b)
    return _output(b)


def _save_solve(ctx, inputs, output):
    _, factor, ctx.upper = inputs
    ctx.save_for_backward(factor, output)


def _grad_solve(ctx, grad):
    factor, x = ctx.saved_tensors
    db = cholesky_solve(grad, factor, ctx.upper)
    product = mm(db, x.T)
    symmetric = product + product.T
    return db, -mm(factor, symmetric) if ctx.upper else -mm(symmetric, factor), None


cholesky_solve.register_autograd(_grad_solve, setup_context=_save_solve)


@torch.library.custom_op('aurora_hip::solve_lu', mutates_args=())
def _solve_lu(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _check(a, b)
    if not b.numel():
        raise ValueError('expected nonempty linear system')
    return _solver().linear(a, b)


@_solve_lu.register_fake
def _fake_lu(a, b):
    _check(a, b)
    return _output(b), _output(a), a.new_empty(a.size(0), dtype=torch.int32)


def _save_lu(ctx, inputs, output):
    x, lu, piv = output
    ctx.mark_non_differentiable(lu, piv)
    ctx.save_for_backward(inputs[0], x, lu, piv)


def _grad_lu(ctx, grad, _lu, _piv):
    a, x, lu, piv = ctx.saved_tensors
    # Use the saved pivoted factors for first derivatives. Higher derivatives
    # need a differentiable dependence on A, including the adjoint solve.
    if torch.is_grad_enabled():
        db = _solve_lu(a.T, grad)[0]
    else:
        db = _solver().linear(lu, grad, piv, transpose=True)
    return -mm(db, x.T) if ctx.needs_input_grad[0] else None, db


_solve_lu.register_autograd(_grad_lu, setup_context=_save_lu)


def solve(a, b, *, left=True):
    """Solve AX=B or XA=B with partial pivoting. Vector RHS requires left=True."""
    if not left:
        if b.ndim != 2:
            raise ValueError('right solve requires a matrix')
        return _solve_lu(a.T, b.T)[0].T
    if b.ndim == 1:
        return _solve_lu(a, b[:, None])[0][:, 0]
    return _solve_lu(a, b)[0]


def _qr_outputs(a, mode):
    if (a.ndim != 2 or a.device.type != 'cpu' or a.dtype != torch.float32
            or a.layout != torch.strided or a.is_nested or not all(0 < d <= 256 for d in a.shape)
            or mode not in ('reduced', 'complete', 'r')):
        raise ValueError('expected a CPU FP32 matrix with dimensions 1 to 256 and a QR mode')
    m, n = a.shape
    k = m if mode == 'complete' else min(m, n)
    q = a.new_empty(0) if mode == 'r' else a.new_empty((k, m)).T
    return q, a.new_empty((n, k)).T


@torch.library.custom_op('aurora_hip::qr', mutates_args=())
def qr(a: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    return _solver().qr(a, mode)


qr.register_fake(_qr_outputs)


def _save_qr(ctx, inputs, output):
    a, ctx.mode = inputs
    ctx.save_for_backward(a, *output)


def _grad_qr(ctx, dq, dr):
    a, q, r = ctx.saved_tensors
    m, n = a.shape
    if ctx.mode == 'r' or (ctx.mode == 'complete' and m > n):
        raise RuntimeError('QR backward needs reduced Q or a square Q from a wide matrix')
    # In the wide case A = [X Y], factor the square leading block X
    # and include the derivative of the trailing block Q^T Y.
    if m < n:
        dy = mm(q, dr[:, m:])
        dq = dq + mm(a[:, m:], dr[:, m:].T)
        r, dr = r[:, :m], dr[:, :m]
    # The tangent of Q has skew-symmetric Q^T dQ. The adjoint therefore
    # mirrors the lower triangle (including the diagonal exactly once).
    p = mm(r, dr.T) - mm(dq.T, q)
    symmetric = p.tril() + p.tril(-1).T
    dx = triangular(r.T, dq + mm(q, symmetric), False, False, False)
    return (torch.cat((dx, dy), dim=1) if m < n else dx), None


qr.register_autograd(_grad_qr, setup_context=_save_qr)


def lstsq(a, b):
    """Return the least-squares solution for a full-column-rank CPU FP32 matrix."""
    if (a.ndim != 2 or not 0 < a.size(1) <= a.size(0) <= 256
            or b.ndim not in (1, 2) or b.size(0) != a.size(0) or not b.numel()):
        raise ValueError('expected A of shape (m,n), 0 < n <= m <= 256, and a compatible RHS')
    if any(t.dtype != torch.float32 or t.device.type != 'cpu'
           or t.layout != torch.strided or t.is_nested for t in (a, b)):
        raise ValueError('expected dense CPU FP32 inputs')
    q, r = qr(a, 'reduced')
    projected = mm(q.T, b[:, None] if b.ndim == 1 else b)
    result = triangular(r, projected, True, True, False)
    return result[:, 0] if b.ndim == 1 else result
