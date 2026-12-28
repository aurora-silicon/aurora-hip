"""Differentiable FP32 dense solves using Aurora's hipSOLVER and hipBLAS."""
from contextlib import ExitStack
import ctypes as c
from functools import lru_cache

import torch

from aurora_torch import _backend, _bind, mm, P, I, F


class _Solver:
    def __init__(self):
        self.rt = rt = _backend()
        lib = c.CDLL(str(rt.directory / 'libaurora_hipsolver.so'))
        self.create = _bind(lib, 'hipsolverCreate', c.POINTER(P))
        self.destroy = _bind(lib, 'hipsolverDestroy', P)
        self.factor = _bind(lib, 'hipsolverSpotrf', P, I, I, P, I, P, I, P)
        self.solve = _bind(lib, 'hipsolverDnSpotrs', P, I, I, I, P, I, P, I, P)
        self.trsm = _bind(rt.blas, 'hipblasStrsm', P, I, I, I, I, I, I,
                          c.POINTER(F), P, I, P, I)

    def run(self, a, upper, b=None, left=None, unit=False):
        rt = self.rt
        n = a.size(0)
        result = _output(a if b is None else b)
        if not result.numel():
            return result
        with ExitStack() as scope:
            def allocate(size):
                ptr = P()
                rt.malloc(c.byref(ptr), size)
                scope.callback(rt.free, ptr)
                return ptr

            def upload(t):
                data = t.T.resolve_neg().contiguous()
                ptr = allocate(data.nbytes)
                rt.copy(ptr, data.data_ptr(), data.nbytes, 1)
                return ptr

            h = P()
            uplo = 121 if upper else 122
            x = upload(a)
            y = x if b is None else upload(b)
            if left is not None:
                rt.create(c.byref(h))
                scope.callback(rt.destroy, h)
                self.trsm(h, 141 if left else 142, uplo, 111, 132 if unit else 131,
                          *b.shape, c.byref(F(1)), x, n, y, b.size(0))
            else:
                self.create(c.byref(h))
                scope.callback(self.destroy, h)
                info = allocate(c.sizeof(I))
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
