"""Mapped FP32 tensor operations and scaled dot-product attention."""
import ctypes as c
from contextlib import ExitStack, contextmanager
import math

import numpy as np

from aurora_array import _bind, _context, _storage, _P, _F, _I, gemm


class _Tensor:
    def __init__(self, directory):
        lib = c.CDLL(str(directory / 'libaurora_miopen.so'))
        ref = c.POINTER(_P)
        self.create = _bind(lib, 'miopenCreateWithStream', ref, _P)
        self.destroy = _bind(lib, 'miopenDestroy', _P)
        self.tensor = _bind(lib, 'miopenCreateTensorDescriptor', ref)
        self.free = _bind(lib, 'miopenDestroyTensorDescriptor', _P)
        self.shape = _bind(lib, 'miopenSet4dTensorDescriptor', _P, _I, _I, _I, _I, _I)
        self.heads = _bind(lib, "auroraPermuteHeads", _P, _P, _P, _P, *([_I] * 5))
        self.op = _bind(lib, 'miopenOpTensor', _P, _I, *([_P] * 9))
        self.forward = _bind(lib, 'miopenSoftmaxForward_V2', *([_P] * 7), _I, _I)
        self.backward = _bind(lib, 'miopenSoftmaxBackward_V2', *([_P] * 9), _I, _I)


@contextmanager
def _session():
    ctx = _context()
    if not hasattr(ctx, 'tensor_ops'):
        ctx.tensor_ops = _Tensor(ctx.directory)
    api = ctx.tensor_ops
    with ExitStack() as stack:
        handle = _P()
        api.create(c.byref(handle), ctx.capture._stream if ctx.capture else None)
        stack.callback(api.destroy, handle)

        def desc(shape):
            d = _P()
            api.tensor(c.byref(d))
            stack.callback(api.free, d)
            api.shape(d, 1, *(1,) * (4 - len(shape)), *shape)
            return d

        yield api, handle, desc


def _buffers(*arrays):
    buffers = tuple(map(_storage, arrays))
    if any(t.dtype != np.float32 for t in buffers):
        raise TypeError('expected mapped FP32 arrays')
    return buffers


def _broadcast(a, b):
    if len(a.shape) > 4 or len(b.shape) > len(a.shape) or any(
            j not in (1, i) for i, j in zip(reversed(a.shape), reversed(b.shape))):
        raise ValueError('expected second operand broadcastable to rank 1 through 4 input')


def binary(a, b, out, op='add', *, alpha=1, other=1, beta=0):
    """Queue out = op(alpha*a, other*b) + beta*out. Only b can broadcast."""
    x, y, z = _buffers(a, b, out)
    _broadcast(x, y)
    if z.shape != x.shape:
        raise ValueError('output shape must equal the first input')
    modes = {'add': 0, 'mul': 1, 'min': 2, 'max': 3}
    if op not in modes:
        raise ValueError('unknown tensor operation')
    with _session() as (api, handle, desc):
        d = desc(x.shape)
        api.op(handle, modes[op], c.byref(_F(alpha)), d, x.ptr,
               c.byref(_F(other)), desc(y.shape), y.ptr, c.byref(_F(beta)), d, z.ptr)
    return out


def _softmax(x, out, log, grad):
    src, dst = _buffers(x, out)
    if src.shape != dst.shape:
        raise ValueError('incompatible softmax shapes')
    with _session() as (api, handle, desc):
        width = src.shape[-1]
        d = desc((src.size // width, width, 1, 1))
        args = (handle, c.byref(_F(1)), d, src.ptr)
        fn = api.forward
        if grad is not None:
            dy, = _buffers(grad)
            if dy.shape != src.shape:
                raise ValueError('incompatible upstream gradient')
            args += (d, dy.ptr)
            fn = api.backward
        fn(*args, c.byref(_F(0)), d, dst.ptr, 2 if log else 1, 1)
    return out


def softmax(x, out, *, log=False):
    """Normalize each final-axis row, optionally returning log probabilities."""
    return _softmax(x, out, log, None)


def softmax_backward(dy, y, dx, *, log=False):
    """Apply the final-axis derivative using the saved forward output."""
    return _softmax(y, dx, log, dy)


def _attention(q, k, v, probs, out, scale, enable_gqa):
    query, key, value, scores, result = _buffers(q, k, v, probs, out)
    batch = query.shape[:-2]
    if (len(query.shape) not in (2, 3) or len(key.shape) != len(query.shape)
            or len(value.shape) != len(query.shape)
            or (key.shape[:-2] != batch and not (enable_gqa and batch[0] % key.shape[0] == 0))
            or value.shape[:-1] != key.shape[:-1] or query.shape[-1] != key.shape[-1]
            or scores.shape != query.shape[:-1] + (key.shape[-2],)
            or result.shape != query.shape[:-1] + (value.shape[-1],)):
        raise ValueError('invalid attention shapes')
    factor = _F(query.shape[-1] ** -.5 if scale is None else scale).value
    if not math.isfinite(factor):
        raise ValueError('expected finite FP32 scale')
    return factor, key.shape[0] if batch and key.shape[0] != batch[0] else None


def _product(a, b, dst, groups, *, ta=False, tb=False, alpha=1.):
    if groups is None:
        return gemm(a, b, dst, transpose_a=ta, transpose_b=tb, alpha=alpha)
    # One contiguous matrix per KV head. Adjacent query heads become
    # consecutive rows, so transposed products sum their shared gradients.
    def matrix(t):
        buf = _storage(t)
        stride = buf.size // groups
        return buf.ptr, buf.shape[-1], stride

    x, y, z = matrix(a), matrix(b), matrix(dst)
    m, n = z[2] // z[1], z[1]
    inner = x[2] // x[1] if ta else x[1]
    ctx = _context()
    ctx.sbatch(ctx.handle, 112 if tb else 111, 112 if ta else 111, n, m, inner,
               c.byref(_F(alpha)), *y, *x, c.byref(_F(0)), *z, groups)
    return dst


def attention(q, k, v, probs, out, *, bias=None, scale=None, enable_gqa=False):
    """Save softmax(scale*q@k.T + bias) in probs, then compute out = probs@v."""
    factor, groups = _attention(q, k, v, probs, out, scale, enable_gqa)
    inputs = (q, k, v)
    if bias is not None:
        _broadcast(*_buffers(probs, bias))
        inputs += (bias,)
    if probs in inputs or out in inputs or out is probs:
        raise ValueError('attention outputs must be distinct from each other and inputs')
    _product(q, k, probs, groups, tb=True, alpha=factor)
    if bias is not None:
        binary(probs, bias, probs)
    softmax(probs, probs)
    return _product(probs, v, out, groups)


def attention_backward(dy, q, k, v, probs, dq, dk, dv, ds, *, scale=None, enable_gqa=False):
    """Queue Q/K/V gradients and the pre-softmax score gradient ds."""
    factor, groups = _attention(q, k, v, probs, dy, scale, enable_gqa)
    outputs = (dq, dk, dv, ds)
    _buffers(*outputs)
    if any(a.shape != b.shape for a, b in zip(outputs, (q, k, v, probs))):
        raise ValueError('incompatible attention gradient shapes')
    if len(set(outputs)) != 4 or set(outputs).intersection((q, k, v, probs, dy)):
        raise ValueError('gradient buffers must be disjoint')
    _product(probs, dy, dv, groups, ta=True)
    _product(dy, v, ds, groups, tb=True)
    softmax_backward(ds, probs, ds)
    _product(ds, k, dq, groups, alpha=factor)
    _product(ds, q, dk, groups, ta=True, alpha=factor)
    return dq, dk, dv, ds


def _heads(src, dst, angles, merge):
    x, y = _buffers(src, dst)
    split, packed = (x, y) if merge else (y, x)
    if len(split.shape) != 3:
        raise ValueError('expected heads, tokens and features')
    h, n, d = split.shape
    if packed.shape != (n, h * d):
        raise ValueError('incompatible packed shape')
    table, pairs = None, 0
    if angles is not None:
        a, = _buffers(angles)
        if len(a.shape) != 2 or a.shape[0] != n or a.shape[1] > d // 2 or a is y:
            raise ValueError('expected separate token-by-pair angle table')
        table, pairs = a.ptr, a.shape[1]
    with _session() as (api, handle, _):
        api.heads(handle, x.ptr, y.ptr, table, n, h, d, pairs, merge)
    return dst


def split_heads(src, out, angles=None):
    """Split packed tokens into heads, rotating leading pairs by angles in radians."""
    return _heads(src, out, angles, False)


def merge_heads(src, out, angles=None):
    """Pack heads into tokens, applying the transpose of the optional rotation."""
    return _heads(src, out, angles, True)
