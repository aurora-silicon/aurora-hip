"""Dense CPU PyTorch attention with resident Vulkan scores and gradients."""
import ctypes as c
from contextlib import ExitStack
import math

import torch

from aurora_conv import _miopen
from aurora_torch import F, P


def compatible(q, k, v, enable_gqa=False):
    if not all(isinstance(t, torch.Tensor) and t.device.type == 'cpu'
               and t.dtype == torch.float32 and t.layout == torch.strided
               and not t.is_nested and t.ndim >= 2 and 0 < t.numel() <= 2**31 - 1
               for t in (q, k, v)):
        return False
    if enable_gqa:
        if (q.ndim < 3 or q.ndim != k.ndim or q.shape[:-3] != k.shape[:-3]
                or q.shape[-3] % k.shape[-3]):
            return False
    elif q.shape[:-2] != k.shape[:-2]:
        return False
    return (k.shape[:-2] == v.shape[:-2]
            and q.shape[-1] == k.shape[-1] and k.shape[-2] == v.shape[-2]
            and math.prod(q.shape[:-1]) * max(k.shape[-2], v.shape[-1]) <= 2**31 - 1)


def _run(q, k, v, causal, scale, enable_gqa, grad=None):
    if not compatible(q, k, v, enable_gqa):
        raise ValueError('expected compatible nonempty FP32 CPU tensors')
    gpu = _miopen()
    rt = gpu.runtime
    # Merge adjacent query heads into the row dimension of their KV head.
    # The contracting row axis of dK and dV then sums every shared contribution.
    heads = math.prod(k.shape[:-2])
    groups = q.shape[-3] // k.shape[-3] if enable_gqa else 1
    length, width = q.shape[-2:]
    rows = groups * length
    keys, features = v.shape[-2:]
    with ExitStack() as scope:
        def resource(create, destroy):
            obj = P()
            create(c.byref(obj))
            scope.callback(destroy, obj)
            return obj

        handle = resource(rt.create, rt.destroy)
        nn = resource(gpu.create, gpu.destroy)
        desc = resource(gpu.tensor, gpu.free_tensor)
        gpu.set_tensor(desc, 1, heads * rows, keys, 1, 1)
        one, zero = c.byref(F(1)), c.byref(F(0))

        def matrix(m, n, data=None):
            buf = P()
            rt.malloc(c.byref(buf), 4 * heads * m * n)
            scope.callback(rt.free, buf)
            if data is not None:
                packed = data.resolve_neg().contiguous()
                rt.copy(buf, packed.data_ptr(), packed.nbytes, 1)
            return buf, m, n

        def product(a, b, dst, ta=False, tb=False, alpha=1., add=False):
            # Row-major C = A B is column-major C^T = B^T A^T.
            x, xm, xn = a
            y, ym, yn = b
            z, m, n = dst
            rt.batched(handle, 112 if tb else 111, 112 if ta else 111,
                       n, m, xm if ta else xn, c.byref(F(alpha)), y, yn, ym * yn,
                       x, xn, xm * xn, one if add else zero, z, n, m * n, heads)

        def download(buf, shape):
            result = q.new_empty(shape)
            rt.copy(result.data_ptr(), buf[0], result.nbytes, 2)
            return result

        query = matrix(rows, width, q)
        key = matrix(keys, width, k)
        value = matrix(keys, features, v)
        # PyTorch aligns a rectangular causal mask to the upper left.
        bias = None
        if causal:
            bias = q.new_full((length, keys), -math.inf).triu_(1).expand(heads * groups, -1, -1)
        scores = matrix(rows, keys, bias)
        if grad is not None:
            upstream = matrix(rows, features, grad)
            dq, dk, dv = matrix(rows, width), matrix(keys, width), matrix(keys, features)
            ds = matrix(rows, keys)
        else:
            out = matrix(rows, features)

        product(query, key, scores, tb=True, alpha=scale, add=causal)
        gpu.softmax(nn, one, desc, scores[0], zero, desc, scores[0], 1, 1)
        if grad is None:
            product(scores, value, out)
            return download(out, (*q.shape[:-1], features))

        # Recompute probabilities once in backward to avoid a quadratic
        # host-side saved tensor. Only the three final gradients leave Vulkan.
        product(scores, upstream, dv, ta=True)
        product(upstream, value, ds, tb=True)
        gpu.dsoftmax(nn, one, desc, scores[0], desc, ds[0], zero, desc, ds[0], 1, 1)
        product(ds, key, dq, alpha=scale)
        product(ds, query, dk, ta=True, alpha=scale)
        return download(dq, q.shape), download(dk, k.shape), download(dv, v.shape)


@torch.library.custom_op('aurora_hip::attention', mutates_args=())
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              causal: bool, scale: float, enable_gqa: bool = False) -> torch.Tensor:
    return _run(q, k, v, causal, scale, enable_gqa)


@attention.register_fake
def _fake(q, k, v, causal, scale, enable_gqa=False):
    if not compatible(q, k, v, enable_gqa):
        raise ValueError('incompatible attention inputs')
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


def _save(ctx, inputs, output):
    q, k, v, ctx.causal, ctx.scale, ctx.gqa = inputs
    ctx.save_for_backward(q, k, v)


def _backward(ctx, grad):
    q, k, v = ctx.saved_tensors
    if torch.is_grad_enabled():
        if ctx.gqa:
            groups = q.shape[-3] // k.shape[-3]
            k = k.repeat_interleave(groups, dim=-3)
            v = v.repeat_interleave(groups, dim=-3)
        scores = (q @ k.transpose(-1, -2)) * ctx.scale
        if ctx.causal:
            mask = scores.new_ones(scores.shape[-2:], dtype=torch.bool).triu_(1)
            scores = scores.masked_fill(mask, -math.inf)
        p = scores.softmax(-1)
        dp = grad @ v.transpose(-1, -2)
        ds = p * (dp - (p * dp).sum(-1, keepdim=True)) * ctx.scale
        dk, dv = ds.transpose(-1, -2) @ q, p.transpose(-1, -2) @ grad
        if ctx.gqa:
            dk = dk.unflatten(-3, (-1, groups)).sum(-3)
            dv = dv.unflatten(-3, (-1, groups)).sum(-3)
        grads = ds @ k, dk, dv
    else:
        grads = _run(q, k, v, ctx.causal, ctx.scale, ctx.gqa, grad)
    return *grads, None, None, None


attention.register_autograd(_backward, setup_context=_save)
