"""Mapped FP32 tensor operations and scaled dot-product attention."""
import ctypes as c
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import weakref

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
        self.fill = _bind(lib, 'miopenSetTensor', _P, _P, _P, _P)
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


# The mapped NumPy API above does not depend on PyTorch. The following
# routines take packed device pointers, including offsets into HIP buffers.
# Only operations missing from MIOpen need a small runtime-compiled kernel.
def _kernel(name, params, body):
    return f"""
__global__ void {name}({params}, unsigned count) {{
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {{
        {body}
    }}
}}
"""


@lru_cache(None)
def _compile(source, name):
    helper = os.environ.get('AURORA_HIPRTC_COMPILER',
                            Path(__file__).resolve().parents[1] / 'tools/hiprtc-compile')
    result = subprocess.run([helper], input=source.encode(), capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace'))
    lib = c.CDLL(str(_context().directory / 'libaurora_hip.so'))
    ref = c.POINTER(_P)
    load = _bind(lib, 'hipModuleLoadData', ref, _P)
    get = _bind(lib, 'hipModuleGetFunction', ref, _P, c.c_char_p)
    unload = _bind(lib, 'hipModuleUnload', _P)
    launch = _bind(lib, 'hipModuleLaunchKernel', _P, *([c.c_uint] * 7), _P, ref, _P)
    module, fn = _P(), _P()
    load(c.byref(module), result.stdout)
    weakref.finalize(fn, unload, module)
    get(c.byref(fn), module, name.encode())
    return launch, fn


def _launch(name, params, body, count, *args):
    if not count:
        return
    launch, fn = _compile(_kernel(name, params, body), name)
    values = (*args, c.c_uint(count))
    argv = (_P * len(values))(*(c.addressof(v) for v in values))
    launch(fn, min(65535, (count + 255) // 256), 1, 1, 256, 1, 1, 0, None, argv, None)


def device_pack(x, out, *, scatter=False):
    """Gather a strided view, or scatter packed data back into a disjoint view."""
    scalar = {2: 'half', 4: 'unsigned', 8: 'uint2'}[x.element_size()]
    params = f'const {scalar}* x, {scalar}* y'
    body = 'unsigned j = i; unsigned offset = 0u;'
    args = [out._ptr, x._ptr] if scatter else [x._ptr, out._ptr]
    # Coalesce adjacent packed axes so dispatch cost depends on the number
    # of stride breaks rather than the number of dimensions.
    axes = []
    for n, stride in reversed(list(zip(x.shape, x.stride()))):
        if n == 1:
            continue
        if axes and axes[-1][0] * axes[-1][1] == stride:
            axes[-1][0] *= n
        else:
            axes.append([n, stride])
    if len(axes) > 12:
        raise ValueError('too many independent strides for a HIP kernel')
    for k, (n, stride) in enumerate(axes):
        params += f', unsigned n{k}, unsigned s{k}'
        body += f' offset += (j % n{k}) * s{k}; j /= n{k};'
        args.extend((c.c_uint(n), c.c_uint(stride)))
    store = ' y[offset] = x[i];' if scatter else ' y[i] = x[offset];'
    _launch('pack_view', params, body + store, x.numel(), *args)


def device_cast(x, out):
    import torch
    types = {torch.float32: 'float', torch.float16: 'half',
             torch.bfloat16: 'hip_bfloat16'}
    src, dst = types[x.dtype], types[out.dtype]
    value = 'x[i]' if src == 'float' else f'__{src.removeprefix("hip_")}2float(x[i])'
    if dst != 'float':
        value = f'__float2{dst.removeprefix("hip_")}_rn({value})'
    _launch('convert_values', f'const {src}* x, {dst}* y', f'y[i] = {value};',
            x.numel(), x._ptr, out._ptr)


def device_causal(scores, rows, cols):
    _launch('causal', 'float* x, unsigned rows, unsigned cols',
            'if (i % cols > (i / cols) % rows) x[i] = __uint_as_float(0xff800000u);',
            scores.numel(), scores._ptr, c.c_uint(rows), c.c_uint(cols))


def device_fill(out, value):
    if out.numel():
        with _session() as (api, handle, desc):
            api.fill(handle, desc((out.numel(),)), out._ptr, c.byref(_F(value)))
    return out


def device_binary(x, y, out, op, alpha=1., other=1.):
    if not out.numel():
        return out
    if isinstance(y, (int, float)):
        expr = {'add': 'x[i] + v', 'sub': 'x[i] - v', 'mul': 'x[i] * v',
                'div': 'x[i] / v', 'reciprocal': 'v / x[i]'}[op]
        _launch('scalar_op', 'const float* x, float* y, float v',
                f'y[i] = {expr};', x.numel(), x._ptr, out._ptr, _F(y * other))
    elif op == 'div':
        _launch('divide', 'const float* x, const float* y, float* z',
                'z[i] = x[i] / y[i];', x.numel(), x._ptr, y._ptr, out._ptr)
    else:
        with _session() as (api, handle, desc):
            d = desc(x.shape if x.ndim <= 4 else (x.numel(),))
            b = desc(y.shape) if x.shape != y.shape else d
            api.op(handle, int(op == 'mul'), c.byref(_F(alpha)), d, x._ptr,
                   c.byref(_F(-other if op == 'sub' else other)), b, y._ptr,
                   c.byref(_F(0)), d, out._ptr)
    return out


def device_activation(x, out, mode, grad=None):
    from aurora_conv import _miopen
    gpu = _miopen()
    if not x.numel():
        return out
    if grad is not None and mode == 2:
        # ATen saves the tanh output, whereas MIOpen expects its input.
        _launch('tanh_grad', 'const float* y, const float* dy, float* dx',
                'dx[i] = dy[i] * (1.f - y[i] * y[i]);', x.numel(), x._ptr, grad._ptr, out._ptr)
        return out
    with _session() as (_, handle, desc):
        d, act = desc((x.numel(),)), _P()
        gpu.create_activation(c.byref(act))
        try:
            gpu.set_activation(act, mode, 1., 1., 0.)
            one, zero = c.byref(_F(1)), c.byref(_F(0))
            if grad is None:
                gpu.activate(handle, act, one, d, x._ptr, zero, d, out._ptr)
            else:
                # Sigmoid reads y, ReLU only needs its sign, SiLU and GELU read x.
                gpu.dactivate(handle, act, one, d, x._ptr, d, grad._ptr, d, x._ptr,
                              zero, d, out._ptr)
        finally:
            gpu.free_activation(act)
    return out


def device_softmax(x, out, dim, log=False, grad=None):
    if x.numel():
        with _session() as (api, handle, desc):
            d = desc((math.prod(x.shape[:dim]), x.shape[dim], math.prod(x.shape[dim+1:]), 1))
            fn = api.backward if grad is not None else api.forward
            dy = (d, grad._ptr) if grad is not None else ()
            fn(handle, c.byref(_F(1)), d, x._ptr, *dy, c.byref(_F(0)), d, out._ptr,
               2 if log else 1, 1)
    return out


def device_layer_norm(x, shape, weight, bias, eps):
    from aurora_conv import _miopen
    width = math.prod(shape)
    stats = (*x.shape[:-len(shape)], *(1,) * len(shape))
    out, mean, inv = x._empty(x.shape), x._empty(stats), x._empty(stats)
    if weight is None:
        weight = device_fill(x._empty(shape), 1)
    if bias is None:
        bias = device_fill(x._empty(shape), 0)
    with _session() as (_, handle, desc):
        d, p, s = desc((mean.numel(), width)), desc((width,)), desc((mean.numel(), 1))
        _miopen().ln_forward(handle, 1, d, x._ptr, p, weight._ptr, p, bias._ptr,
                             eps, 3, d, out._ptr, s, mean._ptr, s, inv._ptr)
    return out, mean, inv


def device_layer_norm_backward(dy, x, shape, mean, inv, weight, needs):
    from aurora_conv import _miopen
    width = math.prod(shape)
    if (not shape or tuple(shape) != x.shape[-len(shape):] or not x.numel()
            or x.shape != dy.shape or mean.numel() * width != x.numel()
            or inv.shape != mean.shape or weight is not None and weight.shape != tuple(shape)):
        raise ValueError('invalid layer norm backward shapes')
    if weight is None:
        weight = device_fill(x._empty(shape), 1)
    # MIOpen writes all three gradients even for non-affine layer norm.
    dx, dw, db = x._empty(x.shape), x._empty(shape), x._empty(shape)
    with _session() as (_, handle, desc):
        d, p, s = desc((mean.numel(), width)), desc((width,)), desc((mean.numel(), 1))
        _miopen().ln_backward(handle, 1, None, 0, d, dy._ptr, d, x._ptr, p, weight._ptr,
                              s, mean._ptr, s, inv._ptr, 3, d, dx._ptr, p, dw._ptr, p, db._ptr)
    return tuple(t if need else None for t, need in zip((dx, dw, db), needs))


@contextmanager
def _convolution(stride, padding, dilation, groups):
    from aurora_conv import _miopen
    gpu = _miopen()
    with _session() as (_, handle, desc):
        conv = _P()
        gpu.conv(c.byref(conv))
        try:
            gpu.init(conv, 0, *padding, *stride, *dilation)
            gpu.groups(conv, groups)
            yield gpu, handle, desc, conv
        finally:
            gpu.free_conv(conv)


def device_conv(x, weight, bias, stride, padding, dilation, groups):
    from aurora_conv import _shape
    out = x._empty(_shape(x, weight, bias, stride, padding, dilation, groups))
    with _convolution(stride, padding, dilation, groups) as (gpu, handle, desc, conv):
        one, zero = c.byref(_F(1)), c.byref(_F(0))
        dst = desc(out.shape)
        gpu.forward(handle, one, desc(x.shape), x._ptr, desc(weight.shape), weight._ptr,
                    conv, 1, zero, dst, out._ptr, None, 0)
        if bias is not None:
            gpu.bias(handle, one, desc((1, bias.numel(), 1, 1)), bias._ptr, zero, dst, out._ptr)
    return out


def device_conv_backward(dy, x, weight, stride, padding, dilation, groups, needs):
    from aurora_conv import _shape
    if dy.shape != _shape(x, weight, None, stride, padding, dilation, groups):
        raise ValueError('invalid convolution gradient shape')
    dx = x._empty(x.shape) if needs[0] else None
    dw = weight._empty(weight.shape) if needs[1] else None
    db = dy._empty((dy.size(1),)) if needs[2] else None
    with _convolution(stride, padding, dilation, groups) as (gpu, handle, desc, conv):
        one, zero = c.byref(_F(1)), c.byref(_F(0))
        grad = desc(dy.shape)
        for op, src, dst in ((gpu.data, weight, dx), (gpu.weights, x, dw)):
            if dst is not None:
                op(handle, one, grad, dy._ptr, desc(src.shape), src._ptr,
                   conv, 1, zero, desc(dst.shape), dst._ptr, None, 0)
        if db is not None:
            gpu.dbias(handle, one, grad, dy._ptr, zero, desc((1, dy.size(1), 1, 1)), db._ptr)
    return dx, dw, db


def device_pool(x, kernel, stride, padding, mode):
    import torch
    from aurora_conv import _miopen
    from aurora_pool import _shape
    gpu = _miopen()
    out = x._empty(_shape(x, kernel, stride, padding, mode))
    mask = x._empty(out.shape, torch.int32) if mode == 0 else None
    with _session() as (_, handle, desc):
        pool = _P()
        gpu.pool(c.byref(pool))
        try:
            gpu.set_pool(pool, mode, *kernel, *padding, *stride)
            if mask is not None:
                gpu.pool_type(pool, 2)
                gpu.pool_mode(pool, 1)
            gpu.pool_forward(handle, pool, c.byref(_F(1)), desc(x.shape), x._ptr,
                             c.byref(_F(0)), desc(out.shape), out._ptr, mask is not None,
                             mask._ptr if mask is not None else None, out.nbytes if mask is not None else 0)
        finally:
            gpu.free_pool(pool)
    if mask is None:
        return out
    # ATen exposes int64 image indices, while MIOpen emits uint32.
    indices = x._empty(out.shape, torch.int64)
    _launch('widen', 'const unsigned* x, unsigned* y',
            'y[2u*i] = x[i]; y[2u*i+1u] = 0u;', out.numel(), mask._ptr, indices._ptr)
    return out, indices


def device_reduce(x, dims, keepdim, mean):
    """Reduce one packed axis at a time with bounded, interleaved partial sums."""
    shape = [1 if i in dims else n for i, n in enumerate(x.shape)]
    result = shape if keepdim else [n for i, n in enumerate(shape) if i not in dims]
    if not x.numel():
        return device_fill(x._empty(result), math.nan if mean else 0)
    if len(dims) == x.ndim:
        axes = [(x.numel(), 1)]
    else:
        axes = [(x.size(i), math.prod(shape[i+1:])) for i in sorted(dims, reverse=True)]
    for axis, (width, inner) in enumerate(axes):
        scale = 1 / width if mean else 1
        while True:
            parts = (width + 127) // 128
            last = parts == 1 and axis == len(axes) - 1
            out = x._empty(result if last else (x.numel() // width * parts,))
            _launch('reduce_axis', 'const float* x, float* y, unsigned width, unsigned inner, '
                    'unsigned parts, float scale', """
                unsigned row = i / (parts * inner);
                unsigned col = i % (parts * inner);
                float total = 0.f;
                for (unsigned j = col; j < width * inner; j += parts * inner)
                    total += x[row * width * inner + j];
                y[i] = total * scale;
                """, out.numel(), x._ptr, out._ptr, c.c_uint(width), c.c_uint(inner),
                    c.c_uint(parts), _F(scale if parts == 1 else 1))
            x = out
            if parts == 1:
                break
            width = parts
    return x


def device_update(x, a, b, op, value):
    """Fused optimizer operations on packed, equally shaped FP32 buffers."""
    expr = {'lerp_': 'x[i] + v * (a[i] - x[i])',
            'addcmul_': 'x[i] + v * a[i] * b[i]',
            'addcdiv_': 'x[i] + v * a[i] / b[i]'}[op]
    _launch('update', 'float* x, const float* a, const float* b, float v',
            f'x[i] = {expr};', x.numel(), x._ptr, a._ptr, b._ptr, _F(value))
    return x


def device_sqrt(x):
    out = x._empty(x.shape)
    _launch('root', 'const float* x, float* y', 'y[i] = sqrtf(x[i]);',
            x.numel(), x._ptr, out._ptr)
    return out
