"""PyTorch CPU operators and explicit GPU-resident Aurora HIP tensors.

The explicit mm and bmm operators leave torch.mm, torch.bmm and the default
device unchanged. Their inputs and outputs live on the CPU.
"""
import ctypes as c
from contextlib import ExitStack
from functools import lru_cache
import math
import os
import threading
import weakref
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten, tree_map

P = c.c_void_p
I = c.c_int
F = c.c_float
H = c.c_uint16
S = c.c_size_t
Stride = c.c_longlong


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = I

    def checked(*args):
        status = fn(*args)
        if status:
            raise RuntimeError(f"{name} failed with status {status}")

    return checked


class _Complex(c.Structure):
    _fields_ = [('x', F), ('y', F)]


class _Backend:
    def __init__(self, directory):
        self.directory = directory
        self.runtime = c.CDLL(str(directory / 'libaurora_hip.so'))
        self.blas = c.CDLL(str(directory / 'libaurora_hipblas.so'))
        self.malloc = _bind(self.runtime, 'hipMalloc', c.POINTER(P), S)
        self.free = _bind(self.runtime, 'hipFree', P)
        self._copy = _bind(self.runtime, 'hipMemcpy', P, P, S, I)
        self.alloc_async = _bind(self.runtime, 'hipMallocAsync', c.POINTER(P), S, P)
        self.free_async = _bind(self.runtime, 'hipFreeAsync', P, P)
        self.create = _bind(self.blas, 'hipblasCreate', c.POINTER(P))
        self.destroy = _bind(self.blas, 'hipblasDestroy', P)

        def products(prefix, scalar):
            ref = c.POINTER(scalar)
            gemm = _bind(self.blas, prefix, P, I, I, I, I, I, ref,
                         P, I, P, I, ref, P, I)
            batched = _bind(self.blas, prefix + 'StridedBatched', P, I, I, I, I, I,
                            ref, P, I, Stride, P, I, Stride, ref, P, I, Stride, I)
            return gemm, batched

        self.gemm, self.batched = products('hipblasSgemm', F)
        self.cgemm, self.cbatched = products('hipblasCgemm', _Complex)
        self.gemm_ex = _bind(self.blas, 'hipblasGemmStridedBatchedEx',
                             P, I, I, I, I, I, P, P, I, I, Stride,
                             P, I, I, Stride, P, P, I, I, Stride, I, I, I)
        self.hgemm = self.hbatched = None
        capability = getattr(self.runtime, 'auroraHasHalf', None)
        if capability is not None:
            capability.argtypes = ()
            capability.restype = I
            if capability() == 1:
                self.hgemm, self.hbatched = products('hipblasHgemm', H)

    def copy(self, dst, src, size, kind):
        self._copy(dst, src, size, kind)
        if kind in (1, 2):
            prefix = 'h2d' if kind == 1 else 'd2h'
            counts = _counts()
            counts[prefix + '_calls'] += 1
            counts[prefix + '_bytes'] += size.value if isinstance(size, S) else size

    def multiply(self, a, b):
        m, k = a.shape[-2:]
        n = b.shape[-1]
        output = a.new_empty((*a.shape[:-1], n))
        if not output.numel() or not k:
            return output.zero_()
        if a.dtype == torch.bfloat16:
            if self.hgemm is None:
                raise RuntimeError('Aurora Vulkan BF16 storage is unavailable')
            # GemmEx accumulates to FP32. Round only after copying the result.
            output = output.new_empty(output.shape, dtype=torch.float32)
            one, zero = F(1), F(0)
        elif a.dtype == torch.complex64:
            gemm, batched = self.cgemm, self.cbatched
            one, zero = _Complex(1, 0), _Complex(0, 0)
        elif a.dtype == torch.float16:
            if self.hgemm is None:
                raise RuntimeError('Aurora Vulkan FP16 matrix multiplication is unavailable')
            # ctypes lacks a portable binary16 scalar. Pass the exact bits
            # for one and zero to hipBLAS through 16-bit host pointers.
            gemm, batched = self.hgemm, self.hbatched
            one, zero = H(0x3c00), H(0)
        else:
            gemm, batched = self.gemm, self.batched
            one, zero = F(1), F(0)
        with ExitStack() as scope:
            handle = P()
            self.create(c.byref(handle))
            scope.callback(self.destroy, handle)

            def allocate(size):
                buf = P()
                self.malloc(c.byref(buf), size)
                scope.callback(self.free, buf)
                return buf

            def upload(tensor):
                # A view expanded along the batch axis can share one GPU
                # matrix. Other views are packed into consecutive matrices.
                shared = tensor.ndim == 3 and tensor.stride(0) == 0
                packed = (tensor[0] if shared else tensor).resolve_conj().resolve_neg().contiguous()
                buf = allocate(packed.nbytes)
                self.copy(buf, packed.data_ptr(), packed.nbytes, 1)
                return buf, 0 if shared else packed.shape[-2] * packed.shape[-1]

            x, sx = upload(a)
            y, sy = upload(b)
            z = allocate(output.nbytes)
            # Row-major C = A B is column-major C^T = B^T A^T.
            if a.dtype == torch.bfloat16:
                bf16, fp32, compute32, default = 14, 0, 2, 160
                self.gemm_ex(handle, 111, 111, n, m, k, c.byref(one),
                             y, bf16, n, sy, x, bf16, k, sx, c.byref(zero),
                             z, fp32, n, m * n, 1 if a.ndim == 2 else a.size(0),
                             compute32, default)
            elif a.ndim == 2:
                gemm(handle, 111, 111, n, m, k, c.byref(one), y, n,
                     x, k, c.byref(zero), z, n)
            else:
                batched(handle, 111, 111, n, m, k, c.byref(one), y, n, sy,
                        x, k, sx, c.byref(zero), z, n, m * n, a.shape[0])
            self.copy(output.data_ptr(), z, output.nbytes, 2)
            return output.to(a.dtype)


@lru_cache(maxsize=1)
def _backend():
    default = Path(__file__).resolve().parents[1] / 'build-shared'
    return _Backend(Path(os.environ.get('AURORA_HIP_BUILD_DIR', default)).resolve())


def has_half():
    """Whether this runtime and its selected Vulkan device support HGEMM."""
    return _backend().hgemm is not None


def _validate(a, b, rank):
    if a.device.type != 'cpu' or b.device.type != 'cpu':
        raise ValueError('expected CPU tensors')
    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.complex64):
        raise TypeError('expected matching float32, float16, bfloat16 or complex64 inputs')
    if a.layout != torch.strided or b.layout != torch.strided:
        raise ValueError('expected dense tensors')
    if a.ndim != rank or b.ndim != rank or a.shape[-1] != b.shape[-2]:
        raise ValueError(f'expected compatible rank-{rank} inputs')
    if rank == 3 and a.shape[0] != b.shape[0]:
        raise ValueError('expected equal batch sizes')
    if any(n > 2**31 - 1 for n in (*a.shape, *b.shape)):
        raise ValueError('dimension exceeds the BLAS integer range')


@torch.library.custom_op('aurora_hip::mm', mutates_args=())
def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute a dense FP32, complex64, BF16 or FP16 product on Vulkan and return a CPU tensor."""
    _validate(a, b, 2)
    return _backend().multiply(a, b)


@mm.register_fake
def _fake(a, b):
    _validate(a, b, 2)
    return a.new_empty((a.shape[0], b.shape[1]))


@torch.library.custom_op('aurora_hip::bmm', mutates_args=())
def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply two equal-size batches of dense FP32, complex64, BF16 or FP16 matrices on Vulkan."""
    _validate(a, b, 3)
    return _backend().multiply(a, b)


@bmm.register_fake
def _fake_bmm(a, b):
    _validate(a, b, 3)
    return a.new_empty((a.shape[0], a.shape[1], b.shape[2]))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    a, b = ctx.saved_tensors
    op = mm if a.ndim == 2 else bmm
    return (op(grad, b.mH) if ctx.needs_input_grad[0] else None,
            op(a.mH, grad) if ctx.needs_input_grad[1] else None)


mm.register_autograd(_backward, setup_context=_save)
bmm.register_autograd(_backward, setup_context=_save)


@torch.library.custom_op('aurora_hip::inner_product', mutates_args=())
def inner_product(x: torch.Tensor, y: torch.Tensor, conjugate: bool) -> torch.Tensor:
    """Return an FP32 or complex64 scalar from a pair of CPU vectors."""
    import aurora_array as ar
    if (x.ndim != 1 or x.shape != y.shape or not x.numel() or x.dtype != y.dtype
            or x.dtype not in (torch.float32, torch.complex64)
            or any(t.layout != torch.strided or t.device.type != 'cpu' for t in (x, y))):
        raise ValueError('expected matching nonempty CPU FP32 or complex64 vectors')
    dtype = 'complex64' if x.is_complex() else 'float32'
    with ar.Array(x.shape, dtype) as a, ar.Array(y.shape, dtype) as b:
        torch.from_numpy(a.numpy()).copy_(x)
        torch.from_numpy(b.numpy()).copy_(y)
        return x.new_tensor(ar.dot(a, b, conjugate=conjugate))


@inner_product.register_fake
def _fake_inner(x, y, conjugate):
    return x.new_empty(())


def _save_inner(ctx, inputs, output):
    x, y, ctx.conjugate = inputs
    ctx.save_for_backward(x, y)


def _grad_inner(ctx, grad):
    x, y = ctx.saved_tensors
    if ctx.conjugate:
        return grad.conj() * y, grad * x, None
    return grad * y.conj(), grad * x.conj(), None


inner_product.register_autograd(_grad_inner, setup_context=_save_inner)


_local = threading.local()
_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def reset_transfer_stats():
    """Reset this thread's transfer and resident dispatch counters."""
    _local.counts = dict(h2d_calls=0, h2d_bytes=0, d2h_calls=0, d2h_bytes=0,
                         gpu_ops=0, cpu_fallbacks=0)


def _counts():
    if not hasattr(_local, 'counts'):
        reset_transfer_stats()
    return _local.counts


def transfer_stats():
    """Snapshot counters without waiting for the GPU."""
    return _counts().copy()


def strict_resident(enabled=True):
    """Reject CPU fallback for resident inputs on this thread. Return the old setting."""
    previous = getattr(_local, 'strict', False)
    _local.strict = bool(enabled)
    return previous


class _Allocation:
    """All aliases retain this owner. Stream-ordered release protects queued readers."""

    def __init__(self, nbytes, start=0):
        self.start, self.end = start, start + nbytes
        rt = _backend()
        self.ptr = P()
        if nbytes:
            rt.alloc_async(c.byref(self.ptr), nbytes, None)
            weakref.finalize(self, rt.free_async, self.ptr, None)


def _span(t):
    if not t.numel():
        return 0
    return 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))


def to_aurora(tensor, *, requires_grad=False):
    """Upload a snapshot with the CPU input's layout, optionally as a new autograd leaf."""
    if isinstance(tensor, AuroraDeviceTensor):
        tensor._owner()
        return tensor.requires_grad_() if requires_grad else tensor
    if (tensor.device.type != 'cpu' or tensor.layout != torch.strided or tensor.is_nested
            or tensor.dtype not in (*_FLOATS, torch.complex64)):
        raise TypeError('expected a strided CPU float32, float16, bfloat16 or complex64 tensor')
    src = tensor.detach().resolve_conj().resolve_neg()
    size = _span(src)
    base = torch.empty(src.storage_offset() + size, dtype=src.dtype, device='meta')
    meta = base.as_strided(src.shape, src.stride(), src.storage_offset())
    if size > 2**31 - 1:
        raise ValueError('tensor exceeds HIP indexing range')
    # Keep the offset in PyTorch metadata without allocating the unused
    # prefix of a potentially much larger parent tensor.
    allocation = _Allocation(size * src.element_size(), src.storage_offset() * src.element_size())
    out = AuroraDeviceTensor(meta, allocation)
    if size:
        _backend().copy(out._ptr, src.data_ptr(), size * src.element_size(), 1)
    return out.requires_grad_(requires_grad)


def to_cpu(tensor):
    """Read the logical tensor back into independent CPU storage."""
    if not isinstance(tensor, AuroraDeviceTensor):
        return tensor.cpu()
    src = tensor._packed()
    out = torch.empty(src.shape, dtype=src.dtype, device='cpu')
    if out.numel():
        _backend().copy(out.data_ptr(), src._ptr, out.nbytes, 2)
    return out


def _fallback(func, args, kwargs):
    if getattr(_local, 'strict', False):
        raise RuntimeError(f'strict resident mode forbids CPU fallback for {func}')
    if hasattr(func, '_schema') and func._schema.is_mutable:
        raise RuntimeError(f'cannot apply a CPU mutation to resident storage: {func}')
    _counts()['cpu_fallbacks'] += 1
    args, kwargs = tree_map(lambda t: to_cpu(t) if isinstance(t, AuroraDeviceTensor) else t,
                            (args, kwargs))
    return func(*args, **kwargs)


# In inference_mode ATen may dispatch these composites intact. Reuse its
# decomposition, including the clone required by an incompatible reshape.
_COMPOSITES = {
    'matmul', 'linear', 'layer_norm', 'conv2d', 'max_pool2d', 'softmax',
    'log_softmax', 'flatten', 'reshape', 'chunk', 'fft_rfft', 'fft_irfft',
    'fft_fft', 'fft_ifft',
}
_VIEWS = {
    'view', '_unsafe_view', 'transpose', 't', 'permute', 'unsqueeze',
    'squeeze', 'expand', 'slice', 'select', 'detach', 'alias', 'split',
    'split_with_sizes', 'unbind', 'as_strided', 'narrow', 'diagonal',
}


_TRACING = object()


class AuroraDeviceTensor(torch.Tensor):
    """Resident wrapper with PyTorch layout metadata and no PyTorch data storage."""

    @staticmethod
    def __new__(cls, meta, allocation):
        out = torch.Tensor._make_wrapper_subclass(
            cls, meta.shape, strides=meta.stride(), storage_offset=meta.storage_offset(),
            dtype=meta.dtype, device='cpu', requires_grad=False)
        out._meta, out._allocation = meta, allocation
        return out

    def __tensor_flatten__(self):
        # Dynamo needs layout and dtype, never a live HIP address.
        return ['_meta'], None

    @staticmethod
    def __tensor_unflatten__(inner, context, outer_size, outer_stride):
        return AuroraDeviceTensor(inner['_meta'], _TRACING)

    def __repr__(self):
        return f'AuroraDeviceTensor(shape={tuple(self.shape)}, dtype={self.dtype})'

    def _owner(self):
        if self._allocation is _TRACING:
            raise RuntimeError('a metadata-only tensor has no HIP allocation')
        if self._allocation is None:
            raise RuntimeError('Aurora tensor is closed')
        return self._allocation

    @property
    def _ptr(self):
        owner = self._owner()
        return P((owner.ptr.value or 0) + self.storage_offset() * self.element_size() - owner.start)

    def _empty(self, shape, dtype=None):
        meta = torch.empty(tuple(shape), dtype=dtype or self.dtype, device='meta')
        if meta.numel() > 2**31 - 1:
            raise ValueError('tensor exceeds HIP indexing range')
        return AuroraDeviceTensor(meta, _Allocation(meta.nbytes))

    def _view(self, meta):
        # Meta as_strided does not enforce physical storage bounds. Only
        # the portion initialized at upload may be referenced by a view.
        owner = self._owner()
        offset = meta.storage_offset() * meta.element_size()
        if meta.numel() and (offset < owner.start or offset + _span(meta) * meta.element_size() > owner.end):
            raise ValueError('view exceeds Aurora storage')
        return AuroraDeviceTensor(meta, owner)

    def _packed(self, *, copy=False):
        import aurora_tensor as at
        self._owner()
        if not copy and self.is_contiguous():
            return self
        out = self._empty(self.shape)
        at.device_pack(self, out)
        if self.numel():
            _counts()['gpu_ops'] += 1
        return out

    def _cast(self, dtype):
        import aurora_tensor as at
        x = self._packed()
        if dtype == x.dtype:
            return x
        out = self._empty(self.shape, dtype)
        at.device_cast(x, out)
        _counts()['gpu_ops'] += 1
        return out

    def close(self):
        self._allocation = None

    def __enter__(self):
        self._owner()
        return self

    def __exit__(self, *exc):
        self.close()

    def cpu(self, memory_format=torch.preserve_format):
        out = to_cpu(self)
        return out if memory_format == torch.preserve_format else out.contiguous(memory_format=memory_format)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # The composite CPU SDPA implementation can allocate a CPU mask
        # before the first ATen dispatch. Intercept it before decomposition.
        if func in (torch.nn.functional.scaled_dot_product_attention,
                    torch.ops.aten.scaled_dot_product_attention.default,
                    torch.ops.aten.scaled_dot_product_attention):
            q = args[0] if args else (kwargs or {}).get('query')
            if not torch.compiler.is_compiling() and getattr(q, '_allocation', None) is not _TRACING:
                return _sdpa(func, *args, **(kwargs or {}))
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **(kwargs or {}))

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        inputs = [t for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)]
        if any(isinstance(t, cls) and t._allocation is _TRACING for t in inputs):
            # Run fake tensors through ATen shape propagation during FX capture.
            a, k = tree_map(lambda t: t._meta if isinstance(t, cls) else t, (args, kwargs))
            return tree_map(lambda t: cls(t, _TRACING) if isinstance(t, torch.Tensor) else t,
                            func(*a, **k))
        if any(not isinstance(t, cls) for t in inputs):
            return _fallback(func, args, kwargs)
        for t in inputs:
            t._owner()
        name = func._schema.name.removeprefix('aten::')
        if func is torch.ops.aten.squeeze_.dim:
            # Vector @ matrix squeezes its temporary row in place. Update
            # both sets of layout metadata without touching the allocation.
            x, dim = args
            meta = x._meta.squeeze(dim)
            with torch._C._DisableTorchDispatch():
                func(x, dim)
            x._meta = meta
            return x
        if func._schema.is_mutable and func._schema.name.startswith('aten::') and 'out' not in kwargs:
            if all(t.dtype == torch.float32 for t in inputs):
                result = _mutate(name, args, kwargs)
                if result is not NotImplemented:
                    _counts()['gpu_ops'] += 1
                    return result
        if func._schema.is_mutable or not func._schema.name.startswith('aten::'):
            return _fallback(func, args, kwargs)
        if name in _COMPOSITES:
            return func.decompose(*args, **kwargs)
        x = args[0]
        if name in _VIEWS and func is not torch.ops.aten.view.dtype:
            # Use PyTorch's own stride and offset rules for aliasing views.
            meta = func(x._meta, *args[1:], **kwargs)
            return tree_map(x._view, meta)
        if name in ('clone', 'contiguous') and kwargs.get('memory_format') in (
                None, torch.contiguous_format, torch.preserve_format):
            return x._packed(copy=True)
        if name == '_to_copy' and kwargs.get('device') is None and x.dtype in _FLOATS:
            dtype = kwargs.get('dtype', x.dtype)
            if dtype in _FLOATS:
                return x._cast(dtype) if x.dtype != dtype else x._packed(copy=True)
        if name in ('_fft_r2c', '_fft_c2r', '_fft_c2c'):
            result = _fft(name, *args)
        elif all(t.dtype in _FLOATS for t in inputs):
            result = _dispatch(name, args, kwargs)
        else:
            result = NotImplemented
        if result is NotImplemented:
            return _fallback(func, args, kwargs)
        _counts()['gpu_ops'] += 1
        return result


def _matrix(t):
    # Avoid materializing the transposed weights in every linear layer.
    if t.is_contiguous():
        return t, 111, t.size(-1)
    if t._meta.transpose(-1, -2).is_contiguous():
        return t, 112, t.size(-2)
    return t._packed(), 111, t.size(-1)


def _gemm(a, b, alpha=1., *, accumulate=False):
    import aurora_tensor as at
    from aurora_array import _context
    if (a.ndim < 2 or b.ndim < 2 or a.shape[:-2] != b.shape[:-2]
            or a.shape[-1] != b.shape[-2] or a.dtype != b.dtype):
        raise ValueError('expected matching matrix dimensions, batches and dtypes')
    m, k = a.shape[-2:]
    n = b.shape[-1]
    batches = math.prod(a.shape[:-2])
    dtype = torch.float32 if accumulate else a.dtype
    out = a._empty((*a.shape[:-1], n), torch.float32 if dtype == torch.bfloat16 else dtype)
    if not out.numel():
        return out._cast(dtype)
    if not k or alpha == 0:
        return at.device_fill(a._empty(out.shape, torch.float32), 0)._cast(dtype)
    x, ta, lda = _matrix(a)
    y, tb, ldb = _matrix(b)
    ctx = _context()
    # Column-major C^T = B^T A^T. GemmEx keeps the accumulator in
    # FP32 for BF16 and for low-precision products followed by a bias.
    if a.dtype == torch.float32 or (dtype == torch.float16 and alpha == 1):
        fn, one, zero = ((ctx.sbatch, F(alpha), F(0)) if a.dtype == torch.float32
                         else (ctx.hbatch, H(0x3c00), H(0)))
        fn(ctx.handle, tb, ta, n, m, k, c.byref(one), y._ptr, ldb, n*k,
           x._ptr, lda, m*k, c.byref(zero), out._ptr, n, m*n, batches)
    else:
        kind = 14 if a.dtype == torch.bfloat16 else 2
        if out.dtype != torch.float32:
            out = a._empty(out.shape, torch.float32)
        _backend().gemm_ex(ctx.handle, tb, ta, n, m, k, c.byref(F(alpha)),
                           y._ptr, kind, ldb, n*k, x._ptr, kind, lda, m*k,
                           c.byref(F(0)), out._ptr, 0, n, m*n, batches, 2, 160)
    return out._cast(dtype)


def _binary(x, y, op, alpha=1., other=1., *, out=None):
    import aurora_tensor as at
    shape = x.shape
    dtype = x.dtype
    if isinstance(y, AuroraDeviceTensor):
        shape = torch.broadcast_shapes(x.shape, y.shape)
        dtype = torch.promote_types(x.dtype, y.dtype)
        if x.shape != shape:
            x = x._view(x._meta.expand(shape))
        if (op == 'div' or len(shape) > 4) and y.shape != shape:
            y = y._view(y._meta.expand(shape))
        y = y._cast(torch.float32)
    elif not isinstance(y, (int, float)):
        return NotImplemented
    x = x._cast(torch.float32)
    if out is None:
        out = x._empty(shape)
    elif out.shape != shape:
        raise ValueError('in-place operation cannot expand its destination')
    return at.device_binary(x, y, out, op, alpha, other)._cast(dtype)


def _sdpa(func, query, key, value, attn_mask=None, dropout_p=0., is_causal=False,
          *, scale=None, enable_gqa=False):
    tensors = (query, key, value)
    if (attn_mask is not None or dropout_p or not all(isinstance(t, AuroraDeviceTensor)
            and t.dtype == query.dtype and t.dtype in _FLOATS for t in tensors)
            or query.ndim < 2 or key.ndim != query.ndim or value.ndim != key.ndim
            or not all(t.numel() for t in tensors)
            or key.shape[:-1] != value.shape[:-1] or query.size(-1) != key.size(-1)
            or (query.shape[:-2] != key.shape[:-2] and not (
                enable_gqa and query.ndim >= 3 and query.shape[:-3] == key.shape[:-3]
                and query.size(-3) % key.size(-3) == 0))):
        return _fallback(func, (*tensors, attn_mask, dropout_p, is_causal),
                         dict(scale=scale, enable_gqa=enable_gqa))
    return _Attention.apply(query, key, value, is_causal, scale)


class _Attention(torch.autograd.Function):
    """Keep the causal mask and saved probabilities off the CPU."""

    @staticmethod
    def forward(ctx, query, key, value, is_causal, scale):
        import aurora_tensor as at
        q, k, v = (t._cast(torch.float32) for t in (query, key, value))
        factor = q.shape[-1] ** -.5 if scale is None else scale
        rows, cols = q.size(-2), k.size(-2)
        # Group adjacent query heads as extra rows of each KV head. Backward
        # then sums shared key/value gradients over the contracting rows.
        q = q.view(*k.shape[:-2], -1, q.size(-1))
        scores = _gemm(q, k.transpose(-2, -1), factor)
        if is_causal:
            at.device_causal(scores, rows, cols)
        at.device_softmax(scores, scores, scores.ndim - 1)
        result = _gemm(scores, v)
        ctx.save_for_backward(q, k, v, scores)
        ctx.factor, ctx.shape, ctx.dtype = factor, query.shape, query.dtype
        _counts()['gpu_ops'] += 3 + int(is_causal)
        return result.view(*query.shape[:-1], v.size(-1))._cast(query.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        q, k, v, probs = ctx.saved_tensors
        dy = grad._cast(torch.float32).view(*q.shape[:-1], v.size(-1))
        dv = _gemm(probs.transpose(-2, -1), dy)
        dp = _gemm(dy, v.transpose(-2, -1))
        ds = torch.ops.aten._softmax_backward_data(dp, probs, -1, torch.float32)
        dq = _gemm(ds, k, ctx.factor).view(ctx.shape)
        dk = _gemm(ds.transpose(-2, -1), q, ctx.factor)
        _counts()['gpu_ops'] += 4
        return dq._cast(ctx.dtype), dk._cast(ctx.dtype), dv._cast(ctx.dtype), None, None


def _mutate(name, args, kwargs):
    import aurora_tensor as at
    x, *rest = args
    if name not in ('zero_', 'fill_', 'copy_', 'add_', 'sub_', 'mul_', 'div_',
                    'lerp_', 'addcmul_', 'addcdiv_'):
        return NotImplemented
    if not x.is_contiguous():
        # Reject overlapping destinations. Pack once, then scatter back so
        # other aliases and the autograd version counter see the mutation.
        span = 1
        for stride, n in sorted(zip(x.stride(), x.shape)):
            if n > 1 and stride < span:
                raise ValueError('overlapping in-place destination')
            span += (n - 1) * stride
        dst = x._empty(x.shape) if name in ('zero_', 'fill_', 'copy_') else x._packed()
        tmp = _mutate(name, (dst, *rest), kwargs)
        if tmp is NotImplemented:
            return tmp
        at.device_pack(x, tmp, scatter=True)
        return x
    if name == 'zero_' or name == 'fill_' and isinstance(rest[0], (int, float)):
        return at.device_fill(x, 0 if name == 'zero_' else rest[0])
    if name == 'copy_':
        src = rest[0]
        if src._owner() is x._owner():
            src = src._packed(copy=True)
        at.device_pack(src._view(src._meta.expand(x.shape)), x)
        return x
    if name in ('add_', 'sub_', 'mul_', 'div_') and not kwargs.keys() - {'alpha'}:
        return _binary(x, rest[0], name[:-1], other=kwargs.get('alpha', 1), out=x)
    if name in ('lerp_', 'addcmul_', 'addcdiv_'):
        a, b = rest
        value = kwargs.get('value', 1)
        if name == 'lerp_':
            value, b = b, a
        if not isinstance(value, (int, float)) or x.shape != a.shape or x.shape != b.shape:
            return NotImplemented
        return at.device_update(x, a._packed(), b._packed(), name, value)
    return NotImplemented


def _join(tensors, dim, stack):
    # Unbind and split backward assemble the Q/K/V gradients in one buffer.
    import aurora_tensor as at
    op = torch.stack if stack else torch.cat
    shape = op([t._meta for t in tensors], dim).shape
    out = tensors[0]._empty(shape)
    meta = out._meta
    offset = 0
    for t in tensors:
        if not stack and t.shape == (0,):
            continue
        if stack:
            view = meta.select(dim, offset)
            offset += 1
        else:
            view = meta.narrow(dim, offset, t.size(dim))
            offset += t.size(dim)
        at.device_pack(out._view(view), t._packed(), scatter=True)
    return out


def _training(name, x, rest, kwargs):
    import aurora_tensor as at
    if name in ('select_backward', 'slice_backward'):
        shape, *index = rest
        out = at.device_fill(x._empty(shape), 0)
        op = torch.ops.aten.select.int if name == 'select_backward' else torch.ops.aten.slice.Tensor
        view = out._view(op(out._meta, *index))
        if view.shape != x.shape:
            raise ValueError('invalid view gradient shape')
        at.device_pack(view, x._packed(), scatter=True)
        return out
    if name == 'new_empty_strided' and kwargs.get('dtype') in (None, torch.float32):
        # AccumulateGrad asks for the leaf layout when its gradient arrives
        # as a transpose or expansion, then calls copy_ into this buffer.
        meta = torch.empty_strided(*rest, dtype=x.dtype, device='meta')
        size = _span(meta)
        if max(meta.numel(), size) > 2**31 - 1:
            raise ValueError('tensor exceeds HIP indexing range')
        return AuroraDeviceTensor(meta, _Allocation(size * x.element_size()))
    if name in ('zeros_like', 'ones_like', 'empty_like'):
        if (kwargs.get('dtype') not in (None, torch.float32)
                or kwargs.get('device') not in (None, torch.device('cpu'))
                or kwargs.get('layout') not in (None, torch.strided) or kwargs.get('pin_memory')):
            return NotImplemented
        out = x._empty(x.shape)
        return out if name == 'empty_like' else at.device_fill(out, int(name == 'ones_like'))
    if name == 'sqrt':
        return at.device_sqrt(x._packed())
    if name == 'neg':
        return _binary(x, -1, 'mul')
    if name == 'pow' and isinstance(rest[0], (int, float)) and rest[0] in (1, 2):
        return x._packed(copy=True) if rest[0] == 1 else _binary(x, x, 'mul')
    if name in ('sum', 'mean') and kwargs.get('dtype') in (None, torch.float32):
        dims = rest[0] if rest and rest[0] else list(range(x.ndim))
        rank = max(1, x.ndim)
        if any(not -rank <= d < rank for d in dims) or len(set(d % rank for d in dims)) != len(dims):
            raise ValueError('invalid reduction dimensions')
        axes = {d % rank for d in dims} if x.ndim else set()
        return at.device_reduce(x._packed(), axes, len(rest) > 1 and rest[1], name == 'mean')
    if name == 'mse_loss':
        delta = _binary(x, rest[0], 'sub')
        sq = _binary(delta, delta, 'mul')
        reduction = rest[1] if len(rest) > 1 else 1
        if reduction == 0:
            return sq
        return at.device_reduce(sq, set(range(sq.ndim)), False, reduction == 1)
    if name == 'mse_loss_backward':
        src, target, reduction = rest
        delta = _binary(src, target, 'sub')
        scale = 2 / src.numel() if reduction == 1 and src.numel() else 2
        return _binary(delta, x, 'mul', alpha=scale)
    if name == 'convolution_backward':
        src, weight, _, stride, padding, dilation, transposed, output_padding, groups, needs = rest
        if src.ndim != 4 or weight.ndim != 4 or transposed or any(output_padding):
            return NotImplemented
        return at.device_conv_backward(x._packed(), src._packed(), weight._packed(), stride,
                                       padding, dilation, groups, needs)
    if name == 'native_layer_norm_backward':
        src, shape, mean, inv, weight, _, needs = rest
        w = None if weight is None else weight._packed()
        return at.device_layer_norm_backward(x._packed(), src._packed(), shape, mean._packed(),
                                             inv._packed(), w, needs)
    if name in ('_softmax_backward_data', '_log_softmax_backward_data'):
        y, dim, dtype = rest
        if dtype != x.dtype or x.shape != y.shape or not -x.ndim <= dim < x.ndim:
            return NotImplemented
        return at.device_softmax(y._packed(), x._empty(x.shape), dim % x.ndim,
                                 name == '_log_softmax_backward_data', x._packed())
    modes = dict(sigmoid_backward=1, tanh_backward=2, threshold_backward=3,
                 silu_backward=1001, gelu_backward=1002)
    if name in modes:
        if rest[0].shape != x.shape or name == 'threshold_backward' and rest[1] != 0:
            return NotImplemented
        mode = 1003 if kwargs.get('approximate') == 'tanh' else modes[name]
        return at.device_activation(rest[0]._packed(), x._empty(x.shape), mode, x._packed())
    return NotImplemented


def _dispatch(name, args, kwargs):
    import aurora_tensor as at
    x, *rest = args
    if name in ('cat', 'stack') and all(t.dtype == torch.float32 for t in x):
        return _join(x, rest[0] if rest else 0, name == 'stack')
    if name in ('mm', 'bmm'):
        rank = 2 if name == 'mm' else 3
        if x.ndim != rank or rest[0].ndim != rank or kwargs:
            return NotImplemented
        return _gemm(x, rest[0])
    if name in ('mv', 'dot'):
        y, = rest
        if y.ndim != 1 or x.ndim != (2 if name == 'mv' else 1):
            return NotImplemented
        z = _gemm(x if name == 'mv' else x._view(x._meta.unsqueeze(0)),
                  y._view(y._meta.unsqueeze(1)))
        return z._view(z._meta.view(x.shape[:-1]))
    if name == 'addmm':
        a, b = rest
        if (a.ndim != 2 or b.ndim != 2 or x.dtype != a.dtype
                or kwargs.keys() - {'alpha', 'beta'}):
            return NotImplemented
        alpha, beta = kwargs.get('alpha', 1), kwargs.get('beta', 1)
        product = _gemm(a, b, alpha, accumulate=True)
        if torch.broadcast_shapes(x.shape, product.shape) != product.shape:
            raise ValueError('incompatible addmm input shape')
        if beta:
            product = _binary(product, x, 'add', other=beta)
        return product._cast(x.dtype)
    if name in ('add', 'sub', 'mul', 'div') and not kwargs.keys() - {'alpha'}:
        return _binary(x, rest[0], name, other=kwargs.get('alpha', 1))
    if name == 'reciprocal':
        return _binary(x, 1., 'reciprocal')
    if name == 'rsub' and isinstance(rest[0], (int, float)):
        return _binary(_binary(x, -kwargs.get('alpha', 1), 'mul'), rest[0], 'add')
    if name in ('relu', 'sigmoid', 'tanh', 'silu', 'gelu'):
        modes = dict(sigmoid=1, tanh=2, relu=3, silu=1001, gelu=1002)
        if kwargs.get('approximate', 'none') == 'tanh':
            modes['gelu'] = 1003
        elif kwargs.get('approximate', 'none') != 'none':
            raise ValueError('unsupported GELU approximation')
        if not x.numel():
            return x._empty(x.shape)
        src = x._cast(torch.float32)
        return at.device_activation(src, src._empty(x.shape), modes[name])._cast(x.dtype)
    if name in ('_softmax', '_log_softmax'):
        dim, half_to_float = rest
        if not x.ndim or not -x.ndim <= dim < x.ndim:
            return NotImplemented
        src = x._cast(torch.float32)
        out = at.device_softmax(src, src._empty(x.shape), dim % x.ndim, name == '_log_softmax')
        return out if half_to_float else out._cast(x.dtype)
    if name == 'native_layer_norm':
        shape, weight, bias, eps = rest
        if (not shape or x.shape[-len(shape):] != tuple(shape) or not x.numel()
                or any(t is not None and t.shape != tuple(shape) for t in (weight, bias))):
            return NotImplemented
        src, w, b = (t._cast(torch.float32) if t is not None else None for t in (x, weight, bias))
        y, mu, inv = at.device_layer_norm(src, shape, w, b, eps)
        stats_type = weight.dtype if weight is not None else x.dtype
        return y._cast(x.dtype), mu._cast(stats_type), inv._cast(stats_type)
    if name == 'convolution':
        weight, bias, stride, padding, dilation, transposed, output_padding, groups = rest
        if x.ndim != 4 or weight.ndim != 4 or transposed or any(output_padding):
            return NotImplemented
        src, w, b = (t._cast(torch.float32) if t is not None else None for t in (x, weight, bias))
        return at.device_conv(src, w, b, stride, padding, dilation, groups)._cast(x.dtype)
    if name in ('max_pool2d_with_indices', 'avg_pool2d') and x.ndim == 4:
        kernel = rest[0]
        stride = rest[1] if len(rest) > 1 and rest[1] else kernel
        padding = rest[2] if len(rest) > 2 else [0, 0]
        if name == 'max_pool2d_with_indices':
            if len(rest) > 3 and (any(d != 1 for d in rest[3]) or len(rest) > 4 and rest[4]):
                return NotImplemented
            out, idx = at.device_pool(x._cast(torch.float32), kernel, stride, padding, 0)
            return out._cast(x.dtype), idx
        if (len(rest) > 3 and rest[3]) or (len(rest) > 5 and rest[5] is not None):
            return NotImplemented
        mode = 2 if len(rest) < 5 or rest[4] else 1
        return at.device_pool(x._cast(torch.float32), kernel, stride,
                              padding, mode)._cast(x.dtype)
    if (isinstance(x, AuroraDeviceTensor) and x.dtype == torch.float32
            and all(t.dtype == torch.float32 for t in rest if isinstance(t, torch.Tensor))):
        return _training(name, x, rest, kwargs)
    return NotImplemented


def _fft(name, x, dim, normalization, option):
    """Batched trailing-axis transforms with device-side normalization."""
    from aurora_array import _context
    from aurora_fft import _FFT
    if list(dim) != [x.ndim - 1] or not x.numel():
        return NotImplemented
    ctx = _context()
    if not hasattr(ctx, 'fft'):
        ctx.fft = _FFT(ctx.directory)
    api = ctx.fft
    width = option if name == '_fft_c2r' else x.size(-1)
    if width <= 0 or width & (width - 1):
        return NotImplemented
    if name == '_fft_r2c' and option and x.dtype == torch.float32:
        kind, size, dtype = 0x2a, width // 2 + 1, torch.complex64
    elif name == '_fft_c2r' and x.dtype == torch.complex64 and x.size(-1) == width // 2 + 1:
        kind, size, dtype = 0x2c, width, torch.float32
    elif name == '_fft_c2c' and x.dtype == torch.complex64:
        kind, size, dtype = 0x29, width, torch.complex64
    else:
        return NotImplemented
    src = x._packed()
    out = x._empty((*x.shape[:-1], size), dtype)
    plan = P()
    api.plan1(c.byref(plan), width, kind, math.prod(x.shape[:-1]))
    try:
        if kind == 0x29:
            api.c2c(plan, src._ptr, out._ptr, -1 if option else 1)
        elif kind == 0x2a:
            api.r2c(plan, src._ptr, out._ptr)
        else:
            api.c2r(plan, src._ptr, out._ptr)
    finally:
        api.destroy(plan)
    if normalization:
        scale = width ** (-.5 if normalization == 1 else -1.)
        ctx.scal(ctx.handle, out.nbytes // 4, c.byref(F(scale)), out._ptr, 1)
    return out
