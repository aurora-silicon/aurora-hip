"""PyTorch CPU tensor bridge for Aurora HIP's Vulkan matrix products.

The explicit mm and bmm operators leave torch.mm, torch.bmm and the default
device unchanged. Their inputs and outputs live on the CPU.
"""
import ctypes as c
from contextlib import ExitStack
from functools import lru_cache
import os
from pathlib import Path

import torch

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
        self.copy = _bind(self.runtime, 'hipMemcpy', P, P, S, I)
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
