"""Differentiable CSR graph aggregation from dense PyTorch component arrays."""
from contextlib import ExitStack

import torch


def _shape(offsets, columns, values, x):
    for t in (offsets, columns, x) if values is None else (offsets, columns, values, x):
        if t.device.type != 'cpu' or t.layout != torch.strided or t.is_nested:
            raise TypeError('expected strided CPU tensors')
    if any(t.dtype not in (torch.int32, torch.int64) for t in (offsets, columns)):
        raise TypeError('expected int32 or int64 CSR indices')
    if (values is not None and values.dtype != torch.float32) or x.dtype != torch.float32:
        raise TypeError('expected FP32 values and features')
    if (offsets.ndim != 1 or offsets.numel() < 2 or columns.ndim != 1
            or (values is not None and values.shape != columns.shape) or x.ndim not in (1, 2) or not x.numel()):
        raise ValueError('invalid CSR product dimensions')
    rows = offsets.numel() - 1
    if max(offsets.numel(), columns.numel(), x.numel(), rows * (x.shape[-1] if x.ndim == 2 else 1)) > 2**31 - 1:
        raise ValueError('CSR product exceeds 32-bit indexing')
    return (rows, *x.shape[1:])


def _indices(offsets, columns, x):
    # Validate before narrowing the common int64 PyTorch index type.
    if (offsets[0] != 0 or offsets[-1] != columns.numel() or (offsets[1:] < offsets[:-1]).any()
            or (columns < 0).any() or (columns >= x.shape[0]).any()):
        raise ValueError('invalid CSR indices')


def _mapped(stack, t, index=False):
    import aurora_array as ar
    buf = stack.enter_context(ar.Array(t.shape, 'int32' if index else 'float32'))
    torch.from_numpy(buf.numpy()).copy_(t)
    return buf


@torch.library.custom_op('aurora_hip::csr_product', mutates_args=())
def csr_product(offsets: torch.Tensor, columns: torch.Tensor, values: torch.Tensor,
                x: torch.Tensor) -> torch.Tensor:
    """Compute A @ x using zero-based CSR, including duplicate entries."""
    import aurora_array as ar
    from aurora_sparse import csr

    shape = _shape(offsets, columns, values, x)
    _indices(offsets, columns, x)
    with ExitStack() as stack:
        row = _mapped(stack, offsets, True)
        col = _mapped(stack, columns, True) if columns.numel() else None
        val = _mapped(stack, values) if values.numel() else None
        src = _mapped(stack, x)
        out = stack.enter_context(ar.Array(shape))
        csr(row, col, val, src, out)
        # The DLPack tensor retains the coherent mapping after wrapper close.
        return torch.from_dlpack(out)


@csr_product.register_fake
def _fake(offsets, columns, values, x):
    return x.new_empty(_shape(offsets, columns, values, x))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _transpose_product(offsets, columns, values, x, n):
    # Stable grouping keeps duplicate edges and avoids a dense adjacency matrix.
    row = torch.arange(offsets.numel() - 1).repeat_interleave(offsets.diff().long())
    col = columns.long()
    order = torch.argsort(col, stable=True)
    counts = torch.bincount(col, minlength=n)
    ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return csr_product(ptr, row[order], values[order], x)


def _sample_shape(offsets, columns, left, right):
    shape = _shape(offsets, columns, None, right)
    if left.device.type != 'cpu' or left.layout != torch.strided or left.is_nested:
        raise TypeError('expected strided CPU tensors')
    if left.dtype != torch.float32 or right.ndim != 2 or left.shape != shape:
        raise ValueError('expected matching FP32 feature matrices')
    return columns.shape


@torch.library.custom_op('aurora_hip::sampled_product', mutates_args=())
def sampled_product(offsets: torch.Tensor, columns: torch.Tensor, left: torch.Tensor,
                    right: torch.Tensor) -> torch.Tensor:
    """Return one inner product per CSR entry, preserving repeated entries."""
    import aurora_array as ar
    from aurora_sparse import sampled

    shape = _sample_shape(offsets, columns, left, right)
    _indices(offsets, columns, right)
    if not columns.numel():
        return left.new_empty(shape)
    with ExitStack() as stack:
        out = stack.enter_context(ar.Array(shape))
        sampled(_mapped(stack, offsets, True), _mapped(stack, columns, True), out,
                _mapped(stack, left), _mapped(stack, right))
        return torch.from_dlpack(out)


@sampled_product.register_fake
def _sample_fake(offsets, columns, left, right):
    return left.new_empty(_sample_shape(offsets, columns, left, right))


def _sample_backward(ctx, grad):
    offsets, columns, left, right = ctx.saved_tensors
    dl = dr = None
    if ctx.needs_input_grad[2]:
        dl = csr_product(offsets, columns, grad, right)
    if ctx.needs_input_grad[3]:
        dr = _transpose_product(offsets, columns, grad, left, right.shape[0])
    return None, None, dl, dr


def _backward(ctx, grad):
    offsets, columns, values, x = ctx.saved_tensors
    dv = dx = None
    if ctx.needs_input_grad[2]:
        dv = sampled_product(offsets, columns, grad.reshape(len(grad), -1), x.reshape(len(x), -1))
    if ctx.needs_input_grad[3]:
        dx = _transpose_product(offsets, columns, values, grad, x.shape[0])
    return None, None, dv, dx


sampled_product.register_autograd(_sample_backward, setup_context=_save)
csr_product.register_autograd(_backward, setup_context=_save)


def sampled_addmm(input, mat1, mat2, *, beta=1., alpha=1.):
    """Compute torch.sparse.sampled_addmm for a 2D FP32 CPU CSR pattern."""
    if input.layout != torch.sparse_csr or input.ndim != 2 or input.dense_dim():
        raise TypeError('expected a two-dimensional CSR tensor with scalar values')
    if input.device.type != 'cpu' or input.dtype != torch.float32:
        raise TypeError('expected a CPU FP32 CSR tensor')
    if mat1.ndim != 2 or mat2.ndim != 2 or (mat1.size(0), mat2.size(1)) != input.shape:
        raise ValueError('incompatible sampled_addmm shapes')
    offsets, columns = input.crow_indices(), input.col_indices()
    products = sampled_product(offsets, columns, mat1, mat2.T)
    # PyTorch propagates stored NaNs even when beta is zero.
    result = products * alpha + input.values() * beta
    return torch.sparse_csr_tensor(offsets, columns, result, size=input.shape,
                                   check_invariants=True)
