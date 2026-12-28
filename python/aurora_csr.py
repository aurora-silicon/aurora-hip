"""Differentiable CSR graph aggregation from dense PyTorch component arrays."""
from contextlib import ExitStack

import torch


def _shape(offsets, columns, values, x):
    for t in (offsets, columns, values, x):
        if t.device.type != 'cpu' or t.layout != torch.strided or t.is_nested:
            raise TypeError('expected strided CPU tensors')
    if any(t.dtype not in (torch.int32, torch.int64) for t in (offsets, columns)):
        raise TypeError('expected int32 or int64 CSR indices')
    if values.dtype != torch.float32 or x.dtype != torch.float32:
        raise TypeError('expected FP32 values and features')
    if (offsets.ndim != 1 or offsets.numel() < 2 or columns.ndim != 1
            or values.shape != columns.shape or x.ndim not in (1, 2) or not x.numel()):
        raise ValueError('invalid CSR product dimensions')
    rows = offsets.numel() - 1
    if max(offsets.numel(), columns.numel(), x.numel(), rows * (x.shape[-1] if x.ndim == 2 else 1)) > 2**31 - 1:
        raise ValueError('CSR product exceeds 32-bit indexing')
    return (rows, *x.shape[1:])


@torch.library.custom_op('aurora_hip::csr_product', mutates_args=())
def csr_product(offsets: torch.Tensor, columns: torch.Tensor, values: torch.Tensor,
                x: torch.Tensor) -> torch.Tensor:
    """Compute A @ x using zero-based CSR, including duplicate entries."""
    import aurora_array as ar
    from aurora_sparse import csr

    shape = _shape(offsets, columns, values, x)
    # Validate before narrowing the common int64 PyTorch index type.
    if (offsets[0] != 0 or offsets[-1] != columns.numel() or (offsets[1:] < offsets[:-1]).any()
            or (columns < 0).any() or (columns >= x.shape[0]).any()):
        raise ValueError('invalid CSR indices')
    with ExitStack() as stack:
        def mapped(t, index=False):
            buf = stack.enter_context(ar.Array(t.shape, 'int32' if index else 'float32'))
            torch.from_numpy(buf.numpy()).copy_(t)
            return buf

        row = mapped(offsets, True)
        col = mapped(columns, True) if columns.numel() else None
        val = mapped(values) if values.numel() else None
        src = mapped(x)
        out = stack.enter_context(ar.Array(shape))
        csr(row, col, val, src, out)
        # The DLPack tensor retains the coherent mapping after wrapper close.
        return torch.from_dlpack(out)


@csr_product.register_fake
def _fake(offsets, columns, values, x):
    return x.new_empty(_shape(offsets, columns, values, x))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _backward(ctx, grad):
    offsets, columns, values, x = ctx.saved_tensors
    row = torch.arange(offsets.numel() - 1).repeat_interleave(offsets.diff().long())
    col = columns.long()
    dv = dx = None
    if ctx.needs_input_grad[2]:
        products = grad[row] * x[col]
        dv = products.sum(1) if grad.ndim == 2 else products
    if ctx.needs_input_grad[3]:
        # Stable sorting groups entries by input vertex without collapsing
        # repeated edges or allocating a dense copy of the adjacency matrix.
        order = torch.argsort(col, stable=True)
        counts = torch.bincount(col, minlength=x.shape[0])
        ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        dx = csr_product(ptr, row[order], values[order], grad)
    return None, None, dv, dx


csr_product.register_autograd(_backward, setup_context=_save)
