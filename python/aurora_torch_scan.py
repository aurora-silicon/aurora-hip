"""Differentiable prefix sums via rocPRIM segmented addition."""
from contextlib import ExitStack
import ctypes as c

import torch
from aurora_scan import _call
from aurora_torch import P, _backend


def _check(keys, x):
    if (keys.ndim != 1 or x.shape != keys.shape or not 0 < x.numel() < 2**30
            or keys.dtype != torch.int32 or x.dtype not in (torch.int32, torch.float32)
            or any(t.device.type != 'cpu' or t.layout != torch.strided or t.is_nested
                   for t in (keys, x))):
        raise ValueError('expected nonempty CPU int32 keys and matching int32 or float32 vector')


@torch.library.custom_op('aurora_hip::scan_by_key', mutates_args=())
def scan_by_key(keys: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Inclusive sums reset at adjacent key changes, even for previously seen keys."""
    _check(keys, x)
    rt = _backend()
    result = x.new_empty(x.shape)
    with ExitStack() as scope:
        def allocate(size):
            p = P()
            rt.malloc(c.byref(p), max(size, 4))
            scope.callback(rt.free, p)
            return p

        labels, src, dst = (allocate(x.nbytes) for _ in range(3))
        for buf, t in ((labels, keys), (src, x)):
            contiguous = t.resolve_neg().contiguous()
            rt.copy(buf, contiguous.data_ptr(), t.nbytes, 1)
        _call(rt.directory, allocate, labels, src, dst, x.numel(),
              2 if x.dtype == torch.float32 else 0, None, None)
        rt.copy(result.data_ptr(), dst, x.nbytes, 2)
    return result


@scan_by_key.register_fake
def _fake(keys, x):
    _check(keys, x)
    return x.new_empty(x.shape)


def _save(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _grad(ctx, grad):
    # The transpose of each lower-triangular prefix matrix is a suffix sum.
    keys, = ctx.saved_tensors
    return None, scan_by_key(keys.flip(0), grad.flip(0)).flip(0)


scan_by_key.register_autograd(_grad, setup_context=_save)


def cumsum(input, dim, *, dtype=None):
    if (isinstance(dim, int) and -input.ndim <= dim < input.ndim
            and input.layout == torch.strided and input.device.type == 'cpu'
            and not input.is_nested and 0 < input.numel() < 2**30
            and ((input.dtype == torch.float32 and dtype in (None, torch.float32))
                 or input.dtype == dtype == torch.int32)
            and not torch.is_autocast_enabled('cpu')):
        # Flatten independent rows into a single scan across consecutive keys.
        rows = input.movedim(dim, -1)
        keys = torch.arange(input.numel(), device=input.device, dtype=torch.int32) // rows.size(-1)
        values = scan_by_key(keys, rows.reshape(-1))
        return values.view(rows.shape).movedim(-1, dim).contiguous()
    return torch.cumsum(input, dim=dim, dtype=dtype)


def _owners(lengths, count):
    return torch.arange(lengths.numel(), dtype=torch.int32, device=lengths.device).repeat_interleave(
        lengths.long(), output_size=count)


@torch.library.custom_op('aurora_hip::segment_sum', mutates_args=())
def segment_sum(data: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reduce a vector into consecutive segments with a known output shape."""
    from aurora_scan import _reduce_api
    if (data.ndim != 1 or data.dtype != torch.float32 or lengths.ndim != 1
            or lengths.dtype not in (torch.int32, torch.int64)
            or any(t.device.type != 'cpu' or t.layout != torch.strided for t in (data, lengths))
            or not 0 < data.numel() < 2**30 or (lengths < 0).any()
            or (lengths > data.numel()).any() or lengths.sum().item() != data.numel()):
        raise ValueError('expected a CPU FP32 vector and nonnegative integer lengths summing to its size')
    keys = _owners(lengths, data.numel())
    values = data.resolve_neg().contiguous()
    rt = _backend()
    api = _reduce_api(rt.directory)
    with ExitStack() as scope:
        def allocate(size):
            p = P()
            rt.malloc(c.byref(p), size)
            scope.callback(rt.free, p)
            return p

        nonempty = lengths != 0
        reduced = data.new_empty(int(nonempty.sum()))
        k, x = allocate(data.nbytes), allocate(data.nbytes)
        unique, sums = allocate(reduced.nbytes), allocate(reduced.nbytes)
        total = allocate(4)
        rt.copy(k, keys.data_ptr(), keys.nbytes, 1)
        rt.copy(x, values.data_ptr(), values.nbytes, 1)
        size = c.c_size_t()
        args = (c.byref(size), k, x, unique, sums, total, data.numel(), 2, None)
        if api(None, *args) or api(allocate(size.value), *args):
            raise RuntimeError('rocPRIM segment reduction failed')
        count = c.c_uint()
        rt.copy(c.byref(count), total, 4, 2)
        if count.value != reduced.numel():
            raise RuntimeError('unexpected segment count')
        rt.copy(reduced.data_ptr(), sums, reduced.nbytes, 2)
    # Empty segments have no input key and therefore no native output row.
    return data.new_zeros(lengths.shape).masked_scatter_(nonempty, reduced)


@segment_sum.register_fake
def _fake_sum(data, lengths):
    return data.new_empty(lengths.shape)


def _save_sum(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])
    ctx.count = inputs[0].numel()


def _grad_sum(ctx, grad):
    lengths, = ctx.saved_tensors
    return grad.index_select(0, _owners(lengths, ctx.count)), None


segment_sum.register_autograd(_grad_sum, setup_context=_save_sum)


def segment_reduce(data, reduce, *, lengths=None, indices=None, offsets=None,
                   axis=0, unsafe=False, initial=None):
    if (reduce in ('sum', 'mean') and data.ndim > 0 and axis in (0, -data.ndim)
            and not unsafe and initial is None
            and indices is None and offsets is None and lengths is not None
            and lengths.ndim == 1 and data.dtype == torch.float32
            and lengths.dtype in (torch.int32, torch.int64)
            and all(t.device.type == 'cpu' and t.layout == torch.strided and not t.is_nested
                    for t in (data, lengths)) and 0 < data.numel() < 2**30
            and lengths.numel() * (data.numel() // data.size(0)) < 2**30
            and not torch.is_autocast_enabled('cpu')):
        # Each feature has the same boundaries. Lay out all feature columns
        # consecutively to use a single reduction, including for ragged batches.
        columns = data.reshape(data.size(0), -1).T
        features = columns.size(0)
        sums = segment_sum(columns.reshape(-1), lengths.repeat(features))
        result = sums.view(features, -1).T.contiguous()
        if reduce == 'mean':
            # Empty segments have NaN means and contribute no input gradients.
            result = result / lengths.clamp_min(1)[:, None]
            result = result.masked_fill((lengths == 0)[:, None], float('nan'))
        return result.view(lengths.numel(), *data.shape[1:])
    return torch.segment_reduce(data, reduce, lengths=lengths, indices=indices, offsets=offsets,
                                axis=axis, unsafe=unsafe, initial=initial)
