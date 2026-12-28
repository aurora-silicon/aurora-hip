"""Stable key/value sorting via the Aurora rocPRIM library."""
import ctypes as c
from functools import lru_cache
import operator


@lru_cache
def _api(directory):
    lib = c.CDLL(str(directory / 'libaurora_rocprim.so'))
    sort = lib.auroraSortPairs
    p, size = c.c_void_p, c.c_size_t
    sort.argtypes = [p, c.POINTER(size), p, p, p, p, size, c.c_int, c.c_int, c.c_uint, c.c_uint, p]
    sort.restype = c.c_int
    return sort


def _call(directory, scratch, size, kind, descending, begin, end, stream, *buffers):
    length = c.c_size_t()
    api = _api(directory)
    args = (*buffers, size, kind, int(descending), begin, end, stream)
    status = api(None, c.byref(length), *args)
    if status:
        raise RuntimeError(f'Radix sort workspace query failed with status {status}')
    ptr = scratch(length.value)
    status = api(ptr, c.byref(length), *args)
    if status:
        raise RuntimeError(f'Radix sort failed with status {status}')


def sort_pairs(keys, values, sorted_keys, sorted_values, *, descending=False,
               begin=0, end=32):
    """Queue a stable mapped vector sort. All four arrays must be distinct."""
    import numpy as np
    from aurora_array import _context, _storage, Array

    a, b, x, y = map(_storage, (keys, values, sorted_keys, sorted_values))
    if len({a, b, x, y}) != 4 or len(a.shape) != 1 or not a.shape == b.shape == x.shape == y.shape:
        raise ValueError('expected four disjoint equal-length vectors')
    types = (np.int32, np.uint32, np.float32)
    if a.dtype not in types or b.dtype not in types or x.dtype != a.dtype or y.dtype != b.dtype:
        raise TypeError('expected matching int32, uint32 or float32 keys and payloads')
    begin, end = operator.index(begin), operator.index(end)
    if not 0 <= begin < end <= 32 or (a.dtype == np.float32 and (begin, end) != (0, 32)):
        raise ValueError('invalid bit range for radix sort')
    ctx = _context()

    def allocate(size):
        # Captured allocations must remain live across graph replay. Keep
        # one growable scratch allocation for serial default-stream calls.
        if ctx.capture:
            return _storage(Array((size + 3) // 4, np.uint32)).ptr
        if not hasattr(ctx, 'sort_scratch') or ctx.sort_scratch.size * 4 < size:
            ctx.sort_scratch = _storage(Array((size + 3) // 4, np.uint32))
        return ctx.sort_scratch.ptr

    _call(ctx.directory, allocate, a.size, types.index(a.dtype), descending, begin, end,
          ctx.capture._stream if ctx.capture else None, a.ptr, x.ptr, b.ptr, y.ptr)
    return sorted_keys, sorted_values
