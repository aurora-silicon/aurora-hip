"""Segmented prefix sums over adjacent equal keys in mapped Aurora arrays."""
import ctypes as c
from functools import lru_cache


@lru_cache
def _api(directory):
    lib = c.CDLL(str(directory / 'libaurora_rocprim.so'))
    scan = lib.auroraScanByKey
    p = c.c_void_p
    scan.argtypes = [p, c.POINTER(c.c_size_t), p, p, p, c.c_size_t, c.c_int, p, p]
    scan.restype = c.c_int
    return scan


def _call(directory, allocate, keys, values, out, count, kind, initial, stream):
    scalar = (c.c_int32, c.c_uint32, c.c_float)[kind]
    init = None if initial is None else c.byref(scalar(initial))
    api = _api(directory)
    size = c.c_size_t()
    args = (c.byref(size), keys, values, out, count, kind, init, stream)
    status = api(None, *args)
    if status:
        raise RuntimeError(f'Scan workspace query failed with status {status}')
    status = api(allocate(size.value), *args)
    if status:
        raise RuntimeError(f'Scan failed with status {status}')


def _allocator(ctx):
    import numpy as np
    from aurora_array import _storage, Array

    def allocate(size):
        words = max(1, (size + 3) // 4)
        if ctx.capture:
            return _storage(Array(words, np.uint32)).ptr
        if not hasattr(ctx, 'scan_scratch') or ctx.scan_scratch.size < words:
            ctx.scan_scratch = _storage(Array(words, np.uint32))
        return ctx.scan_scratch.ptr

    return allocate


def scan_by_key(keys, values, out, *, initial=None):
    """Queue an inclusive sum or, given initial, an exclusive sum per run."""
    import numpy as np
    from aurora_array import _context, _storage

    labels, x, y = map(_storage, (keys, values, out))
    if labels in (x, y) or len(x.shape) != 1 or not labels.shape == x.shape == y.shape:
        raise ValueError('expected equal-length vectors with separate keys')
    types = (np.int32, np.uint32, np.float32)
    if labels.dtype not in types[:2] or x.dtype not in types or x.dtype != y.dtype:
        raise TypeError('expected 32-bit integer keys and matching 32-bit values and output')
    ctx = _context()

    _call(ctx.directory, _allocator(ctx), labels.ptr, x.ptr, y.ptr, x.size, types.index(x.dtype),
          initial, ctx.capture._stream if ctx.capture else None)
    return out


@lru_cache
def _reduce_api(directory):
    lib = c.CDLL(str(directory / 'libaurora_rocprim.so'))
    reduce = lib.auroraReduceByKey
    p = c.c_void_p
    reduce.argtypes = [p, c.POINTER(c.c_size_t), p, p, p, p, p, c.c_size_t, c.c_int, p]
    reduce.restype = c.c_int
    return reduce


def reduce_by_key(keys, values, unique, sums, runs):
    """Write one key and sum per consecutive run and a device-side run count."""
    import numpy as np
    from aurora_array import _context, _storage

    k, x, u, y, r = map(_storage, (keys, values, unique, sums, runs))
    if (len({k, x, u, y, r}) != 5 or len(k.shape) != 1 or r.shape != (1,)
            or not k.shape == x.shape == u.shape == y.shape):
        raise ValueError('expected disjoint equal-length vectors and a separate count')
    types = (np.int32, np.uint32, np.float32)
    if (k.dtype not in types[:2] or k.dtype != u.dtype or x.dtype not in types
            or x.dtype != y.dtype or r.dtype not in types[:2]):
        raise TypeError('expected integer keys/count, matching outputs and 32-bit values')
    ctx = _context()
    api = _reduce_api(ctx.directory)
    size = c.c_size_t()
    args = (c.byref(size), k.ptr, x.ptr, u.ptr, y.ptr, r.ptr, k.size,
            types.index(x.dtype), ctx.capture._stream if ctx.capture else None)
    status = api(None, *args)
    if status:
        raise RuntimeError(f'Reduction workspace query failed with status {status}')
    status = api(_allocator(ctx)(size.value), *args)
    if status:
        raise RuntimeError(f'Reduction failed with status {status}')
    return unique, sums, runs
