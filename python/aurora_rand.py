"""Asynchronous Philox fills of mapped Aurora arrays, including graph capture."""
import ctypes as c
import math
import operator
import threading
import weakref

import numpy as np

from aurora_array import _bind, _context, _storage, _P, _I, _F


class _Rand:
    def __init__(self, directory):
        lib = c.CDLL(str(directory / 'libaurora_hiprand.so'))
        self.create = _bind(lib, 'hiprandCreateGenerator', c.POINTER(_P), _I)
        self.destroy = _bind(lib, 'hiprandDestroyGenerator', _P)
        self.stream = _bind(lib, 'hiprandSetStream', _P, _P)
        self.seed = _bind(lib, 'hiprandSetPseudoRandomGeneratorSeed', _P, c.c_ulonglong)
        self.offset = _bind(lib, 'hiprandSetGeneratorOffset', _P, c.c_ulonglong)
        args = (_P, _P, c.c_size_t)
        self.words = _bind(lib, 'hiprandGenerate', *args)
        self.uniform = _bind(lib, 'hiprandGenerateUniform', *args)
        self.normal = _bind(lib, 'hiprandGenerateNormal', *args, _F, _F)
        self.lognormal = _bind(lib, 'hiprandGenerateLogNormal', *args, _F, _F)


def _uint64(value):
    value = operator.index(value)
    if not 0 <= value < 2**64:
        raise ValueError('expected an unsigned 64-bit seed or offset')
    return value


class Generator:
    """A reusable Philox4x32-10 generator. Offsets count individual 32-bit words."""

    def __init__(self, seed=0, offset=0):
        seed, offset = _uint64(seed), _uint64(offset)
        ctx = _context()
        if not hasattr(ctx, 'rand'):
            ctx.rand = _Rand(ctx.directory)
        self._api = ctx.rand
        self._lock = threading.Lock()
        self._handle = _P()
        self._api.create(c.byref(self._handle), 405)  # HIPRAND_RNG_PSEUDO_PHILOX4_32_10
        self._destroy = weakref.finalize(self, self._api.destroy, self._handle)
        self.set_seed(seed)
        self.set_offset(offset)

    def _get(self):
        if not self._destroy.alive:
            raise RuntimeError('generator is closed')
        return self._handle

    def close(self):
        """Release host state. Submitted kernels retain their own seed and offset."""
        with self._lock:
            self._destroy()

    def __enter__(self):
        self._get()
        return self

    def __exit__(self, *exc):
        self.close()

    def set_seed(self, seed):
        """Change the seed and rewind to the configured absolute offset."""
        seed = _uint64(seed)
        with self._lock:
            self._api.seed(self._get(), seed)

    def set_offset(self, offset):
        """Set the absolute starting word for generation and future reseeding."""
        offset = _uint64(offset)
        with self._lock:
            self._api.offset(self._get(), offset)

    def _fill(self, fn, out, *params):
        buf = _storage(out)
        if fn is self._api.words:
            if buf.dtype not in (np.int32, np.uint32):
                raise TypeError('expected int32 or uint32 output')
        elif buf.dtype != np.float32:
            raise TypeError('expected float32 output')
        if params:
            if buf.size % 2:
                raise ValueError('normal and log-normal fills require an even element count')
            mean, stddev = (_F(value).value for value in params)
            if not math.isfinite(mean) or not math.isfinite(stddev) or stddev < 0:
                raise ValueError('expected finite FP32 parameters and nonnegative stddev')
            params = mean, stddev
        graph = _context().capture
        # Capture streams are destroyed at the end of the block. Select the
        # current stream on every fill, including the first one after capture.
        with self._lock:
            handle = self._get()
            self._api.stream(handle, graph._stream if graph is not None else None)
            fn(handle, buf.ptr, buf.size, *params)
        return out

    def words(self, out):
        """Fill an int32 or uint32 array with raw 32-bit words."""
        return self._fill(self._api.words, out)

    def uniform(self, out):
        """Fill an FP32 array with uniforms in (0, 1]."""
        return self._fill(self._api.uniform, out)

    def normal(self, out, mean=0, stddev=1):
        """Fill an FP32 array with normal samples."""
        return self._fill(self._api.normal, out, mean, stddev)

    def lognormal(self, out, mean=0, stddev=1):
        """Fill an FP32 array with exp(normal(mean, stddev))."""
        return self._fill(self._api.lognormal, out, mean, stddev)
