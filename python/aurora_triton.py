"""Explicit adapter from a Triton JIT function to Aurora Vulkan."""
import ctypes as c
from contextlib import ExitStack
import operator
import os
from pathlib import Path
import struct
import subprocess
import threading

import numpy as np

from aurora_ttir import lower

_ROOT = Path(__file__).resolve().parents[1]
_P = c.c_void_p
_U = c.c_uint
_DTYPES = {'*fp16': np.float16, '*fp32': np.float32, '*i32': np.int32, '*u32': np.uint32}


def _check(status):
    if status:
        raise RuntimeError(f'Aurora HIP call failed with error {status}')


def _library():
    root = Path(os.environ.get('AURORA_HIP_BUILD_DIR', _ROOT / 'build-shared'))
    lib = c.CDLL(str(root.resolve() / 'libaurora_hip.so'))
    signatures = {
        'auroraHasHalf': [],
        'hipModuleLoadData': [c.POINTER(_P), _P],
        'hipModuleGetFunction': [c.POINTER(_P), _P, c.c_char_p],
        'hipModuleUnload': [_P],
        'hipModuleLaunchKernel': [_P, *([_U] * 7), _P, c.POINTER(_P), _P],
        'hipMalloc': [c.POINTER(_P), c.c_size_t],
        'hipFree': [_P],
        'hipMemcpy': [_P, _P, c.c_size_t, c.c_int],
        'hipDeviceSynchronize': [],
    }
    for name, signature in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = signature
        fn.restype = c.c_int
    return lib


def has_half():
    """Whether the runtime selected a Vulkan device with half support."""
    return _library().auroraHasHalf() == 1


class _CoopMatrixCaps(c.Structure):
    _fields_ = [('mask', _U), ('subgroupSize', _U), ('maxInvocations', _U)]


def coop_subgroup():
    """Return the lane count for FP16 16x16x16 with FP32 accumulation."""
    if os.environ.get('AURORA_HIP_DISABLE_COOPMAT') == '1':
        return 0
    # aurora::coopMatrixCaps() has C++ linkage in the Linux shared runtime.
    query = getattr(_library(), '_ZN6aurora14coopMatrixCapsEv', None)
    if query is None:
        return 0
    query.argtypes = []
    query.restype = _CoopMatrixCaps
    caps = query()
    if (caps.mask & 1 and caps.subgroupSize in (32, 64) and caps.maxInvocations >= 256):
        return caps.subgroupSize
    return 0


def _scalar(kind, value):
    if kind == 'fp32':
        return c.c_float(value)
    integer = operator.index(value)
    if kind == 'i32' and -(2**31) <= integer < 2**31:
        return c.c_int32(integer)
    if kind == 'u32' and 0 <= integer < 2**32:
        return c.c_uint32(integer)
    raise ValueError(f'unsupported scalar {value!r} for {kind}')


def _grid(grid):
    dims = grid if isinstance(grid, tuple) else (grid,)
    dims = tuple(map(operator.index, dims))
    if not 1 <= len(dims) <= 3 or any(not 0 < d < 2**32 for d in dims):
        raise ValueError('expected one to three positive grid dimensions')
    return dims + (1,) * (3 - len(dims))


def compile_image(source):
    """Compile without loading a driver so bundles can be exported offline."""
    if source.startswith('#version 460'):
        # Keep the bundle's SPIR-V 1.3 encoding. The KHR extensions express
        # the extra capabilities even with this older binary version.
        result = subprocess.run(['glslc', '--target-env=vulkan1.2', '--target-spv=spv1.3',
                                 '-fshader-stage=compute',
                                 '-', '-o', '-'], input=source.encode(), capture_output=True)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors='replace'))
        metadata, = (line[3:] for line in source.splitlines()
                     if line.startswith('// aurora_triton_kernel '))
        code = ''.join(f'{word:08x}' for word, in struct.iter_unpack('<I', result.stdout))
        return f'AURORA_HIP_6\n{metadata} {code}\n'.encode()
    helper = os.environ.get('AURORA_HIPRTC_COMPILER', _ROOT / 'tools/hiprtc-compile')
    result = subprocess.run([helper], input=source.encode(), capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors='replace'))
    return result.stdout


class Kernel:
    """Compile once and explicitly close the module after the final launch."""

    def __init__(self, fn, signature, constants):
        if list(signature) != list(fn.arg_names):
            raise ValueError('signature must be in function argument order')
        self._kinds = [kind for kind in signature.values() if kind != 'constexpr']
        self.source, self.block = lower(fn, signature, constants, subgroup=coop_subgroup())
        self.image = compile_image(self.source)
        self._lock = threading.Lock()
        self._lib = _library()
        self._module = _P()
        self._fn = _P()
        _check(self._lib.hipModuleLoadData(c.byref(self._module), self.image))
        try:
            _check(self._lib.hipModuleGetFunction(c.byref(self._fn), self._module,
                                                  b'aurora_triton_kernel'))
        except BaseException:
            self.close()
            raise

    def close(self):
        with self._lock:
            if self._module:
                _check(self._lib.hipModuleUnload(self._module))
                self._module = _P()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def enqueue(self, grid, *args):
        """Launch asynchronously using only persistent aurora_array.Array pointers."""
        import aurora_array as ar

        groups = _grid(grid)
        if len(args) != len(self._kinds):
            raise ValueError('invalid grid or argument count')
        with self._lock:
            if not self._module:
                raise RuntimeError('kernel is closed')
            values = []
            owners = []
            for kind, arg in zip(self._kinds, args):
                if kind.startswith('*'):
                    storage = ar._storage(arg)
                    if storage.dtype != _DTYPES[kind]:
                        raise ValueError(f'expected mapped allocation of type {kind}')
                    owners.append(storage)
                    values.append(storage.ptr)
                else:
                    values.append(_scalar(kind, arg))
            params = (_P * len(values))(*(c.addressof(v) for v in values))
            graph = ar._context().capture
            stream = graph._stream if graph is not None else None
            _check(self._lib.hipModuleLaunchKernel(self._fn, *groups, self.block, 1, 1,
                                                   0, stream, params, None))

    def run(self, grid, *args):
        """Launch a 1D, 2D or 3D grid against contiguous, writable NumPy arrays."""
        groups = _grid(grid)
        if len(args) != len(self._kinds):
            raise ValueError('invalid grid or argument count')
        lib = self._lib
        with self._lock, ExitStack() as scope:
            if not self._module:
                raise RuntimeError('kernel is closed')
            values = []
            arrays = {}
            for kind, arg in zip(self._kinds, args):
                if not kind.startswith('*'):
                    values.append(_scalar(kind, arg))
                    continue
                if (not isinstance(arg, np.ndarray) or kind not in _DTYPES
                        or arg.dtype != _DTYPES[kind] or not arg.size
                        or not arg.flags.c_contiguous or not arg.flags.writeable):
                    raise ValueError(f'expected nonempty writable contiguous array of type {kind}')
                key = (arg.ctypes.data, arg.nbytes)
                if key not in arrays:
                    if any(np.shares_memory(arg, old) for old, _ in arrays.values()):
                        raise ValueError('partially overlapping arguments are unsupported')
                    buf = _P()
                    _check(lib.hipMalloc(c.byref(buf), arg.nbytes))
                    scope.callback(lib.hipFree, buf)
                    _check(lib.hipMemcpy(buf, arg.ctypes.data, arg.nbytes, 1))
                    arrays[key] = arg, buf
                values.append(arrays[key][1])
            params = (_P * len(values))(*(c.addressof(v) for v in values))
            _check(lib.hipModuleLaunchKernel(self._fn, *groups, self.block, 1, 1,
                                             0, None, params, None))
            _check(lib.hipDeviceSynchronize())
            for array, buf in arrays.values():
                _check(lib.hipMemcpy(array.ctypes.data, buf, array.nbytes, 2))
