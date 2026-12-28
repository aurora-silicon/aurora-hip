"""Check the public C symbols and independent module lifetimes without C++ headers."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
from pathlib import Path
import subprocess
import sys
import unittest


def check(library):
    root = Path(__file__).resolve().parents[1]
    image = subprocess.check_output([root / 'tools/hiprtc-compile'],
                                    input=(root / 'tests/fences.hip').read_bytes())
    lib = c.CDLL(library)
    ptr = c.c_void_p
    case = unittest.TestCase()

    def api(symbol, *args, result=c.c_int):
        fn = getattr(lib, symbol)
        fn.argtypes = args
        fn.restype = result
        return fn

    current = api('hipCtxGetCurrent', c.POINTER(ptr))
    device = api('hipCtxGetDevice', c.POINTER(c.c_int))
    sync = api('hipCtxSynchronize')
    load = api('hipModuleLoadData', c.POINTER(ptr), c.c_char_p)
    enumerate_functions = api('hipModuleEnumerateFunctions', c.POINTER(ptr), c.c_uint, ptr)
    name = api('hipKernelNameRef', ptr, result=c.c_char_p)
    unload = api('hipModuleUnload', ptr)

    def cycle(_):
        ctx, module = ptr(), ptr()
        ordinal = c.c_int(-1)
        case.assertEqual(current(c.byref(ctx)), 0)
        case.assertTrue(ctx.value)
        case.assertEqual(device(c.byref(ordinal)), 0)
        case.assertEqual(ordinal.value, 0)
        case.assertEqual(load(c.byref(module), image), 0)
        try:
            out = (ptr * 3)(None, None, 99)
            case.assertEqual(enumerate_functions(out, 3, module), 0)
            case.assertEqual(out[2], 99)
            case.assertEqual([name(out[0]), name(out[1])], [b'peer_read', b'publish'])
            handles = (module.value, out[0], out[1])
        finally:
            case.assertEqual(unload(module), 0)
        # A concurrent load must not recycle either the module or its functions.
        case.assertEqual(enumerate_functions(out, 2, module), 400)  # Invalid resource handle
        case.assertIsNone(name(handles[1]))
        case.assertIsNone(name(handles[2]))
        return ctx.value, handles

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(cycle, range(512)))
    case.assertEqual(len({ctx for ctx, _ in results}), 1)
    case.assertEqual(len({h for _, handles in results for h in handles}), 3 * len(results))
    case.assertEqual(sync(), 0)
    print('512 module cycles, 1536 unique handles, one shared context')


if __name__ == '__main__':
    check(sys.argv[1])
