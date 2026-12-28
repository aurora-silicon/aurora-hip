"""Issue overlapping fill, host edit, copy and completion sequences via the C ABI."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import sys
import threading
import unittest


def check(library):
    lib = c.CDLL(library)
    ptr, out = c.c_void_p, c.POINTER(c.c_void_p)
    host_fn = c.CFUNCTYPE(None, ptr)
    notify_fn = c.CFUNCTYPE(None, ptr, c.c_int, ptr)
    case = unittest.TestCase()

    def api(symbol, *args):
        fn = getattr(lib, symbol)
        fn.argtypes = args
        fn.restype = c.c_int

        def call(*params):
            case.assertEqual(fn(*params), 0, symbol)
        return call

    create = api('hipStreamCreateWithFlags', out, c.c_uint)
    destroy = api('hipStreamDestroy', ptr)
    sync = api('hipStreamSynchronize', ptr)
    alloc = api('hipMallocManaged', out, c.c_size_t, c.c_uint)
    free = api('hipFree', ptr)
    fill = api('hipMemsetD32Async', ptr, c.c_int, c.c_size_t, ptr)
    copy = api('hipMemcpyDtoDAsync', ptr, ptr, c.c_size_t, ptr)
    edit = api('hipLaunchHostFunc', ptr, host_fn, ptr)
    done = api('hipStreamAddCallback', ptr, notify_fn, ptr, c.c_uint)
    words = c.c_uint32 * 64
    workers, cycles = 8, 128
    start = threading.Barrier(workers, timeout=10)

    def run(worker):
        stream, buf = ptr(), ptr()
        create(c.byref(stream), 1)
        alloc(c.byref(buf), 2 * c.sizeof(words), 1)
        src = words.from_address(buf.value)
        dst = words.from_address(buf.value + c.sizeof(words))
        observed = []

        # Record observations here. Assertions raised through a ctypes
        # callback would be printed and ignored by the C caller.
        @host_fn
        def transform(value):
            observed.append((value, src[0], src[-1]))
            src[0] += 3
            src[-1] += 7

        @notify_fn
        def verify(origin, status, value):
            observed.append((value, origin, status, dst[0], dst[-1]))

        expected = []
        try:
            start.wait()
            for i in range(cycles):
                value = 1 + worker * cycles + i
                fill(buf, value, len(src), stream)
                edit(stream, transform, value)
                copy(c.addressof(dst), buf, c.sizeof(words), stream)
                done(stream, verify, value, 0)
                expected.append((value, value, value))
                expected.append((value, stream.value, 0, value + 3, value + 7))
        finally:
            sync(stream)
            destroy(stream)
            free(buf)
        case.assertEqual(observed, expected)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, range(workers)))
    print(f'{workers} streams, {workers * cycles} fill-edit-copy sequences, '
          f'{workers * cycles * 2} ordered callbacks')


if __name__ == '__main__':
    check(sys.argv[1])
