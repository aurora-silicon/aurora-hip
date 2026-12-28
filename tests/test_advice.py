"""Compare sparse range hints against one independent record per CPU page."""
import ctypes as c
import os
import random
import sys
import unittest


def check(library):
    lib = c.CDLL(library)
    case = unittest.TestCase()
    ptr, size, integer = c.c_void_p, c.c_size_t, c.c_int
    lib.hipMallocManaged.argtypes = [c.POINTER(ptr), size, c.c_uint]
    lib.hipMemAdvise.argtypes = [ptr, size, integer, integer]
    lib.hipMemPrefetchAsync.argtypes = [ptr, size, integer, ptr]
    lib.hipMemRangeGetAttributes.argtypes = [c.POINTER(ptr), c.POINTER(size),
                                             c.POINTER(integer), size, ptr, size]
    lib.hipFree.argtypes = [ptr]
    page = os.sysconf('SC_PAGESIZE')
    length = 97 * page + 19
    base = ptr()
    case.assertEqual(lib.hipMallocManaged(c.byref(base), length, 1), 0)
    rng = random.Random(19407)
    offset = base.value % page
    pages = (length + offset + page - 1) // page
    mostly, preferred, fetch = [False] * pages, [-2] * pages, [-2] * pages
    access = [set() for _ in range(pages)]
    rm, dest, devices, last = integer(), integer(), (integer * 3)(), integer()
    outputs = (ptr * 4)(*(c.addressof(x) for x in (rm, dest, devices, last)))
    sizes = (size * 4)(4, 4, 12, 4)
    attrs = (integer * 4)(1, 2, 3, 4)

    def sample():
        lo = rng.randrange(length)
        hi = min(length, lo + rng.choice([1, page, rng.randrange(1, 31 * page)]))
        return base.value + lo, hi - lo, range((offset + lo) // page, (offset + hi - 1) // page + 1)

    def common(values, span):
        unique = {values[j] for j in span}
        return unique.pop() if len(unique) == 1 else -2

    try:
        for step in range(4096):
            start, count, span = sample()
            op, device = rng.randrange(7), rng.choice([0, -1])
            if op:
                case.assertEqual(lib.hipMemAdvise(start, count, op, device), 0)
            else:
                case.assertEqual(lib.hipMemPrefetchAsync(start, count, device, None), 0)
            for j in span:
                if op == 0:
                    fetch[j] = device
                elif op in (1, 2):
                    mostly[j] = op == 1
                elif op in (3, 4):
                    preferred[j] = device if op == 3 else -2
                elif op == 5:
                    access[j].add(device)
                else:
                    access[j].discard(device)
            if step % 2:
                start, count, span = sample()
            case.assertEqual(lib.hipMemRangeGetAttributes(outputs, sizes, attrs, 4, start, count), 0)
            expected = set.intersection(*(access[j] for j in span))
            case.assertEqual(rm.value, all(mostly[j] for j in span))
            case.assertEqual(dest.value, common(preferred, span))
            case.assertEqual(last.value, common(fetch, span))
            case.assertEqual(sorted(devices), sorted(list(expected) + [-2] * (3 - len(expected))))
    finally:
        case.assertEqual(lib.hipFree(base), 0)
    print(f'4096 managed range changes and 16384 attribute comparisons on {page}-byte pages')


if __name__ == '__main__':
    check(sys.argv[1])
