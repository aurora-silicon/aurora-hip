"""Verify the HIP C layout and independently varied source and destination pitches."""
import ctypes as c
import random
import sys
import unittest

ptr, size, integer = c.c_void_p, c.c_size_t, c.c_int


class Location(c.Structure):
    _fields_ = [('kind', integer), ('device', integer)]


class Pointer(c.Structure):
    _fields_ = [('base', ptr), ('pitch', size), ('height', size), ('location', Location)]


class Operand(c.Structure):
    # The alternate array member has the same size as the pointer member.
    _fields_ = [('kind', integer), ('memory', Pointer)]


class Op(c.Structure):
    _fields_ = [('src', Operand), ('dst', Operand), ('extent', size * 3),
                ('order', integer), ('flags', c.c_uint)]


def check(library):
    lib = c.CDLL(library)
    case = unittest.TestCase()
    lib.hipMallocManaged.argtypes = [c.POINTER(ptr), size, c.c_uint]
    lib.hipFree.argtypes = [ptr]
    lib.hipStreamCreate.argtypes = [c.POINTER(ptr)]
    lib.hipStreamDestroy.argtypes = lib.hipStreamSynchronize.argtypes = [ptr]
    lib.hipMemcpy3DBatchAsync.argtypes = [size, c.POINTER(Op), c.POINTER(size), c.c_ulonglong, ptr]
    stream, source, target = ptr(), ptr(), ptr()
    rng = random.Random(31001)
    slots, stride = 67, 8192
    total = slots * stride
    data = rng.randbytes(total)
    case.assertEqual(lib.hipStreamCreate(c.byref(stream)), 0)
    case.assertEqual(lib.hipMallocManaged(c.byref(source), total, 1), 0)
    case.assertEqual(lib.hipMallocManaged(c.byref(target), total, 1), 0)
    rows = 0
    try:
        c.memmove(source, data, total)
        for iteration in range(32):
            sentinel = (iteration * 29) % 256
            expected = bytearray([sentinel]) * total
            c.memset(target, sentinel, total)
            ops = (Op * slots)()
            for i, dst in enumerate(rng.sample(range(slots), slots)):
                width = 4 * rng.randint(1, 18)
                height, depth = rng.randint(1, 11), rng.randint(1, 5)
                origin = i * stride + 4 * rng.randrange(16)
                dest = dst * stride + 4 * rng.randrange(16)
                sp, dp = width + 4 * rng.randrange(6), width + 4 * rng.randrange(6)
                sh, dh = height + rng.randrange(5), height + rng.randrange(5)
                src_op = Operand(1, Pointer(source.value + origin, sp, sh, Location(1, 0)))
                dst_op = Operand(1, Pointer(target.value + dest, dp, dh, Location(1, 0)))
                ops[i] = Op(src_op, dst_op, (width, height, depth), 1, 0)
                for z in range(depth):
                    for y in range(height):
                        a = origin + (z * sh + y) * sp
                        b = dest + (z * dh + y) * dp
                        expected[b:b + width] = data[a:a + width]
                        rows += 1
            failed = size(-1)
            rc = lib.hipMemcpy3DBatchAsync(slots, ops, c.byref(failed), 0, stream)
            case.assertEqual(rc, 0, f'iteration {iteration}, copy {failed.value}')
            case.assertEqual(lib.hipStreamSynchronize(stream), 0)
            got = c.string_at(target, total)
            if got != expected:
                pos = next(j for j in range(total) if got[j] != expected[j])
                raise AssertionError(f'iteration {iteration}, byte {pos}, got {got[pos]}, expected {expected[pos]}')
    finally:
        case.assertEqual(lib.hipFree(target), 0)
        case.assertEqual(lib.hipFree(source), 0)
        case.assertEqual(lib.hipStreamDestroy(stream), 0)
    print(f'{32 * slots} shuffled volumes, {rows} pitched rows and all guards verified')


if __name__ == '__main__':
    check(sys.argv[1])
