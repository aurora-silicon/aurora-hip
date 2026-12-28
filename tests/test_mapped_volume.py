"""Compare randomized 3D subview transfers with independent NumPy slicing."""
import ctypes as c
import unittest

import numpy as np

import aurora_array as ar


class Triple(c.Structure):
    _fields_ = [(axis, c.c_size_t) for axis in 'xyz']


class Pitched(c.Structure):
    _fields_ = [('data', c.c_void_p), ('pitch', c.c_size_t),
                ('width', c.c_size_t), ('rows', c.c_size_t)]


class Params(c.Structure):
    _fields_ = [('srcArray', c.c_void_p), ('srcPos', Triple), ('srcPtr', Pitched),
                ('dstArray', c.c_void_p), ('dstPos', Triple), ('dstPtr', Pitched),
                ('extent', Triple), ('kind', c.c_int)]


class Volume(unittest.TestCase):
    def test_subvolumes(self):
        lib = c.CDLL(str(ar._context().directory / 'libaurora_hip.so'))
        copy = ar._bind(lib, 'hipMemcpy3DAsync', c.POINTER(Params), c.c_void_p)
        rng = np.random.default_rng(478)
        with ar.Array(65536, np.uint32) as src, ar.Array(65536, np.uint32) as dst:
            x, y = src.numpy().view(np.uint8), dst.numpy().view(np.uint8)
            x[:] = rng.integers(256, size=x.size, dtype=np.uint8)
            for case in range(192):
                # Aligned cases exercise graph replay. Others include odd
                # addresses, odd row lengths and partial final planes.
                unit = 4 if case % 2 == 0 else 1
                width = int(rng.integers(1, 24)) * unit
                height, depth = map(int, rng.integers(1, (22, 10)))

                def region(buf):
                    px, py, pz = map(int, rng.integers(0, (5, 5, 3)))
                    px *= unit
                    rows = py + height + int(rng.integers(5))
                    pitch = px + width + int(rng.integers(6)) * unit
                    first = int(rng.integers(9)) * unit
                    ptr = Pitched(buf.ctypes.data + first, pitch, px + width, rows)
                    def view(data):
                        planes = data[first:first + (pz + depth)*rows*pitch].reshape(-1, rows, pitch)
                        return planes[pz:, py:py + height, px:px + width]
                    return ptr, Triple(px, py, pz), view

                p = Params()
                p.srcPtr, p.srcPos, read = region(x)
                p.dstPtr, p.dstPos, write = region(y)
                p.extent, p.kind = Triple(width, height, depth), 3
                y.fill(93)
                ref = y.copy()
                write(ref)[:] = read(x)
                if unit == 4:
                    with ar.capture() as graph:
                        copy(c.byref(p), graph._stream)
                    try:
                        graph.replay()
                        ar.synchronize()
                    finally:
                        graph.close()
                else:
                    copy(c.byref(p), None)
                    ar.synchronize()
                self.assertTrue(np.array_equal(y, ref), f'volume case {case}')


if __name__ == '__main__':
    unittest.main()
