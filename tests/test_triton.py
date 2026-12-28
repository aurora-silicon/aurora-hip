"""Execute actual Triton JIT functions with the Aurora backend."""
import unittest
import numpy as np
import triton
import triton.language as tl
from aurora_triton import Kernel


@triton.jit
def add(x, y, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < n
    a = tl.load(x + i, active, other=0.0)
    b = tl.load(y + i, active, other=0.0)
    tl.store(out + i, a + b, active)


@triton.jit
def saxpy(x, alpha, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, i < n, other=0.0)
    b = tl.load(y + i, i < n, other=0.0)
    tl.store(y + i, a * alpha + b, i < n)


@triton.jit
def increment(x, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, i < n, other=0)
    tl.store(x + i, a + 1, i < n)


@triton.jit
def unsupported_axis(x, BLOCK: tl.constexpr):
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x + i, i)


SIGNATURE = dict(x='*fp32', y='*fp32', out='*fp32', n='i32', BLOCK='constexpr')


class TestTriton(unittest.TestCase):
    def test_add(self):
        with Kernel(add, SIGNATURE, {'BLOCK': 128}) as compiled:
            for n in [1, 127, 128, 129, 4099]:
                x = np.arange(n, dtype=np.float32)
                y = x * np.float32(0.25)
                result = np.full(n + 5, -1, dtype=np.float32)
                compiled.run(triton.cdiv(n, 128), x, y, result, n)
                np.testing.assert_array_equal(result[:n], x + y)
                np.testing.assert_array_equal(result[n:], -1)
            with self.assertRaises(ValueError):
                compiled.run(1, x[::2], y, result, 64)
            with self.assertRaises(ValueError):
                compiled.run(1, x, y, x[1:], 64)
        with self.assertRaises(RuntimeError):
            compiled.run(1, x, y, result, n)

    def test_integer(self):
        sig = dict(x='*u32', n='i32', BLOCK='constexpr')
        with Kernel(increment, sig, {'BLOCK': 32}) as compiled:
            x = np.array([0, 2**31 - 1, 2**31, 2**32 - 1, 42], dtype=np.uint32)
            compiled.run(1, x, 4)
            np.testing.assert_array_equal(x, [1, 2**31, 2**31 + 1, 0, 42])

    def test_unsupported_axis(self):
        sig = dict(x='*i32', BLOCK='constexpr')
        with self.assertRaisesRegex(ValueError, 'program_id'):
            Kernel(unsupported_axis, sig, {'BLOCK': 32})

    def test_saxpy(self):
        sig = dict(x='*fp32', alpha='fp32', y='*fp32', n='i32', BLOCK='constexpr')
        with Kernel(saxpy, sig, {'BLOCK': 64}) as compiled:
            rng = np.random.default_rng(17)
            x, y = rng.normal(size=(2, 333)).astype(np.float32)
            expected = x * np.float32(2.5) + y
            compiled.run(6, x, 2.5, y, x.size)
            np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
