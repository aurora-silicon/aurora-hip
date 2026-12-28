"""Execute actual Triton JIT functions with the Aurora backend."""
import unittest
import numpy as np
import triton
import triton.language as tl
from aurora_triton import Kernel, has_half
from aurora_ttir import lower
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from triton_rmsnorm import rms_relu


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
def round_trip(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, i < n, other=0.0)
    half = value.to(tl.float16)
    tl.store(out + i, half.to(tl.float32), i < n)


@triton.jit
def half_sum(x, y, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, i < n, other=0.0)
    b = tl.load(y + i, i < n, other=0.0)
    tl.store(out + i, (a + b).to(tl.float32), i < n)


@triton.jit
def increment(x, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, i < n, other=0)
    tl.store(x + i, a + 1, i < n)


@triton.jit
def block_sum(x, out, n, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = row * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i, mask=i < n, other=0)
    tl.store(out + row, tl.sum(a, axis=0))


@triton.jit
def centered(x, out, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x + i)
    tl.store(out + i, a - tl.min(a, axis=0))


@triton.jit
def transcendental(x, out, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    a = tl.load(x + i)
    tl.store(out + i, tl.sqrt(a) + tl.log(a) + tl.log2(a) + tl.exp2(a))


@triton.jit
def multiply(a, b):
    return a * b


@triton.jit
def unsupported_product(x, out, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(out + tl.program_id(0), tl.reduce(tl.load(x + i), 0, multiply))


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

    def test_fp16_lowering(self):
        sig = dict(x='*fp16', alpha='fp32', y='*fp16', n='i32', BLOCK='constexpr')
        source, block = lower(saxpy, sig, {'BLOCK': 64})
        self.assertEqual(block, 64)
        self.assertIn('__half* arg0', source)
        self.assertIn('__half2float(', source)
        self.assertIn('__float2half_rn(', source)
        with self.assertRaisesRegex(ValueError, 'signature type fp16'):
            lower(saxpy, dict(sig, alpha='fp16'), {'BLOCK': 64})

    def test_fp16_storage(self):
        if not has_half():
            self.skipTest('Vulkan FP16 unavailable')
        sig = dict(x='*fp16', alpha='fp32', y='*fp16', n='i32', BLOCK='constexpr')
        with Kernel(saxpy, sig, {'BLOCK': 64}) as compiled:
            rng = np.random.default_rng(12)
            for n in (1, 63, 64, 65, 1027):
                x = rng.normal(size=n).astype(np.float16)
                y = rng.normal(size=n + 2).astype(np.float16)
                expected = y.copy()
                expected[:n] = x.astype(np.float32) * np.float32(2.5) + y[:n].astype(np.float32)
                compiled.run(triton.cdiv(n, 64), x, 2.5, y, n)
                np.testing.assert_array_equal(y, expected)
            with self.assertRaisesRegex(ValueError, 'fp16'):
                compiled.run(1, x.astype(np.float32), 2.5, y, 32)

    def test_half_intermediates(self):
        if not has_half():
            self.skipTest('Vulkan FP16 unavailable')
        # Exact midpoints exercise both tie directions, including negative
        # numbers. A skipped narrowing step would preserve the FP32 inputs.
        values = np.array([1 + 2**-11, 1 + 3*2**-11, -1 - 3*2**-11, 2049], dtype=np.float32)
        out = np.zeros_like(values)
        sig = dict(x='*fp32', out='*fp32', n='i32', BLOCK='constexpr')
        with Kernel(round_trip, sig, {'BLOCK': 32}) as compiled:
            compiled.run(1, values, out, len(values))
            np.testing.assert_array_equal(out, values.astype(np.float16).astype(np.float32))
        sig = dict(SIGNATURE, x='*fp16', y='*fp16')
        with Kernel(half_sum, sig, {'BLOCK': 32}) as compiled:
            x = np.array([1, 1, -1, 2048], dtype=np.float16)
            y = np.array([2**-11, 3*2**-11, -3*2**-11, 1], dtype=np.float16)
            out.fill(0)
            compiled.run(1, x, y, out, x.size)
            np.testing.assert_array_equal(out, (x + y).astype(np.float32))

    def test_integer(self):
        sig = dict(x='*u32', n='i32', BLOCK='constexpr')
        with Kernel(increment, sig, {'BLOCK': 32}) as compiled:
            x = np.array([0, 2**31 - 1, 2**31, 2**32 - 1, 42], dtype=np.uint32)
            compiled.run(1, x, 4)
            np.testing.assert_array_equal(x, [1, 2**31, 2**31 + 1, 0, 42])

    def test_masked_block_sum(self):
        for kind, dtype in [('fp32', np.float32), ('i32', np.int32)]:
            sig = dict(x='*' + kind, out='*' + kind, n='i32', BLOCK='constexpr')
            for width in (32, 128):
                with Kernel(block_sum, sig, {'BLOCK': width}) as kernel:
                    for n in (1, width, width * 3 + 7):
                        rows = triton.cdiv(n, width)
                        x = (np.arange(n) % 23 - 11).astype(dtype)
                        out = np.full(rows + 1, -12345, dtype=dtype)
                        kernel.run(rows, x, out, n)
                        ref = np.add.reduceat(x, np.arange(0, n, width))
                        np.testing.assert_array_equal(out[:rows], ref)
                        self.assertEqual(out[rows], -12345)

    def test_reduction_broadcast(self):
        sig = dict(x='*fp32', out='*fp32', BLOCK='constexpr')
        x = np.random.default_rng(33).normal(size=(11, 64)).astype(np.float32)
        out = np.empty_like(x)
        with Kernel(centered, sig, {'BLOCK': 64}) as kernel:
            kernel.run(11, x, out)
        np.testing.assert_array_equal(out, x - x.min(axis=1, keepdims=True))
        with self.assertRaisesRegex(ValueError, 'unsupported TTIR reduction'):
            lower(unsupported_product, sig, {'BLOCK': 64})

    def test_masked_rms_relu(self):
        for kind, dtype in [('fp32', np.float32), ('fp16', np.float16)]:
            if kind == 'fp16' and not has_half():
                continue
            sig = dict(x='*' + kind, out='*fp32', cols='i32', BLOCK='constexpr')
            with Kernel(rms_relu, sig, {'BLOCK': 128}) as kernel:
                for cols in (1, 17, 97, 128):
                    x = np.random.default_rng(27).normal(size=(13, cols)).astype(dtype)
                    x[0] = 0
                    expected = x.astype(np.float64)
                    expected /= np.sqrt(np.mean(expected**2, axis=1, keepdims=True) + 1.e-5)
                    y = np.full(x.size + 1, -3, np.float32)
                    kernel.run(len(x), x, y, cols)
                    np.testing.assert_allclose(y[:-1], np.maximum(expected, 0).ravel(),
                                               atol=1.e-6, rtol=2.e-6)
                    self.assertEqual(y[-1], -3)

    def test_math(self):
        sig = dict(x='*fp32', out='*fp32', BLOCK='constexpr')
        x = np.linspace(0.125, 4, 64, dtype=np.float32)
        y = np.zeros_like(x)
        with Kernel(transcendental, sig, {'BLOCK': 64}) as kernel:
            kernel.run(1, x, y)
        expected = np.sqrt(x) + np.log(x) + np.log2(x) + np.exp2(x)
        np.testing.assert_allclose(y, expected, atol=2.e-6, rtol=2.e-6)

    def test_mapped_graph(self):
        from unittest.mock import patch
        import aurora_array as ar
        from triton_softmax import softmax, signature
        rng = np.random.default_rng(21)
        with ar.Array((11, 19)) as a, ar.Array((19, 128)) as b, ar.Array((11, 128)) as scores, \
                ar.Array((11, 128)) as out:
            b.numpy()[:] = rng.normal(size=b.shape)
            out.numpy().fill(-1)
            with Kernel(softmax, signature, {'BLOCK': 128}) as kernel:
                with patch.object(kernel._lib, 'hipMemcpy', side_effect=AssertionError), \
                        patch.object(kernel._lib, 'hipMalloc', side_effect=AssertionError), \
                        patch.object(kernel._lib, 'hipDeviceSynchronize', side_effect=AssertionError):
                    with ar.capture() as graph:
                        ar.gemm(a, b, scores)
                        kernel.enqueue(11, scores, out)
                with self.assertRaises(TypeError):
                    kernel.enqueue(11, scores.numpy(), out)
            # The executable owns the shader words after module unload.
            scores.close()
            np.testing.assert_array_equal(out.numpy(), -1)
            for _ in range(3):
                a.numpy()[:] = rng.normal(size=a.shape)
                expected = a.numpy().astype(np.float64) @ b.numpy()
                expected = np.exp(expected - expected.max(axis=1, keepdims=True))
                expected /= expected.sum(axis=1, keepdims=True)
                graph.replay()
                ar.synchronize()
                np.testing.assert_allclose(out.numpy(), expected, rtol=1.e-5, atol=1.e-6)
            graph.close()

    def test_mapped_attention(self):
        from contextlib import ExitStack
        import aurora_array as ar
        from triton_softmax import softmax, signature
        rng = np.random.default_rng(928)
        with ExitStack() as stack:
            q, k, v, scores, out = (stack.enter_context(ar.Array((6, *shape))) for shape in
                                    [(17, 31), (128, 31), (128, 23), (17, 128), (17, 23)])
            scale = 31 ** -0.5
            with Kernel(softmax, signature, {'BLOCK': 128}) as kernel:
                with ar.capture() as graph:
                    ar.gemm(q, k, scores, transpose_b=True, alpha=scale)
                    kernel.enqueue(6 * 17, scores, scores)
                    ar.gemm(scores, v, out)
            stack.callback(graph.close)
            for _ in range(3):
                for buf in (q, k, v):
                    buf.numpy()[:] = rng.standard_normal(buf.shape)
                logits = scale * (q.numpy().astype(np.float64) @ k.numpy().swapaxes(1, 2))
                weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
                expected = (weights / weights.sum(axis=-1, keepdims=True)) @ v.numpy()
                graph.replay()
                np.testing.assert_allclose(np.from_dlpack(out), expected, rtol=1.e-5, atol=1.e-6)

    def test_mapped_integer(self):
        import aurora_array as ar
        sig = dict(x='*u32', n='i32', BLOCK='constexpr')
        with Kernel(increment, sig, {'BLOCK': 32}) as kernel, ar.Array(65, np.uint32) as x:
            x.numpy().fill(4)
            kernel.enqueue(2, x, 63)
            kernel.enqueue(2, x, 64)
            ar.synchronize()
            np.testing.assert_array_equal(x.numpy()[:63], 6)
            np.testing.assert_array_equal(x.numpy()[63:], [5, 4])
            with ar.Array(65) as wrong, self.assertRaisesRegex(ValueError, 'u32'):
                kernel.enqueue(2, wrong, 64)
            x.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                kernel.enqueue(1, x, 1)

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
