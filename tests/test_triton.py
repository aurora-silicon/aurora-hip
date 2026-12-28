"""Execute actual Triton JIT functions with the Aurora backend."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl
from aurora_triton import Kernel, compile_image, coop_subgroup, has_half
from aurora_ttir import lower

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
import triton_flash_attn as flash
from triton_matmul import matmul_kernel, signature as matmul_signature, TILE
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
def grid_ids(x):
    i = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) +
                                                tl.num_programs(1) * tl.program_id(2))
    tl.store(x + i, tl.program_id(0) + 10 * tl.program_id(1) + 100 * tl.program_id(2)
             + 1000 * tl.num_programs(2))


@triton.jit
def recurrence(x, n, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    a = tl.load(x + i)
    b = a + 1
    for j in range(1, n, 2):
        a, b = b, a + b + j
    tl.store(x + i, a * 17 + b)


@triton.jit
def dot_accumulate(x, y, out, count):
    # Each step consumes an 8x32 and 32x8 matrix and updates an 8x8 tile.
    i = tl.arange(0, 8)
    j = tl.arange(0, 32)
    a = x + i[:, None] * 32 + j[None, :]
    b = y + j[:, None] * 8 + i[None, :]
    acc = tl.full((8, 8), 1.25, tl.float32)
    for _ in range(count):
        acc = tl.dot(tl.load(a), tl.load(b), acc)
        a += 256
        b += 256
    tl.store(out + i[:, None] * 8 + i[None, :], acc)


@triton.jit
def masked_tile(x, bias, out, m, n, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    valid = (rows[:, None] < m) & (cols[None, :] < n)
    offsets = rows[:, None] * n + cols[None, :]
    tile = tl.load(x + offsets, valid & (cols[None, :] > 0), other=-3.5)
    shift = tl.load(bias + rows, rows < m, other=0.0)
    tl.store(out + offsets, tile.to(tl.float32) + shift[:, None], valid)


@triton.jit
def transpose_sum(x, out, sums, M: tl.constexpr, N: tl.constexpr):
    rows = tl.arange(0, M)
    cols = tl.arange(0, N)
    a = tl.load(x + rows[:, None] * N + cols[None, :])
    b = tl.trans(a)
    tl.store(out + cols[:, None] * M + rows[None, :], b)
    tl.store(sums + cols, tl.sum(b, axis=1))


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

    def test_grid(self):
        import aurora_array as ar
        with Kernel(grid_ids, dict(x='*i32'), {}) as kernel:
            for grid in [(4,), (3, 5), (2, 3, 4)]:
                shape = grid + (1,) * (3 - len(grid))
                z, y, x = np.indices(shape[::-1])
                expected = x + 10 * y + 100 * z + 1000 * shape[2]
                out = np.full(expected.shape, -1, np.int32)
                kernel.run(grid, out)
                np.testing.assert_array_equal(out, expected)
                with ar.Array(out.shape, np.int32) as mapped:
                    mapped.numpy().fill(-1)
                    kernel.enqueue(grid, mapped)
                    ar.synchronize()
                    np.testing.assert_array_equal(mapped.numpy(), expected)
            for invalid in [(), (1, 0), (-1, 2), (2**32,), (1, 1, 1, 1)]:
                with self.assertRaisesRegex(ValueError, 'grid'):
                    kernel.run(invalid, out)

    def test_loop_parallel_yield(self):
        sig = dict(x='*i32', n='i32', BLOCK='constexpr')
        with Kernel(recurrence, sig, {'BLOCK': 32}) as kernel:
            for n in (0, 1, 2, 10, 17):
                x = np.arange(32, dtype=np.int32)
                a, b = x.copy(), x + 1
                for j in range(1, n, 2):
                    a, b = b, a + b + j
                kernel.run(1, x, n)
                np.testing.assert_array_equal(x, a * 17 + b)

    def test_masked_tiles(self):
        m, n = 19, 41
        for kind, dtype in [('fp32', np.float32), ('fp16', np.float16)]:
            if kind == 'fp16' and not has_half():
                continue
            sig = dict(x='*' + kind, bias='*fp32', out='*' + kind, m='i32', n='i32',
                       BM='constexpr', BN='constexpr')
            with Kernel(masked_tile, sig, dict(BM=16, BN=32)) as kernel:
                x = np.arange(m * n, dtype=dtype).reshape(m, n)
                bias = np.arange(m, dtype=np.float32) / 7
                expected = x.astype(np.float32)
                expected[:, 0] = -3.5
                expected += bias[:, None]
                out = np.full(x.size + 3, -71, dtype)
                kernel.run((2, 2), x, bias, out, m, n)
                np.testing.assert_array_equal(out[:-3], expected.astype(dtype).ravel())
                np.testing.assert_array_equal(out[-3:], -71)

    def test_matmul(self):
        rng = np.random.default_rng(1234)
        for kind, dtype in [('fp32', np.float32), ('fp16', np.float16)]:
            if kind == 'fp16' and not has_half():
                continue
            for activation in ('none', 'relu', 'silu'):
                constants = dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=8, ACTIVATION=activation)
                with Kernel(matmul_kernel, matmul_signature(kind), constants) as kernel:
                    for m, n, k in ((32, 64, 32), (37, 67, 19), (1, 1, 1)):
                        with self.subTest(kind=kind, activation=activation, shape=(m, n, k)):
                            a = rng.normal(size=(m, k)).astype(dtype)
                            b = rng.normal(size=(k, n)).astype(dtype)
                            out = np.full(m * n + 7, -101, np.float32)
                            kernel.run((triton.cdiv(m, 16), triton.cdiv(n, 32)), a, b, out, m, n, k)
                            ref = a.astype(np.float64) @ b.astype(np.float64)
                            if activation == 'relu':
                                ref = np.maximum(ref, 0.0)
                            elif activation == 'silu':
                                ref /= 1.0 + np.exp(-ref)
                            np.testing.assert_allclose(out[:-7], ref.ravel(), atol=5e-6, rtol=3e-6)
                            np.testing.assert_array_equal(out[-7:], -101)

    def test_transpose_row_reduce(self):
        sig = dict(x='*fp32', out='*fp32', sums='*fp32', M='constexpr', N='constexpr')
        for m, n in ((4, 16), (32, 16)):
            x = np.arange(m * n, dtype=np.float32).reshape(m, n)
            out = np.full((n, m), np.nan, np.float32)
            sums = np.full(n, np.nan, np.float32)
            with Kernel(transpose_sum, sig, dict(M=m, N=n)) as kernel:
                kernel.run(1, x, out, sums)
            np.testing.assert_array_equal(out, x.T)
            np.testing.assert_array_equal(sums, x.sum(axis=0))

    def test_cooperative_selection(self):
        sig = matmul_signature('fp16')
        for subgroup in (32, 64):
            source, block = lower(matmul_kernel, sig, dict(TILE, ACTIVATION='none'),
                                  subgroup=subgroup)
            self.assertIn('coopMatMulAdd', source)
            self.assertIn('coopMatStore(acc[', source)
            self.assertEqual(block % subgroup, 0)
            source, _ = lower(matmul_kernel, sig, dict(TILE, ACTIVATION='relu'),
                              subgroup=subgroup)
            self.assertIn('coopMatMulAdd', source)
            self.assertNotIn('coopMatStore(acc[', source)
            source, _ = lower(matmul_kernel, sig, dict(TILE, BLOCK_K=8, ACTIVATION='none'),
                              subgroup=subgroup)
            self.assertNotIn('coopMatMulAdd', source)
        with patch.dict(os.environ, AURORA_HIP_DISABLE_COOPMAT='1'):
            self.assertEqual(coop_subgroup(), 0)

    def test_cooperative_matmul(self):
        if not has_half():
            self.skipTest('Vulkan FP16 unavailable')
        rng = np.random.default_rng(378)
        for activation in ('none', 'relu'):
            constants = dict(TILE, BLOCK_N=64, ACTIVATION=activation)
            with Kernel(matmul_kernel, matmul_signature('fp16'), constants) as kernel:
                self.assertEqual('coopMatMulAdd' in kernel.source, bool(coop_subgroup()))
                # A complete non-square grid exercises direct descriptor loads
                # and the workgroup permutation. The tails need shared storage.
                for m, n, k in ((96, 128, 48), (65, 83, 37), (1, 1, 1)):
                    a = rng.integers(-3, 4, size=(m, k)).astype(np.float16)
                    b = rng.integers(-3, 4, size=(k, n)).astype(np.float16)
                    out = np.full(m * n + 7, -91, np.float32)
                    kernel.run((triton.cdiv(m, 32), triton.cdiv(n, 64)), a, b, out, m, n, k)
                    expected = a.astype(np.float64) @ b.astype(np.float64)
                    if activation == 'relu':
                        expected = np.maximum(expected, 0)
                    np.testing.assert_allclose(out[:-7], expected.ravel(), atol=1.e-5, rtol=1.e-6)
                    np.testing.assert_array_equal(out[-7:], -91)

    def test_flash_attention(self):
        rng = np.random.default_rng(96)
        d = flash.TILE['D']
        for kind, dtype in [('fp32', np.float32), ('fp16', np.float16)]:
            if kind == 'fp16' and not has_half():
                continue
            for causal in (False, True):
                with Kernel(flash.flash_attn, flash.signature(kind),
                            dict(flash.TILE, CAUSAL=causal)) as kernel:
                    self.assertEqual('coopMatMulAdd' in kernel.source,
                                     kind == 'fp16' and bool(coop_subgroup()))
                    for size in (1, 33, 137):
                        q, k, v = rng.normal(size=(3, size, d)).astype(dtype)
                        expected = flash.reference(q, k, v, causal)
                        out = np.full((size + 1, d), -79, np.float32)
                        kernel.run(triton.cdiv(size, flash.TILE['BLOCK_M']),
                                   q, k, v, out, size, 1 / np.sqrt(d))
                        tol = 6e-4 if kind == 'fp16' else 3e-6
                        np.testing.assert_allclose(out[:-1], expected, atol=tol, rtol=tol)
                        np.testing.assert_array_equal(out[-1], -79)

    @unittest.skipUnless(shutil.which('spirv-val') and shutil.which('spirv-dis'),
                         'SPIR-V tools unavailable')
    def test_cooperative_spirv(self):
        for subgroup in (32, 64):
            for fn, sig, constants in (
                    (matmul_kernel, matmul_signature('fp16'), dict(TILE, ACTIVATION='none')),
                    (flash.flash_attn, flash.signature('fp16'), dict(flash.TILE, CAUSAL=True))):
                source, block = lower(fn, sig, constants, subgroup=subgroup)
                self.assertEqual(block % subgroup, 0)
                fields = compile_image(source).splitlines()[1].split()
                self.assertLessEqual(int(fields[2]), 32 * 1024)
                self.assertEqual(list(map(int, fields[5:8])), [1, 1, subgroup])
                code = fields[-1]
                binary = b''.join(struct.pack('<I', int(code[i:i + 8], 16))
                                  for i in range(0, len(code), 8))
                subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', '-'],
                               input=binary, check=True)
                asm = subprocess.check_output(['spirv-dis', '-'], input=binary)
                self.assertIn(b'OpMemoryModel Logical Vulkan', asm)
                self.assertGreaterEqual(asm.count(b'OpCooperativeMatrixMulAddKHR'), 2)

    def test_dot_pointer_loop(self):
        sig = dict(x='*fp32', y='*fp32', out='*fp32', count='i32')
        rng = np.random.default_rng(71)
        a = rng.integers(-3, 4, size=(3, 8, 32)).astype(np.float32)
        b = rng.integers(-3, 4, size=(3, 32, 8)).astype(np.float32)
        with Kernel(dot_accumulate, sig, {}) as kernel:
            for count in (0, 1, 3):
                out = np.full((8, 8), np.nan, np.float32)
                kernel.run(1, a, b, out, count)
                np.testing.assert_array_equal(out, 1.25 + (a[:count] @ b[:count]).sum(axis=0))

    def test_dot_shared_limit(self):
        constants = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=128, ACTIVATION='none')
        with self.assertRaisesRegex(ValueError, '32 KiB'):
            lower(matmul_kernel, matmul_signature('fp16'), constants)

    @unittest.skipUnless(shutil.which('spirv-val'), 'spirv-val unavailable')
    def test_dot_spirv(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind in ('fp32', 'fp16'):
                source, block = lower(matmul_kernel, matmul_signature(kind),
                                      dict(TILE, ACTIVATION='silu'))
                self.assertEqual(block, 256)
                image = compile_image(source)
                fields = image.splitlines()[1].split()
                self.assertEqual(int(fields[2]), 4 * (TILE['BLOCK_M'] + TILE['BLOCK_N'])
                                 * TILE['BLOCK_K'])
                self.assertEqual(int(fields[5]), kind == 'fp16')
                path = Path(folder) / f'{kind}.bundle'
                path.write_bytes(image)
                subprocess.run([sys.executable, '-B', Path(__file__).with_name('test_spirv.py'),
                                'spirv-val', path], check=True)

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
