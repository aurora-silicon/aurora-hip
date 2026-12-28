"""Check persistent mapped arrays against NumPy and verify the native call path."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gc
import itertools
import os
from pathlib import Path
import select
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

import aurora_array as ar


class MappedArrays(unittest.TestCase):
    def test_memory_info(self):
        initial, capacity = ar.mem_get_info()
        self.assertTrue(0 <= initial <= capacity)
        with ar.Array((513, 517)) as data:
            live, total = ar.mem_get_info()
            self.assertEqual(capacity, total)
            self.assertTrue(0 <= live <= total - data.numpy().nbytes)

    def test_dgmm_replay(self):
        rng = np.random.default_rng(511)
        ctx = ar._context()
        for m, n in ((1, 13), (7, 1), (13, 137)):
            with (ar.Array((m, n)) as a, ar.Array(m) as rows, ar.Array(n) as cols,
                  ar.Array((m, n)) as out):
                with (patch.object(ctx, 'dgmm', wraps=ctx.dgmm) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.dgmm(a, rows, out), out)
                    self.assertIs(ar.dgmm(out, cols, out, left=False), out)
                self.addCleanup(graph.close)
                self.assertEqual(calls.call_count, 2)
                for call, mat, vec in zip(calls.call_args_list, (a, out), (rows, cols)):
                    for slot, arr in ((4, mat), (6, vec), (8, out)):
                        self.assertEqual(call.args[slot].value, arr.numpy().ctypes.data)
                for _ in range(3):
                    for arr in (a, rows, cols):
                        arr.numpy()[:] = rng.uniform(-2, 2, arr.shape)
                    before = a.numpy().copy()
                    out.numpy().fill(np.nan)
                    expected = before * rows.numpy()[:, None] * cols.numpy()[None, :]
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(a.numpy(), before)
                graph.close()

    def test_dgmm_in_place(self):
        with ar.Array((2, 3)) as a, ar.Array(2) as rows, ar.Array(3) as cols:
            a.numpy()[:] = [[1, 2, 3], [4, 5, 6]]
            rows.numpy()[:] = [0, -2]
            cols.numpy()[:] = [-1, 2, .5]
            ar.dgmm(a, rows, a)
            ar.dgmm(a, cols, a, left=False)
            ar.synchronize()
            np.testing.assert_array_equal(a.numpy(), [[0, 0, 0], [8, -20, -6]])

    def test_dgmm_shared_scale(self):
        with ar.Array((3, 5)) as a, ar.Array(1) as scale:
            with ar.capture() as graph:
                ar.dgmm(a, scale, a, left=False)
            self.addCleanup(graph.close)
            data = np.arange(15, dtype=np.float32).reshape(a.shape)
            for value in (2, 0, -.25):
                a.numpy()[:] = data
                scale.numpy()[0] = value
                graph.replay()
                ar.synchronize()
                np.testing.assert_array_equal(a.numpy(), value * data)

    def test_dgmm_invalid(self):
        with (ar.Array((3, 5)) as a, ar.Array(3) as rows, ar.Array(5) as cols,
              ar.Array((3, 1)) as wrong, ar.Array((5, 3)) as transposed,
              ar.Array(3, np.int32) as integer, ar.Array(a.shape, np.float16) as half):
            for args in ((a, rows, transposed), (a, wrong, a), (a, cols, a),
                         (a, rows, rows), (rows, rows, rows)):
                with self.assertRaises(ValueError):
                    ar.dgmm(*args)
            with self.assertRaises(ValueError):
                ar.dgmm(a, rows, a, left=False)
            for args in ((a, integer, a), (half, rows, a), (a, rows, half)):
                with self.assertRaises(TypeError):
                    ar.dgmm(*args)
            cols.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.dgmm(a, cols, a, left=False)

    def test_trmm_graph(self):
        rng = np.random.default_rng(599)
        ctx = ar._context()
        shape = (13, 21)
        for upper, left, trans, unit in itertools.product((False, True), repeat=4):
            order = shape[0 if left else 1]
            with (self.subTest(upper=upper, left=left, transpose=trans, unit=unit),
                  ar.Array((order, order)) as a, ar.Array(shape) as b, ar.Array(shape) as out):
                with (patch.object(ctx, 'trmm', wraps=ctx.trmm) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    result = ar.trmm(a, b, out, upper=upper, left=left, transpose=trans,
                                     unit=unit, alpha=-.75)
                    self.assertIs(result, out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                for slot, arr in ((8, a), (10, b), (12, out)):
                    self.assertEqual(calls.call_args.args[slot].value, arr.numpy().ctypes.data)
                mask = np.tri(order, k=-int(unit), dtype=bool)
                for _ in range(2):
                    raw = rng.integers(-5, 6, a.shape).astype(np.float32)
                    stored = np.where(mask.T if upper else mask, raw, np.nan)
                    a.numpy()[:] = stored
                    data = rng.integers(-7, 8, shape).astype(np.float32)
                    b.numpy()[:] = data
                    out.numpy().fill(np.nan)
                    mat = np.triu(raw) if upper else np.tril(raw)
                    if unit:
                        np.fill_diagonal(mat, 1)
                    op = mat.T if trans else mat
                    expected = -.75 * (op @ data if left else data @ op)
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(a.numpy(), stored)
                    np.testing.assert_array_equal(b.numpy(), data)
                graph.close()

    def test_trmm_in_place(self):
        # In-place traversal must consume the original values, even when
        # there are more independent systems than lanes in a block.
        rng = np.random.default_rng(329)
        for left, upper, trans in itertools.product((True, False), repeat=3):
            shape = (17, 133) if left else (133, 17)
            with ar.Array((17, 17)) as a, ar.Array(shape) as b:
                with ar.capture() as graph:
                    ar.trmm(a, b, b, upper=upper, left=left, transpose=trans)
                self.addCleanup(graph.close)
                for _ in range(3):
                    raw = rng.integers(-2, 3, a.shape).astype('f')
                    tri = np.triu(raw) if upper else np.tril(raw)
                    a.numpy()[:] = raw
                    x = rng.integers(-7, 8, shape).astype('f')
                    b.numpy()[:] = x
                    op = tri.T if trans else tri
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(b.numpy(), op @ x if left else x @ op)
                graph.close()

    def test_trmm_zero_and_invalid(self):
        with (ar.Array((3, 3)) as a, ar.Array((3, 2)) as b, ar.Array((3, 2)) as out,
              ar.Array((3, 3)) as square, ar.Array(3) as vec,
              ar.Array((3, 3), np.float16) as half):
            for arr in (a, b, out):
                arr.numpy().fill(np.nan)
            ar.trmm(a, b, out, alpha=0)
            ar.synchronize()
            np.testing.assert_array_equal(out.numpy(), 0)
            with self.assertRaisesRegex(ValueError, 'distinct'):
                ar.trmm(a, square, a)
            for args in ((a, b, square), (a, vec, out), (b, b, out), (a, vec, vec)):
                with self.assertRaises(ValueError):
                    ar.trmm(*args)
            with self.assertRaises(ValueError):
                ar.trmm(a, b, out, left=False)
            for args in ((half, b, out), (a, half, square), (a, square, half)):
                with self.assertRaises(TypeError):
                    ar.trmm(*args)
            out.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.trmm(a, b, out)

    def test_triangular_packed_graph(self):
        rng = np.random.default_rng(621)
        ctx = ar._context()
        for upper, trans, unit in itertools.product((False, True), repeat=3):
            opts = dict(upper=upper, transpose=trans, unit=unit)
            n = 137
            with (self.subTest(**opts), ar.Array(n * (n + 1) // 2) as packed,
                  ar.Array(n) as x, ar.Array(n) as rhs):
                with (patch.object(ctx, 'tpmv', wraps=ctx.tpmv) as mv,
                      patch.object(ctx, 'tpsv', wraps=ctx.tpsv) as sv,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.tpmv(packed, x, **opts), x)
                    self.assertIs(ar.tpsv(packed, rhs, **opts), rhs)
                self.addCleanup(graph.close)
                for fn, vec in ((mv, x), (sv, rhs)):
                    fn.assert_called_once()
                    self.assertEqual(fn.call_args.args[5].value, packed.numpy().ctypes.data)
                    self.assertEqual(fn.call_args.args[6].value, vec.numpy().ctypes.data)
                cols, rows = np.tril_indices(n) if upper else np.triu_indices(n)
                for _ in range(2):
                    raw = rng.integers(-7, 8, (n, n)) / 256.
                    dense = np.triu(raw) if upper else np.tril(raw)
                    np.fill_diagonal(dense, 1 if unit else 1.25)
                    stored = dense[rows, cols]
                    if unit:
                        stored[rows == cols] = np.nan
                    packed.numpy()[:] = stored
                    op = dense.T if trans else dense
                    x.numpy()[:] = rng.normal(size=n)
                    product = op @ x.numpy()
                    solution = rng.normal(size=n)
                    rhs.numpy()[:] = op @ solution
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_allclose(x.numpy(), product, atol=4.e-6, rtol=5.e-6)
                    np.testing.assert_allclose(rhs.numpy(), solution, atol=4.e-6, rtol=5.e-6)
                    np.testing.assert_array_equal(packed.numpy(), stored)
                graph.close()

    def test_triangular_packed_singleton(self):
        with ar.Array(1) as packed, ar.Array(1) as x:
            packed.numpy()[:] = -2
            x.numpy()[:] = 5
            ar.tpmv(packed, x)
            ar.synchronize()
            np.testing.assert_array_equal(x.numpy(), [-10])
            ar.tpsv(packed, x)
            ar.synchronize()
            np.testing.assert_array_equal(x.numpy(), [5])

    def test_triangular_packed_invalid(self):
        with (ar.Array(6) as packed, ar.Array(3) as x, ar.Array((3, 2)) as matrix,
              ar.Array((1, 3)) as row, ar.Array(1) as one, ar.Array(3, np.int32) as integer):
            for fn in (ar.tpmv, ar.tpsv):
                for args in ((matrix, x), (packed, row), (one, one), (one, x), (packed, one)):
                    with self.assertRaises(ValueError):
                        fn(*args)
                with self.assertRaises(TypeError):
                    fn(packed, integer)
            packed.close()
            for fn in (ar.tpmv, ar.tpsv):
                with self.assertRaisesRegex(RuntimeError, 'closed'):
                    fn(packed, x)

    def test_triangular_band_graph(self):
        rng = np.random.default_rng(741)
        ctx = ar._context()
        n, k = 139, 5
        for upper, trans, unit in itertools.product((False, True), repeat=3):
            opts = dict(bandwidth=k, upper=upper, transpose=trans, unit=unit)
            with (self.subTest(**opts), ar.Array((n, k + 3)) as bands, ar.Array(n) as x,
                  ar.Array(n) as rhs):
                with (patch.object(ctx, 'tbmv', wraps=ctx.tbmv) as mv,
                      patch.object(ctx, 'tbsv', wraps=ctx.tbsv) as sv,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.tbmv(bands, x, **opts), x)
                    self.assertIs(ar.tbsv(bands, rhs, **opts), rhs)
                self.addCleanup(graph.close)
                for fn, vec in ((mv, x), (sv, rhs)):
                    fn.assert_called_once()
                    self.assertEqual(fn.call_args.args[6].value, bands.numpy().ctypes.data)
                    self.assertEqual(fn.call_args.args[8].value, vec.numpy().ctypes.data)
                for _ in range(2):
                    packed = np.full(bands.shape, np.nan, dtype=np.float32)
                    dense = np.eye(n) * (1 if unit else 1.25)
                    if not unit:
                        packed[:, k if upper else 0] = 1.25
                    for d in range(1, k + 1):
                        v = rng.integers(-6, 7, n - d) / 128.
                        indices = np.arange(n - d)
                        dense[indices + d, indices] = v
                        if upper:
                            packed[d:, k - d] = v
                        else:
                            packed[:n - d, d] = v
                    if upper:
                        dense = dense.T
                    op = dense.T if trans else dense
                    bands.numpy()[:] = packed
                    x.numpy()[:] = rng.normal(size=n)
                    product = op @ x.numpy()
                    solution = rng.normal(size=n)
                    rhs.numpy()[:] = op @ solution
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_allclose(x.numpy(), product, atol=3.e-6, rtol=4.e-6)
                    np.testing.assert_allclose(rhs.numpy(), solution, atol=3.e-6, rtol=4.e-6)
                    np.testing.assert_array_equal(bands.numpy(), packed)
                graph.close()

    def test_triangular_band_diagonal(self):
        with ar.Array((3, 1)) as bands, ar.Array(3) as x:
            bands.numpy()[:, 0] = [2, -4, 8]
            x.numpy()[:] = [1, 2, 3]
            ar.tbmv(bands, x, bandwidth=0)
            ar.synchronize()
            np.testing.assert_array_equal(x.numpy(), [2, -8, 24])
            ar.tbsv(bands, x, bandwidth=0)
            ar.synchronize()
            np.testing.assert_array_equal(x.numpy(), [1, 2, 3])

    def test_triangular_band_invalid(self):
        with (ar.Array((4, 3)) as bands, ar.Array(4) as x, ar.Array(3) as short,
              ar.Array(4, np.int32) as integer):
            for fn in (ar.tbmv, ar.tbsv):
                for width in (-1, 3, 2**32):
                    with self.assertRaises(ValueError):
                        fn(bands, x, bandwidth=width)
                for args in ((x, x), (bands, short), (bands, bands)):
                    with self.assertRaises(ValueError):
                        fn(*args, bandwidth=1)
                with self.assertRaises(TypeError):
                    fn(bands, x, bandwidth=1.5)
                with self.assertRaises(TypeError):
                    fn(bands, integer, bandwidth=1)
            bands.close()
            for fn in (ar.tbmv, ar.tbsv):
                with self.assertRaisesRegex(RuntimeError, 'closed'):
                    fn(bands, x, bandwidth=1)

    def test_triangular_vector_graph(self):
        rng = np.random.default_rng(913)
        ctx = ar._context()
        n = 139
        for upper, trans, unit in itertools.product((False, True), repeat=3):
            opts = dict(upper=upper, transpose=trans, unit=unit)
            with (self.subTest(**opts), ar.Array((n, n)) as a, ar.Array(n) as x,
                  ar.Array(n) as rhs):
                with (patch.object(ctx, 'trmv', wraps=ctx.trmv) as mv,
                      patch.object(ctx, 'trsv', wraps=ctx.trsv) as sv,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.trmv(a, x, **opts), x)
                    self.assertIs(ar.trsv(a, rhs, **opts), rhs)
                self.addCleanup(graph.close)
                for fn, vec in ((mv, x), (sv, rhs)):
                    fn.assert_called_once()
                    self.assertEqual(fn.call_args.args[5].value, a.numpy().ctypes.data)
                    self.assertEqual(fn.call_args.args[7].value, vec.numpy().ctypes.data)
                mask = np.tri(n, k=-int(unit), dtype=bool)
                for _ in range(2):
                    raw = rng.integers(-5, 6, a.shape) / 512.
                    np.fill_diagonal(raw, 1 if unit else 1.25)
                    stored = np.where(mask.T if upper else mask, raw, np.nan)
                    mat = np.triu(raw) if upper else np.tril(raw)
                    op = mat.T if trans else mat
                    # Independent inputs prevent reciprocal bugs in the two
                    # native routines from canceling each other out.
                    a.numpy()[:] = stored
                    x.numpy()[:] = rng.normal(size=n)
                    product = op @ x.numpy()
                    solution = rng.normal(size=n)
                    rhs.numpy()[:] = op @ solution
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_allclose(x.numpy(), product, atol=3.e-6, rtol=4.e-6)
                    np.testing.assert_allclose(rhs.numpy(), solution, atol=3.e-6, rtol=4.e-6)
                    np.testing.assert_array_equal(a.numpy(), stored)
                graph.close()

    def test_triangular_vector_long(self):
        # Multiple pivots share each lane. Include a partial final group
        # and use independent vectors for the product and the solve.
        rng = np.random.default_rng(8221)
        n = 513
        with ar.Array((n, n)) as a, ar.Array(n) as x, ar.Array(n) as rhs:
            for upper, unit, transpose in itertools.product((False, True), repeat=3):
                raw = rng.normal(0, .08 / np.sqrt(n), a.shape).astype('f')
                np.fill_diagonal(raw, rng.uniform(.6, 1.6, n))
                mask = np.tri(n, k=-int(unit), dtype=bool)
                a.numpy()[:] = np.where(mask.T if upper else mask, raw, np.nan)
                tri = np.triu(raw) if upper else np.tril(raw)
                if unit:
                    np.fill_diagonal(tri, 1)
                op = (tri.T if transpose else tri).astype('d')
                u, v = rng.normal(size=(2, n)).astype('f')
                x.numpy()[:] = u
                rhs.numpy()[:] = op @ v
                with ar.capture() as graph:
                    ar.trmv(a, x, upper=upper, transpose=transpose, unit=unit)
                    ar.trsv(a, rhs, upper=upper, transpose=transpose, unit=unit)
                self.addCleanup(graph.close)
                graph.replay()
                ar.synchronize()
                np.testing.assert_allclose(x.numpy(), op @ u, rtol=5e-6, atol=5e-6)
                np.testing.assert_allclose(rhs.numpy(), v, rtol=5e-6, atol=5e-6)
                graph.close()

    def test_triangular_vector_singleton(self):
        with ar.Array((1, 1)) as a, ar.Array(1) as x:
            a.numpy().fill(-2)
            x.numpy().fill(3)
            ar.trmv(a, x)
            ar.synchronize()
            self.assertEqual(x.numpy()[0], -6)
            ar.trsv(a, x)
            ar.synchronize()
            self.assertEqual(x.numpy()[0], 3)

    def test_triangular_vector_invalid(self):
        with (ar.Array((3, 3)) as a, ar.Array(3) as x, ar.Array(2) as short,
              ar.Array((3, 2)) as rect, ar.Array((3, 1)) as column,
              ar.Array((3, 3), np.float16) as half, ar.Array(3, np.int32) as integer):
            for fn in (ar.trmv, ar.trsv):
                for mat, vec in ((a, a), (x, x), (a, short), (a, column), (rect, x)):
                    with self.assertRaises(ValueError):
                        fn(mat, vec)
                for mat, vec in ((half, x), (a, integer)):
                    with self.assertRaises(TypeError):
                        fn(mat, vec)
            x.close()
            for fn in (ar.trmv, ar.trsv):
                with self.assertRaisesRegex(RuntimeError, 'closed'):
                    fn(a, x)

    def test_trsm_graph(self):
        rng = np.random.default_rng(254)
        ctx = ar._context()
        n = 11
        for upper, left, trans, unit in itertools.product((False, True), repeat=4):
            with self.subTest(upper=upper, left=left, transpose=trans, unit=unit):
                shape = (n, 5) if left else (5, n)
                with ar.Array((n, n)) as a, ar.Array(shape) as b:
                    with (patch.object(ctx, 'trsm', wraps=ctx.trsm) as calls,
                          patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                          ar.capture() as graph):
                        result = ar.trsm(a, b, upper=upper, left=left, transpose=trans,
                                         unit=unit, alpha=-.5)
                        self.assertIs(result, b)
                    self.addCleanup(graph.close)
                    calls.assert_called_once()
                    self.assertEqual(calls.call_args.args[8].value, a.numpy().ctypes.data)
                    self.assertEqual(calls.call_args.args[10].value, b.numpy().ctypes.data)
                    for _ in range(2):
                        # Form a RHS from a known solution in float64. Unused
                        # triangle and implicit diagonal are deliberately NaN.
                        raw = rng.integers(-8, 9, a.shape) / 128.
                        mat = np.triu(raw) if upper else np.tril(raw)
                        np.fill_diagonal(mat, 1 if unit else 1.25)
                        mask = np.tri(n, k=-int(unit), dtype=bool)
                        stored = np.where(mask.T if upper else mask, mat, np.nan)
                        a.numpy()[:] = stored
                        op = mat.T if trans else mat
                        expected = rng.normal(size=shape)
                        b.numpy()[:] = (op @ expected if left else expected @ op) / -.5
                        graph.replay()
                        ar.synchronize()
                        np.testing.assert_allclose(b.numpy(), expected, rtol=2.e-6, atol=1.e-6)
                        np.testing.assert_array_equal(a.numpy(), stored)
                    graph.close()

    def test_trsm_vector(self):
        with ar.Array((3, 3)) as a, ar.Array(3) as b:
            a.numpy()[:] = [[2, np.nan, np.nan], [1, 4, np.nan], [-3, 2, 1]]
            for left in (False, True):
                matrix = np.tril(a.numpy())
                b.numpy()[:] = [1, 2, -3]
                expected = np.linalg.solve(matrix if left else matrix.T, b.numpy())
                self.assertIs(ar.trsm(a, b, left=left), b)
                ar.synchronize()
                np.testing.assert_allclose(b.numpy(), expected, atol=1.e-6)
            a.numpy().fill(np.nan)
            b.numpy().fill(np.nan)
            ar.trsm(a, b, alpha=0)
            ar.synchronize()
            np.testing.assert_array_equal(b.numpy(), 0)

    def test_trsm_invalid(self):
        with (ar.Array((3, 3)) as a, ar.Array(3) as v, ar.Array(2) as short,
              ar.Array((3, 2)) as b, ar.Array((3, 1, 2)) as batch,
              ar.Array((3, 3), np.float16) as half):
            for mat, rhs in ((a, a), (a, short), (a, batch), (b, v), (v, b)):
                with self.assertRaises(ValueError):
                    ar.trsm(mat, rhs)
            with self.assertRaises(ValueError):
                ar.trsm(a, b, left=False)
            for mat, rhs in ((half, b), (a, half)):
                with self.assertRaises(TypeError):
                    ar.trsm(mat, rhs)
            v.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.trsm(a, v)

    def test_spr2_graph(self):
        rng = np.random.default_rng(191)
        ctx = ar._context()
        for upper, n in itertools.product((False, True), (1, 133)):
            with (self.subTest(upper=upper, n=n), ar.Array(n * (n + 1) // 2) as packed,
                  ar.Array(n) as x, ar.Array(n) as y):
                with (patch.object(ctx, 'spr2', wraps=ctx.spr2) as update,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.spr2(x, y, packed, upper=upper, alpha=-.375), packed)
                self.addCleanup(graph.close)
                update.assert_called_once()
                for slot, arr in ((4, x), (6, y), (8, packed)):
                    self.assertEqual(update.call_args.args[slot].value, arr.numpy().ctypes.data)
                cols, rows = np.tril_indices(n) if upper else np.triu_indices(n)
                expected = rng.normal(size=packed.shape)
                packed.numpy()[:] = expected
                for _ in range(3):
                    a, b = rng.normal(size=(2, n)).astype(np.float32)
                    x.numpy()[:] = a
                    y.numpy()[:] = b
                    cross = np.outer(a.astype(np.float64), b)
                    expected -= .375 * (cross + cross.T)[rows, cols]
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_allclose(packed.numpy(), expected, atol=2.e-6, rtol=2.e-6)
                    np.testing.assert_array_equal(x.numpy(), a)
                    np.testing.assert_array_equal(y.numpy(), b)
                graph.close()
                # Both read-only operands may reference the same vector.
                ar.spr2(x, x, packed, upper=upper, alpha=.5)
                ar.synchronize()
                expected += np.outer(a.astype(np.float64), a)[rows, cols]
                np.testing.assert_allclose(packed.numpy(), expected, atol=2.e-6, rtol=2.e-6)

    def test_spr2_invalid(self):
        with (ar.Array(3) as x, ar.Array(3) as y, ar.Array(6) as packed, ar.Array(1) as one,
              ar.Array((1, 3)) as row, ar.Array((2, 3)) as matrix, ar.Array(1) as other,
              ar.Array(3, np.int32) as integer, ar.Array(6, np.float16) as half):
            for args in ((x, one, packed), (row, row, packed), (x, y, matrix),
                         (x, y, one), (one, other, one), (one, other, other)):
                with self.assertRaises(ValueError):
                    ar.spr2(*args)
            for args in ((integer, y, packed), (x, integer, packed), (x, y, half)):
                with self.assertRaises(TypeError):
                    ar.spr2(*args)
            y.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.spr2(x, y, packed)

    def test_packed_symmetric_graph(self):
        rng = np.random.default_rng(818)
        ctx = ar._context()
        for upper, n in itertools.product((False, True), (1, 137)):
            with (self.subTest(upper=upper, n=n), ar.Array(n * (n + 1) // 2) as packed,
                  ar.Array(n) as x, ar.Array(n) as y, ar.Array(n) as out):
                with (patch.object(ctx, 'spr', wraps=ctx.spr) as rank,
                      patch.object(ctx, 'spmv', wraps=ctx.spmv) as mv,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.spr(x, packed, upper=upper, alpha=-.5), packed)
                    self.assertIs(ar.spmv(packed, y, out, upper=upper, alpha=.75, beta=-.25), out)
                self.addCleanup(graph.close)
                rank.assert_called_once()
                mv.assert_called_once()
                self.assertEqual(rank.call_args.args[6].value, packed.numpy().ctypes.data)
                self.assertEqual(mv.call_args.args[4].value, packed.numpy().ctypes.data)
                self.assertEqual(mv.call_args.args[8].value, out.numpy().ctypes.data)
                # NumPy enumerates triangles by row. Swap the indices to
                # obtain consecutive BLAS columns in the opposite triangle.
                cols, rows = np.tril_indices(n) if upper else np.triu_indices(n)
                seed = rng.normal(scale=.25, size=(n, n))
                dense = seed + seed.T
                packed.numpy()[:] = dense[rows, cols]
                for _ in range(3):
                    x.numpy()[:] = rng.normal(scale=.25, size=n)
                    y.numpy()[:] = rng.normal(size=n)
                    out.numpy()[:] = rng.normal(size=n)
                    delta = x.numpy().astype(np.float64)
                    dense -= .5 * np.outer(delta, delta)
                    expected = .75 * (dense @ y.numpy()) - .25 * out.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_allclose(packed.numpy(), dense[rows, cols],
                                               atol=5.e-7, rtol=1.e-6)
                    np.testing.assert_allclose(out.numpy(), expected, atol=1.e-5, rtol=1.e-5)
                graph.close()
                out.numpy().fill(np.nan)
                ar.spmv(packed, y, out, upper=upper)
                ar.synchronize()
                np.testing.assert_allclose(out.numpy(), dense @ y.numpy(), atol=1.e-5, rtol=1.e-5)

    def test_packed_symmetric_invalid(self):
        with (ar.Array(6) as packed, ar.Array(3) as x, ar.Array(3) as out,
              ar.Array((2, 3)) as matrix, ar.Array(1) as one, ar.Array(3, np.int32) as integer):
            for bad in (matrix, one, x):
                with self.assertRaises(ValueError):
                    ar.spmv(bad, x, out)
                with self.assertRaises(ValueError):
                    ar.spr(x, bad)
            for args in ((packed, x, x), (packed, x, one), (packed, matrix, out),
                         (one, one, one)):
                with self.assertRaises(ValueError):
                    ar.spmv(*args)
            with self.assertRaises(ValueError):
                ar.spr(one, one)
            with self.assertRaises(TypeError):
                ar.spr(integer, packed)
            with self.assertRaises(TypeError):
                ar.spmv(packed, integer, out)
            packed.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.spr(x, packed)
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.spmv(packed, x, out)

    def test_sbmv_graph(self):
        rng = np.random.default_rng(871)
        ctx = ar._context()
        for (n, width, pad), upper in itertools.product(
                ((1, 0, 0), (7, 0, 1), (13, 12, 0), (139, 5, 3)), (False, True)):
            opts = dict(bandwidth=width, upper=upper)
            with (self.subTest(n=n, **opts), ar.Array((n, width + 1 + pad)) as bands,
                  ar.Array(n) as x, ar.Array(n) as out):
                with (patch.object(ctx, 'sbmv', wraps=ctx.sbmv) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.sbmv(bands, x, out, alpha=-.75, beta=.5, **opts), out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                for slot, arr in ((5, bands), (7, x), (10, out)):
                    self.assertEqual(calls.call_args.args[slot].value, arr.numpy().ctypes.data)
                for _ in range(2):
                    packed = np.full(bands.shape, np.nan, dtype=np.float32)
                    dense = np.zeros((n, n), dtype=np.float32)
                    for d in range(width + 1):
                        diagonal = rng.integers(-7, 8, n - d)
                        idx = np.arange(n - d)
                        dense[idx, idx + d] = dense[idx + d, idx] = diagonal
                        if upper:
                            packed[d:, width - d] = diagonal
                        else:
                            packed[:n - d, d] = diagonal
                    bands.numpy()[:] = packed
                    x.numpy()[:] = rng.integers(-5, 6, n)
                    out.numpy()[:] = rng.integers(-3, 4, n)
                    product = dense @ x.numpy()
                    expected = -.75 * product + .5 * out.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(bands.numpy(), packed)
                graph.close()
                out.numpy().fill(np.nan)
                ar.sbmv(bands, x, out, **opts)
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), product)
                x.numpy().fill(np.nan)
                bands.numpy().fill(np.nan)
                ar.sbmv(bands, x, out, alpha=0, beta=-2, **opts)
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), -2 * product)

    def test_sbmv_invalid(self):
        with (ar.Array((5, 3)) as bands, ar.Array(5) as x, ar.Array(5) as out,
              ar.Array(3) as short, ar.Array((5, 1)) as column, ar.Array(5, np.int32) as integer):
            for width in (-1, 3, 2**32):
                with self.assertRaises(ValueError):
                    ar.sbmv(bands, x, out, bandwidth=width)
            for args in ((x, x, out), (bands, x, x), (bands, x, bands),
                         (bands, short, out), (bands, x, short), (bands, column, out)):
                with self.assertRaises(ValueError):
                    ar.sbmv(*args, bandwidth=1)
            with self.assertRaises(TypeError):
                ar.sbmv(bands, x, out, bandwidth=1.5)
            with self.assertRaises(TypeError):
                ar.sbmv(bands, integer, out, bandwidth=1)
            bands.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.sbmv(bands, x, out, bandwidth=1)

    def test_gbmv_graph(self):
        rng = np.random.default_rng(743)
        ctx = ar._context()
        # Include empty edge rows/columns, a rectangular diagonal, and a
        # declared bandwidth larger than the logical matrix dimensions.
        cases = [(139, 17, 3, 1, 4), (11, 137, 0, 5, 0), (5, 7, 0, 0, 0), (3, 2, 4, 3, 2)]
        for (m, n, lower, upper, pad), trans in itertools.product(cases, (False, True)):
            opts = dict(rows=m, lower=lower, upper=upper, transpose=trans)
            inner, length = (m, n) if trans else (n, m)
            lda = lower + upper + 1 + pad
            with (self.subTest(**opts, cols=n), ar.Array((n, lda)) as bands,
                  ar.Array(inner) as x, ar.Array(length) as out):
                with (patch.object(ctx, 'gbmv', wraps=ctx.gbmv) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.gbmv(bands, x, out, alpha=-.75, beta=.25, **opts), out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                for slot, arr in ((7, bands), (9, x), (12, out)):
                    self.assertEqual(calls.call_args.args[slot].value, arr.numpy().ctypes.data)
                i, j = np.indices((m, n))
                keep = (i - j <= lower) & (j - i <= upper)
                for _ in range(2):
                    dense = rng.integers(-6, 7, (m, n)).astype(np.float32)
                    dense[~keep] = 0
                    packed = np.full((n, lda), np.nan, np.float32)
                    packed[j[keep], upper + i[keep] - j[keep]] = dense[keep]
                    bands.numpy()[:] = packed
                    x.numpy()[:] = rng.integers(-9, 10, inner)
                    out.numpy()[:] = rng.integers(-4, 5, length)
                    product = (dense.T if trans else dense) @ x.numpy()
                    expected = -.75 * product + .25 * out.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(bands.numpy(), packed)
                graph.close()
                out.numpy().fill(np.nan)
                ar.gbmv(bands, x, out, **opts)
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), product)
                bands.numpy().fill(np.nan)
                x.numpy().fill(np.nan)
                ar.gbmv(bands, x, out, alpha=0, beta=-2, **opts)
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), -2 * product)

    def test_gbmv_invalid(self):
        with (ar.Array((5, 4)) as bands, ar.Array(5) as x, ar.Array(3) as out,
              ar.Array((5, 1)) as column, ar.Array(5, np.int32) as integer):
            for m, lo, hi in ((0, 1, 1), (3, -1, 0), (3, 0, -1), (3, 2, 2),
                              (3, 2**32, 0), (3 + 2**32, 1, 1)):
                with self.assertRaises(ValueError):
                    ar.gbmv(bands, x, out, rows=m, lower=lo, upper=hi)
            opts = dict(rows=3, lower=1, upper=1)
            for args in ((x, x, out), (bands, column, out), (bands, out, x),
                         (bands, x, x), (bands, x, bands)):
                with self.assertRaises(ValueError):
                    ar.gbmv(*args, **opts)
            with self.assertRaises(ValueError):
                ar.gbmv(bands, x, out, transpose=True, **opts)
            with self.assertRaises(TypeError):
                ar.gbmv(bands, integer, out, **opts)
            with self.assertRaises(TypeError):
                ar.gbmv(bands, x, out, rows=3, lower=1.25, upper=1)
            bands.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.gbmv(bands, x, out, **opts)

    def test_gemv(self):
        rng = np.random.default_rng(276)
        ctx = ar._context()
        for batch, transpose in itertools.product(((), (3,)), (False, True)):
            m, n = 13, 137
            rows, inner = (n, m) if transpose else (m, n)
            with (ar.Array(batch + (m, n)) as a, ar.Array(batch + (inner,)) as x,
                  ar.Array(batch + (rows,)) as out):
                name = 'gemv_batch' if batch else 'gemv'
                with (patch.object(ctx, name, wraps=getattr(ctx, name)) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    result = ar.gemv(a, x, out, transpose=transpose, alpha=-.25, beta=.5)
                    self.assertIs(result, out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                indices = (5, 8, 12) if batch else (5, 7, 10)
                for slot, arr in zip(indices, (a, x, out)):
                    self.assertEqual(calls.call_args.args[slot].value, arr.numpy().ctypes.data)
                for _ in range(2):
                    for arr in (a, x, out):
                        arr.numpy()[:] = rng.integers(-5, 6, arr.shape)
                    mat = a.numpy().swapaxes(-1, -2) if transpose else a.numpy()
                    product = (mat @ x.numpy()[..., None])[..., 0]
                    expected = -.25 * product + .5 * out.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                graph.close()
                out.numpy().fill(np.nan)
                ar.gemv(a, x, out, transpose=transpose)
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), product)
                if transpose:
                    out.numpy().fill(np.nan)
                    ar.gemv(a, x, out, adjoint=True)
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), product)

    def test_complex_gemv_graph(self):
        ctx = ar._context()
        rng = np.random.default_rng(719)
        alpha, beta = .25 - .5j, -.125 + .75j
        m, n = 17, 137
        for transpose, adjoint in ((False, False), (True, False), (False, True)):
            opts = dict(transpose=transpose, adjoint=adjoint)
            rows, inner = (n, m) if transpose or adjoint else (m, n)
            name = 'cgemm' if adjoint else 'cgemv'
            with (self.subTest(**opts), ar.Array((m, n), np.complex64) as a,
                  ar.Array(inner, np.complex64) as x, ar.Array(rows, np.complex64) as out):
                with (patch.object(ctx, name, wraps=getattr(ctx, name)) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.gemv(a, x, out, alpha=alpha, beta=beta, **opts), out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                indices = (9, 7, 12) if adjoint else (5, 7, 10)
                for slot, arr in zip(indices, (a, x, out)):
                    self.assertEqual(calls.call_args.args[slot].value, arr.numpy().ctypes.data)
                for _ in range(2):
                    for buf in (a, x, out):
                        buf.numpy()[:] = (rng.integers(-4, 5, buf.shape)
                                          + 1j * rng.integers(-4, 5, buf.shape))
                    mat = a.numpy().astype(np.complex128)
                    op = mat.conj().T if adjoint else mat.T if transpose else mat
                    product = op @ x.numpy()
                    expected = alpha * product + beta * out.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                graph.close()
                out.numpy().fill(complex(np.nan, np.nan))
                ar.gemv(a, x, out, **opts)
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), product)

    def test_complex_gemv_batches(self):
        rng = np.random.default_rng(297)
        ctx = ar._context()
        for b, m, n in ((1, 1, 9), (3, 19, 7), (5, 17, 129)):
            for transpose, adjoint in ((False, False), (True, False), (False, True)):
                rows, inner = (n, m) if transpose or adjoint else (m, n)
                with (ar.Array((b, m, n), np.complex64) as a,
                      ar.Array((b, inner), np.complex64) as x,
                      ar.Array((b, rows), np.complex64) as y):
                    name = 'cbatch' if adjoint else 'cgemv_batch'
                    with (patch.object(ctx, name, wraps=getattr(ctx, name)) as calls,
                          patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                          ar.capture() as graph):
                        ar.gemv(a, x, y, transpose=transpose, adjoint=adjoint,
                                alpha=.5j, beta=.25-.25j)
                    self.addCleanup(graph.close)
                    calls.assert_called_once()
                    for _ in range(3):
                        for buf in (a, x, y):
                            buf.numpy()[:] = (rng.integers(-5, 6, buf.shape)
                                              + 1j * rng.integers(-5, 6, buf.shape))
                        op = a.numpy().astype(np.complex128)
                        if transpose or adjoint:
                            op = op.swapaxes(-2, -1)
                        if adjoint:
                            op = op.conj()
                        expected = .5j * np.einsum('bij,bj->bi', op, x.numpy()) + (.25-.25j) * y.numpy()
                        graph.replay()
                        ar.synchronize()
                        np.testing.assert_array_equal(y.numpy(), expected)
                    graph.close()

    def test_gemv_shared_input(self):
        rng = np.random.default_rng(713)
        for dtype, shared_a, op in itertools.product((np.float32, np.complex64), (True, False),
                                                     ('normal', 'transpose', 'adjoint')):
            rows, inner = (13, 35) if op == 'normal' else (35, 13)
            with (ar.Array((13, 35) if shared_a else (7, 13, 35), dtype) as a,
                  ar.Array((7, inner) if shared_a else inner, dtype) as x,
                  ar.Array((7, rows), dtype) as y):
                with ar.capture() as graph:
                    ar.gemv(a, x, y, transpose=op == 'transpose', adjoint=op == 'adjoint',
                            alpha=-.5, beta=.25)
                self.addCleanup(graph.close)
                for _ in range(2):
                    for buf in (a, x, y):
                        buf.numpy()[:] = rng.integers(-5, 6, buf.shape)
                        if dtype == np.complex64:
                            buf.numpy().imag[:] = rng.integers(-5, 6, buf.shape)
                    mat = a.numpy() if op == 'normal' else a.numpy().swapaxes(-2, -1)
                    if op == 'adjoint':
                        mat = mat.conj()
                    expected = -.5 * (mat @ x.numpy()[..., None])[..., 0] + .25 * y.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(y.numpy(), expected)
                graph.close()

    def test_complex_gemv_invalid(self):
        with (ar.Array((3, 3), np.complex64) as a, ar.Array(3, np.complex64) as x,
              ar.Array(3, np.complex64) as y, ar.Array(3) as real,
              ar.Array((2, 3, 3), np.complex64) as batch, ar.Array((2, 3), np.complex64) as bx,
              ar.Array((2, 3), np.complex64) as by):
            with self.assertRaises(ValueError):
                ar.gemv(a, x, y, transpose=True, adjoint=True)
            with self.assertRaises(ValueError):
                ar.gemv(a, x, x, adjoint=True)
            with self.assertRaises(ValueError):
                ar.gemv(batch, bx, y)
            with self.assertRaises(ValueError):
                ar.gemv(batch, x, y)
            for args in ((a, real, y), (a, x, real)):
                with self.assertRaises(TypeError):
                    ar.gemv(*args)
            with self.assertRaises(TypeError):
                ar.symv(a, x, y)

    def test_symv(self):
        rng = np.random.default_rng(217)
        for n, upper in itertools.product((1, 139), (False, True)):
            with (ar.Array((n, n)) as a, ar.Array(n) as x, ar.Array(n) as out,
                  ar.Array(n) as tmp):
                with ar.capture() as graph:
                    self.assertIs(ar.symv(a, x, tmp, upper=upper), tmp)
                    ar.symv(a, tmp, out, upper=upper, alpha=.5, beta=-.25)
                self.addCleanup(graph.close)
                tmp.numpy().fill(np.nan)
                tmp.close()
                for _ in range(2):
                    raw = rng.integers(-3, 4, a.shape).astype(np.float32)
                    triangle = np.triu(raw) if upper else np.tril(raw)
                    symmetric = triangle + triangle.T - np.diag(raw.diagonal())
                    mask = np.tri(n, dtype=bool)
                    a.numpy()[:] = np.where(mask.T if upper else mask, raw, np.nan)
                    x.numpy()[:] = rng.integers(-4, 5, n)
                    out.numpy()[:] = rng.integers(-2, 3, n)
                    expected = .5 * (symmetric @ (symmetric @ x.numpy())) - .25 * out.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                graph.close()

    def test_matvec_invalid(self):
        with (ar.Array((3, 3)) as a, ar.Array(3) as x, ar.Array(3) as out,
              ar.Array((3, 2)) as rectangular, ar.Array((1, 3, 3)) as batched,
              ar.Array(3, np.float16) as half):
            for fn in (ar.gemv, ar.symv):
                with self.assertRaisesRegex(ValueError, 'distinct'):
                    fn(a, x, x)
                with self.assertRaisesRegex(ValueError, 'distinct'):
                    fn(a, x, a)
                with self.assertRaises(TypeError):
                    fn(a, half, out)
                for matrix, src, dst in ((rectangular, x, out), (x, x, out),
                                         (a, a, out), (batched, x, out), (a, x, rectangular)):
                    with self.assertRaises(ValueError):
                        fn(matrix, src, dst)
            x.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.symv(a, x, out)

    def test_ger_graph(self):
        ctx = ar._context()
        rng = np.random.default_rng(263)
        for dtype, conjugate in itertools.product((np.float32, np.complex64), (False, True)):
            complex_data = dtype == np.complex64
            name = ('cgerc' if conjugate else 'cgeru') if complex_data else 'ger'
            alpha = -.25 + .5j if complex_data else -.25
            with (self.subTest(dtype=dtype, conjugate=conjugate), ar.Array(19, dtype) as x,
                  ar.Array(37, dtype) as y, ar.Array((19, 37), dtype) as out):
                with (patch.object(ctx, name, wraps=getattr(ctx, name)) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    result = ar.ger(x, y, out, alpha=alpha, conjugate=conjugate)
                    self.assertIs(result, out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                for slot, arr in ((4, y), (6, x), (8, out)):
                    self.assertEqual(calls.call_args.args[slot].value, arr.numpy().ctypes.data)
                expected = rng.integers(-5, 6, out.shape).astype(np.complex128 if complex_data
                                                               else np.float64)
                out.numpy()[:] = expected
                for _ in range(3):
                    a, b = rng.integers(-4, 5, x.shape), rng.integers(-4, 5, y.shape)
                    if complex_data:
                        a = a + 1j * rng.integers(-4, 5, x.shape)
                        b = b + 1j * rng.integers(-4, 5, y.shape)
                    x.numpy()[:] = a
                    y.numpy()[:] = b
                    expected += alpha * np.outer(a.conj() if conjugate else a, b)
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(x.numpy(), a)
                    np.testing.assert_array_equal(y.numpy(), b)
                graph.close()

    def test_ger_invalid(self):
        with (ar.Array(3, np.complex64) as x, ar.Array(5, np.complex64) as y,
              ar.Array((3, 5), np.complex64) as out, ar.Array((1, 3), np.complex64) as row,
              ar.Array(3) as real, ar.Array((3, 5)) as real_out, ar.Array(1, np.int32) as integer,
              ar.Array((1, 1), np.int32) as integer_out):
            for args in ((y, x, out), (row, y, out), (x, x, out), (x, y, x), (x, y, y)):
                with self.assertRaises(ValueError):
                    ar.ger(*args)
            for args in ((real, y, out), (x, y, real_out), (integer, integer, integer_out)):
                with self.assertRaises(TypeError):
                    ar.ger(*args)
            out.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.ger(x, y, out)

    def test_hemv_graph(self):
        rng = np.random.default_rng(306)
        ctx = ar._context()
        alpha, beta = -.5 + .25j, .25 - .125j
        for upper, n in itertools.product((False, True), (1, 137)):
            selected = np.triu_indices(n) if upper else np.tril_indices(n)
            with (self.subTest(upper=upper, n=n), ar.Array((n, n), np.complex64) as a,
                  ar.Array(n, np.complex64) as x, ar.Array(n, np.complex64) as out):
                with (patch.object(ctx, 'hemv', wraps=ctx.hemv) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.hemv(a, x, out, upper=upper, alpha=alpha, beta=beta), out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                for _ in range(2):
                    raw = rng.integers(-3, 4, a.shape) + 1j * rng.integers(-3, 4, a.shape)
                    matrix = raw + raw.conj().T
                    stored = np.full(a.shape, complex(np.nan, np.nan), dtype=np.complex64)
                    stored[selected] = matrix[selected]
                    stored.imag[np.diag_indices(n)] = np.nan
                    a.numpy()[:] = stored
                    source = rng.integers(-4, 5, n) + 1j * rng.integers(-4, 5, n)
                    x.numpy()[:] = source
                    out.numpy()[:] = rng.integers(-3, 4, n) + 1j * rng.integers(-3, 4, n)
                    product = matrix @ source
                    expected = alpha * product + beta * out.numpy()
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(x.numpy(), source)
                    np.testing.assert_array_equal(a.numpy(), stored)
                graph.close()
                out.numpy().fill(complex(np.nan, np.nan))
                ar.hemv(a, x, out, upper=upper)
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), product)

    def test_hemv_batches(self):
        rng = np.random.default_rng(173)
        n, count = 19, 5
        for matrices, vectors in ((True, False), (False, True), (True, True)):
            ashape = (count, n, n) if matrices else (n, n)
            xshape = (count, n) if vectors else (n,)
            with (ar.Array(ashape, np.complex64) as a, ar.Array(xshape, np.complex64) as x,
                  ar.Array((count, n), np.complex64) as y):
                raw = rng.integers(-3, 4, ashape) + 1j * rng.integers(-3, 4, ashape)
                full = raw + raw.swapaxes(-1, -2).conj()
                a.numpy()[:] = np.where(np.triu(np.ones((n, n))), full, np.nan)
                x.numpy()[:] = rng.integers(-5, 6, xshape) + 1j * rng.integers(-4, 5, xshape)
                y.numpy().fill(2j)
                ar.hemv(a, x, y, upper=True, alpha=1j, beta=-1)
                ar.synchronize()
                expected = np.matmul(full, x.numpy()[..., None])[..., 0]
                np.testing.assert_array_equal(y.numpy(), 1j * expected - 2j)
                if matrices:
                    with self.assertRaises(ValueError):
                        ar.hemv(a, x, x)

    def test_row_dot_graph(self):
        for dtype in (np.complex64, np.float32):
            with (ar.Array((7, 33), dtype) as a, ar.Array(a.shape, dtype) as b,
                  ar.Array(7, dtype) as out, ar.Array(6, dtype) as short):
                with self.assertRaises(ValueError):
                    ar.row_dot(a, b, short)
                for conjugate in (False, True):
                    with ar.capture() as graph:
                        ar.row_dot(a, b, out, conjugate=conjugate)
                    self.addCleanup(graph.close)
                    for k in (1, 3):
                        a.numpy()[:] = np.arange(np.prod(a.shape)).reshape(a.shape) % 11 - k
                        b.numpy()[:] = np.arange(np.prod(a.shape)).reshape(a.shape) % 5 + k
                        if dtype == np.complex64:
                            a.numpy()[:] += 1j * k
                            b.numpy()[:] -= 2j
                        graph.replay()
                        ar.synchronize()
                        left = a.numpy().conj() if conjugate else a.numpy()
                        np.testing.assert_array_equal(out.numpy(), (left * b.numpy()).sum(axis=1))
                    graph.close()

    def test_hemv_invalid(self):
        with (ar.Array((3, 3), np.complex64) as a, ar.Array((3, 2), np.complex64) as rect,
              ar.Array(3, np.complex64) as x, ar.Array(3, np.complex64) as out,
              ar.Array(2, np.complex64) as short, ar.Array((3, 3)) as real, ar.Array(3) as v):
            for args in ((rect, x, out), (a, x, x), (a, x, a), (a, short, out), (a, x, short)):
                with self.assertRaises(ValueError):
                    ar.hemv(*args)
            for args in ((a, v, out), (a, x, v), (real, x, out), (real, v, v)):
                with self.assertRaises(TypeError):
                    ar.hemv(*args)
            out.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.hemv(a, x, out)

    def test_her_graph(self):
        rng = np.random.default_rng(714)
        ctx = ar._context()
        for upper, n in itertools.product((False, True), (1, 41)):
            selected = np.triu_indices(n) if upper else np.tril_indices(n)
            diag = np.diag_indices(n)
            with (self.subTest(upper=upper, n=n), ar.Array(n, np.complex64) as x,
                  ar.Array((n, n), np.complex64) as out):
                with (patch.object(ctx, 'her', wraps=ctx.her) as calls,
                      patch.object(ctx, 'malloc', side_effect=AssertionError('allocation')),
                      ar.capture() as graph):
                    self.assertIs(ar.her(x, out, upper=upper, alpha=-.25), out)
                self.addCleanup(graph.close)
                calls.assert_called_once()
                for slot, arr in ((4, x), (6, out)):
                    self.assertEqual(calls.call_args.args[slot].value, arr.numpy().ctypes.data)
                expected = (rng.integers(-5, 6, out.shape) + 1j * rng.integers(-5, 6, out.shape))
                # Imaginary diagonal entries must not participate in the update.
                expected.imag[diag] = np.nan
                out.numpy()[:] = expected
                for _ in range(3):
                    sample = rng.integers(-5, 6, n) + 1j * rng.integers(-5, 6, n)
                    x.numpy()[:] = sample
                    expected.imag[diag] = 0
                    expected[selected] -= .25 * np.outer(sample.conj(), sample)[selected]
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                    np.testing.assert_array_equal(x.numpy(), sample)
                graph.close()

    def test_her_invalid(self):
        with (ar.Array(5, np.complex64) as x, ar.Array((5, 5), np.complex64) as out,
              ar.Array((1, 5), np.complex64) as row, ar.Array(5) as real,
              ar.Array((5, 5)) as real_out):
            for args in ((x, x), (row, out), (x, row), (out, out)):
                with self.assertRaises(ValueError):
                    ar.her(*args)
            for args in ((real, out), (x, real_out)):
                with self.assertRaises(TypeError):
                    ar.her(*args)
            for alpha in (1j, np.complex64(1 + 2j)):
                with self.assertRaises(TypeError):
                    ar.her(x, out, alpha=alpha)
            out.close()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                ar.her(x, out)

    def test_symmetric_updates(self):
        rng = np.random.default_rng(312)
        for n, upper in itertools.product((1, 37), (True, False)):
            with ar.Array(n) as x, ar.Array(n) as y, ar.Array((n, n)) as out:
                with ar.capture() as graph:
                    ar.syr(x, out, upper=upper, alpha=.5)
                    ar.syr2(x, y, out, upper=upper, alpha=-.25)
                self.addCleanup(graph.close)
                out.numpy()[:] = rng.integers(-8, 9, out.shape)
                mask = np.tri(n, dtype=bool)
                for _ in range(3):
                    a, b = x.numpy(), y.numpy()
                    a[:] = rng.integers(-7, 8, n)
                    b[:] = rng.integers(-7, 8, n)
                    before = out.numpy().copy()
                    update = .5 * np.outer(a, a) - .25 * (np.outer(a, b) + np.outer(b, a))
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), before + np.where(
                        mask.T if upper else mask, update, 0))
                graph.close()
        with ar.Array(4) as x, ar.Array((4, 4)) as out:
            with self.assertRaises(ValueError):
                ar.syr(out, out)
            with self.assertRaises(ValueError):
                ar.syr2(x, out, out)

    def test_syr2k(self):
        rng = np.random.default_rng(675)
        for batch, upper, trans in itertools.product(((), (3,)), (True, False), (True, False)):
            n, k = 21, 9
            shape = batch + ((k, n) if trans else (n, k))
            with ar.Array(shape) as a, ar.Array(shape) as b, ar.Array(batch + (n, n)) as out:
                with ar.capture() as graph:
                    ar.syr2k(a, b, out, upper=upper, transpose=trans, alpha=.5, beta=-2)
                self.addCleanup(graph.close)
                out.numpy()[:] = rng.integers(-9, 9, out.shape)
                for _ in range(2):
                    x, y = a.numpy(), b.numpy()
                    x[:] = rng.integers(-4, 4, shape)
                    y[:] = rng.integers(-4, 4, shape)
                    product = x.swapaxes(-1, -2) @ y if trans else x @ y.swapaxes(-1, -2)
                    old = out.numpy().copy()
                    expected = .5 * (product + product.swapaxes(-1, -2)) - 2 * old
                    graph.replay()
                    ar.synchronize()
                    mask = np.tri(n, dtype=bool)
                    np.testing.assert_array_equal(out.numpy(), np.where(mask.T if upper else mask,
                                                                        expected, old))
                graph.close()
        with ar.Array((4, 4)) as a, ar.Array((4, 3)) as b:
            with self.assertRaises(ValueError):
                ar.syr2k(a, b, a)
            with self.assertRaisesRegex(ValueError, 'distinct'):
                ar.syr2k(a, a, a)

    def test_symm(self):
        rng = np.random.default_rng(431)
        for left, upper in itertools.product((False, True), repeat=2):
            shape = (17, 23)
            n = shape[0 if left else 1]
            with ar.Array((n, n)) as a, ar.Array(shape) as b, ar.Array(shape) as out:
                with ar.capture() as graph:
                    ar.symm(a, b, out, left=left, upper=upper, alpha=-.25, beta=.5)
                self.addCleanup(graph.close)
                out.numpy()[:] = rng.integers(-8, 8, shape)
                for _ in range(3):
                    data = rng.integers(-5, 5, (n, n))
                    full = data + data.T
                    mask = np.tri(n, dtype=bool)
                    a.numpy()[:] = np.where(mask.T if upper else mask, full, np.nan)
                    b.numpy()[:] = rng.integers(-9, 9, shape)
                    product = full @ b.numpy() if left else b.numpy() @ full
                    expected = .5 * out.numpy() - .25 * product
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), expected)
                graph.close()
                with self.assertRaises(ValueError):
                    ar.symm(a, b, b, left=left)
                with self.assertRaises(ValueError):
                    ar.symm(a, b, out, left=not left)

    def test_syrk(self):
        rng = np.random.default_rng(352)
        for batch, upper, trans in itertools.product(((), (3,)), (True, False), (True, False)):
            n, k = 13, 7
            shape = batch + ((k, n) if trans else (n, k))
            mask = np.tri(n, dtype=bool)
            with ar.Array(shape) as a, ar.Array(batch + (n, n)) as out:
                with ar.capture() as graph:
                    ar.syrk(a, out, transpose=trans, upper=upper, alpha=.5, beta=-2)
                out.numpy()[:] = rng.integers(-4, 4, out.shape)
                for _ in range(2):
                    x = a.numpy()
                    x[:] = rng.integers(-4, 4, shape)
                    y = x.swapaxes(-1, -2) if trans else x
                    old = out.numpy().copy()
                    update = .5 * (y @ y.swapaxes(-1, -2)) - 2 * old
                    graph.replay()
                    ar.synchronize()
                    np.testing.assert_array_equal(out.numpy(), np.where(mask.T if upper else mask,
                                                                        update, old))
                graph.close()
        with ar.Array((4, 4)) as a, ar.Array((4, 5)) as b:
            with self.assertRaisesRegex(ValueError, 'distinct'):
                ar.syrk(a, a)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                ar.syrk(a, b)

    def test_view_lifetime(self):
        # NumPy's base chain must own the actual allocation, including when
        # the wrapper is deleted without an explicit close.
        for close in (True, False):
            with self.subTest(close=close):
                array = ar.Array((3, 5))
                view = array.numpy()
                self.assertFalse(view.flags.owndata)
                self.assertTrue(np.shares_memory(view, array.numpy()))
                view[:] = np.arange(15).reshape(3, 5)
                owner = weakref.ref(view.base)
                tail = view[1:, ::2]
                del view
                if close:
                    array.close()
                    array.close()
                    with self.assertRaisesRegex(RuntimeError, 'closed'):
                        array.numpy()
                    with self.assertRaisesRegex(RuntimeError, 'closed'):
                        ar.scal(1, array)
                del array
                gc.collect()
                self.assertIsNotNone(owner())
                np.testing.assert_array_equal(tail, [[5, 7, 9], [10, 12, 14]])
                tail.fill(-2)
                np.testing.assert_array_equal(tail, -2)
                del tail
                gc.collect()
                self.assertIsNone(owner())

    def test_close_waits_for_work(self):
        with ar.Array(4099) as x:
            view = x.numpy()
            view.fill(1.5)
            ar.scal(3, x)
        np.testing.assert_array_equal(view, 4.5)

    def test_level_one(self):
        rng = np.random.default_rng(11)
        x, y = rng.normal(size=(2, 16387)).astype(np.float32)
        with ar.Array(x.shape) as a, ar.Array(y.shape) as b, ar.Array(x.shape) as tmp:
            a.numpy()[:] = x
            b.numpy()[:] = y
            self.assertIs(ar.copy(a, tmp), tmp)
            self.assertIs(ar.scal(0.5, tmp), tmp)
            self.assertIs(ar.axpy(-0.25, tmp, b), b)
            ar.swap(tmp, b)
            ar.synchronize()
            expected = y - 0.125 * x
            np.testing.assert_array_equal(a.numpy(), x)
            np.testing.assert_array_equal(b.numpy(), 0.5 * x)
            np.testing.assert_array_equal(tmp.numpy(), expected)
            np.testing.assert_allclose(ar.dot(a, tmp), np.dot(x, expected), rtol=2e-5)
            np.testing.assert_allclose(ar.asum(tmp), np.abs(expected).sum(), rtol=2e-5)
            np.testing.assert_allclose(ar.nrm2(tmp), np.linalg.norm(expected), rtol=2e-5)

    def check_gemm(self, dtype):
        ctx = ar._context()
        fn = 'hgemm' if dtype == np.float16 else 'sgemm'
        rng = np.random.default_rng(27)
        for ta, tb in itertools.product([False, True], repeat=2):
            with self.subTest(transpose_a=ta, transpose_b=tb):
                x = rng.normal(size=(7, 13)).astype(dtype)
                y = rng.normal(size=(13, 5)).astype(dtype)
                lhs, rhs = x.T if ta else x, y.T if tb else y
                with (ar.Array(lhs.shape, dtype) as a, ar.Array(rhs.shape, dtype) as b,
                      ar.Array((7, 5), dtype) as out):
                    a.numpy()[:] = lhs
                    b.numpy()[:] = rhs
                    result = out.numpy()
                    result.fill(np.nan)
                    product = x.astype(np.float32) @ y.astype(np.float32)
                    # Check both submissions use the same mapped pointers
                    # without allocating any staging buffers or new output.
                    with (patch.object(ctx, fn, wraps=getattr(ctx, fn)) as calls,
                          patch.object(ctx, 'malloc', side_effect=AssertionError('allocation'))):
                        self.assertIs(ar.gemm(a, b, out, transpose_a=ta, transpose_b=tb), out)
                        ar.gemm(a, b, out, alpha=-0.25, beta=0.5, transpose_a=ta, transpose_b=tb)
                        ar.synchronize()
                    self.assertEqual(calls.call_count, 2)
                    for call in calls.call_args_list:
                        for index, view in [(7, b.numpy()), (9, a.numpy()), (12, result)]:
                            self.assertEqual(call.args[index].value, view.ctypes.data)
                    expected = (-0.25 * product + 0.5 * product.astype(dtype).astype(np.float32))
                    tol = 2e-3 if dtype == np.float16 else 2e-5
                    np.testing.assert_allclose(result, expected.astype(dtype), rtol=tol, atol=tol)

    def test_sgemm(self):
        self.check_gemm(np.float32)

    def test_hgemm(self):
        if not ar.has_half():
            self.skipTest('Vulkan FP16 unavailable')
        self.check_gemm(np.float16)

    def test_batched_replay(self):
        rng = np.random.default_rng(31)
        for dtype in (np.float32, np.float16):
            if dtype == np.float16 and not ar.has_half():
                continue
            for ta, tb in itertools.product((False, True), repeat=2):
                with ar.Array((6, 7, 3) if ta else (6, 3, 7), dtype) as a, \
                        ar.Array((6, 5, 7) if tb else (6, 7, 5), dtype) as b, \
                        ar.Array((6, 3, 5), dtype) as out:
                    with ar.capture() as graph:
                        ar.gemm(a, b, out, transpose_a=ta, transpose_b=tb, alpha=0.5, beta=1)
                    out.numpy().fill(1)
                    for _ in range(2):
                        x, y = a.numpy(), b.numpy()
                        x[:] = rng.integers(-4, 4, x.shape)
                        y[:] = rng.integers(-4, 4, y.shape)
                        expected = out.numpy() + 0.5 * ((x.swapaxes(1, 2) if ta else x)
                                                      @ (y.swapaxes(1, 2) if tb else y))
                        graph.replay()
                        ar.synchronize()
                        np.testing.assert_array_equal(out.numpy(), expected)
                    graph.close()
        with ar.Array((3, 5, 5)) as a, ar.Array((2, 5, 5)) as b:
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                ar.gemm(a, a, b)

    def test_dlpack_owns_mapping(self):
        for dtype in (np.float32, np.float16, np.int32, np.uint32, np.complex64):
            with ar.Array((7, 5), dtype) as array:
                array.numpy().fill(3)
                if dtype == np.float32:
                    ar.scal(4, array)
                remote = np.from_dlpack(array)
                self.assertEqual(remote.ctypes.data, array.numpy().ctypes.data)
                self.assertEqual(array.__dlpack_device__(), (1, 0))
            gc.collect()
            np.testing.assert_array_equal(remote, 12 if dtype == np.float32 else 3)

    def test_graph_lifetime(self):
        with ar.Array((9, 3)) as a, ar.Array((3, 7)) as b, ar.Array((9, 7)) as out:
            a.numpy().fill(3)
            b.numpy().fill(2)
            out.numpy().fill(-1)
            with ar.capture() as graph:
                ar.gemm(a, b, out)
                ar.scal(2, out)
            np.testing.assert_array_equal(out.numpy(), -1)
            ref = weakref.ref(b.numpy().base)
            b.close()
            gc.collect()
            self.assertIsNotNone(ref())
            for value in (3, -1, 2):
                a.numpy().fill(value)
                graph.replay()
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), value * 12)
            graph.close()
            graph.close()
            gc.collect()
            self.assertIsNone(ref())
            with self.assertRaisesRegex(RuntimeError, 'executable'):
                graph.replay()

    def test_clone_controls(self):
        with ar.Array(19) as x:
            x.numpy().fill(1)
            with ar.capture() as graph:
                self.assertEqual(graph.position(), 0)
                ar.scal(2, x)
                split = graph.position()
                ar.scal(3, x)
                ar.scal(5, x)
            self.addCleanup(graph.close)
            self.assertEqual(split, 1)
            self.assertEqual(graph.node_types, ('kernel',) * 3)
            graph.set_enabled(slice(split, None), False)
            other = graph.clone()
            self.addCleanup(other.close)
            self.assertFalse(other.enabled(-1))
            other.set_enabled(-1, True)
            self.assertFalse(graph.enabled(-1))
            with self.assertRaises(IndexError):
                other.set_enabled(3, False)
            with self.assertRaises(RuntimeError):
                other.position()
            graph.replay()
            graph.close()
            other.replay()
            ar.synchronize()
            np.testing.assert_array_equal(x.numpy(), 20)
            storage = weakref.ref(x.numpy().base)
            x.close()
            gc.collect()
            self.assertIsNotNone(storage())
            other.close()
            gc.collect()
            self.assertIsNone(storage())
            with self.assertRaises(RuntimeError):
                other.clone()

    def test_composite_graph(self):
        with ar.Array(37) as x, ar.Array(37) as ones:
            x.numpy().fill(1)
            ones.numpy().fill(1)
            with ar.capture() as scale:
                ar.scal(2, x)
            with ar.capture() as add:
                ar.axpy(1, ones, x)
            self.addCleanup(scale.close)
            self.addCleanup(add.close)
            pair = ar.sequence(scale, add)
            self.addCleanup(pair.close)
            run = ar.sequence(pair, pair, scale)
            self.addCleanup(run.close)
            self.assertEqual(run.node_types, ('graph',) * 3)
            with self.assertRaises(ValueError):
                run.set_enabled(0, False)
            scale.set_enabled(0, False)
            with self.assertRaises(ValueError):
                ar.sequence(scale)
            with self.assertRaises(ValueError):
                ar.sequence()
            scale.close()
            add.close()
            pair.close()
            cloned = run.clone()
            self.addCleanup(cloned.close)
            run.close()
            cloned.replay()
            ar.synchronize()
            np.testing.assert_array_equal(x.numpy(), 14)

    def test_graph_dot(self):
        with tempfile.TemporaryDirectory() as tmp, ar.Array(8) as x:
            path = Path(tmp) / 'captured graph.dot'
            with ar.capture() as child:
                ar.scal(2, x)
                ar.scal(3, x)
            self.addCleanup(child.close)
            parent = ar.sequence(child, child)
            self.addCleanup(parent.close)
            child.close()
            parent.write_dot(path, parameters=True)
            text = path.read_text()
            self.assertEqual(text.count('subgraph cluster_'), 2)
            self.assertEqual(text.count('Child graph 1'), 2)
            self.assertEqual(text.count('grid='), 2)
            self.assertIn('n1_0 -> n1_1', text)
            self.assertNotIn('func=', text)
            parent.write_dot(bytes(path), handles=True)
            text = path.read_text()
            self.assertNotIn('grid=', text)
            self.assertIn('func=', text)
            with self.assertRaises(ValueError):
                parent.write_dot(str(path) + '\0ignored')
            with self.assertRaisesRegex(RuntimeError, '304'):
                parent.write_dot(tmp)
            parent.close()
            with self.assertRaises(RuntimeError):
                parent.write_dot(path)

    def test_graph_dot_repeated_children(self):
        # A tree expansion would print the leaf 4096 times. Every child
        # wrapper closes before export, so only graph-owned data survives.
        with tempfile.TemporaryDirectory() as tmp, ar.Array(8) as x:
            path = Path(tmp) / 'nested.dot'
            with ar.capture() as graph:
                ar.scal(2, x)
            try:
                for _ in range(12):
                    parent = ar.sequence(graph, graph)
                    graph.close()
                    graph = parent
                graph.write_dot(path, parameters=True)
                text = path.read_text()
                self.assertEqual(text.count('subgraph cluster_'), 13)
                self.assertEqual(text.count('Child graph '), 24)
                self.assertEqual(text.count('grid='), 1)
            finally:
                graph.close()

    def test_graph_dot_blocked_writer(self):
        # Bound the pipe below the DOT file size. Once the first bytes
        # arrive the export holds a snapshot, but must release the runtime
        # lock so another thread can destroy the original graph.
        with ar.Array(8) as x, ThreadPoolExecutor(max_workers=2) as workers:
            with ar.capture() as graph:
                for _ in range(1024):
                    ar.scal(1.25, x)
            self.addCleanup(graph.close)
            reader, writer = os.pipe()
            with os.fdopen(reader, 'rb') as data, os.fdopen(writer, 'wb') as dest:
                capacity = fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 4096)
                export = workers.submit(graph.write_dot, f'/proc/self/fd/{writer}', parameters=True)
                self.assertTrue(select.select([reader], [], [], 5)[0])
                dest.close()
                self.assertFalse(export.done())
                workers.submit(graph.close).result(timeout=5)
                text = data.read()
                export.result(timeout=5)
                self.assertGreater(len(text), capacity)
                self.assertEqual(text.count(b'grid='), 1024)
                self.assertEqual(text.count(b' -> '), 1023)
                self.assertTrue(text.endswith(b'}\n'))

    def test_capture_cleanup(self):
        with ar.Array(4) as a:
            a.numpy().fill(2)
            with self.assertRaisesRegex(ValueError, 'body failed'):
                with ar.capture() as aborted:
                    ar.scal(5, a)
                    raise ValueError('body failed')
            with self.assertRaises(RuntimeError):
                aborted.replay()
            with self.assertRaisesRegex(RuntimeError, 'nest'):
                with ar.capture(), ar.capture():
                    pass
            with self.assertRaisesRegex(RuntimeError, 'hipDeviceSynchronize'):
                with ar.capture():
                    ar.synchronize()
            with ar.capture() as ok:
                ar.scal(2, a)
            ok.replay()
            ar.synchronize()
            np.testing.assert_array_equal(a.numpy(), 4)
            ok.close()

    def test_invalid(self):
        for shape in [0, (), (7, -1), (2**20, 2**20)]:
            with self.assertRaises(ValueError):
                ar.Array(shape)
        with self.assertRaises(TypeError):
            ar.Array(4, np.float64)
        with ar.Array((3, 3)) as a, ar.Array((2, 3)) as b, ar.Array((3, 3), np.float16) as h:
            with self.assertRaisesRegex(ValueError, 'distinct'):
                ar.gemm(a, a, a)
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                ar.gemm(a, a, b)
            with self.assertRaises(TypeError):
                ar.gemm(a, a, h)
            with self.assertRaises(TypeError):
                ar.asum(h)
            with self.assertRaises(ValueError):
                ar.dot(a, b)
            with self.assertRaises(TypeError):
                ar.copy(a.numpy(), b)


if __name__ == '__main__':
    unittest.main()
