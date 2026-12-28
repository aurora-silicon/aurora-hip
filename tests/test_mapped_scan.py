"""Exercise graph capture, transposed weighted addition and segmented sums."""
import itertools
import unittest

import numpy as np

import aurora_array as ar
from aurora_scan import scan_by_key, reduce_by_key
from aurora_sort import sort_pairs


class Segments(unittest.TestCase):
    def array(self, shape, dtype=np.float32):
        return self.enterContext(ar.Array(shape, dtype))

    def test_geam(self):
        rng = np.random.default_rng(763)
        for ta, tb in itertools.product((False, True), repeat=2):
            a = self.array((11, 29) if ta else (29, 11))
            b = self.array((11, 29) if tb else (29, 11))
            out = self.array((29, 11)) if ta else a
            with ar.capture() as graph:
                ar.geam(a, b, out, alpha=.5, beta=-2, transpose_a=ta, transpose_b=tb)
            self.addCleanup(graph.close)
            for _ in range(2):
                x, y = a.numpy(), b.numpy()
                x[:] = rng.integers(-7, 7, x.shape)
                y[:] = rng.integers(-7, 7, y.shape)
                expected = .5 * (x.T if ta else x) - 2 * (y.T if tb else y)
                graph.replay()
                ar.synchronize()
                np.testing.assert_array_equal(out.numpy(), expected)
        with self.assertRaises(ValueError):
            ar.geam(a, b, a, transpose_a=True)
        with self.assertRaises(ValueError):
            ar.geam(a, b, out)

    def test_graph(self):
        rng = np.random.default_rng(311)
        n = 33037
        for dtype, initial in itertools.product((np.int32, np.uint32, np.float32), (None, 7)):
            labels = self.array(n, np.int32)
            x = self.array(n, dtype)
            y = self.array(n, dtype) if initial is None else x
            with ar.capture() as graph:
                scan_by_key(labels, x, y, initial=initial)
            self.addCleanup(graph.close)
            for period in (37, 128, 17217):
                keys = labels.numpy()
                keys[:] = np.arange(n) // period % 5 - 2
                data = x.numpy()
                data[:] = rng.integers(-8, 8, n).astype(dtype)
                expected = np.empty_like(data)
                for start in range(0, n, period):
                    part = data[start:start + period]
                    if initial is not None:
                        part = np.r_[np.array([initial], dtype=dtype), part[:-1]]
                    expected[start:start + period] = part.cumsum(dtype=dtype)
                graph.replay()
                ar.synchronize()
                np.testing.assert_array_equal(y.numpy(), expected)

    def test_coalesce(self):
        rng = np.random.default_rng(416)
        n = 16387
        keys, ordered, unique = (self.array(n, np.uint32) for _ in range(3))
        values, sorted_values, sums = (self.array(n) for _ in range(3))
        count = self.array(1, np.int32)
        with ar.capture() as graph:
            sort_pairs(keys, values, ordered, sorted_values)
            reduce_by_key(ordered, sorted_values, unique, sums, count)
        self.addCleanup(graph.close)
        for bins in (1, 129, 4096, 2**18):
            keys.numpy()[:] = rng.integers(0, bins, n)
            values.numpy()[:] = rng.integers(-15, 16, n) / 16
            expected_keys, inverse = np.unique(keys.numpy(), return_inverse=True)
            expected = np.bincount(inverse, weights=values.numpy())
            graph.replay()
            ar.synchronize()
            size = count.numpy()[0]
            self.assertEqual(size, len(expected_keys))
            np.testing.assert_array_equal(unique.numpy()[:size], expected_keys)
            np.testing.assert_array_equal(sums.numpy()[:size], expected)
        with self.assertRaises(ValueError):
            reduce_by_key(keys, values, keys, sums, count)
        with self.assertRaises(TypeError):
            reduce_by_key(keys, values, unique, sums, self.array(1))

    def test_invalid(self):
        keys, x = self.array(17, np.uint32), self.array(17)
        with self.assertRaises(ValueError):
            scan_by_key(keys, keys, keys)
        with self.assertRaises(TypeError):
            scan_by_key(x, keys, keys)
        with self.assertRaises(ValueError):
            scan_by_key(keys, x, self.array(18))


if __name__ == '__main__':
    unittest.main()
