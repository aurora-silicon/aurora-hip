"""Mapped radix sorting with capture and reused storage."""
import unittest
import numpy as np

import aurora_array as ar
from aurora_sort import sort_pairs


class MappedSort(unittest.TestCase):
    def test_capture(self):
        rng = np.random.default_rng(17)
        for dtype in (np.float32, np.int32, np.uint32):
            a, b, x, y = [self.enterContext(ar.Array(1031, t))
                          for t in (dtype, np.int32, dtype, np.int32)]
            keys, values, result, indices = (t.numpy() for t in (a, b, x, y))
            values[:] = np.arange(1031)
            with ar.capture() as graph:
                sort_pairs(a, b, x, y)
            self.addCleanup(graph.close)
            for _ in range(2):
                keys[:] = rng.integers(-10, 10, 1031).astype(dtype)
                graph.replay()
                ar.synchronize()
                expected = np.argsort(keys, kind='stable')
                np.testing.assert_array_equal(indices, expected)
                np.testing.assert_array_equal(result, keys[expected])
            graph.close()
            sort_pairs(a, b, x, y, descending=True)
            ar.synchronize()
            np.testing.assert_array_equal(indices, np.argsort(-keys.astype(float), kind='stable'))
            with self.assertRaises(ValueError):
                sort_pairs(a, b, x, b)
            with self.assertRaises(ValueError):
                sort_pairs(a, b, x, y, end=33)


if __name__ == '__main__':
    unittest.main()
