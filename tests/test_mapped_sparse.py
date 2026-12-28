"""Exercise mapped CSR products, composition with BLAS and storage retention."""
from contextlib import ExitStack
import unittest

import numpy as np

import aurora_array as ar
from aurora_sparse import csr


class Sparse(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        self.rng = np.random.default_rng(74)

    def array(self, shape, dtype=np.float32):
        return self.stack.enter_context(ar.Array(shape, dtype))

    def matrix(self, base):
        rows = self.array(6, np.int32)
        cols = self.array(8, np.int32)
        vals = self.array(8)
        rows.numpy()[:] = np.array([0, 3, 3, 4, 6, 8]) + base
        cols.numpy()[:] = np.array([0, 2, 2, 1, 3, 0, 0, 2]) + base
        vals.numpy()[:] = [1, 2, -1, 4, -3, 7, 2, -5]
        return rows, cols, vals

    def test_affine(self):
        dense = np.array([[1, 0, 1, 0], [0, 0, 0, 0], [0, 4, 0, 0],
                          [7, 0, 0, -3], [2, 0, -5, 0]], dtype=np.float32)
        for base in (0, 1):
            mat = self.matrix(base)
            for shape, trans in [((4,), False), ((4, 13), False), ((13, 4), True)]:
                x = self.array(shape)
                x.numpy()[:] = self.rng.normal(size=shape)
                expected = dense @ (x.numpy().T if trans else x.numpy())
                out = self.array(expected.shape)
                out.numpy().fill(3)
                csr(*mat, x, out, alpha=-2, beta=0.5, base=base, transpose_x=trans)
                ar.synchronize()
                np.testing.assert_allclose(out.numpy(), -2 * expected + 1.5, atol=3.e-6)

    def test_graph(self):
        rows, cols, vals = self.matrix(0)
        x, tmp, w, y = [self.array(shape) for shape in [(4, 7), (5, 7), (7, 3), (5, 3)]]
        w.numpy()[:] = self.rng.integers(-3, 4, w.shape)
        with ar.capture() as graph:
            csr(rows, cols, vals, x, tmp)
            ar.gemm(tmp, w, y)
        self.stack.callback(graph.close)
        rows.close()
        cols.close()
        tmp.close()
        for i in (3, 7, -4):
            vals.numpy()[1] = i
            x.numpy()[:] = self.rng.integers(-3, 4, x.shape)
            matrix = np.array([[1, 0, i - 1, 0], [0, 0, 0, 0], [0, 4, 0, 0],
                               [7, 0, 0, -3], [2, 0, -5, 0]])
            graph.replay()
            np.testing.assert_array_equal(np.from_dlpack(y), matrix @ x.numpy() @ w.numpy())

    def test_empty_and_invalid(self):
        rows = self.array(5, np.int32)
        rows.numpy().fill(0)
        for shape in ((4,), (4, 2)):
            x, y = self.array(shape), self.array(shape)
            y.numpy().fill(3)
            csr(rows, None, None, x, y, beta=-1)
            ar.synchronize()
            np.testing.assert_array_equal(y.numpy(), -3)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                csr(rows, None, None, x, x)
            with self.assertRaises(ValueError):
                csr(rows, None, None, x, y, base=2)
            with self.assertRaises(TypeError):
                csr(x, None, None, x, y)


if __name__ == '__main__':
    unittest.main()
