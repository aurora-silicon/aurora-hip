"""Check graph replay, triangle selection and mapped row-major solves."""
from itertools import product
import unittest

import numpy as np

import aurora_array as ar
from aurora_solver import cholesky, cholesky_solve, triangular, lu_factor, lu_solve, lstsq


class Solver(unittest.TestCase):
    def array(self, shape, dtype=np.float32):
        return self.enterContext(ar.Array(shape, dtype))

    def test_replay(self):
        rng = np.random.default_rng(98)
        for upper in (False, True):
            a, b, info = self.array((19, 19)), self.array((19, 7)), self.array(1, np.int32)
            av, bv, status = a.numpy(), b.numpy(), info.numpy()
            with ar.capture() as graph:
                cholesky(a, info, upper=upper)
                cholesky_solve(a, b, upper=upper)
            self.addCleanup(graph.close)
            for _ in range(3):
                x = rng.normal(size=a.shape)
                matrix = x @ x.T + np.eye(19) * 5
                rhs = rng.normal(size=b.shape)
                av[:] = matrix
                av[np.tril_indices(19, -1) if upper else np.triu_indices(19, 1)] = np.nan
                bv[:] = rhs
                status[:] = -1
                graph.replay()
                ar.synchronize()
                self.assertEqual(status[0], 0)
                np.testing.assert_allclose(matrix @ bv, rhs, atol=4.e-6)
            graph.close()
            av[:] = np.eye(19)
            av[6, 6] = -1
            cholesky(a, info)
            ar.synchronize()
            self.assertEqual(status[0], 7)

    def test_lstsq(self):
        rng = np.random.default_rng(376)
        for m, n, p in ((69, 13, 4), (7, 7, 1), (31, 1, 2)):
            at, qt = self.array((n, m)), self.array((n, m))
            tau, info = self.array(n), self.array(2, np.int32)
            b, x = self.array((m, p)), self.array((n, p))
            with ar.capture() as graph:
                lstsq(at, b, x, qt, tau, info)
            self.addCleanup(graph.close)
            for _ in range(3):
                a = rng.normal(size=(m, n)) + 5 * np.eye(m, n)
                at.numpy()[:] = a.T
                b.numpy()[:] = rng.normal(size=(m, p))
                info.numpy().fill(-1)
                graph.replay()
                ar.synchronize()
                np.testing.assert_array_equal(info.numpy(), [0, 0])
                np.testing.assert_allclose(qt.numpy() @ qt.numpy().T, np.eye(n), atol=2e-6)
                np.testing.assert_allclose(qt.numpy().T @ np.triu(at.numpy().T[:n]), a, atol=5e-6)
                expected = np.linalg.lstsq(a, b.numpy(), rcond=None)[0]
                np.testing.assert_allclose(x.numpy(), expected, atol=2e-6, rtol=2e-5)
            with self.assertRaisesRegex(ValueError, 'distinct'):
                lstsq(at, b, x, at, tau, info)
            with self.assertRaisesRegex(ValueError, 'status'):
                lstsq(at, b, x, qt, tau, self.array(1, np.int32))

    def test_lu(self):
        n = 31
        a, b, c = self.array((n, n)), self.array((4, n)), self.array(n)
        piv = self.array(n, np.int32)
        statuses = [self.array(1, np.int32) for _ in range(3)]
        rng = np.random.default_rng(37)
        with ar.capture() as graph:
            lu_factor(a, piv, statuses[0])
            lu_solve(a, piv, b, statuses[1])
            lu_solve(a, piv, c, statuses[2], transpose=True)
        self.addCleanup(graph.close)
        for shift in (1, 13, 7):
            matrix = np.roll(5 * np.eye(n) + rng.normal(scale=.15, size=a.shape), shift, axis=0)
            x, y = rng.normal(size=b.shape), rng.normal(size=c.shape)
            a.numpy()[:] = matrix
            b.numpy()[:] = x @ matrix.T
            c.numpy()[:] = matrix.T @ y
            graph.replay()
            ar.synchronize()
            for info in statuses:
                self.assertEqual(info.numpy()[0], 0)
            np.testing.assert_allclose(x, b.numpy(), atol=3.e-6)
            np.testing.assert_allclose(y, c.numpy(), atol=3.e-6)
        graph.close()
        a.numpy()[:] = np.eye(n)
        a.numpy()[4, 4] = 0
        lu_factor(a, piv, statuses[0])
        ar.synchronize()
        self.assertEqual(statuses[0].numpy()[0], 5)
        with self.assertRaises(ValueError):
            lu_solve(a, piv, self.array((n, 3)), statuses[1])

    def test_modes(self):
        rng = np.random.default_rng(329)
        a = self.array((17, 17))
        for upper, left, transpose, unit in product((False, True), repeat=4):
            raw = rng.normal(scale=.08, size=a.shape).astype(np.float32)
            raw[np.diag_indices(17)] = np.nan if unit else 1.25
            a.numpy()[:] = raw
            t = np.triu(raw) if upper else np.tril(raw)
            if unit:
                np.fill_diagonal(t, 1)
            op = t.T if transpose else t
            b = self.array((17, 6) if left else (6, 17))
            rhs = rng.normal(size=b.shape).astype(np.float32)
            b.numpy()[:] = rhs
            triangular(a, b, left=left, upper=upper, transpose=transpose,
                       unit=unit, alpha=-.75)
            ar.synchronize()
            result = op @ b.numpy() if left else b.numpy() @ op
            np.testing.assert_allclose(result, -.75 * rhs, atol=1.e-6)

    def test_right(self):
        a = self.array((5, 5))
        a.numpy()[:] = np.triu(np.arange(25).reshape(5, 5) / 100)
        unit = np.triu(a.numpy(), 1) + np.eye(5)
        for shape in [(5,), (7, 5)]:
            b = self.array(shape)
            b.numpy().fill(1)
            triangular(a, b, left=False, unit=True, upper=True, alpha=-2)
            ar.synchronize()
            np.testing.assert_allclose(b.numpy() @ unit, -2, atol=1.e-6)
        for rhs in [a, self.array(6), self.array((5, 2))]:
            with self.assertRaises(ValueError):
                triangular(a, rhs, left=False)
        with self.assertRaises(ValueError):
            cholesky(a, self.array(1))


if __name__ == '__main__':
    unittest.main()
