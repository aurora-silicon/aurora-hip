"""Compare dense solver outputs and derivatives with eager CPU PyTorch."""
from itertools import product
import unittest
from unittest.mock import patch

import torch

import aurora_linalg as la
from aurora_backend import backend


class Dense(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(312)
        torch.set_num_threads(1)
        self.a = torch.randn(13, 13)
        self.a = (self.a.T @ self.a + torch.eye(13) * 5).requires_grad_()
        self.b = torch.randn(4, 13).T.requires_grad_()

    def check(self, actual, expected, inputs):
        def close(x, y):
            torch.testing.assert_close(x, y, rtol=4.e-5, atol=2.e-5)
        close(actual, expected)
        self.assertEqual(actual.stride(), expected.stride())
        v = torch.randn_like(expected)
        def derivatives(result):
            grads = torch.autograd.grad(result, inputs, v, create_graph=True)
            second = torch.autograd.grad(sum(g.square().sum() for g in grads), inputs)
            return grads, second
        close(derivatives(actual), derivatives(expected))

    def test_triangular(self):
        for upper, left, unit in product((False, True), repeat=3):
            a = (self.a.detach() * .01 + torch.eye(13)).requires_grad_()
            b = self.b if left else self.b.T
            ref = torch.linalg.solve_triangular(a, b, upper=upper, left=left, unitriangular=unit)
            self.check(la.triangular(a, b, upper, left, unit), ref, (a, b))

    def test_triangular_vector(self):
        solver = la._solver()
        with (patch.object(solver, 'trsv', wraps=solver.trsv) as calls,
              patch.object(solver, 'trsm', side_effect=AssertionError('matrix path'))):
            for upper, left, unit in product((False, True), repeat=3):
                a = (self.a.detach() * .01 + torch.eye(13)).requires_grad_()
                b = self.b[:, :1] if left else self.b[:, :1].T
                ref = torch.linalg.solve_triangular(a, b, upper=upper, left=left, unitriangular=unit)
                calls.reset_mock()
                actual = la.triangular(a, b, upper, left, unit)
                calls.assert_called_once()
                self.assertEqual(calls.call_args.args[2], 111 if left else 112)
                self.check(actual, ref, (a, b))

    def test_factor_and_solve(self):
        for upper in (False, True):
            chol = torch.linalg.cholesky(self.a, upper=upper)
            self.check(la.cholesky(self.a, upper), chol, (self.a,))
            f = chol.detach().requires_grad_()
            self.check(la.cholesky_solve(self.b, f, upper),
                       torch.cholesky_solve(self.b, f, upper=upper), (self.b, f))

    def test_compiled(self):
        def predict(a, b):
            l = torch.linalg.cholesky(a)
            return torch.cholesky_solve(b, l) + torch.linalg.solve_triangular(l, b, upper=False)
        solver = la._solver()
        calls = [self.enterContext(patch.object(solver, name, wraps=getattr(solver, name)))
                 for name in ('factor', 'solve', 'trsm')]
        compiled = torch.compile(predict, backend=backend, fullgraph=True)
        result = compiled(self.a, self.b)
        self.assertEqual([f.call_count for f in calls], [1, 1, 1])
        self.check(result, predict(self.a, self.b), (self.a, self.b))
        for f in calls:
            f.reset_mock()
        for a, b in [(self.a.double(), self.b.double()),
                     (self.a[None], self.b[None]), (torch.eye(257), torch.ones(257, 2))]:
            torch.testing.assert_close(compiled(a, b), predict(a, b))
        self.assertFalse(any(f.called for f in calls))

    def test_general_solve(self):
        # A row permutation forces nontrivial pivoting. The perturbation
        # ensures that the coefficient matrix is not symmetric.
        a = (torch.eye(13) * 3 + .1 * torch.randn(13, 13)).roll(4, 0).requires_grad_()
        for left, b in [(True, self.b), (True, self.b[:, 1]), (False, self.b.T)]:
            ref = torch.linalg.solve(a, b, left=left)
            self.check(la.solve(a, b, left=left), ref, (a, b))

    def test_lu_workgroup_boundaries(self):
        torch.manual_seed(293)
        for n in (1, 2, 17, 127, 128, 129, 255, 256):
            a = (4 * torch.eye(n) + .02 * torch.randn(n, n)).roll(n // 2, 0)
            b = torch.randn(n, 5)
            for left, rhs in [(True, b), (False, b.T)]:
                solution = la.solve(a, rhs, left=left)
                reference = torch.linalg.solve(a.double(), rhs.double(), left=left)
                torch.testing.assert_close(solution.double(), reference, atol=3.e-6, rtol=1.e-5)

    def test_lu_reuse(self):
        def model(a, b):
            return torch.linalg.solve(a, b) + torch.linalg.inv(a) @ b
        solver = la._solver()
        calls = [self.enterContext(patch.object(solver, name, wraps=getattr(solver, name)))
                 for name in ('getrf', 'getrs')]
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        a, b = self.a.roll(3, 0), self.b
        expected, actual = model(a, b), compiled(a, b)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(expected)
        torch.testing.assert_close(torch.autograd.grad(actual, (a, b), grad),
                                   torch.autograd.grad(expected, (a, b), grad))
        self.assertEqual([f.call_count for f in calls], [2, 4])
        for x, y in [(a.double(), b.double()), (a[None], b[None])]:
            torch.testing.assert_close(compiled(x, y), model(x, y))
        self.assertEqual([f.call_count for f in calls], [2, 4])

    def test_failure(self):
        with self.assertRaisesRegex(torch.linalg.LinAlgError, 'pivot 2'):
            la.solve(torch.diag(torch.tensor([1., 0., 2.])), torch.ones(3))
        with self.assertRaisesRegex(torch.linalg.LinAlgError, 'minor 2'):
            la.cholesky(torch.diag(torch.tensor([1., -1., 2.])), False)
        with self.assertRaises(ValueError):
            la.cholesky(torch.eye(257), False)
        with self.assertRaises(ValueError):
            la.triangular(self.a, self.b, True, False, False)


if __name__ == '__main__':
    unittest.main()
