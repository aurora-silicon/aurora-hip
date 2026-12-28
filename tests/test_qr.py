"""Exercise Householder QR through compiled PyTorch and its adjoint."""
import unittest
from unittest.mock import patch

import torch
import aurora_linalg as la
from aurora_backend import backend


class QR(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(263)

    def test_shapes(self):
        solver = la._solver()
        for m, n in ((1, 1), (17, 7), (7, 17), (16, 16)):
            a = torch.randn(n, m).T
            for mode in ('reduced', 'complete', 'r'):
                with self.subTest(m=m, n=n, mode=mode), patch.object(
                        solver, 'orgqr', wraps=solver.orgqr) as form_q:
                    q, r = la.qr(a, mode)
                    ref = torch.linalg.qr(a, mode)
                    self.assertEqual(form_q.call_count, int(mode != 'r'))
                    self.assertEqual(q.stride(), ref.Q.stride())
                    self.assertEqual(r.stride(), ref.R.stride())
                    torch.testing.assert_close(r, ref.R)
                    self.assertEqual(torch.count_nonzero(r.tril(-1)), 0)
                    if mode != 'r':
                        torch.testing.assert_close(q.T @ q, torch.eye(q.size(1)))
                        torch.testing.assert_close(q @ r, a)

    def test_adjoint(self):
        run = torch.compile(lambda a: torch.linalg.qr(a), backend=backend, fullgraph=True)
        solver = la._solver()
        with patch.object(solver, 'geqrf', wraps=solver.geqrf) as factor:
            for m, n in ((9, 5), (5, 9), (5, 5)):
                x = (torch.randn(m, n) + 6 * torch.eye(m, n)).requires_grad_()
                direction = torch.randn_like(x)
                ref = torch.linalg.qr(x)
                seed = tuple(torch.randn_like(t) for t in ref)

                def derivatives(pair):
                    g, = torch.autograd.grad(pair, x, seed, create_graph=True)
                    return g, torch.autograd.grad(g, x, direction)[0]

                actual = run(x)
                torch.testing.assert_close(actual, ref)
                torch.testing.assert_close(derivatives(actual), derivatives(ref),
                                           atol=2e-5, rtol=2e-4)
            self.assertEqual(factor.call_count, 3)
            for other in (torch.randn(257, 3), torch.randn(4, 5).double(),
                          torch.randn(2, 5, 3), torch.empty(0, 4)):
                torch.testing.assert_close(run(other), torch.linalg.qr(other))
            self.assertEqual(factor.call_count, 3)

    def test_least_squares(self):
        solve = torch.compile(la.lstsq, backend=backend, fullgraph=True)
        for m, n, rhs in ((33, 6, ()), (73, 17, (5,)), (6, 6, (1,))):
            a = (torch.randn(n, m).T + 7 * torch.eye(m, n)).requires_grad_()
            b = torch.randn(*rhs, m).reshape(-1, m).T.reshape(m, *rhs).requires_grad_()
            actual = solve(a, b)
            ref = torch.linalg.lstsq(a, b, driver='gels').solution
            torch.testing.assert_close(actual, ref)
            seed = torch.randn_like(ref)
            torch.testing.assert_close(torch.autograd.grad(actual, (a, b), seed),
                                       torch.autograd.grad(ref, (a, b), seed),
                                       atol=1e-5, rtol=1e-4)
        for a, b in ((torch.randn(3, 5), torch.randn(3)),
                     (torch.randn(5, 3), torch.randn(6)),
                     (torch.randn(5, 3), torch.randn(5).double())):
            with self.assertRaises(ValueError):
                la.lstsq(a, b)

    def test_randomized(self):
        torch.manual_seed(339)
        for _ in range(50):
            m, n = torch.randint(1, 257, (2,)).tolist()
            # Shift the leading block away from singularity to compare
            # adjoints without amplifying small changes in the factors.
            a = torch.randn(m, n) + 22 * torch.eye(m, n)
            q, r = la.qr(a, 'reduced')
            self.assertLess((q @ r - a).norm() / a.norm(), 4e-5)
            self.assertLess((q.T @ q - torch.eye(min(m, n))).abs().max(), 4e-5)
            if m < n:
                a = a.T
            a.requires_grad_()
            b = torch.randn(max(m, n), 3, requires_grad=True)
            y = la.lstsq(a, b)
            ref = torch.linalg.lstsq(a, b, driver='gels').solution
            seed = torch.randn_like(y)
            actual = torch.autograd.grad(y, (a, b), seed)
            expected = torch.autograd.grad(ref, (a, b), seed)
            for value, target in zip((y.detach(), *actual), (ref.detach(), *expected)):
                self.assertLess((value - target).norm() / target.norm(), 4e-5)

    def test_nondifferentiable(self):
        x = torch.randn(6, 3, requires_grad=True)
        for mode in ('r', 'complete'):
            with self.assertRaisesRegex(RuntimeError, 'QR backward'):
                la.qr(x, mode)[1].sum().backward()


if __name__ == '__main__':
    unittest.main()
