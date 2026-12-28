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

    def test_nondifferentiable(self):
        x = torch.randn(6, 3, requires_grad=True)
        for mode in ('r', 'complete'):
            with self.assertRaisesRegex(RuntimeError, 'QR backward'):
                la.qr(x, mode)[1].sum().backward()


if __name__ == '__main__':
    unittest.main()
