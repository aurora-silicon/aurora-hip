"""Compare CSR message passing with a dense, differentiable CPU reference."""
import unittest
from unittest.mock import patch

import torch

import aurora_sparse
from aurora_backend import backend
from aurora_csr import csr_product, sampled_product, sampled_addmm


class CSR(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(730)
        self.ptr = torch.tensor([0, 2, 2, 5, 6])
        self.col = torch.tensor([2, 1, 0, 0, 2, 1], dtype=torch.int32)
        self.row = torch.tensor([0, 0, 2, 2, 2, 3])
        self.calls = self.enterContext(patch.object(aurora_sparse, 'csr', wraps=aurora_sparse.csr))

    def test_products(self):
        for shape in [(3,), (3, 7)]:
            val = torch.randn(6, requires_grad=True)
            x = torch.randn(*shape).requires_grad_()
            got = csr_product(self.ptr, self.col, val, x)
            dense = torch.zeros(4, 3).index_put((self.row, self.col.long()), val, accumulate=True)
            ref = dense @ x
            torch.testing.assert_close(got, ref)
            grad = torch.randn_like(ref)
            torch.testing.assert_close(torch.autograd.grad(got, (val, x), grad),
                                       torch.autograd.grad(ref, (val, x), grad))
        self.assertEqual(self.calls.call_count, 4)

    def test_sampled(self):
        left = torch.randn(11, 4).t().requires_grad_()
        right = torch.randn(3, 11, requires_grad=True)
        compiled = torch.compile(sampled_product, backend=backend, fullgraph=True)
        with patch.object(aurora_sparse, 'sampled', wraps=aurora_sparse.sampled) as sample:
            got = compiled(self.ptr, self.col, left, right)
            sample.assert_called_once()
        ref = (left @ right.T)[self.row, self.col.long()]
        torch.testing.assert_close(got, ref)
        def derivatives(y):
            first = torch.autograd.grad(y.square().sum(), (left, right), create_graph=True)
            second = torch.autograd.grad(sum(t.sum() for t in first), (left, right))
            return first, second
        torch.testing.assert_close(derivatives(got), derivatives(ref), rtol=3e-5, atol=3e-5)
        empty = sampled_product(self.ptr * 0, self.col[:0], left, right)
        empty.sum().backward()
        torch.testing.assert_close(left.grad, torch.zeros_like(left))
        torch.testing.assert_close(right.grad, torch.zeros_like(right))
        with self.assertRaises(ValueError):
            sampled_product(self.ptr, self.col.long() + 2**32, left, right)

    def test_sampled_addmm(self):
        ptr = torch.tensor([0, 2, 2, 4, 5])
        col = torch.tensor([0, 2, 0, 1, 2])
        a = torch.randn(4, 7, requires_grad=True)
        b = torch.randn(3, 7).T.requires_grad_()
        for beta in (0., -0.75):
            values = torch.randn(5) if beta else torch.full((5,), float('nan'))
            values.requires_grad_()
            pattern = torch.sparse_csr_tensor(ptr, col, values, size=(4, 3), check_invariants=True)
            got = sampled_addmm(pattern, a, b, beta=beta, alpha=-1.25)
            ref = torch.sparse.sampled_addmm(pattern.detach(), a, b, beta=beta, alpha=-1.25)
            torch.testing.assert_close(got, ref, equal_nan=True)
            row = torch.tensor([0, 0, 2, 2, 3])
            expected = -1.25 * (a @ b)[row, col]
            gradients = torch.autograd.grad(got.values().sum(), (a, b, values))
            torch.testing.assert_close(gradients[:2], torch.autograd.grad(expected.sum(), (a, b)))
            torch.testing.assert_close(gradients[2], torch.full_like(values, beta))

    def test_compiled(self):
        def model(ptr, col, val, x, w):
            return torch.tanh(csr_product(ptr, col, val, x) @ w)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        val = torch.randn(6, requires_grad=True)
        x = torch.randn(5, 3).t().requires_grad_()
        w = torch.randn(5, 2, requires_grad=True)
        got = compiled(self.ptr, self.col, val, x, w)
        ref = torch.zeros(4, 5).index_add(0, self.row, val[:, None] * x[self.col])
        ref = torch.tanh(ref @ w)
        torch.testing.assert_close(got, ref)
        def derivatives(y):
            first = torch.autograd.grad(y.square().sum(), (x, val, w), create_graph=True)
            return torch.autograd.grad(sum(g.square().sum() for g in first), (x, val, w))
        torch.testing.assert_close(derivatives(got), derivatives(ref), atol=3.e-5, rtol=3.e-5)
        self.assertGreaterEqual(self.calls.call_count, 3)

    def test_empty(self):
        x = torch.randn(5, 4, requires_grad=True)
        val = torch.empty(0, requires_grad=True)
        y = csr_product(torch.zeros(3, dtype=torch.int64), self.col[:0], val, x)
        torch.testing.assert_close(y, torch.zeros(2, 4))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))
        self.assertEqual(val.grad.numel(), 0)

    def test_invalid(self):
        for ptr, col in [(self.ptr, self.col.long() + 2**32),
                         (torch.tensor([0, 5, 1, 6]), self.col),
                         (self.ptr + 1, self.col)]:
            with self.assertRaisesRegex(ValueError, 'indices'):
                csr_product(ptr, col, torch.ones(6), torch.ones(3))
        self.calls.assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
