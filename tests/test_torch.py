"""Optional integration checks. Run with the project's python/ on PYTHONPATH."""
import unittest
import torch
from aurora_torch import bmm, mm


class TorchBridge(unittest.TestCase):
    def test_views_and_gradients(self):
        rng = torch.Generator().manual_seed(247)
        for m, n, k in [(7, 19, 13), (65, 33, 31), (0, 4, 8), (8, 9, 0), (5, 0, 7)]:
            a = torch.randn(k, m, generator=rng).t().requires_grad_()
            b = torch.randn(k, 2*n, generator=rng)[:, ::2].requires_grad_()
            actual = mm(a, b)
            expected = a @ b
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            weight = torch.randn(m, n, generator=rng)
            grads = torch.autograd.grad(actual, (a, b), weight)
            refs = torch.autograd.grad(expected, (a, b), weight)
            torch.testing.assert_close(grads, refs, atol=2e-5, rtol=2e-5)

    def test_batched_views_and_gradients(self):
        rng = torch.Generator().manual_seed(212)
        for count, m, k, n in [(5, 7, 11, 3), (1, 2, 9, 7), (0, 7, 5, 9),
                               (3, 0, 5, 2), (2, 3, 0, 5), (3, 1, 7, 0)]:
            with self.subTest(shape=(count, m, k, n)):
                a = torch.randn(count, k, m, generator=rng).mT.requires_grad_()
                b = torch.randn(count, k, 2*n, generator=rng)[:, :, ::2].requires_grad_()
                actual = bmm(a, b)
                expected = torch.bmm(a, b)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
                weight = torch.randn(count, n, m, generator=rng).mT
                grads = torch.autograd.grad(actual, (a, b), weight)
                refs = torch.autograd.grad(expected, (a, b), weight)
                torch.testing.assert_close(grads, refs, atol=2e-5, rtol=2e-5)

    def test_expanded_batch(self):
        # Share the left operand across batches. Backpropagation through sum()
        # also gives the operator a zero-stride upstream gradient.
        a = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
        b = torch.arange(40, dtype=torch.float32).reshape(5, 4, 2)
        x = a.expand(5, -1, -1)
        actual = bmm(x, b)
        expected = torch.bmm(x, b)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), a),
                                   torch.autograd.grad(expected.sum(), a))
        torch.testing.assert_close(bmm(b.mT, x.mT), expected.mT)

    def test_invalid(self):
        with self.assertRaises(TypeError):
            mm(torch.ones(3, 4).double(), torch.ones(4, 2))
        with self.assertRaises(ValueError):
            mm(torch.ones(2, 3), torch.ones(2, 4))

        with self.assertRaises(ValueError):
            bmm(torch.ones(1, 2, 3), torch.ones(4, 3, 2))
        with self.assertRaises(ValueError):
            bmm(torch.ones(2, 3), torch.ones(3, 2))

    def test_bmm_registration(self):
        rng = torch.Generator().manual_seed(178)
        a = torch.randn(3, 4, 5, generator=rng, requires_grad=True)
        b = torch.randn(3, 5, 6, generator=rng, requires_grad=True)
        torch.library.opcheck(bmm, (a, b))

    def test_compile_graph(self):
        compiled = torch.compile(mm, backend='eager', fullgraph=True)
        x = torch.arange(21, dtype=torch.float32).view(3, 7)
        torch.testing.assert_close(compiled(x, x.t()), x @ x.t())
        compiled_batch = torch.compile(bmm, backend='eager', fullgraph=True)
        y = x.expand(3, -1, -1)
        torch.testing.assert_close(compiled_batch(y, y.mT), torch.bmm(y, y.mT))


if __name__ == '__main__':
    unittest.main()
