"""Check MIOpen normalization, backward, dispatch and fallback through PyTorch."""
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F

from aurora_backend import backend
from aurora_conv import _miopen
from aurora_softmax import softmax


class Softmax(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(424)
        m = _miopen()
        self.forward = self.enterContext(patch.object(m, 'softmax', wraps=m.softmax))
        self.backward = self.enterContext(patch.object(m, 'dsoftmax', wraps=m.dsoftmax))

    def compare(self, x, result, ref):
        torch.testing.assert_close(result, ref, atol=3.e-6, rtol=2.e-5)
        grad = torch.randn(ref.shape, generator=self.rng)
        actual, = torch.autograd.grad(result, x, grad)
        expected, = torch.autograd.grad(ref, x, grad)
        torch.testing.assert_close(actual, expected, atol=8.e-6, rtol=2.e-5)

    def test_axes(self):
        for shape, dim in [((1,), 0), ((19, 257), -1), ((5, 31, 17), 1),
                           ((2, 7, 13, 3), 0), ((2, 1, 3, 4, 5), -3)]:
            x = torch.randn(shape, generator=self.rng) * 3 + 1000
            x = x.transpose(0, -1).contiguous().transpose(0, -1).requires_grad_()
            for log in (False, True):
                reference = torch.log_softmax if log else torch.softmax
                self.compare(x, softmax(x, dim, log), reference(x, dim))
        self.assertEqual((self.forward.call_count, self.backward.call_count), (10, 10))

    def test_compile(self):
        def model(x):
            return (x.softmax(-1) + torch.softmax(x, dim=1) + F.log_softmax(x, dim=0)
                    + torch.ops.aten._log_softmax.default(x, -1, False))

        x = torch.randn((5, 13), generator=self.rng, requires_grad=True)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        self.compare(x, compiled(x), model(x))
        self.assertEqual((self.forward.call_count, self.backward.call_count), (4, 4))

    def test_second_order(self):
        x = torch.randn((3, 7), generator=self.rng, requires_grad=True)
        for log in (False, True):
            def second(y):
                dx, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
                return torch.autograd.grad(dx.square().sum(), x)[0]
            op = torch.log_softmax if log else torch.softmax
            torch.testing.assert_close(second(softmax(x, 1, log)), second(op(x, 1)),
                                       atol=1.e-5, rtol=2.e-5)

    def test_fallback(self):
        def model(x):
            return x.softmax(-1), F.log_softmax(x, dim=0, dtype=torch.float64)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        for x in (torch.ones(0, 4), torch.ones(4, dtype=torch.float64), torch.tensor(1.)):
            torch.testing.assert_close(compiled(x), model(x))
        self.forward.assert_not_called()
        with self.assertRaises(IndexError):
            softmax(torch.ones(2, 3), -3)
        with self.assertRaises(TypeError):
            softmax(torch.ones(2).double(), 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
