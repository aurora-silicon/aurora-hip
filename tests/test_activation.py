"""Check graph activation dispatch, gradients and PyTorch fallbacks."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from aurora_backend import backend
from aurora_conv import _miopen


class Activation(unittest.TestCase):
    def setUp(self):
        gpu = _miopen()
        self.ops = [self.enterContext(patch.object(gpu, name, wraps=getattr(gpu, name)))
                    for name in ('activate', 'dactivate')]

    def test_compiled(self):
        def model(x):
            return x.tanh() + torch.sigmoid(x) + F.relu(x) + torch.ops.aten.relu.default(x)

        compiled = torch.compile(model, backend=backend, fullgraph=True)
        x = torch.linspace(-100, 100, 10001, requires_grad=True)
        actual, reference = compiled(x), model(x)
        torch.testing.assert_close(actual, reference, atol=1.e-6, rtol=2.e-6)
        grad = torch.linspace(-1, 1, x.numel())
        torch.testing.assert_close(torch.autograd.grad(actual, x, grad),
                                   torch.autograd.grad(reference, x, grad),
                                   atol=1.e-6, rtol=2.e-6)
        self.assertEqual([op.call_count for op in self.ops], [4, 4])

    def test_higher_order(self):
        x = torch.linspace(-3, 3, 51, requires_grad=True)
        def second(y):
            dx, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
            return torch.autograd.grad(dx.sum(), x)
        def model(x):
            return torch.tanh(x) * x.sigmoid() + x.relu()
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        torch.testing.assert_close(second(compiled(x)), second(model(x)), atol=2.e-6, rtol=5.e-6)
        self.assertEqual(self.ops[0].call_count, 3)

    def test_gates(self):
        def model(x):
            return F.silu(x), F.gelu(x), F.gelu(x, approximate='tanh')
        run = torch.compile(model, backend=backend, fullgraph=True)
        x = torch.linspace(-15, 15, 7013, requires_grad=True)
        for got, ref in zip(run(x), model(x)):
            torch.testing.assert_close(got, ref, atol=3.e-6, rtol=2.e-6)
            grad = torch.cos(x.detach())
            torch.testing.assert_close(torch.autograd.grad(got, x, grad),
                                       torch.autograd.grad(ref, x, grad),
                                       atol=3.e-6, rtol=3.e-6)
        self.assertEqual([op.call_count for op in self.ops], [3, 3])
        def second(y):
            dx, = torch.autograd.grad(y.sin().sum(), x, create_graph=True)
            return torch.autograd.grad(dx.sum(), x)
        for got, ref in zip(run(x), model(x)):
            torch.testing.assert_close(second(got), second(ref), atol=6.e-6, rtol=5.e-6)

    def test_fallback(self):
        def model(x):
            return F.relu(x, inplace=True), torch.tanh(x)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        for x in (torch.empty(0), torch.arange(-3., 4.).double(), torch.randn(4, 2).t()):
            expected = model(x.clone())
            got = compiled(x)
            torch.testing.assert_close(got, expected)
            self.assertEqual(got[0].data_ptr(), x.data_ptr())
        self.ops[0].assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
