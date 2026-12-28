"""Check pooling values, saved indices, overlap gradients and native fallbacks."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from aurora_backend import backend
from aurora_conv import _miopen


class Pooling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        gpu = _miopen()
        self.ops = [self.enterContext(patch.object(gpu, name, wraps=getattr(gpu, name)))
                    for name in ('pool_forward', 'pool_backward')]

    def test_training(self):
        def model(x):
            a, indices = F.max_pool2d(x, (3, 2), (1, 2), (1, 1), return_indices=True)
            b = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
            c = F.avg_pool2d(x, 3, 2, 1)
            d = F.max_pool2d(x, 2)
            return a, indices, b, c, d

        compiled = torch.compile(model, backend=backend, fullgraph=True)
        x = torch.randint(-2, 3, (2, 3, 9, 7)).float().requires_grad_()
        got, ref = compiled(x), model(x)
        torch.testing.assert_close(got, ref)
        self.assertEqual(got[1].dtype, torch.int64)
        self.assertFalse(got[1].requires_grad)
        for i in (0, 2, 3, 4):
            grad = torch.randn_like(ref[i])
            torch.testing.assert_close(torch.autograd.grad(got[i], x, grad),
                                       torch.autograd.grad(ref[i], x, grad))
        self.assertEqual([op.call_count for op in self.ops], [4, 4])

    def test_export(self):
        class Net(torch.nn.Module):
            def forward(self, x):
                return F.max_pool2d(x, 2, return_indices=True)
        x = torch.randn(3, 2, 5, 7)
        gm = torch.export.export(Net(), (x,)).run_decompositions().module()
        torch.testing.assert_close(backend(gm, [x])(x), Net()(x))
        self.assertEqual(self.ops[0].call_count, 1)

    def test_second_order(self):
        def model(x):
            return F.avg_pool2d(x, 3, 1) + F.max_pool2d(x, 3, 1)
        x = torch.randn(2, 3, 7, 5, requires_grad=True)
        def second(y):
            dx, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
            return torch.autograd.grad(dx.square().sum(), x)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        torch.testing.assert_close(second(compiled(x)), second(model(x)))
        self.assertEqual(self.ops[0].call_count, 2)

    def test_fallback(self):
        def model(x):
            return (F.max_pool2d(x, 2, 1, dilation=2),
                    F.avg_pool2d(x, 2, divisor_override=3),
                    F.max_pool2d(x, 2, ceil_mode=True))
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        x = torch.randn(3, 4, 7, 9)
        torch.testing.assert_close(compiled(x), model(x))
        self.ops[0].assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
