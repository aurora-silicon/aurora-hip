"""Cross-check graph lowering, saved statistics and gradients against PyTorch."""
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from aurora_backend import backend
from aurora_conv import _miopen


class LayerNorm(unittest.TestCase):
    def setUp(self):
        torch.compiler.reset()
        torch.manual_seed(579)
        gpu = _miopen()
        self.fwd, self.bwd = [self.enterContext(patch.object(gpu, name, wraps=getattr(gpu, name)))
                              for name in ('ln_forward', 'ln_backward')]

    def check(self, x, module):
        run = torch.compile(module, backend=backend, fullgraph=True)
        x.requires_grad_()
        params = (x, *module.parameters())
        expected = module(x)
        actual = run(x)
        torch.testing.assert_close(actual, expected, atol=4.e-5, rtol=3.e-5)
        grad = torch.randn_like(expected)
        torch.testing.assert_close(torch.autograd.grad(actual, params, grad),
                                   torch.autograd.grad(expected, params, grad),
                                   atol=5.e-5, rtol=5.e-5)

    def test_shapes(self):
        for shape, dims in [((1,), 1), ((13, 7), 2), ((3, 5, 11), 1),
                            ((2, 2, 3, 5, 7), 3), ((2, 4, 1031), 1)]:
            norm = nn.LayerNorm(shape[-dims:])
            with torch.no_grad():
                norm.weight.normal_()
                norm.bias.normal_()
            self.check(torch.randn(shape), norm)
        self.assertEqual((self.fwd.call_count, self.bwd.call_count), (5, 5))

    def test_no_affine(self):
        x = torch.randn(4, 23, 3).transpose(1, 2)
        x[0].fill_(.25)
        self.check(x, nn.LayerNorm(23, elementwise_affine=False, eps=.02))
        self.check(x, nn.LayerNorm(23, bias=False))
        self.assertEqual((self.fwd.call_count, self.bwd.call_count), (2, 2))

    def test_higher(self):
        def model(x, w, b):
            return F.layer_norm(x, (3, 7), w, b, eps=.005)
        run = torch.compile(model, backend=backend, fullgraph=True)
        args = [torch.randn(*shape, requires_grad=True) for shape in ((4, 3, 7), (3, 7), (3, 7))]
        def derivatives(y):
            first = torch.autograd.grad(y.sin().sum(), args, create_graph=True)
            return torch.autograd.grad(sum(g.square().mean() for g in first), args)
        torch.testing.assert_close(derivatives(run(*args)), derivatives(model(*args)),
                                   atol=2.e-5, rtol=3.e-5)
        self.fwd.assert_called_once()
        self.bwd.assert_called_once()

    def test_rms(self):
        gpu = _miopen()
        with patch.object(gpu, 'rms_forward', wraps=gpu.rms_forward) as fwd, \
                patch.object(gpu, 'rms_backward', wraps=gpu.rms_backward) as bwd:
            self.check(torch.randn(3, 7, 513), nn.RMSNorm(513))
            self.check(torch.randn(2, 5, 9).mT, nn.RMSNorm((9, 5), eps=.03))
            self.check(torch.randn(2, 11), nn.RMSNorm(11, elementwise_affine=False))
            self.check(torch.zeros(4, 31), nn.RMSNorm(31))
            self.assertEqual((fwd.call_count, bwd.call_count), (4, 4))

    def test_rms_higher(self):
        def model(x, w):
            return F.rms_norm(x, (3, 7), w)
        run = torch.compile(model, backend=backend, fullgraph=True)
        args = [torch.randn(*shape, requires_grad=True) for shape in ((4, 3, 7), (3, 7))]
        def derivatives(y):
            first = torch.autograd.grad(y.sin().sum(), args, create_graph=True)
            return torch.autograd.grad(sum(g.square().mean() for g in first), args)
        torch.testing.assert_close(derivatives(run(*args)), derivatives(model(*args)),
                                   atol=2.e-5, rtol=3.e-5)

    def test_fallback(self):
        model = nn.LayerNorm(7, elementwise_affine=False)
        run = torch.compile(model, backend=backend, fullgraph=True)
        x = torch.randn(3, 7)
        for t in (x.double(), x[:0], x.bfloat16()):
            torch.testing.assert_close(run(t), model(t))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            torch.testing.assert_close(run(x), model(x))
        self.fwd.assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
