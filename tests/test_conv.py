"""Compare MIOpen forward execution and convolution gradients."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from aurora_conv import _miopen, conv2d
from aurora_backend import backend


class Convolution(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(3912)
        gpu = _miopen()
        self.grads = [self.enterContext(patch.object(gpu, name, wraps=getattr(gpu, name)))
                      for name in ('data', 'weights', 'dbias')]
        self.dispatch = self.enterContext(patch.object(gpu, 'run', wraps=gpu.run))

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.rng, requires_grad=True)

    def compare(self, actual, ref, args):
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)
        grad = torch.randn(ref.shape, generator=self.rng)
        inputs = tuple(t for t in args if t is not None)
        grads = torch.autograd.grad(actual, inputs, grad)
        expected = torch.autograd.grad(ref, inputs, grad)
        torch.testing.assert_close(grads, expected, atol=3e-5, rtol=3e-5)

    def test_explicit(self):
        for groups, outputs, bias in [(1, 5, True), (2, 6, False), (4, 8, True)]:
            x = self.rand(2, 4, 15, 11).transpose(2, 3)
            w = self.rand(outputs, 4 // groups, 3, 2).flip(3)
            b = self.rand(outputs * 2)[::2] if bias else None
            args = (x, w, b)
            kw = dict(stride=(1, 2), padding=(2, 1), dilation=(2, 1), groups=groups)
            self.compare(conv2d(*args, **kw), F.conv2d(*args, **kw), args)
        self.assertEqual(self.dispatch.call_count, 3)
        self.assertEqual([op.call_count for op in self.grads], [3, 3, 2])

    def test_compiled(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 6, 3, padding=1, groups=3),
                                    torch.nn.ReLU(), torch.nn.Conv2d(6, 4, 1, bias=False))
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=True)
        for width in (11, 23):
            x = self.rand(2, 3, 9, width)
            self.compare(compiled(x), model(x), (x, *model.parameters()))
        self.assertEqual(self.dispatch.call_count, 4)

    def test_aten_convolution(self):
        def forward(x, w, transposed):
            return torch.ops.aten.convolution.default(
                x, w, None, [2, 1], [1, 1], [1, 1], transposed, [0, 0], 1)

        compiled = torch.compile(forward, backend=backend, fullgraph=True)
        x, w = self.rand(2, 3, 7, 11), self.rand(3, 3, 3, 3)
        for transposed in (False, True):
            self.compare(compiled(x, w, transposed), forward(x, w, transposed), (x, w))
        self.assertEqual(self.dispatch.call_count, 1)
        self.assertEqual([op.call_count for op in self.grads], [1, 1, 0])

    def test_decomposed_export(self):
        x = self.rand(2, 4, 9, 11)
        model = torch.nn.Conv2d(4, 6, 3, groups=2)
        gm = torch.export.export(model, (x,)).run_decompositions().module()
        forward = backend(gm, [x])
        self.compare(forward(x), model(x), (x, *model.parameters()))
        self.assertEqual(self.dispatch.call_count, 1)

    def test_fallback(self):
        compiled = torch.compile(F.conv2d, backend=backend, fullgraph=True)
        x, w = self.rand(2, 3, 9, 8), self.rand(4, 3, 3, 3)
        for a, b in [(x.double(), w.double()), (x[0], w), (x[:0], w),
                     (x.to(memory_format=torch.channels_last), w)]:
            torch.testing.assert_close(compiled(a, b), F.conv2d(a, b))
        torch.testing.assert_close(compiled(x, w, padding='same'), F.conv2d(x, w, padding='same'))
        self.dispatch.assert_not_called()

    def test_fake_and_dispatch(self):
        # The fake rule must predict the same shape, strides and dtype as
        # the kernel, including for non-square strided outputs.
        from aurora_conv import _conv
        x, w = self.rand(2, 4, 9, 10), self.rand(6, 2, 3, 2)
        torch.library.opcheck(_conv, (x, w, None, [1, 2], [2, 0], [2, 1], 2),
                              test_utils=('test_schema', 'test_autograd_registration',
                                          'test_faketensor'))

    def test_bias_only(self):
        x, w = self.rand(2, 3, 4, 5).detach(), self.rand(6, 3, 1, 1).detach()
        bias = self.rand(6)
        conv2d(x, w, bias).sum().backward()
        torch.testing.assert_close(bias.grad, torch.full_like(bias, 40))
        self.assertEqual([op.call_count for op in self.grads], [0, 0, 1])

    def test_second_derivative(self):
        x, w = self.rand(1, 2, 5, 5), self.rand(3, 2, 2, 3)
        def mixed(op):
            dx, = torch.autograd.grad(op(x, w).sum(), x, create_graph=True)
            return torch.autograd.grad(dx.sum(), w)[0]
        torch.testing.assert_close(mixed(conv2d), mixed(F.conv2d))
        self.assertEqual([op.call_count for op in self.grads], [0, 0, 0])

    def test_invalid(self):
        x, w = self.rand(1, 2, 5, 5), self.rand(6, 2, 2, 3)
        for kwargs in [dict(groups=2), dict(padding=-1), dict(stride=0), dict(dilation=9),
                       dict(bias=self.rand(7))]:
            with self.assertRaises(ValueError):
                conv2d(x, w, **kwargs)
        with self.assertRaises(TypeError):
            conv2d(x.double(), w)
        self.dispatch.assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
