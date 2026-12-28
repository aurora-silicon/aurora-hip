"""Compare compiled spatial normalization and state updates to CPU PyTorch."""
import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from aurora_backend import backend
from aurora_conv import _miopen


class BatchNorm(unittest.TestCase):
    def setUp(self):
        torch.compiler.reset()
        torch.manual_seed(135)
        gpu = _miopen()
        self.ops = [self.enterContext(patch.object(gpu, name, wraps=getattr(gpu, name)))
                    for name in ('bn_train', 'bn_eval', 'bn_grad')]

    def compare(self, a, b):
        torch.testing.assert_close(a, b, atol=2.e-5, rtol=3.e-5)

    def test_tracked(self):
        for layer, shape in [(nn.BatchNorm1d, (17, 5)), (nn.BatchNorm1d, (3, 5, 7)),
                             (nn.BatchNorm2d, (5, 5, 7, 11)), (nn.BatchNorm3d, (2, 5, 4, 5, 7))]:
            ref = layer(5, momentum=.27)
            with torch.no_grad():
                ref.weight.normal_()
                ref.bias.normal_()
            model = copy.deepcopy(ref)
            run = torch.compile(model, backend=backend, fullgraph=True)
            for training in (True, True, False):
                ref.train(training)
                model.train(training)
                x = (torch.randn(shape) * 2 + 3).requires_grad_()
                actual, expected = run(x), ref(x)
                self.compare(actual, expected)
                self.compare(model.state_dict(), ref.state_dict())
                grad = torch.randn_like(expected)
                self.compare(torch.autograd.grad(actual, (x, *model.parameters()), grad),
                             torch.autograd.grad(expected, (x, *ref.parameters()), grad))
        self.assertEqual([op.call_count for op in self.ops], [8, 4, 8])

    def test_untracked(self):
        def normalize(x):
            return F.batch_norm(x, None, None, training=True)
        run = torch.compile(normalize, backend=backend, fullgraph=True)
        x = torch.randn(4, 7, 9).requires_grad_()
        with torch.no_grad():
            x[:, 1].fill_(.5)
        ref, actual = normalize(x), run(x)
        self.compare(actual, ref)
        self.compare(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(ref.sum(), x))
        self.assertEqual([op.call_count for op in self.ops], [1, 0, 1])

    def test_higher_order(self):
        def normalize(x, w, b):
            return F.batch_norm(x, None, None, w, b, training=True, eps=.03)
        run = torch.compile(normalize, backend=backend, fullgraph=True)
        args = [torch.randn(*shape, requires_grad=True) for shape in ((4, 3, 7), (3,), (3,))]
        def derivatives(y):
            first = torch.autograd.grad(y.sin().sum(), args, create_graph=True)
            return torch.autograd.grad(sum(t.sum() for t in first), args)
        self.compare(derivatives(run(*args)), derivatives(normalize(*args)))
        self.assertEqual([op.call_count for op in self.ops], [1, 0, 1])

    def test_fallback(self):
        def f(x):
            return F.batch_norm(x, None, None, training=True)
        run = torch.compile(f, backend=backend, fullgraph=True)
        x = torch.randn(2, 4, 7, 9)
        for t in (x.double(), x.mT, x.contiguous(memory_format=torch.channels_last), x[:0]):
            self.compare(run(t), f(t))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            self.compare(run(x), f(x))
        self.ops[0].assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
