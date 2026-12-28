"""Exercise the optional Dynamo backend against the shared Vulkan libraries."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from aurora_backend import backend
from aurora_torch import _backend


def compiled(fn, **options):
    return torch.compile(fn, backend=backend, fullgraph=True, **options)


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(493)
        # Correct outputs alone cannot distinguish Vulkan from a CPU fallback.
        runtime = _backend()
        self.products = self.enterContext(patch.object(runtime, 'multiply', wraps=runtime.multiply))

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.rng, requires_grad=True)

    def compare(self, actual, expected, inputs):
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        weight = torch.randn(expected.shape, generator=self.rng)
        grads = torch.autograd.grad(actual, inputs, weight)
        refs = torch.autograd.grad(expected, inputs, weight)
        torch.testing.assert_close(grads, refs, atol=3e-5, rtol=3e-5)

    def test_products(self):
        def model(a, b):
            return (torch.mm(input=a, mat2=b) + a.mm(b) + a @ b
                    + torch.ops.aten.mm.default(a, b)).sin()

        a, b = self.rand(3, 7), self.rand(7, 4)
        self.compare(compiled(model)(a, b), model(a, b), (a, b))
        self.assertEqual(self.products.call_count, 12)

    def test_bmm(self):
        def model(x, y):
            return torch.bmm(x, y) + x.bmm(y) + x.matmul(y)

        x, y = self.rand(5, 3, 7), self.rand(5, 7, 4)
        self.compare(compiled(model)(x, y), model(x, y), (x, y))
        self.assertEqual(self.products.call_count, 9)

    def test_addmm(self):
        def model(bias, x, y):
            return torch.addmm(bias, x, y, alpha=-0.5, beta=0.25) + bias.addmm(x, y)

        args = self.rand(4), self.rand(3, 7), self.rand(7, 4)
        self.compare(compiled(model)(*args), model(*args), args)
        self.assertEqual(self.products.call_count, 6)

    def test_ignored_bias(self):
        def model(bias, x, y):
            return torch.addmm(bias, x, y, beta=0)

        args = torch.full((4,), float('nan'), requires_grad=True), self.rand(3, 7), self.rand(7, 4)
        self.compare(compiled(model)(*args), model(*args), args)
        self.assertEqual(self.products.call_count, 3)

    def test_network(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            model = nn.Sequential(nn.Linear(7, 11), nn.ReLU(), nn.Linear(11, 4, bias=False))
        run = compiled(model, dynamic=True)
        for shape in [(2, 5, 7), (3, 9, 7), (7,), (0, 7)]:
            x = self.rand(*shape)
            self.compare(run(x), model(x), (x, *model.parameters()))
        self.assertEqual(self.products.call_count, 24)

    def test_fallback(self):
        def model(a, b):
            return (a @ b).cos()

        run = compiled(model)
        for a, b in [(torch.ones(2, 3).double(), torch.ones(3, 4).double()),
                     (self.rand(3), self.rand(3, 4)),
                     (self.rand(1, 2, 3), self.rand(5, 3, 4))]:
            torch.testing.assert_close(run(a, b), model(a, b))
        x, y = self.rand(3, 4), self.rand(4, 5)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            torch.testing.assert_close(run(x, y), model(x, y))
        self.products.assert_not_called()

    def test_mixed_graph(self):
        def model(x, y):
            return torch.mm(x, y).double() + torch.mm(x.double(), y.double())

        args = self.rand(4, 2), self.rand(2, 3)
        self.compare(compiled(model)(*args), model(*args), args)
        self.assertEqual(self.products.call_count, 3)

    def test_zero_alpha(self):
        def model(bias, x, y):
            return torch.addmm(bias, x, y, alpha=0)

        args = torch.ones(4), torch.full((3, 7), float('nan')), torch.ones(7, 4)
        torch.testing.assert_close(compiled(model)(*args), model(*args))
        self.products.assert_not_called()

    def test_out(self):
        def model(a, b, out):
            return torch.mm(a, b, out=out)

        x, y, out = torch.ones(2, 3), torch.ones(3, 4), torch.empty(2, 4)
        self.assertIs(compiled(model)(x, y, out), out)
        torch.testing.assert_close(out, x @ y)
        self.products.assert_not_called()


if __name__ == '__main__':
    unittest.main()
