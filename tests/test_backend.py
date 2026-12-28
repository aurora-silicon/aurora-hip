"""Exercise the optional Dynamo backend against the shared Vulkan libraries."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from aurora_backend import backend
from aurora_torch import _backend, has_half


def compiled(fn, **options):
    return torch.compile(fn, backend=backend, fullgraph=True, **options)


class BackendTests(unittest.TestCase):
    def setUp(self):
        # Isolate Dynamo guards for builtin functions shared by unrelated tests.
        torch.compiler.reset()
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

    def test_half_products(self):
        if not has_half():
            self.skipTest('Vulkan FP16 unavailable')
        runtime = _backend()
        hgemm = self.enterContext(patch.object(runtime, 'hgemm', wraps=runtime.hgemm))
        hbatched = self.enterContext(patch.object(runtime, 'hbatched', wraps=runtime.hbatched))
        for fn, shape in [(torch.mm, ()), (torch.bmm, (3,)),
                          (lambda a, b: a @ b, ()), (torch.matmul, (3,)),
                          (lambda a, b: nn.functional.linear(a, b.t()), ())]:
            with self.subTest(fn=fn, shape=shape):
                op = hbatched if shape else hgemm
                op.reset_mock()
                x = self.rand(*shape, 5, 7).detach().half().requires_grad_()
                y = self.rand(*shape, 7, 3).detach().half().requires_grad_()
                actual = compiled(fn)(x, y)
                expected = fn(x.float(), y.float()).half()
                torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-3)
                grad = torch.randn(expected.shape, generator=self.rng).half()
                torch.testing.assert_close(torch.autograd.grad(actual, (x, y), grad),
                                           torch.autograd.grad(expected, (x, y), grad),
                                           atol=2e-3, rtol=1e-3)
                self.assertEqual(op.call_count, 3)

    def test_bfloat_products(self):
        if not has_half():
            self.skipTest('Vulkan 16-bit storage unavailable')
        rt = _backend()
        with patch.object(rt, 'gemm_ex', wraps=rt.gemm_ex) as ex:
            for op, shape in [(torch.mm, ()), (torch.bmm, (5,))]:
                x = self.rand(7, 9).detach().bfloat16().T.expand(*shape, 9, 7).requires_grad_()
                y = self.rand(*shape, 7, 10).detach().bfloat16()[..., ::2].requires_grad_()
                actual = compiled(op)(x, y)
                expected = op(x.float(), y.float()).bfloat16()
                torch.testing.assert_close(actual, expected)
                grad = torch.randn(expected.shape, generator=self.rng).bfloat16()
                torch.testing.assert_close(torch.autograd.grad(actual, (x, y), grad),
                                           torch.autograd.grad(expected, (x, y), grad))
            self.assertEqual(ex.call_count, 6)
            with patch.object(rt, 'hgemm', None):
                torch.testing.assert_close(compiled(torch.bmm)(x, y), torch.bmm(x, y))
            self.assertEqual(ex.call_count, 6)

    def test_half_native_paths(self):
        x = self.rand(5, 7).detach().half()
        y = self.rand(7, 3).detach().half()
        bias = self.rand(3).detach().half()

        def with_bias(a, b, c):
            return torch.addmm(c, a, b) + nn.functional.linear(a, b.t(), c)

        torch.testing.assert_close(compiled(with_bias)(x, y, bias), with_bias(x, y, bias))
        with patch.object(_backend(), 'hgemm', None):
            for fn, a, b in [(torch.mm, x, y), (torch.bmm, x[None], y[None])]:
                torch.testing.assert_close(compiled(fn)(a, b), fn(a, b))
        self.products.assert_not_called()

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
