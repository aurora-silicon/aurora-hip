"""Verify compiled complex products and spectral adjoints against eager PyTorch."""
import unittest
from unittest.mock import patch

import torch

import aurora_fft
from aurora_backend import backend
from aurora_torch import _backend


class Spectral(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(133)
        self.fft = self.enterContext(patch.object(aurora_fft, 'fft', wraps=aurora_fft.fft))

    def check(self, ref, got, inputs):
        torch.testing.assert_close(got, ref, rtol=3.e-5, atol=2.e-5)
        grad = torch.randn_like(ref)
        torch.testing.assert_close(torch.autograd.grad(got, inputs, grad),
                                   torch.autograd.grad(ref, inputs, grad),
                                   rtol=3.e-5, atol=2.e-5)

    def test_spectral(self):
        for shape in [(3, 2, 32), (4, 16)]:
            suffix = '2' if len(shape) == 2 else ''
            for kind in ('fft', 'ifft', 'rfft', 'irfft'):
                op = getattr(torch.fft, kind + suffix)
                size = (*shape[:-1], shape[-1] // 2 + 1) if kind == 'irfft' else shape
                dtype = torch.float32 if kind == 'rfft' else torch.complex64
                x = torch.randn(size, dtype=dtype, requires_grad=True)
                def model(data):
                    return op(data, norm='ortho')
                compiled = torch.compile(model, backend=backend, fullgraph=True)
                self.check(model(x), compiled(x), (x,))
        self.assertEqual(self.fft.call_count, 16)

    def test_image_batch(self):
        def model(x):
            return torch.fft.irfft2(x, s=(8, 16))
        x = torch.randn(2, 3, 8, 9, dtype=torch.complex64, requires_grad=True)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        self.check(model(x), compiled(x), (x,))
        self.assertEqual(self.fft.call_count, 2)

    def test_permuted_axes(self):
        def model(x):
            return torch.fft.fft(x, dim=0), torch.fft.rfft2(x, dim=(2, 0))
        x = torch.randn(8, 3, 16, requires_grad=True)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        for ref, got in zip(model(x), compiled(x)):
            self.check(ref, got, (x,))
        self.assertEqual(self.fft.call_count, 4)

    def test_norms(self):
        def model(x):
            return (torch.fft.fft(x), torch.fft.ifft(x), torch.fft.fft(x, norm='forward'),
                    torch.fft.ifft(x, norm='forward'))
        x = torch.randn(5, 64, dtype=torch.complex64).conj()
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        torch.testing.assert_close(compiled(x), model(x), atol=2.e-5, rtol=2.e-5)
        self.assertEqual(self.fft.call_count, 4)

    def test_complex_products(self):
        rt = _backend()
        for batch, name in [((), 'cgemm'), ((3,), 'cbatched')]:
            x = torch.randn(*batch, 8, 5, dtype=torch.complex64, requires_grad=True)
            w = torch.randn(*batch, 4, 5, dtype=torch.complex64, requires_grad=True)
            def model(x, w):
                return x @ w.mH
            with patch.object(rt, name, wraps=getattr(rt, name)) as calls:
                compiled = torch.compile(model, backend=backend, fullgraph=True)
                self.check(model(x, w), compiled(x, w), (x, w))
                self.assertEqual(calls.call_count, 3)

    def test_frequency_filter(self):
        def model(x, w):
            return torch.fft.irfft(torch.fft.rfft(x) * w, n=64)
        x = torch.randn(3, 64, requires_grad=True)
        w = torch.randn(33, dtype=torch.complex64, requires_grad=True)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        self.check(model(x, w), compiled(x, w), (x, w))
        self.assertEqual(self.fft.call_count, 4)

    def test_second_derivative(self):
        def model(x):
            return torch.fft.rfft2(x, norm='ortho').abs().square().sum()
        def second(y):
            dx, = torch.autograd.grad(y, x, create_graph=True)
            return torch.autograd.grad(dx.square().sum(), x)
        x = torch.randn(3, 8, 16, requires_grad=True)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        torch.testing.assert_close(second(compiled(x)), second(model(x)), atol=3.e-5, rtol=3.e-5)
        self.assertGreaterEqual(self.fft.call_count, 3)

    def test_broadcast_conjugate(self):
        def model(a, b):
            return torch.bmm(a, b.conj().expand(5, -1, -1))
        a = torch.randn(5, 3, 7, dtype=torch.complex64, requires_grad=True)
        b = torch.randn(1, 7, 4, dtype=torch.complex64, requires_grad=True)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        rt = _backend()
        with patch.object(rt, 'cbatched', wraps=rt.cbatched) as calls:
            self.check(model(a, b), compiled(a, b), (a, b))
            self.assertEqual(calls.call_count, 3)
            # PyTorch may materialize a lazy conjugate before custom-op
            # dispatch. Check broadcast storage with resolved input too.
            calls.reset_mock()
            self.check(model(a, b.conj()), compiled(a, b.conj()), (a, b))
            self.assertEqual(calls.call_args_list[0].args[9], 0)

    def test_native_fallback(self):
        def model(x):
            return (torch.fft.fft(x), torch.fft.rfft(x, n=16), torch.fft.rfft(x, dim=0),
                    torch.fft.rfft2(x))
        x = torch.randn(3, 4, 7)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        torch.testing.assert_close(compiled(x), model(x))
        self.fft.assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
