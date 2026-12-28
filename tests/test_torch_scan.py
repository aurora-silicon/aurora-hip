"""Compare segmented sums and compiled scans including higher derivatives."""
from unittest.mock import patch
import unittest

import torch
from aurora_backend import backend
import aurora_torch_scan as ops


class Prefix(unittest.TestCase):
    def test_cumsum(self):
        torch.manual_seed(754)
        def both(x):
            return torch.cumsum(x, dim=1), x.cumsum(-1)
        compiled = torch.compile(both, backend=backend, fullgraph=True)
        with patch.object(ops, '_call', wraps=ops._call) as calls:
            x = torch.randn(3, 17, 301).transpose(1, 2).requires_grad_()
            target = both(x)
            actual = compiled(x)
            self.assertEqual(calls.call_count, 2)
            torch.testing.assert_close(actual, target, atol=1e-5, rtol=2e-5)
            seed = tuple(torch.randn_like(t) for t in actual)
            torch.testing.assert_close(torch.autograd.grad(actual, x, seed),
                                       torch.autograd.grad(target, x, seed),
                                       atol=1e-5, rtol=2e-5)
            self.assertEqual(calls.call_count, 4)
            for data in (x.detach().double(), x.detach().int(), torch.empty(3, 0, 1)):
                torch.testing.assert_close(compiled(data), both(data))
            self.assertEqual(calls.call_count, 4)

    def test_integer(self):
        x = torch.tensor([2**31 - 1, 2, -1, -17] * 100, dtype=torch.int32)
        def run(x):
            return x.cumsum(0, dtype=torch.int32)
        with patch.object(ops, '_call', wraps=ops._call) as calls:
            torch.testing.assert_close(torch.compile(run, backend=backend, fullgraph=True)(x),
                                       run(x))
            self.assertEqual(calls.call_count, 1)

    def test_segments(self):
        keys = torch.tensor([4, 4, 2, 2, 4, 4, 4, 1], dtype=torch.int32)
        x = torch.arange(8.).requires_grad_()
        y = ops.scan_by_key(keys, x)
        torch.testing.assert_close(y, torch.tensor([0., 1., 2., 5., 4., 9., 15., 7.]))
        g, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
        grad, = torch.autograd.grad(g.sum(), x)
        torch.testing.assert_close(grad, torch.tensor([6., 4., 6., 4., 12., 10., 6., 2.]))
        x = torch.tensor([1., float('nan'), 2., 3., 1., 0., 7., 4.])
        torch.testing.assert_close(ops.scan_by_key(keys, x),
                                   torch.tensor([1., float('nan'), 2., 5., 1., 1., 8., 4.]),
                                   equal_nan=True)


if __name__ == '__main__':
    unittest.main()
