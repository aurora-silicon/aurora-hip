"""Check stable values, source indices and permutation gradients."""
import unittest
from unittest.mock import patch

import torch

from aurora_backend import backend
import aurora_torch_sort as ops


class Stable(unittest.TestCase):
    def test_sort(self):
        torch.manual_seed(42)
        def sort(x, descending):
            return torch.sort(x, stable=True, descending=descending)
        run = torch.compile(sort, backend=backend, fullgraph=True)
        with patch.object(ops, '_call', wraps=ops._call) as calls:
            for descending in (False, True):
                keys = torch.randint(-30, 30, (1031, 2), dtype=torch.int32)[:, 0]
                torch.testing.assert_close(run(keys, descending), sort(keys, descending))
                x = keys.float()
                x[:4] = torch.tensor([-0., 0., float('inf'), -float('inf')])
                x.requires_grad_()
                actual, ref = run(x, descending), sort(x, descending)
                torch.testing.assert_close(actual, ref)
                self.assertTrue(torch.equal(actual.values.signbit(), ref.values.signbit()))
                grad = torch.randn_like(x)
                torch.testing.assert_close(torch.autograd.grad(actual.values, x, grad),
                                           torch.autograd.grad(ref.values, x, grad))
            self.assertEqual(calls.call_count, 4)

    def test_argsort(self):
        def rank(x):
            return torch.argsort(x, stable=True), x.argsort(stable=True, descending=True)
        x = torch.tensor([3., -2., 0., 0., 2., -2.])
        with patch.object(ops, '_call', wraps=ops._call) as calls:
            result = torch.compile(rank, backend=backend, fullgraph=True)(x)
            torch.testing.assert_close(result, rank(x))
            self.assertEqual(calls.call_count, 2)

    def test_fallback(self):
        def sort(x):
            return x.sort(stable=True)
        run = torch.compile(sort, backend=backend, fullgraph=True)
        with patch.object(ops, '_call', side_effect=AssertionError('unexpected GPU sort')):
            for x in (torch.randn(3, 4), torch.randn(9).double(), torch.empty(0),
                      torch.tensor([float('nan'), 1., float('-nan')])):
                torch.testing.assert_close(run(x), sort(x), equal_nan=True)


if __name__ == '__main__':
    unittest.main()
