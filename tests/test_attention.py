"""Compare compiled attention and gradients with PyTorch's CPU implementation."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from aurora_attention import attention
from aurora_backend import backend
from aurora_conv import _miopen


class Attention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        gpu = _miopen()
        self.norm = self.enterContext(patch.object(gpu, 'softmax', wraps=gpu.softmax))
        self.dnorm = self.enterContext(patch.object(gpu, 'dsoftmax', wraps=gpu.dsoftmax))
        rt = gpu.runtime
        self.products = self.enterContext(patch.object(rt, 'batched', wraps=rt.batched))
        self.transfers = self.enterContext(patch.object(rt, 'copy', wraps=rt.copy))

    def compare(self, args, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=3.e-5, atol=4.e-6)
        grad = torch.randn_like(actual)
        got = torch.autograd.grad(actual, args, grad)
        ref = torch.autograd.grad(expected, args, grad)
        for g, r in zip(got, ref):
            torch.testing.assert_close(g, r, rtol=4.e-5, atol=6.e-6)

    def test_compiled(self):
        def model(q, k, v, causal, scale):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)

        compiled = torch.compile(model, backend=backend, fullgraph=True)
        for batch, rows, keys, causal, scale in [
                ((), 7, 1, False, None), ((3,), 23, 11, True, 0.25),
                ((2, 3), 17, 137, False, None), ((2, 3), 7, 21, True, -0.25)]:
            args = [torch.randn(*batch, width, n).transpose(-2, -1).requires_grad_()
                    for n, width in [(rows, 31), (keys, 31), (keys, 23)]]
            self.compare(args, compiled(*args, causal, scale), model(*args, causal, scale))
        self.assertEqual(self.norm.call_count, 8)
        self.assertEqual(self.dnorm.call_count, 4)
        self.assertEqual(self.products.call_count, 28)
        # Only output, dQ, dK and dV are copied back for each invocation.
        self.assertEqual(sum(call.args[-1] == 2 for call in self.transfers.call_args_list), 16)

    def test_grouped_query(self):
        def model(q, k, v, causal, scale):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                                  scale=scale, enable_gqa=True)

        compiled = torch.compile(model, backend=backend, fullgraph=True)
        for batch, heads, groups, causal, scale in [
                ((), 2, 3, False, None), ((2,), 1, 4, True, .25),
                ((2, 1), 3, 2, True, -.125)]:
            args = [torch.randn(*batch, h, width, length).transpose(-2, -1).requires_grad_()
                    for h, width, length in [(heads * groups, 13, 7), (heads, 13, 11),
                                             (heads, 9, 11)]]
            self.products.reset_mock()
            self.compare(args, compiled(*args, causal, scale), model(*args, causal, scale))
            # Each product runs once per KV head, even for shared-gradient reductions.
            self.assertEqual(self.products.call_count, 7)
            for call in self.products.call_args_list:
                self.assertEqual(call.args[-1], args[1].numel() // (13 * 11))
        self.assertEqual(self.dnorm.call_count, 3)
        self.assertEqual(sum(call.args[-1] == 2 for call in self.transfers.call_args_list), 12)

    def test_grouped_second_order(self):
        q, k, v = [torch.randn(2, h, n, d, requires_grad=True)
                   for h, n, d in [(6, 5, 4), (2, 7, 4), (2, 7, 3)]]
        def second(result):
            first = torch.autograd.grad(result.sum(), (q, k, v), create_graph=True)
            return torch.autograd.grad(sum(g.square().sum() for g in first), (q, k, v))

        scores = q @ k.repeat_interleave(3, -3).transpose(-1, -2) * .5
        ref = scores.softmax(-1) @ v.repeat_interleave(3, -3)
        torch.testing.assert_close(second(attention(q, k, v, False, .5, True)), second(ref),
                                   atol=3.e-5, rtol=4.e-5)

    def test_second_order(self):
        q, k, v = [torch.randn(2, 5, 4, requires_grad=True) for _ in range(3)]
        def second(result):
            dq, = torch.autograd.grad(result.square().sum(), q, create_graph=True)
            return torch.autograd.grad(dq.square().sum(), (q, k, v))
        mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
        scores = (q @ k.transpose(-1, -2) * 0.5).masked_fill(mask, -torch.inf)
        torch.testing.assert_close(second(attention(q, k, v, True, 0.5)),
                                   second(scores.softmax(-1) @ v), atol=1.e-5, rtol=3.e-5)

    def test_fallback(self):
        def model(q, k, v, mask):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        q = torch.randn(3, 4, 5)
        for args in [(q, q, q, torch.eye(4, dtype=torch.bool)),
                     (q.double(), q.double(), q.double(), None),
                     (q, q[:1], q[:1], None)]:
            torch.testing.assert_close(compiled(*args), model(*args))
        self.norm.assert_not_called()
        self.products.assert_not_called()


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
