"""Compare the captured training step with independent PyTorch autograd."""
from contextlib import ExitStack
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from mapped_decoder import Decoder, initialize
import aurora_array as ar


def eager(x, w, count, rotary):
    n = (x.shape[-1],)
    h = F.rms_norm(x, n, w['pre'], eps=1.e-5)
    depth = x.size(-1) // count
    def project(name):
        a = (h @ w[name]).reshape(len(x), -1, depth).transpose(0, 1)
        if not rotary or name == 'value':
            return a
        pairs = depth // 2
        angle = torch.outer(torch.arange(len(x), dtype=x.dtype),
                            10000 ** (-2 * torch.arange(pairs, dtype=x.dtype) / depth))
        even, odd = a[..., :2*pairs:2], a[..., 1:2*pairs:2]
        rot = torch.stack((angle.cos() * even - angle.sin() * odd,
                           angle.sin() * even + angle.cos() * odd), -1)
        return torch.cat((rot.flatten(-2), a[..., 2*pairs:]), -1)
    q, k, v = map(project, ('query', 'key', 'value'))
    k = k.repeat_interleave(count // len(k), 0)
    v = v.repeat_interleave(count // len(v), 0)
    heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    skip = x + heads.transpose(0, 1).reshape_as(x) @ w['merge']
    h = F.layer_norm(skip, n, w['post'], w['shift'])
    return skip + (F.silu(h @ w['gate']) * (h @ w['up'])) @ w['down']


class Training(unittest.TestCase):
    def test_replay(self):
        torch.manual_seed(938)
        rng = np.random.default_rng(348)
        for length, width, hidden, heads, rotary, groups in [
                (1, 7, 13, 1, False, 1), (17, 15, 32, 3, True, 3),
                (65, 24, 41, 4, True, 2), (21, 15, 24, 3, True, 1)]:
            rate = .17
            initial = initialize(rng, width, hidden, groups)
            weights = {k: torch.tensor(a, dtype=torch.double, requires_grad=True)
                       for k, a in initial.items()}
            optimizer = torch.optim.SGD(weights.values(), lr=rate)
            with ExitStack() as scope:
                decoder = Decoder(scope, length, initial, rate, heads, rotary)
                for _ in range(3):
                    x = torch.randn(length, width).double().requires_grad_()
                    target = torch.randn_like(x, dtype=torch.float32).double()
                    decoder.input.numpy()[:] = x.detach().numpy()
                    decoder.target.numpy()[:] = target.numpy()
                    decoder.graph.replay()
                    optimizer.zero_grad(set_to_none=True)
                    y = eager(x, weights, heads, rotary)
                    F.mse_loss(y, target).backward()
                    optimizer.step()
                    ar.synchronize()
                    def compare(buf, t):
                        np.testing.assert_allclose(buf.numpy(), t.detach().numpy(),
                                                   rtol=4.e-5, atol=5.e-6)
                    compare(decoder.output, y)
                    compare(decoder.dx, x.grad)
                    for name, value in weights.items():
                        compare(decoder.grad[name], value.grad)
                        compare(decoder.weights[name], value)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
