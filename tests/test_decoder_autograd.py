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


def eager(x, w):
    n = (x.shape[-1],)
    h = F.rms_norm(x, n, w['pre'], eps=1.e-5)
    q, k, v = (h @ w[name] for name in ('query', 'key', 'value'))
    heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    skip = x + heads @ w['merge']
    h = F.layer_norm(skip, n, w['post'], w['shift'])
    return skip + (F.silu(h @ w['gate']) * (h @ w['up'])) @ w['down']


class Training(unittest.TestCase):
    def test_replay(self):
        torch.manual_seed(938)
        rng = np.random.default_rng(348)
        for length, width, hidden in [(1, 7, 13), (17, 15, 32), (65, 24, 41)]:
            rate = .17
            initial = initialize(rng, width, hidden)
            weights = {k: torch.tensor(a, dtype=torch.double, requires_grad=True)
                       for k, a in initial.items()}
            optimizer = torch.optim.SGD(weights.values(), lr=rate)
            with ExitStack() as scope:
                decoder = Decoder(scope, length, initial, rate)
                for _ in range(3):
                    x = torch.randn(length, width).double().requires_grad_()
                    target = torch.randn_like(x, dtype=torch.float32).double()
                    decoder.input.numpy()[:] = x.detach().numpy()
                    decoder.target.numpy()[:] = target.numpy()
                    decoder.graph.replay()
                    optimizer.zero_grad(set_to_none=True)
                    y = eager(x, weights)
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
