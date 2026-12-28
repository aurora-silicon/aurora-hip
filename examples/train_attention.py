"""Train a causal multi-head attention layer to estimate running means."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from aurora_backend import backend
from aurora_conv import _miopen
from aurora_torch import _backend


class PrefixMean(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(6, 3 * 3 * 8, bias=False)
        self.output = nn.Linear(3 * 8, 6, bias=False)

    def forward(self, x):
        batch, length, _ = x.shape
        packed = self.project(x).view(batch, length, 3, 3, 8)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.output(result.transpose(1, 2).reshape(batch, length, 24))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(197)
    cpu = PrefixMean()
    model = deepcopy(cpu)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    opts = [torch.optim.SGD(net.parameters(), lr=0.45, momentum=0.7) for net in (cpu, model)]
    steps = 16
    worst = 0.

    def compare(a, b):
        nonlocal worst
        torch.testing.assert_close(a, b, rtol=3.e-5, atol=5.e-6)
        worst = max(worst, (a.detach() - b.detach()).abs().max().item())

    def batch():
        x = torch.randn(9, 13, 6)
        return x, x.cumsum(1) / torch.arange(1, 14).view(1, -1, 1)

    held, target = batch()
    with torch.no_grad():
        initial = F.mse_loss(cpu(held), target).item()
    with ExitStack() as scope:
        calls = {}
        for obj, names in [(_backend(), ('gemm', 'batched')), (_miopen(), ('softmax', 'dsoftmax'))]:
            for name in names:
                calls[name] = scope.enter_context(patch.object(obj, name, wraps=getattr(obj, name)))
        for _ in range(steps):
            inputs, labels = batch()
            results = []
            for opt, net in zip(opts, (cpu, compiled)):
                opt.zero_grad(set_to_none=True)
                x = inputs.clone().requires_grad_()
                y = net(x)
                loss = F.mse_loss(y, labels)
                loss.backward()
                opt.step()
                results.append((y, loss, x.grad))
            for a, b in zip(*results):
                compare(a, b)
            for a, b in zip(cpu.parameters(), model.parameters()):
                compare(a.grad, b.grad)
                compare(a, b)
        with torch.no_grad():
            result = compiled(held)
            compare(result, cpu(held))
            final = F.mse_loss(result, target).item()
        if final >= 0.5 * initial:
            raise AssertionError(f'held-out error did not halve ({initial} to {final})')
        counts = {key: op.call_count for key, op in calls.items()}
        if counts != dict(gemm=6 * steps + 2, batched=7 * steps + 2,
                          softmax=2 * steps + 1, dsoftmax=steps):
            raise AssertionError(f'unexpected library calls {counts}')
        print(f'{steps} SGD steps, held-out MSE {initial:.7f} to {final:.7f}, '
              f'max absolute difference {worst:.3g}, {counts}')


if __name__ == '__main__':
    main()
