"""Check two-layer message passing on three noisy synthetic communities."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import aurora_sparse
from aurora_backend import backend
from aurora_csr import csr_product
from aurora_torch import _backend


class GraphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(8, 12)
        self.output = nn.Linear(12, 3)

    def forward(self, x, ptr, col, val):
        h = torch.tanh(self.hidden(csr_product(ptr, col, val, x)))
        return self.output(csr_product(ptr, col, val, h))

    def reference(self, x, adjacency):
        h = torch.tanh(self.hidden(adjacency @ x))
        return self.output(adjacency @ h)


def main():
    torch.manual_seed(356)
    torch.set_num_threads(1)
    # Each vertex sees itself and four nearby vertices in its own ring.
    # One weak inter-ring edge makes the matrix asymmetric.
    n = 96
    rows = torch.arange(n)
    labels = rows // 32
    neighbors = [(rows + offset) % 32 + 32 * labels for offset in range(-2, 3)]
    neighbors.append((rows + 33) % n)
    col = torch.stack(neighbors, dim=1).reshape(-1)
    ptr = torch.arange(0, col.numel() + 1, 6)
    val = torch.tensor([0.19] * 5 + [0.05]).repeat(n)
    adjacency = torch.zeros(n, n)
    adjacency[rows.repeat_interleave(6), col] = val
    features = torch.randn(3, 8)[labels] + 0.85 * torch.randn(n, 8)
    held = rows % 4 == 0
    cpu = GraphNet()
    model = deepcopy(cpu)
    run = torch.compile(model, backend=backend, fullgraph=True)
    opts = [torch.optim.SGD(net.parameters(), lr=0.35) for net in (cpu, model)]
    worst = 0.

    def compare(a, b):
        nonlocal worst
        torch.testing.assert_close(a, b, atol=1.e-5, rtol=3.e-5)
        worst = max(worst, (a.detach() - b.detach()).abs().max().item())

    steps = 12
    with torch.no_grad():
        initial = F.cross_entropy(cpu.reference(features, adjacency)[held], labels[held]).item()
    with ExitStack() as scope:
        sparse = scope.enter_context(patch.object(aurora_sparse, 'csr', wraps=aurora_sparse.csr))
        blas = scope.enter_context(patch.object(_backend(), 'gemm', wraps=_backend().gemm))
        for _ in range(steps):
            results = []
            for i, opt in enumerate(opts):
                opt.zero_grad(set_to_none=True)
                x = features.clone().requires_grad_()
                y = run(x, ptr, col, val) if i else cpu.reference(x, adjacency)
                loss = F.cross_entropy(y[~held], labels[~held])
                loss.backward()
                opt.step()
                results.append((y, loss, x.grad))
            for a, b in zip(*results):
                compare(a, b)
            for a, b in zip(cpu.parameters(), model.parameters()):
                compare(a, b)
                compare(a.grad, b.grad)
        with torch.no_grad():
            y = run(features, ptr, col, val)
            compare(cpu.reference(features, adjacency), y)
            final = F.cross_entropy(y[held], labels[held]).item()
            correct = int((y[held].argmax(1) == labels[held]).sum())
        if sparse.call_count != 4 * steps + 2 or blas.call_count != 6 * steps + 2:
            raise AssertionError('incomplete hipSPARSE or hipBLAS coverage')
        if final >= initial or correct < 21:
            raise AssertionError(f'held-out loss {final}, correct {correct}/24')
        print(f'{steps} SGD steps, held-out loss {initial:.6f} to {final:.6f}, '
              f'accuracy {correct}/24, max error {worst:.3g}, '
              f'{sparse.call_count} SpMMs and {blas.call_count} SGEMMs')


if __name__ == '__main__':
    main()
