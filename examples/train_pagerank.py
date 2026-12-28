"""Infer a random walk's continuation probability from observed rankings."""
from unittest.mock import patch

import torch

from aurora_backend import backend
from aurora_linalg import _solver


def rank(transition, restart, continuation):
    # Columns are distributions. One factorization handles all restarts.
    identity = torch.eye(transition.size(0))
    return torch.linalg.solve(identity - continuation * transition,
                              (1 - continuation) * restart)


def observations(transition, restart):
    # Generate observations independently, via a double-precision Markov chain.
    scores = restart.double()
    for _ in range(200):
        scores = .81 * (transition.double() @ scores) + .19 * restart.double()
    return scores.float()


def train(model, transition, restart, target):
    continuation = torch.tensor(.42, requires_grad=True)
    history = []
    for _ in range(20):
        prediction = model(transition, restart, continuation)
        loss = (prediction - target).square().sum(0).mean()
        grad, = torch.autograd.grad(loss, continuation)
        history.append(torch.stack((continuation.detach().clone(), loss.detach(), grad)))
        with torch.no_grad():
            continuation.sub_(.21 * grad)
    return torch.stack(history), continuation.detach()


if __name__ == '__main__':
    torch.set_num_threads(1)
    n = 53
    transition = torch.zeros(n, n)
    j = torch.arange(n)
    transition[(j + 1) % n, j] = .4
    transition.index_put_(((j * 7 + 3) % n, j), torch.full((n,), .6), accumulate=True)
    restart = torch.eye(n)[:, ::5]
    target = observations(transition, restart)
    reference = train(rank, transition, restart, target)
    solver = _solver()
    with patch.object(solver, 'getrf', wraps=solver.getrf) as factors, \
         patch.object(solver, 'getrs', wraps=solver.getrs) as solves:
        actual = train(torch.compile(rank, backend=backend, fullgraph=True),
                       transition, restart, target)
    torch.testing.assert_close(actual, reference, atol=3.e-6, rtol=2.e-5)
    history, estimate = actual
    if factors.call_count != 20 or solves.call_count != 40:
        raise RuntimeError('Expected one LU and two solves per training step')
    if not abs(estimate.item() - .81) < 1.e-4:
        raise RuntimeError(f'Failed to recover continuation probability, got {estimate}')
    print(f'PageRank estimated {estimate:.7f}, loss {history[0, 1]:.4g} to {history[-1, 1]:.4g}, '
          f'{factors.call_count} factorizations, {solves.call_count} solves')
