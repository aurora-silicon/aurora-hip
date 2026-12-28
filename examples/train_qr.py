"""Learn a low-dimensional subspace with a differentiable orthogonal basis."""
from unittest.mock import patch

import torch
from aurora_backend import backend
from aurora_linalg import _solver


def projector(weights):
    q, _ = torch.linalg.qr(weights)
    return q @ q.T


def train(model, start, target):
    weights = start.clone().requires_grad_()
    history = []
    for _ in range(16):
        projection = model(weights)
        loss = (projection - target).square().sum()
        grad, = torch.autograd.grad(loss, weights)
        history.append((loss.detach(), grad))
        with torch.no_grad():
            weights.sub_(.12 * grad)
    return history, weights.detach(), projection.detach()


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(951)
    basis = torch.linalg.qr(torch.randn(19, 4)).Q
    target = basis @ basis.T
    start = basis + .16 * torch.randn_like(basis)
    reference = train(projector, start, target)
    solver = _solver()
    with patch.object(solver, 'geqrf', wraps=solver.geqrf) as factors, \
         patch.object(solver, 'orgqr', wraps=solver.orgqr) as bases, \
         patch.object(solver, 'trsm', wraps=solver.trsm) as solves:
        actual = train(torch.compile(projector, backend=backend, fullgraph=True), start, target)
        assert factors.call_count == bases.call_count == solves.call_count == 16
    torch.testing.assert_close(actual, reference, atol=8e-6, rtol=5e-5)
    history = actual[0]
    assert history[-1][0] < .01 * history[0][0]
    print(f'Subspace projection loss {history[0][0]:.6g} -> {history[-1][0]:.6g}')
