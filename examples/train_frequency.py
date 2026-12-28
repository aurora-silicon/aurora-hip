"""Fit one shared frequency and independent linear coefficients for three signals."""
from unittest.mock import patch

import torch
import aurora_linalg as la
from aurora_backend import backend


def design(t, frequency):
    phase = frequency * t
    return torch.stack((phase.sin(), phase.cos(), torch.ones_like(t)), dim=1)


def predict(t, y, frequency):
    basis = design(t, frequency)
    coefficients = la.lstsq(basis, y)
    return basis @ coefficients, coefficients


def reference(t, y, frequency):
    basis = design(t, frequency)
    coefficients = torch.linalg.lstsq(basis, y, driver='gels').solution
    return basis @ coefficients, coefficients


def train(model, t, y):
    frequency = torch.tensor(2.1, requires_grad=True)
    history = []
    for _ in range(16):
        prediction, coefficients = model(t, y, frequency)
        loss = (prediction - y).square().mean()
        grad, = torch.autograd.grad(loss, frequency)
        history.append((frequency.detach().clone(), coefficients.detach(), loss.detach(), grad))
        with torch.no_grad():
            frequency.sub_(.18 * grad)
    return history


if __name__ == '__main__':
    torch.set_num_threads(1)
    t = torch.linspace(-3., 3., 157)
    known = torch.tensor([[1., -.7, .6], [.3, .9, -1.], [-.1, .6, .2]])
    y = design(t, 2.45) @ known
    baseline = train(reference, t, y)
    solver = la._solver()
    with patch.object(solver, 'geqrf', wraps=solver.geqrf) as factors, \
         patch.object(solver, 'trsm', wraps=solver.trsm) as solves:
        history = train(torch.compile(predict, backend=backend, fullgraph=True), t, y)
        assert factors.call_count == 16 and solves.call_count == 48
    torch.testing.assert_close(history, baseline, atol=5e-6, rtol=5e-5)
    omega, weights, loss, _ = history[-1]
    torch.testing.assert_close(weights, known, atol=2e-5, rtol=2e-5)
    assert abs(omega - 2.45) < 1e-5
    print(f'Fitted frequency {omega:.7f}, mean squared error {loss:.3g}')
