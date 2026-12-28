"""Learn a Gaussian process length scale by differentiating through Cholesky."""
from contextlib import ExitStack
from unittest.mock import patch

import torch

from aurora_backend import backend
from aurora_linalg import _solver


def kernel(x, y, log_scale):
    distance = (x[:, None] - y[None, :]) * torch.exp(-log_scale)
    return torch.exp(-.5 * distance.square())


def fit(x, y, log_scale):
    covariance = kernel(x, x, log_scale) + .04 * torch.eye(x.numel())
    factor = torch.linalg.cholesky(covariance)
    whitened = torch.linalg.solve_triangular(factor, y, upper=False)
    # Negative log marginal likelihood, omitting the constant term.
    return (.5 * whitened.square().sum() + factor.diagonal().log().sum()) / x.numel()


def predict(x, y, query, log_scale):
    covariance = kernel(x, x, log_scale) + .04 * torch.eye(x.numel())
    weights = torch.cholesky_solve(y, torch.linalg.cholesky(covariance))
    return kernel(query, x, log_scale) @ weights


def run(loss, prediction):
    x = torch.linspace(-3, 3, 41)
    y = (torch.sin(2 * x) + .07 * torch.cos(17 * x)).unsqueeze(-1)
    log_scale = torch.tensor(-1.5, requires_grad=True)
    trajectory = []
    for _ in range(16):
        value = loss(x, y, log_scale)
        grad, = torch.autograd.grad(value, log_scale)
        with torch.no_grad():
            trajectory.append(torch.stack((value, grad, log_scale)))
            log_scale.sub_(.18 * grad)
    with torch.no_grad():
        query = torch.linspace(-2.9, 2.9, 57)
        result = prediction(x, y, query, log_scale).flatten()
        rmse = (result - torch.sin(2 * query)).square().mean().sqrt()
    return torch.stack(trajectory), result, rmse


if __name__ == '__main__':
    torch.set_num_threads(1)
    reference = run(fit, predict)
    solver = _solver()
    with ExitStack() as scope:
        calls = [scope.enter_context(patch.object(solver, name, wraps=getattr(solver, name)))
                 for name in ('factor', 'trsm', 'trsv', 'solve')]
        actual = run(torch.compile(fit, backend=backend, fullgraph=True),
                     torch.compile(predict, backend=backend, fullgraph=True))
        counts = [f.call_count for f in calls]
    torch.testing.assert_close(actual, reference, rtol=1.e-4, atol=3.e-5)
    history, result, error = actual
    if counts != [17, 32, 32, 1] or history[-1, 0] >= history[0, 0] or not error < .05:
        raise RuntimeError(f'Unexpected dispatch counts {counts}, history {history}, RMSE {error}')
    print(f'GP loss {history[0, 0]:.6f} to {history[-1, 0]:.6f}, RMSE {error:.6f}, '
          f'{counts[0]} factorizations, {counts[1]} matrix and {counts[2]} vector triangular solves, '
          f'{counts[3]} Cholesky solve')
