"""Fit an affine transform by matching two unpaired one-dimensional samples."""
from unittest.mock import patch

import torch

from aurora_backend import backend
import aurora_torch_sort as ops


def distance(params, points, reference):
    # For equally weighted one-dimensional samples, the optimal squared
    # transport cost pairs the observations in sorted order.
    mapped = points * params[0] + params[1]
    a = torch.sort(mapped, stable=True).values
    b = torch.sort(reference, stable=True).values
    return (a - b).square().mean()


def fit(loss, points, reference):
    params = torch.tensor([.7, .35], requires_grad=True)
    trajectory = []
    for _ in range(14):
        value = loss(params, points, reference)
        grad, = torch.autograd.grad(value, params)
        with torch.no_grad():
            trajectory.append(torch.cat((value.view(1), params, grad)))
            params.sub_(.28 * grad)
    return torch.stack(trajectory), params.detach()


if __name__ == '__main__':
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(140)
    # Duplicate observations also exercise stability of the saved permutation.
    points = torch.randn(1027, generator=rng).mul(16).round().div(16)
    reference = points[torch.randperm(points.numel(), generator=rng)] * 1.6 - .8
    expected = fit(distance, points, reference)
    with patch.object(ops, '_call', wraps=ops._call) as calls:
        actual = fit(torch.compile(distance, backend=backend, fullgraph=True), points, reference)
    torch.testing.assert_close(actual, expected)
    history, params = actual
    torch.testing.assert_close(params, torch.tensor([1.6, -.8]), atol=1.e-4, rtol=0)
    if calls.call_count != 28:
        raise RuntimeError(f'Expected 28 GPU sorts, got {calls.call_count}')
    print(f'Quantile fit, slope {params[0]:.6f}, intercept {params[1]:.6f}, '
          f'loss {history[0, 0]:.4g} to {history[-1, 0]:.4g}, {calls.call_count} sorts')
