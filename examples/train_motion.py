"""Recover accelerometer gains from position traces by differentiating two scans."""
from unittest.mock import patch

import torch
from aurora_backend import backend
import aurora_torch_scan as scans


def integrate(samples, gain):
    # Unit-duration records start at rest. Semi-implicit Euler updates
    # velocity first, then integrates the updated velocity into position.
    acceleration = samples * gain
    velocity = torch.cumsum(acceleration, dim=1) / samples.shape[1]
    return velocity.cumsum(1) / samples.shape[1]


def fit(model, samples, target):
    gain = torch.ones(3, requires_grad=True)
    history = []
    for _ in range(18):
        prediction = model(samples, gain)
        loss = (prediction - target).square().sum(-1).mean()
        grad, = torch.autograd.grad(loss, gain)
        history.append((gain.detach().clone(), grad, loss.detach()))
        with torch.no_grad():
            gain.sub_(5.0 * grad)
    return history, gain.detach()


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(835)
    records, frames = 13, 521
    scales = torch.tensor([.82, 1.24, 1.09])
    samples = torch.randn(records, frames, 3) * .25 + 1.
    # Independent reference from the impulse response of two integrators.
    t = torch.arange(frames, dtype=torch.float64)
    impulse = (t[:, None] - t + 1).clamp(min=0) / frames**2
    positions = (impulse @ (samples.double() * scales)).float()
    reference = fit(integrate, samples, positions)
    with patch.object(scans, '_call', wraps=scans._call) as calls:
        actual = fit(torch.compile(integrate, backend=backend, fullgraph=True), samples, positions)
        assert calls.call_count == 4 * 18
    torch.testing.assert_close(actual, reference, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(actual[1], scales, atol=2e-5, rtol=0)
    print(f'Calibrated gains {actual[1].tolist()}, position loss {actual[0][-1][-1]:.3g}')
