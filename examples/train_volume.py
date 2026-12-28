"""Estimate a periodic 3D diffusion coefficient from synthetic observations."""
from unittest.mock import patch

import torch
import aurora_fft
from aurora_backend import backend


def step(volume, rate, spectrum):
    axes = (-3, -2, -1)
    transformed = torch.fft.rfftn(volume, dim=axes)
    return torch.fft.irfftn(transformed * (1 - rate * spectrum), dim=axes)


def train(model, source, target, spectrum):
    rate = torch.tensor(.025, requires_grad=True)
    history = []
    for _ in range(12):
        prediction = model(source, rate, spectrum)
        loss = (prediction - target).square().mean()
        grad, = torch.autograd.grad(loss, rate)
        history.append(torch.stack((rate.detach().clone(), loss.detach(), grad)))
        with torch.no_grad():
            rate.sub_(.006 * grad)
    return torch.stack(history), prediction.detach()


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(561)
    d, h, w = 8, 16, 32
    source = torch.randn(3, d, h, w)
    # Build the target directly from six nearest neighbors in spatial coordinates.
    x = source.double()
    laplacian = sum(x.roll(1, i) + x.roll(-1, i) - 2*x for i in (1, 2, 3))
    target = (x + .115 * laplacian).float()
    frequencies = torch.meshgrid(torch.fft.fftfreq(d), torch.fft.fftfreq(h),
                                 torch.fft.rfftfreq(w), indexing='ij')
    spectrum = sum(4 * torch.sin(torch.pi * f).square() for f in frequencies)
    ref = train(step, source, target, spectrum)
    with patch.object(aurora_fft, 'fft', wraps=aurora_fft.fft) as calls:
        actual = train(torch.compile(step, backend=backend, fullgraph=True), source, target, spectrum)
        assert calls.call_count == 36
    torch.testing.assert_close(actual, ref, atol=4e-6, rtol=2e-5)
    rate, loss, _ = actual[0][-1]
    assert abs(rate - .115) < .0001 and loss < 1e-6
    print(f'3D diffusion coefficient {rate:.7f}, mean squared error {loss:.4g}')
