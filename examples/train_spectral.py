"""Learn a periodic multichannel filter using FFTs and batched complex products."""
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.functional import mse_loss

import aurora_fft
from aurora_backend import backend
from aurora_torch import _backend


class Filter(nn.Module):
    def __init__(self):
        super().__init__()
        # One complex channel mixer per nonnegative frequency, including DC.
        self.weight = nn.Parameter(torch.zeros(33, 3, 2, dtype=torch.complex64))

    def forward(self, x):
        bins = torch.fft.rfft(x, norm='ortho').permute(2, 0, 1)
        mixed = torch.bmm(bins, self.weight)
        return torch.fft.irfft(mixed.permute(1, 2, 0), n=64, norm='ortho')


def batch():
    x = torch.randn(24, 3, 64)
    # Construct targets in the time domain, independent of the FFT model.
    a, b, c = x.unbind(1)
    return x, torch.stack((0.75 * a.roll(2, -1) - 0.25 * b,
                           0.5 * (b.roll(-1, -1) + c.roll(3, -1))), 1)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(432)
    cpu = Filter()
    model = deepcopy(cpu)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    optimizers = [torch.optim.SGD(net.parameters(), lr=8.) for net in (cpu, model)]
    held, target = batch()
    steps = 16
    worst = 0.

    def compare(a, b):
        nonlocal worst
        torch.testing.assert_close(a, b, atol=6.e-6, rtol=3.e-5)
        worst = max(worst, (a.detach() - b.detach()).abs().max().item())

    with torch.no_grad():
        initial = mse_loss(cpu(held), target).item()

    rt = _backend()
    with patch.object(rt, 'cbatched', wraps=rt.cbatched) as products, \
            patch.object(aurora_fft, 'fft', wraps=aurora_fft.fft) as transforms:
        for _ in range(steps):
            inputs, labels = batch()
            results = []
            for net, opt in zip((cpu, compiled), optimizers):
                opt.zero_grad(set_to_none=True)
                x = inputs.clone().requires_grad_()
                y = net(x)
                loss = mse_loss(y, labels)
                loss.backward()
                opt.step()
                results.append((y, loss, x.grad))
            for a, b in zip(*results):
                compare(a, b)
            compare(cpu.weight.grad, model.weight.grad)
            compare(cpu.weight, model.weight)
        with torch.no_grad():
            prediction = compiled(held)
            compare(cpu(held), prediction)
            final = mse_loss(prediction, target).item()
        if transforms.call_count != 4 * steps + 2 or products.call_count != 3 * steps + 1:
            raise AssertionError(f'expected GPU transforms and products, got '
                                 f'{transforms.call_count} and {products.call_count}')
        if not final < 0.01 * initial:
            raise AssertionError(f'held-out MSE {initial} to {final}')
        print(f'Spectral filter {steps} steps, held-out MSE {initial:.6g} to {final:.6g}, '
              f'max error {worst:.3g}, {transforms.call_count} transforms, '
              f'{products.call_count} batched CGEMMs')


if __name__ == '__main__':
    main()
