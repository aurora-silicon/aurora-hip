"""Compare compiled convolution training against eager CPU PyTorch."""
import argparse
import copy
from contextlib import ExitStack
from unittest.mock import patch

import torch
from torch import nn

from aurora_backend import backend
from aurora_conv import _miopen
from aurora_torch import _backend


def batch(generator, size):
    # Three distinct textures with independent per-pixel noise.
    y, x = torch.meshgrid(torch.arange(9), torch.arange(9), indexing='ij')
    patterns = torch.stack([x % 2, y % 2, (x + y) % 2]).float() * 2 - 1
    labels = torch.arange(size) % len(patterns)
    noise = torch.randn(size, 1, 9, 9, generator=generator) * 0.3
    return patterns[labels, None] + noise, labels


def main(normalize=False):
    torch.set_num_threads(1)
    torch.manual_seed(25)
    generator = torch.Generator().manual_seed(123)
    cpu = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.Tanh(),
                        nn.Conv2d(4, 4, 3, groups=2), nn.Tanh(),
                        nn.Flatten(), nn.Linear(4 * 7 * 7, 3))
    if normalize:
        cpu.insert(1, nn.BatchNorm2d(4))
        cpu.insert(4, nn.BatchNorm2d(4))
    model = copy.deepcopy(cpu)
    compiled = torch.compile(model, backend=backend, fullgraph=True)
    opts = [torch.optim.SGD(net.parameters(), lr=0.08, momentum=0.5) for net in (cpu, model)]
    largest = 0.0

    def compare(a, b):
        nonlocal largest
        torch.testing.assert_close(a, b, atol=2.e-5, rtol=2.e-5)
        largest = max(largest, (a.detach() - b.detach()).abs().max().item())

    with ExitStack() as scope:
        gpu = _miopen()
        calls = {name: scope.enter_context(patch.object(gpu, name, wraps=getattr(gpu, name)))
                 for name in ('forward', 'bias', 'data', 'weights', 'dbias', 'activate', 'dactivate')}
        if normalize:
            for name in ('bn_train', 'bn_eval', 'bn_grad'):
                calls[name] = scope.enter_context(patch.object(gpu, name, wraps=getattr(gpu, name)))
        gemm = scope.enter_context(patch.object(_backend(), 'gemm', wraps=_backend().gemm))
        steps = 8
        for step in range(steps):
            inputs, labels = batch(generator, 12)
            outputs = []
            for opt, net in zip(opts, (cpu, compiled)):
                opt.zero_grad(set_to_none=True)
                x = inputs.clone().requires_grad_()
                logits = net(x)
                loss = nn.functional.cross_entropy(logits, labels)
                loss.backward()
                opt.step()
                outputs.append((logits, loss, x.grad))
            for a, b in zip(*outputs):
                compare(a, b)
            for a, b in zip(cpu.parameters(), model.parameters()):
                compare(a.grad, b.grad)
                compare(a, b)
            for a, b in zip(cpu.buffers(), model.buffers()):
                compare(a, b)
            if step == 0:
                initial = loss.item()

        model.eval()
        cpu.eval()
        with torch.no_grad():
            inputs, labels = batch(generator, 30)
            logits = compiled(inputs)
            compare(logits, cpu(inputs))
            correct = int((logits.argmax(1) == labels).sum())
            final = nn.functional.cross_entropy(logits, labels).item()
        for name, op in calls.items():
            expected = 2 * (steps + int(name in ('forward', 'bias', 'activate')))
            if name == 'bn_eval':
                expected = 2
            if op.call_count != expected:
                raise RuntimeError(f'{name} called {op.call_count} times, expected {expected}')
        if gemm.call_count != steps * 3 + 1:
            raise RuntimeError('missing hipBLAS products')
        if correct < 27 or final >= initial:
            raise RuntimeError('classifier failed to learn')
        print(f'{steps} SGD steps, loss {initial:.6f} to {final:.6f}, accuracy {correct}/30, '
              f'max absolute error {largest:.3g}, {sum(op.call_count for op in calls.values())} '
              f'MIOpen calls and {gemm.call_count} SGEMMs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-norm', action='store_true')
    main(parser.parse_args().batch_norm)
