"""Train a small classifier and verify the Aurora execution path against eager CPU."""
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn

from aurora_backend import backend
from aurora_torch import _backend


WIDTHS = (24, 48, 32, 5)
BATCH = 40
STEPS = 12


def dataset():
    """Generate balanced noisy clusters and a separate validation batch."""
    rng = torch.Generator().manual_seed(389)
    centers = torch.randn(WIDTHS[-1], WIDTHS[0], generator=rng)
    for _ in range(STEPS + 1):
        labels = torch.randperm(BATCH, generator=rng) % WIDTHS[-1]
        noise = torch.randn(BATCH, WIDTHS[0], generator=rng)
        yield centers[labels] + 0.4 * noise, labels


def check_dispatches(calls):
    # The bridge passes a row-major product as its column-major transpose.
    # All layer widths differ from each other and the batch size, so the
    # three roles have distinct GEMM shapes even within a single layer.
    expected = Counter()
    for layer, (left, right) in enumerate(zip(WIDTHS, WIDTHS[1:]), start=1):
        for role, shape, count in [
            ('forward', (BATCH, left, right), STEPS + 1),
            ('input gradient', (BATCH, right, left), STEPS),
            ('weight gradient', (left, BATCH, right), STEPS),
        ]:
            expected[shape] += count
            m, k, n = shape
            print(f'Layer {layer} {role:15s}  {m:2d}×{k:2d} @ {k:2d}×{n:2d}  '
                  f'{calls[shape]:2d} Vulkan SGEMMs')
    if calls != expected:
        raise AssertionError(f'Unexpected SGEMMs: missing {expected - calls}, extra {calls - expected}')


def main():
    torch.set_num_threads(1)
    torch.manual_seed(263)
    reference = nn.Sequential(
        nn.Linear(WIDTHS[0], WIDTHS[1]), nn.GELU(),
        nn.Linear(WIDTHS[1], WIDTHS[2]), nn.Tanh(),
        nn.Linear(WIDTHS[2], WIDTHS[3]),
    )
    model = deepcopy(reference)
    run = torch.compile(model, backend=backend, fullgraph=True)
    cpu_optimizer = torch.optim.SGD(reference.parameters(), lr=0.12, momentum=0.8)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.12, momentum=0.8)
    criterion = nn.CrossEntropyLoss()
    batches = dataset()
    errors = Counter()

    def compare(name, got, want):
        got, want = got.detach(), want.detach()
        torch.testing.assert_close(got, want, atol=3e-5, rtol=3e-5,
                                   msg=lambda msg: f'{name} mismatch\n{msg}')
        errors[name] = max(errors[name], (got - want).abs().max().item())

    # Count successful calls at the native BLAS boundary. The subsequent
    # blocking output copy in the bridge also checks for execution errors.
    runtime = _backend()
    gemm = runtime.gemm
    calls = Counter()

    def counted_gemm(*args):
        gemm(*args)
        n, m, k = args[3:6]
        calls[m, k, n] += 1

    with patch.object(runtime, 'gemm', counted_gemm):
        for step in range(STEPS):
            x, labels = next(batches)
            cpu_x = x.clone().requires_grad_()
            x.requires_grad_()
            cpu_optimizer.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            cpu_logits, logits = reference(cpu_x), run(x)
            cpu_loss, loss = criterion(cpu_logits, labels), criterion(logits, labels)
            compare('logits', logits, cpu_logits)
            compare('loss', loss, cpu_loss)
            if step == 0:
                initial = loss.item()
            if step == 0 or (step + 1) % 4 == 0:
                print(f'Step {step + 1:2d}  CPU loss {cpu_loss.item():.6f}  '
                      f'Aurora loss {loss.item():.6f}')

            cpu_loss.backward()
            loss.backward()
            compare('input gradient', x.grad, cpu_x.grad)
            pairs = list(zip(model.parameters(), reference.parameters()))
            for got, want in pairs:
                compare('parameter gradient', got.grad, want.grad)

            before = [(got.detach().clone(), want.detach().clone()) for got, want in pairs]
            cpu_optimizer.step()
            optimizer.step()
            for (got, want), (old, cpu_old) in zip(pairs, before):
                compare('update', got - old, want - cpu_old)
                compare('parameter', got, want)
                if step == 0 and torch.equal(got, old):
                    raise AssertionError('Optimizer left a parameter unchanged on the first step')

        model.eval()
        reference.eval()
        with torch.no_grad():
            x, labels = next(batches)
            cpu_logits, logits = reference(x), run(x)
            compare('logits', logits, cpu_logits)
            final = criterion(logits, labels)
            compare('loss', final, criterion(cpu_logits, labels))
            correct = (logits.argmax(1) == labels).sum().item()
            print(f'Validation loss {final.item():.6f}  accuracy {correct}/{BATCH}')
            if not final.item() < initial or correct < 0.9 * BATCH:
                raise AssertionError('Classifier did not learn the synthetic clusters')

    check_dispatches(calls)
    print('Maximum absolute differences against CPU')
    for name, error in errors.items():
        print(f'  {name:18s} {error:.3g}')


if __name__ == '__main__':
    main()
