"""Fit user and item factors using only observed ratings in the sparse path."""
from unittest.mock import patch

import torch
import aurora_sparse
from aurora_backend import backend
from aurora_csr import sampled_product


def main():
    torch.manual_seed(732)
    torch.set_num_threads(1)
    users, items, rank = 73, 97, 5
    truth = torch.randn(users, rank), torch.randn(items, rank)
    ratings = truth[0] @ truth[1].T
    observed = torch.rand(users, items) < 0.32
    rows, col = observed.nonzero(as_tuple=True)
    ptr = torch.cat((torch.zeros(1, dtype=torch.long), observed.sum(1).cumsum(0)))
    target = ratings[rows, col]
    # Start near a prior estimate. Only the dense oracle sees the full product.
    cpu = [(v + 0.4 * torch.randn_like(v)).requires_grad_() for v in truth]
    gpu = [v.detach().clone().requires_grad_() for v in cpu]
    run = torch.compile(sampled_product, backend=backend, fullgraph=True)
    steps = 24
    errors = []
    with patch.object(aurora_sparse, 'sampled', wraps=aurora_sparse.sampled) as sample, \
            patch.object(aurora_sparse, 'csr', wraps=aurora_sparse.csr) as csr:
        for _ in range(steps):
            pred = run(ptr, col, *gpu)
            reference = (cpu[0] @ cpu[1].T)[rows, col]
            torch.testing.assert_close(pred, reference, atol=2e-5, rtol=2e-5)
            for result, params in ((pred, gpu), (reference, cpu)):
                (result - target).square().mean().backward()
                with torch.no_grad():
                    for p in params:
                        p.add_(p.grad, alpha=-5.)
            for a, b in zip(cpu, gpu):
                torch.testing.assert_close(a.grad, b.grad)
                torch.testing.assert_close(a, b)
                a.grad = b.grad = None
            errors.append((pred.detach() - target).square().mean().sqrt().item())
        if sample.call_count != steps or csr.call_count != 2 * steps:
            raise AssertionError('expected one sampled and two CSR products per step')
    if errors[-1] > 0.5 * errors[0]:
        raise AssertionError(errors)
    print(f'{len(col)} synthetic ratings, {steps} updates, training RMSE {errors[0]:.5f} to {errors[-1]:.5f}')


if __name__ == '__main__':
    main()
