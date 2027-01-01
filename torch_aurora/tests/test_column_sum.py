"""Broadcast gradient reductions over the leading dimensions of activations."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora")


@pytest.mark.parametrize("shape", [
    (1023, 128), (1024, 32), (1025, 96), (1, 1024, 2048),
    (2, 513, 3, 64), (1, 1024, 16, 128), (1024, 4096), (1024, 129),
])
def test_column_sum(shape):
    rng = torch.Generator().manual_seed(137)
    # Integer-valued floats keep the result exact across all reduction orders.
    x = torch.randint(-100, 101, shape, generator=rng).float()
    dims = tuple(range(x.ndim - 1))
    gpu = x.to("aurora")
    for keep in (False, True):
        axes = tuple(d - x.ndim for d in reversed(dims))
        actual = gpu.sum(axes, keepdim=keep)
        torch.testing.assert_close(actual.cpu(), x.sum(dims, keepdim=keep), atol=0, rtol=0)


def test_column_sum_weight_gradient():
    rng = torch.Generator().manual_seed(14)
    x = torch.randn(1, 1024, 16, 128, generator=rng).bfloat16()
    dy = torch.randn(x.shape, generator=rng)
    w = torch.ones(128, device="aurora", requires_grad=True)
    (x.to("aurora") * w).backward(dy.to("aurora"))
    expected = (x.double() * dy.double()).sum((0, 1, 2))
    torch.testing.assert_close(w.grad.cpu(), expected.float(), atol=2e-4, rtol=1e-5)


def test_column_sum_layout_and_type():
    x = torch.arange(1024 * 64).reshape(64, 1024).remainder(17)
    gpu = x.to("aurora")
    for a, b in [(gpu.t(), x.t()), (gpu.float().t(), x.float().t()),
                 (gpu.reshape(1024, 64), x.reshape(1024, 64))]:
        torch.testing.assert_close(a.sum(0).cpu(), b.sum(0), rtol=0, atol=0)
    a = gpu.float().view(32, 64, 32)
    torch.testing.assert_close(a.sum((0, 2)).cpu(), a.cpu().sum((0, 2)), atol=0, rtol=0)


def test_column_sum_replay():
    x = torch.zeros(3, 349, 128, device="aurora")
    x.sum((0, 1))
    graph = au.Graph()
    with au.graph(graph):
        out = x.sum((0, 1))
    for value in [1., -4., 0.]:
        x.fill_(value)
        graph.replay()
        torch.testing.assert_close(out.cpu(), torch.full((128,), 1047 * value), atol=0, rtol=0)
