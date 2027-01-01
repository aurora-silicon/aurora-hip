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


@pytest.mark.parametrize("shape", [
    (1023, 128), (1024, 32), (1025, 96), (1, 1024, 2048),
    (2, 513, 3, 64), (1, 1024, 16, 128), (1024, 4096), (1024, 129),
])
def test_bf16_column_sum(shape):
    rng = torch.Generator().manual_seed(312)
    x = torch.randint(-32, 33, shape, generator=rng).bfloat16()
    buf = torch.empty(x.numel() + 1, device="aurora", dtype=x.dtype)
    gpu = buf[1:].view(shape)
    gpu.copy_(x)
    # Sum all but the last dimension, using negative indices in reverse order.
    axes = tuple(range(-2, -x.ndim - 1, -1))
    ref = x.double().sum(axes)
    for dtype in (torch.bfloat16, torch.float32):
        out = gpu.sum(axes, dtype=dtype, keepdim=True)
        assert out.dtype == dtype and out.shape == (1,) * (x.ndim - 1) + (shape[-1],)
        assert torch.equal(out.cpu().view(-1), ref.to(dtype))


def test_bf16_column_sum_replay():
    # At 1024 rows, the first pass uses 32 tiles. Rows 0 and 256
    # contribute to the same tile. Rounding the partial loses the unit.
    x = torch.zeros(1024, 128, dtype=torch.bfloat16)
    x[0], x[256], x[8] = 256., 1., -256.
    gpu = x.to("aurora")
    gpu.sum(0)
    graph = au.Graph()
    with au.graph(graph):
        y = gpu.sum(0)
    for scale in (1., -2.):
        gpu.copy_(x * scale)
        graph.replay()
        assert torch.equal(y.cpu(), torch.full((128,), scale, dtype=x.dtype))
