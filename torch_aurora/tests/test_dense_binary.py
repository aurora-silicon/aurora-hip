"""Dense FP32 residuals and gradient products with and without BF16 promotion."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora")


@pytest.mark.parametrize("length,offset", [(32767, 0), (32768, 0), (32769, 0), (65536, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dense_binary(length, offset, dtype):
    rng = torch.Generator().manual_seed(168)
    a = torch.randn(length, generator=rng)
    b = torch.randn(length + offset, generator=rng).to(dtype)
    x, y = a.to("aurora"), b.to("aurora")[offset:]
    b = b[offset:]
    for u, v, r, s in [(x, y, a, b), (y, x, b, a)]:
        torch.testing.assert_close((u + v).cpu(), r + s, atol=0, rtol=0)
        torch.testing.assert_close((u * v).cpu(), r * s, atol=0, rtol=0)
        torch.testing.assert_close(torch.add(u, v, alpha=-2).cpu(), r - 2 * s.float(),
                                   atol=0, rtol=0)
    x.add_(y)
    torch.testing.assert_close(x.cpu(), a + b, atol=0, rtol=0)
    x.mul_(x)
    torch.testing.assert_close(x.cpu(), (a + b).square(), atol=0, rtol=0)


def test_dense_binary_replay():
    x = torch.ones(32, 1024, device="aurora")
    y = torch.ones_like(x, dtype=torch.bfloat16)
    (x + y) * x
    graph = au.Graph()
    with au.graph(graph):
        out = (x + y) * x
    for value in (2., -3., 0.):
        x.fill_(value)
        y.fill_(value + 1)
        graph.replay()
        torch.testing.assert_close(out.cpu(), (x.cpu() + y.cpu()) * x.cpu(), atol=0, rtol=0)
