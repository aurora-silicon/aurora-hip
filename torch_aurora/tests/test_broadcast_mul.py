"""Broadcasts used by affine normalization and rotary embeddings."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "sliced", "offset"])
@pytest.mark.parametrize("table", [(128,), (1, 1, 65, 128), (2, 1, 65, 128)])
def test_table_product(dtype, layout, table):
    rng = torch.Generator().manual_seed(78)
    x = torch.randn(2, 65, 4, 128, generator=rng).to(dtype).to("aurora").transpose(1, 2)
    if layout == "contiguous":
        x = x.contiguous()
    elif layout == "sliced":
        x = torch.randn(2, 4, 65, 256, generator=rng).to(dtype).to("aurora")[..., ::2]
    elif layout == "offset":
        x = torch.randn(x.numel() + 1, generator=rng).to(dtype).to("aurora")[1:].view(x.shape)
    w = torch.randn(table, generator=rng).to("aurora")
    expected = x.cpu() * w.cpu()
    for actual in (x * w, w * x):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_table_product_replay():
    x = torch.ones((2, 65, 4, 128), device="aurora").transpose(1, 2)
    w = torch.ones((1, 1, 65, 128), device="aurora")
    x * w
    graph = au.Graph()
    with au.graph(graph):
        y = x * w
    for v in [3., -1.]:
        x.fill_(v)
        w.fill_(v + 2)
        graph.replay()
        torch.testing.assert_close(y.cpu(), x.cpu() * w.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("width,offset", [(128, 0), (2048, 0), (120, 0), (129, 0), (128, 1)])
def test_bf16_weight_product(width, offset):
    rng = torch.Generator().manual_seed(98)
    x = torch.randn(2, 150, width, generator=rng).bfloat16()
    w = torch.randn(width + offset, generator=rng).bfloat16()
    a = x.to("aurora")
    b = w.to("aurora")[offset:]
    expected = (x.float() * w[offset:].float()).bfloat16()
    for y in (a * b, b * a, a.mul_(b)):
        assert torch.equal(y.cpu(), expected)


def test_bf16_weight_product_replay():
    x = torch.ones(1024, 128, device="aurora", dtype=torch.bfloat16)
    w = torch.ones(128, device="aurora", dtype=x.dtype)
    x * w
    graph = au.Graph()
    with au.graph(graph):
        y = x * w
    for value in (3., -2.5):
        x.fill_(value)
        w.fill_(value + 1)
        graph.replay()
        assert torch.equal(y.cpu(), x.cpu() * w.cpu())
