"""Check BF16 residual sums, products and split-half RoPE against FP32 references."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora")


@pytest.mark.parametrize("length,offset", [(7, 0), (8, 0), (257, 0), (257, 1), (2048 * 768, 0)])
def test_bf16_add(length, offset):
    rng = torch.Generator().manual_seed(65)
    a, b = [torch.randn(length + offset, generator=rng).bfloat16() for _ in range(2)]
    # Include signed zero, NaN, and halfway cases with both even and odd mantissas.
    a[offset:offset + 5] = torch.tensor([-0., float("inf"), float("nan"), 1., 1.0078125])
    b[offset:offset + 5] = torch.tensor([-0., -float("inf"), 1., 2**-8, 2**-8])
    before = au.cpu_fallback_count()
    x, y = (t.to("aurora")[offset:] for t in (a, b))
    a, b = a[offset:].float(), b[offset:].float()
    for actual, expected in [(x + y, a + b), (x + y[3], a + b[3]),
                             (x * y, a * b), (x * y[3], a * b[3]),
                             (torch.add(x, y, alpha=-2), a - 2 * b), (x.add_(y), a + b)]:
        result = actual.cpu()
        torch.testing.assert_close(result, expected.bfloat16(), rtol=0, atol=0, equal_nan=True)
        assert torch.signbit(result[0]) == torch.signbit(expected[0])
    assert au.cpu_fallback_count() == before


@pytest.mark.skipif(not hasattr(au, "fused_rope"), reason="requires libaurora_train")
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("seq,offset", [(1, 0), (63, 0), (64, 1), (1024, 0)])
def test_bf16_rope(dim, seq, offset):
    rng = torch.Generator().manual_seed(511)
    shape = (2, 3, seq, dim)
    x, grad = [torch.randn(shape, generator=rng).bfloat16() for _ in range(2)]
    phase = torch.randn(seq, dim // 2, generator=rng)
    c, s = phase.cos().bfloat16(), phase.sin().bfloat16()

    def rotate(t, sign):
        u, v = t.float().chunk(2, dim=-1)
        return torch.cat((u * c - sign * v * s, v * c + sign * u * s), dim=-1).bfloat16()

    before = au.cpu_fallback_count()
    src = torch.empty(x.numel() + offset, dtype=x.dtype, device="aurora")[offset:].view(shape)
    src.copy_(x).requires_grad_()
    out = au.fused_rope(src, c.to("aurora"), s.to("aurora"))
    out.backward(grad.to("aurora"))
    assert torch.equal(out.cpu(), rotate(x, 1))
    assert torch.equal(src.grad.cpu(), rotate(grad, -1))
    assert au.cpu_fallback_count() == before


@pytest.mark.parametrize("tail", [0, 5])
def test_bf16_silu_rounding(tail):
    # Compare every BF16 encoding to the ordinary scalar path. In particular
    # retain the exact sign of zero, infinity handling and NaN encoding.
    values = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.bfloat16)
    inputs = torch.cat((values, values[:tail]))
    aligned = inputs.to("aurora")
    misaligned = torch.empty(inputs.numel() + 1, device="aurora", dtype=torch.bfloat16)[1:]
    misaligned.copy_(aligned)
    ref = torch.nn.functional.silu(misaligned).cpu().view(torch.int16)
    for inplace in (False, True):
        result = torch.nn.functional.silu(aligned, inplace=inplace)
        assert torch.equal(result.cpu().view(torch.int16), ref)


def test_bf16_silu_replay():
    x = torch.ones(32768, device="aurora", dtype=torch.bfloat16)
    torch.nn.functional.silu(x)
    graph = au.Graph()
    with au.graph(graph):
        y = torch.nn.functional.silu(x)
    for value in (-3., 1.25):
        x.fill_(value)
        graph.replay()
        expected = torch.nn.functional.silu(x.cpu().float()).bfloat16()
        assert torch.equal(y.cpu(), expected)
