"""Check BF16 rounding, subview offsets and changing inputs under graph replay."""

import os
from pathlib import Path

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(
    not au.is_available() or not hasattr(torch.ops.torch_aurora, "_swiglu_down_backward"),
    reason="requires Aurora training support",
)


@pytest.mark.parametrize(
    "tokens,k,offset,eligible",
    [
        (256, 256, 8, True),   # Aligned subviews and complete tiles.
        (257, 256, 8, False),  # Partial token tile.
        (256, 256, 1, False),  # Unaligned subviews.
        (128, 1024, 8, False),  # Preserve the split-K reduction.
    ],
)
def test_down_backward_replay(tokens, k, offset, eligible):
    op = torch.ops.torch_aurora._swiglu_down_backward
    rng = torch.Generator().manual_seed(519)
    m = 512

    def matrix(rows, cols):
        buf = torch.randn(rows * cols + offset, generator=rng).bfloat16().to("aurora")
        return buf[offset:].view(rows, cols)

    gate, up = matrix(tokens, m), matrix(tokens, m)
    dy, weight = matrix(tokens, k), matrix(k, m)
    before = au.cpu_fallback_count()
    _, _, fused = op(dy, weight, gate, up)
    if not eligible or os.getenv("AURORA_TEST_REQUIRE_SWIGLU_DX") == "1":
        assert fused == eligible
    graph = au.Graph()
    with au.graph(graph):
        dg, du, captured = op(dy, weight, gate, up)
    assert captured == fused
    for _ in range(2):
        graph.replay()
        x, u = gate.detach().requires_grad_(), up.detach().requires_grad_()
        ref = torch.autograd.grad(au.fused_swiglu(x, u), (x, u), dy @ weight)
        for actual, expected in zip((dg, du), ref):
            assert torch.equal(actual.cpu(), expected.cpu())
        gate.neg_()
        dy.neg_()
    assert au.cpu_fallback_count() == before


def test_down_weight_and_input_gradients(monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    from train_hf_peft_aurora import _SwigluDown

    def tensor(*shape):
        return torch.randn(shape).bfloat16().to("aurora").requires_grad_()

    g, u, w = tensor(2, 128, 512), tensor(2, 128, 512), tensor(256, 512)
    ref = torch.nn.functional.linear(au.fused_swiglu(g, u), w)
    out = _SwigluDown.apply(g, u, w)
    assert torch.equal(out.cpu(), ref.cpu())
    dy = torch.randn_like(out)
    for actual, expected in zip(torch.autograd.grad(out, (g, u, w), dy),
                                torch.autograd.grad(ref, (g, u, w), dy)):
        assert torch.equal(actual.cpu(), expected.cpu())


def test_down_rejects_mismatched_shapes():
    x = torch.zeros(64, 128, dtype=torch.bfloat16, device="aurora")
    with pytest.raises(RuntimeError, match="Incompatible"):
        torch.ops.torch_aurora._swiglu_down_backward(x, x, x, x)
