"""Rank-16 LoRA A/B checks. Set AURORA_HIP_LORA_FUSED=1 to require M5 hits."""

import os

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")
FLAG = "AURORA_HIP_LORA_FUSED"


def _compare(monkeypatch, inputs, dy, scale, expected):
    require_hits = os.getenv(FLAG) == "1" or "M5" in au.get_device_name()
    op = torch.ops.aurora
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv(FLAG, enabled)
        leaves = [t.detach().requires_grad_(True) for t in inputs]
        x, w, a, b, *bias = leaves
        before = op._lora_gemm_counts()
        y = op.lora_linear(x, w, bias[0] if bias else None, a, b, scale)
        grads = torch.autograd.grad(y, leaves, dy)
        results.append([t.detach().cpu() for t in (y, *grads)])
        hits = tuple(end - start for start, end in zip(before, op._lora_gemm_counts()))
        if enabled == "1" and any(expected) and not require_hits and hits == (0, 0):
            pytest.skip("M5 cooperative matrix path unavailable")
        assert hits == (expected if enabled == "1" else (0, 0))
    for name, ref, got in zip(("y", "dx", "dw", "da", "db", "dbias"), *results):
        assert torch.equal(ref.view(torch.uint8), got.view(torch.uint8)), name
    return results[1]


@pytest.mark.parametrize(
    "tokens,inp,out,rank,scale,offset,expected",
    [
        (128, 256, 192, 16, -0.75, 8, (1, 1)),  # Aligned views and rectangular weights.
        (64, 144, 192, 16, 2.0, 0, (1, 0)),    # Only forward has full output tiles.
        (64, 192, 144, 16, 2.0, 0, (0, 1)),    # Only dX has full output tiles.
        (1024, 1024, 1024, 16, 2.0, 0, (1, 1)),  # Large K, 256 tiles.
        (64, 1024, 1024, 16, 2.0, 0, (0, 0)),  # Preserve Split-K.
        (66, 256, 192, 16, 2.0, 0, (0, 0)),
        (64, 256, 192, 8, 2.0, 0, (0, 0)),
        (64, 256, 192, 16, 0.0, 0, (0, 0)),
        (64, 256, 192, 16, 2.0, 1, (0, 0)),    # Misaligned subviews.
    ],
)
def test_lora_bf16_ab(monkeypatch, tokens, inp, out, rank, scale, offset, expected):
    torch.manual_seed(3016)

    def matrix(rows, cols):
        raw = (torch.randn(rows * cols + offset) * 0.125).bfloat16().to("aurora")
        return raw[offset:].view(rows, cols)

    x = matrix(tokens, inp).view(2, tokens // 2, inp)
    w, a, b = matrix(out, inp), matrix(rank, inp), matrix(out, rank)
    bias = matrix(1, out).view(out)
    dy = matrix(tokens, out).view(2, tokens // 2, out)
    _compare(monkeypatch, (x, w, a, b, bias), dy, scale, expected)


def test_lora_bf16_base_rounding(monkeypatch):
    # Both directions produce 1 + 1/256, exactly halfway between BF16
    # values. Rounding to 1 before cancelling with -1 must give zero.
    x = torch.zeros(64, 128, dtype=torch.bfloat16)
    x[:, :2] = 1
    w = torch.zeros(128, 128, dtype=x.dtype)
    w[0, 0] = 1
    w[0, 1] = w[1, 0] = 1 / 256
    a = torch.zeros(16, 128, dtype=x.dtype)
    b = torch.zeros(128, 16, dtype=x.dtype)
    a[0, 0], b[0, 0] = 1, -1
    inputs = [t.to("aurora") for t in (x, w, a, b)]
    y, dx, *_ = _compare(monkeypatch, inputs, inputs[0], 1.0, (1, 1))
    assert torch.count_nonzero(y[:, 0]) == torch.count_nonzero(dx[:, 0]) == 0
