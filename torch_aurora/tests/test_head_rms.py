"""Exercise the short BF16 RMSNorm row groups including partial workgroups."""

import pytest
import torch
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")


@pytest.mark.skipif(not au.is_available(), reason="requires Aurora")
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("rows", [1, 17, 257, 8192])
def test_short_rms(width, rows):
    gen = torch.Generator().manual_seed(441)
    x = torch.randn(rows, width, generator=gen).bfloat16()
    w = torch.randn(width, generator=gen).bfloat16()
    x[0].zero_()
    y = F.rms_norm(x.to("aurora"), (width,), w.to("aurora"), 1e-6)
    # Each lane contributes four squares, paired in descending XOR order.
    a = x.float().reshape(rows, width // 4, 4).square()
    s = ((a[:, :, 0] + a[:, :, 1]) + a[:, :, 2]) + a[:, :, 3]
    while s.size(1) > 1:
        left, right = s.chunk(2, dim=1)
        s = left + right
    ref = x.float() * torch.rsqrt(s / width + 1e-6) * w.float()
    torch.testing.assert_close(y.cpu().float(), ref, rtol=.004, atol=1e-6)


@pytest.mark.skipif(not au.is_available(), reason="requires Aurora")
@pytest.mark.parametrize("rows", [4095, 4096, 24576])
def test_long_head_weight_gradient(monkeypatch, rows):
    rng = torch.Generator().manual_seed(312)
    x = torch.randn(rows, 64, generator=rng).bfloat16()
    g = torch.randn(rows, 64, generator=rng).bfloat16()
    w = torch.randn(64, generator=rng).bfloat16()
    a, b = [t.to("aurora").requires_grad_() for t in (x, w)]

    def backward(flag):
        monkeypatch.setenv("AURORA_HIP_HEAD_WIDE", flag)
        y = F.rms_norm(a, (64,), b, 1e-6)
        dx, dw = torch.autograd.grad(y, (a, b), g.to("aurora"))
        return dx.cpu(), dw.cpu().float()

    old_dx, _ = backward("0")
    dx, dw = backward("1")
    assert torch.equal(old_dx, dx)
    inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    ref = (g.float() * x.float() * inv).sum(0)
    torch.testing.assert_close(dw, ref, rtol=.004, atol=.001)
