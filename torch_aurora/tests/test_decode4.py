"""Check four-row decode with exact integer dots, even and odd offsets and batching."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")


@pytest.mark.skipif(not au.is_available(), reason="requires Aurora")
@pytest.mark.parametrize("k,n,offset", [
    (512, 256, 0), (514, 257, 2), (2048, 512, 8), (8192, 259, 0),
    (513, 257, 0), (1024, 256, 1), (8194, 257, 2),
])
@pytest.mark.parametrize("batch", [1, 3])
def test_decode4(monkeypatch, k, n, offset, batch):
    gen = torch.Generator().manual_seed(419)

    def matrix(rows, cols):
        x = torch.randint(-3, 4, (batch * rows * cols + offset,), generator=gen)
        return x.bfloat16().to("aurora")[offset:].view(batch, rows, cols)

    x, w, c = matrix(4, k), matrix(n, k), matrix(4, n)
    before = au.cpu_fallback_count()
    ref = torch.baddbmm(c.cpu().float(), x.cpu().float(), w.cpu().float().mT,
                        alpha=0.75, beta=-0.5).bfloat16()
    for flag in ("0", "1"):
        monkeypatch.setenv("AURORA_HIP_DECODE4", flag)
        if batch == 1:
            actual = torch.addmm(c[0], x[0], w[0].T, alpha=0.75, beta=-0.5)[None]
        else:
            actual = torch.baddbmm(c, x, w.mT, alpha=0.75, beta=-0.5)
        assert torch.equal(actual.cpu(), ref)
    assert au.cpu_fallback_count() == before
