"""The parallel reduction must preserve PyTorch indices on ties and NaNs."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora")


@pytest.mark.parametrize("width", [1024, 1025, 32000, 151936])
def test_row_max(width):
    x = torch.randn(7, width, generator=torch.Generator().manual_seed(101))
    x[0, 255] = x[0, 512] = float("inf")
    x[1, 19] = x[1, 256] = float("nan")
    x[2].fill_(-float("inf"))
    x[3, -1] = float("nan")
    x[4].zero_()
    x[4, 0] = -0.0
    x[5, -1] = 20
    y = x.to("aurora")
    baseline = au.cpu_fallback_count()
    for view, ref in [(y, x), (y[:, 1:], x[:, 1:]), (y.flatten(), x.flatten())]:
        val, idx = view.max(dim=-1)
        expected, pos = ref.max(dim=-1)
        torch.testing.assert_close(val.cpu(), expected, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(idx.cpu(), pos)
        assert torch.equal(view.argmax(dim=-1, keepdim=True).cpu(), pos.unsqueeze(-1))
    assert torch.equal(y.argmax().cpu(), x.argmax())
    assert au.cpu_fallback_count() == baseline
