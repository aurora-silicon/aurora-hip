"""Unweighted FP32 normalization used before casting attention heads."""

import pytest
import torch
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora")


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("rows", [1, 17, 4099])
def test_unweighted_head_backward(width, rows):
    rng = torch.Generator().manual_seed(1701)
    x = torch.randn(rows, width, generator=rng)
    dy = torch.randn(rows, width, generator=rng)
    x[0].zero_()
    ref = x.double().requires_grad_()
    F.rms_norm(ref, (width,), eps=1e-6).backward(dy.double())
    actual = x.to("aurora").requires_grad_()
    F.rms_norm(actual, (width,), eps=1e-6).backward(dy.to("aurora"))
    torch.testing.assert_close(actual.grad.cpu(), ref.grad.float(), atol=2e-6, rtol=2e-5)

    # A frozen unit weight keeps the generic backward path. Compare the
    # exact gradient before BF16 conversion can magnify rounding differences.
    generic = x.to("aurora").requires_grad_()
    ones = torch.ones(width, device="aurora")
    F.rms_norm(generic, (width,), ones, eps=1e-6).backward(dy.to("aurora"))
    torch.testing.assert_close(actual.grad.cpu(), generic.grad.cpu(), atol=0, rtol=0)
