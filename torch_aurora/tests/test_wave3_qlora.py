"""Exercise a multi-strip BF16 QLoRA projection, including a nonzero adapter."""

import pytest
import torch
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")


@pytest.mark.parametrize("fmt", ["nf4", "int4"])
def test_qlora_wide_gradients(monkeypatch, fmt):
    from torch_aurora.qlora import QloraLinear

    # 36 MiB dense. With 256 tokens the extra allocation is distinguishable
    # from the activations and their gradients in the PyTorch allocator.
    m, k, n = 256, 4096, 4608
    torch.manual_seed(105)
    mod = QloraLinear.from_empty(k, n, fmt=fmt, bias=True, seed=77)
    with torch.no_grad():
        mod.lora_B.copy_(torch.randn(n, mod.r) * 0.01)
    x = torch.randn(2, m // 2, k, dtype=torch.bfloat16)
    dy = torch.randn(2, m // 2, n, dtype=x.dtype)
    gpu_x = x.to("aurora").requires_grad_()
    gpu_dy = dy.to("aurora")
    before = au.cpu_fallback_count()
    results = []
    for wide in ("0", "1"):
        monkeypatch.setenv("AURORA_HIP_QLORA_WIDE", wide)
        au.reset_peak_memory_stats()
        start = au.memory_allocated()
        with torch.amp.autocast("aurora", dtype=x.dtype):
            y = mod(gpu_x)
        peak = au.max_memory_allocated() - start
        assert (peak >= 2 * k * n) == (wide == "1")
        grads = torch.autograd.grad(y, (gpu_x, mod.lora_A, mod.lora_B), gpu_dy)
        results.append([t.detach().float().cpu() for t in (y, *grads)])
    assert au.cpu_fallback_count() == before

    # Independent CPU reference, including the exact quantized base.
    a, b = [p.detach().cpu().requires_grad_() for p in (mod.lora_A, mod.lora_B)]
    x.requires_grad_()
    base = F.linear(x, mod.cpu().dequantize_weight(x.dtype))
    ref = base + F.linear(F.linear(x, a.bfloat16()), b.bfloat16()) * mod.scaling
    grads = torch.autograd.grad(ref, (x, a, b), dy)
    for tensors in results:
        for actual, expected in zip(tensors, (ref, *grads), strict=True):
            expected = expected.detach().float()
            assert torch.isfinite(actual).all()
            assert (actual - expected).norm() <= 0.012 * expected.norm()
