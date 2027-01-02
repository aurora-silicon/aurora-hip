"""Exercise a multi-strip BF16 QLoRA projection, including a nonzero adapter."""

import importlib.util

import pytest
import torch
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")
needs_training_pkg = pytest.mark.skipif(
    importlib.util.find_spec("aurora_training") is None,
    reason="requires aurora-training",
)


@needs_training_pkg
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


@needs_training_pkg
@pytest.mark.parametrize("shape", [(32, 128), (2, 16, 128), (2, 2, 8, 128)])
def test_wide_adapter_updates_matrix_without_copy_slices(monkeypatch, shape):
    from torch_aurora.qlora import QloraLinear

    monkeypatch.setenv("AURORA_HIP_QLORA_WIDE", "1")
    torch.manual_seed(151)
    mod = QloraLinear.from_empty(128, 256, bias=True, seed=127)
    with torch.no_grad():
        mod.lora_B.copy_(torch.randn(256, mod.r) * 0.01)
    # Include a non-contiguous input with a nonzero storage offset.
    x = torch.randn(*shape[:-1], 144, dtype=torch.bfloat16).to("aurora")[..., 16:]
    x.requires_grad_()
    dy = torch.randn(*shape[:-1], 256, dtype=x.dtype).to("aurora")
    before = au.cpu_fallback_count()
    y = mod(x)
    assert y.shape == dy.shape
    assert y.is_contiguous()
    inputs = (x, mod.lora_A, mod.lora_B)
    calls = au.memory_stats()["alloc_calls"]
    grads = torch.autograd.grad(y, inputs, dy)
    backward_calls = au.memory_stats()["alloc_calls"] - calls

    # Reproduce the original view update with the same BF16 rounding.
    base = au.qlora_linear(
        x, mod.weight_packed, mod.weight_scales, mod.bias, 256, 128,
        mod.block_size, mod.qlora_format,
    )
    mid = F.linear(x, mod.lora_A.bfloat16())
    base.view(-1, 256).addmm_(
        mid.reshape(-1, mod.r), mod.lora_B.bfloat16().t(), alpha=mod.scaling
    )
    calls = au.memory_stats()["alloc_calls"]
    ref_grads = torch.autograd.grad(base, inputs, dy)
    ref_calls = au.memory_stats()["alloc_calls"] - calls
    assert au.cpu_fallback_count() == before
    for actual, expected in zip((y, *grads), (base, *ref_grads), strict=True):
        assert torch.equal(actual.detach().cpu(), expected.detach().cpu())
    assert backward_calls < ref_calls


def test_qlora_wide_down_projection(monkeypatch):
    if not (hasattr(au, "qlora_quantize") and hasattr(au, "qlora_linear")):
        pytest.skip("requires libaurora_qlora")

    # With 3072 output rows the SDK balances the work across two strips.
    # Halving the token count instead preserves the original single GEMM
    # for each half of the reference output and input gradient.
    monkeypatch.setenv("AURORA_HIP_QLORA_WIDE", "1")
    torch.manual_seed(191)
    n, k, m = 2048, 24576, 3072
    gen = torch.Generator(device="aurora").manual_seed(51)
    dense = torch.empty((m, k), dtype=torch.bfloat16, device="aurora").normal_(
        0.0, 0.02, generator=gen
    )
    packed, scales = au.qlora_quantize(dense, 64, 0)
    del dense
    x = torch.randn(n, k, dtype=torch.bfloat16).to("aurora").requires_grad_()
    dy = torch.randn(n, m, dtype=x.dtype).to("aurora")

    def project(a):
        return au.qlora_linear(a, packed, scales, None, m, k, 64, 0)

    before = au.cpu_fallback_count()
    au.reset_peak_memory_stats()
    start = au.memory_allocated()
    y = project(x)
    peak = au.max_memory_allocated() - start
    assert (96 << 20) <= peak < (144 << 20)
    (dx,) = torch.autograd.grad(y, x, dy)
    ref = torch.cat([project(part) for part in x.chunk(2)])
    (ref_dx,) = torch.autograd.grad(ref, x, dy)
    assert au.cpu_fallback_count() == before
    assert torch.equal(y.detach().cpu().view(torch.uint8), ref.detach().cpu().view(torch.uint8))
    assert torch.equal(dx.cpu().view(torch.uint8), ref_dx.cpu().view(torch.uint8))
