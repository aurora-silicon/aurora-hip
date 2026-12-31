"""Check large BF16 TN projections against the swizzled tile and exact CPU sums."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")


@pytest.mark.skipif(
    not au.is_available() or "M5" not in au.get_device_name(),
    reason="requires M5 cooperative matrices",
)
@pytest.mark.parametrize(
    "tokens,inp,out,beta",
    [
        (1024, 8192, 24576, 0.0),   # Lower dispatch boundary.
        (1024, 28672, 8192, -0.5),  # 70B down projection.
        (1088, 8208, 28736, 0.5),   # Partial final strip in the reference grid.
    ],
)
def test_large_bf16_tn(monkeypatch, tokens, inp, out, beta):
    rng = torch.Generator().manual_seed(28736)

    def matrix(rows, cols):
        # Small integers make the sampled FP32 dot products exact. Exercise
        # nonzero aligned offsets without materializing a padded transpose.
        data = torch.randint(-3, 4, (rows * cols + 8,), generator=rng, dtype=torch.int8)
        return data.bfloat16().to("aurora")[8:].view(rows, cols)

    x, w = matrix(tokens, inp), matrix(out, inp)
    c = matrix(tokens, out)
    before = au.cpu_fallback_count()

    def project(enabled):
        monkeypatch.setenv("AURORA_HIP_GEMM_TN_OPT", enabled)
        return torch.addmm(c, x, w.t(), alpha=0.75, beta=beta).cpu()

    ref = project("0")
    actual = project("1")
    assert au.cpu_fallback_count() == before
    assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))

    # Check both ends of the grid independently of either shader.
    for row, col in [(0, 0), (tokens - 1, out - 1)]:
        dot = x[row].cpu().float().dot(w[col].cpu().float())
        expected = 0.75 * dot + beta * c[row, col].cpu().float()
        assert actual[row, col] == expected.bfloat16()
