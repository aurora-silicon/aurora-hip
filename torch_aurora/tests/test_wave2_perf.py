"""Wave 2-C performance & correctness verification tests for torch_aurora.

Run on an Aurora host with:
    PYTHONPATH=<cmake-build> pytest torch_aurora/tests/test_wave2_perf.py -v
"""

from __future__ import annotations

import gc
import math

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_aurora as au
except ImportError:
    au = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(
    au is None or not au.is_available(),
    reason="Requires Aurora HIP device and built torch_aurora extension",
)

DEVICE = torch.device("aurora")


def _tols(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return (1e-4, 1e-4)
    if dtype == torch.float16:
        return (1e-2, 1e-2)
    return (2e-2, 2e-2)


# ---------------------------------------------------------------------------
# 1. Vectorized 4D transpose, 16x16 tiled 2D transpose, slices, and flips
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (2, 17, 8, 128),  # aligned 128-bit inner-contiguous [B,S,H,D] <-> [B,H,S,D]
        (1, 32, 16, 64),  # aligned 128-bit power-of-2
        (2, 7, 5, 13),    # odd head_dim -> scalar compact_kernel fallback
    ],
)
def test_transpose_4d_bshd_bhsd(dtype: torch.dtype, shape: tuple[int, int, int, int]) -> None:
    torch.manual_seed(101)
    x_cpu = torch.randn(shape, dtype=dtype)
    x_au = x_cpu.to(DEVICE)

    y_cpu = x_cpu.transpose(1, 2).contiguous()
    y_au = x_au.transpose(1, 2).contiguous()
    torch.testing.assert_close(y_au.cpu(), y_cpu, atol=0.0, rtol=0.0)

    # Round-trip back [B,H,S,D] -> [B,S,H,D]
    z_cpu = y_cpu.transpose(1, 2).contiguous()
    z_au = y_au.transpose(1, 2).contiguous()
    torch.testing.assert_close(z_au.cpu(), z_cpu, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_transpose_noncontiguous_slices_broadcast_and_flip(dtype: torch.dtype) -> None:
    torch.manual_seed(102)
    x_cpu = torch.randn((2, 19, 8, 64), dtype=dtype)
    x_au = x_cpu.to(DEVICE)

    # Non-contiguous outer slice + transpose (still inner-contiguous)
    s_cpu = x_cpu[:, 1:-1, ::2, :].transpose(1, 2).contiguous()
    s_au = x_au[:, 1:-1, ::2, :].transpose(1, 2).contiguous()
    torch.testing.assert_close(s_au.cpu(), s_cpu, atol=0.0, rtol=0.0)

    # Non-contiguous inner slice (breaks inner-contiguous -> scalar fallback)
    si_cpu = x_cpu[:, :, :, 3:51:2].transpose(1, 2).contiguous()
    si_au = x_au[:, :, :, 3:51:2].transpose(1, 2).contiguous()
    torch.testing.assert_close(si_au.cpu(), si_cpu, atol=0.0, rtol=0.0)

    # Stride-0 broadcast with inner-contiguous 128-bit lanes
    b_cpu = torch.randn((1, 8, 1, 64), dtype=dtype)
    b_au = b_cpu.to(DEVICE)
    torch.testing.assert_close(
        b_au.expand(2, 8, 11, 64).contiguous().cpu(),
        b_cpu.expand(2, 8, 11, 64).contiguous(),
        atol=0.0,
        rtol=0.0,
    )

    # Negative-stride flip (must leave BDA hints opaque and produce exact output)
    for dims in ([1], [2], [3], [1, 3]):
        torch.testing.assert_close(
            torch.flip(x_au, dims=dims).cpu(),
            torch.flip(x_cpu, dims=dims),
            atol=0.0,
            rtol=0.0,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(64, 128), (37, 53), (16, 16), (7, 19)])
def test_transpose_2d_tiled(dtype: torch.dtype, shape: tuple[int, int]) -> None:
    torch.manual_seed(103)
    x_cpu = torch.randn(shape, dtype=dtype)
    x_au = x_cpu.to(DEVICE)

    y_cpu = x_cpu.t().contiguous()
    y_au = x_au.t().contiguous()
    torch.testing.assert_close(y_au.cpu(), y_cpu, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. 128-bit point8/point4, device-scalar broadcast (t.width == 1), cast8
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("n", [8, 13, 1024, 1031])
def test_point_vec128_and_scalar_broadcast(dtype: torch.dtype, n: int) -> None:
    torch.manual_seed(201 + n)
    atol, rtol = _tols(dtype)
    a_cpu = torch.randn(n, dtype=dtype)
    b_cpu = torch.randn(n, dtype=dtype)
    c_cpu = torch.randn(n, dtype=dtype)
    a_au, b_au, c_au = a_cpu.to(DEVICE), b_cpu.to(DEVICE), c_cpu.to(DEVICE)

    torch.testing.assert_close((a_au + b_au).cpu(), a_cpu + b_cpu, atol=atol, rtol=rtol)
    torch.testing.assert_close((a_au - b_au).cpu(), a_cpu - b_cpu, atol=atol, rtol=rtol)
    torch.testing.assert_close((a_au * b_au).cpu(), a_cpu * b_cpu, atol=atol, rtol=rtol)
    torch.testing.assert_close(F.silu(a_au).cpu(), F.silu(a_cpu), atol=atol, rtol=rtol)
    torch.testing.assert_close(F.relu(a_au).cpu(), F.relu(a_cpu), atol=atol, rtol=rtol)
    torch.testing.assert_close(
        torch.lerp(a_au, b_au, 0.25).cpu(), torch.lerp(a_cpu, b_cpu, 0.25), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        torch.addcmul(a_au, b_au, c_au, value=0.5).cpu(),
        torch.addcmul(a_cpu, b_cpu, c_cpu, value=0.5),
        atol=atol,
        rtol=rtol,
    )

    # 0-D FP32 device scalar broadcast (t.width == 1) against BF16/FP16/FP32 tensors
    s_cpu = torch.tensor(0.375, dtype=torch.float32)
    s_au = s_cpu.to(DEVICE)

    torch.testing.assert_close((a_au * s_au).cpu(), a_cpu * s_cpu, atol=atol, rtol=rtol)
    torch.testing.assert_close((a_au + s_au).cpu(), a_cpu + s_cpu, atol=atol, rtol=rtol)

    # In-place with 0-D FP32 device scalar
    a_ip_au = a_au.clone()
    a_ip_cpu = a_cpu.clone()
    a_ip_au.mul_(s_au)
    a_ip_cpu.mul_(s_cpu)
    torch.testing.assert_close(a_ip_au.cpu(), a_ip_cpu, atol=atol, rtol=rtol)

    a_ip_au.add_(s_au)
    a_ip_cpu.add_(s_cpu)
    torch.testing.assert_close(a_ip_au.cpu(), a_ip_cpu, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "src_dt,dst_dt",
    [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float16),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float16),
        (torch.float16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("n", [8, 13, 1024, 1031])
def test_cast_vec128(src_dt: torch.dtype, dst_dt: torch.dtype, n: int) -> None:
    torch.manual_seed(202 + n)
    x_cpu = torch.randn(n, dtype=src_dt)
    x_au = x_cpu.to(DEVICE)
    torch.testing.assert_close(x_au.to(dst_dt).cpu(), x_cpu.to(dst_dt), atol=0.0, rtol=0.0)

    # Unaligned slice (offset by 1 element) tests fallback path
    torch.testing.assert_close(
        x_au[1:].to(dst_dt).cpu(), x_cpu[1:].to(dst_dt), atol=0.0, rtol=0.0
    )


# ---------------------------------------------------------------------------
# 3. ChunkedCE & FusedCrossEntropy with DevScale
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("ignore_index,label_smoothing", [(-100, 0.0), (-100, 0.1), (0, 0.05)])
def test_chunked_ce_devscale(
    dtype: torch.dtype, ignore_index: int, label_smoothing: float
) -> None:
    if not hasattr(au, "chunked_cross_entropy"):
        pytest.skip("libaurora_train chunked_cross_entropy not enabled")

    torch.manual_seed(301)
    n_tok, hidden_dim, vocab = 37, 64, 192
    atol, rtol = _tols(dtype)

    h_ref = torch.randn(n_tok, hidden_dim, dtype=dtype).float().requires_grad_(True)
    w_ref = torch.randn(vocab, hidden_dim, dtype=dtype).float().requires_grad_(True)
    targets_cpu = torch.randint(0, vocab, (n_tok,), dtype=torch.long)
    targets_cpu[::7] = ignore_index

    logits_ref = F.linear(h_ref, w_ref)
    loss_ref = F.cross_entropy(
        logits_ref, targets_cpu, ignore_index=ignore_index, label_smoothing=label_smoothing
    )
    loss_ref.backward()

    h_au = h_ref.detach().to(device=DEVICE, dtype=dtype).requires_grad_(True)
    w_au = w_ref.detach().to(device=DEVICE, dtype=dtype).requires_grad_(True)
    targets_au = targets_cpu.to(DEVICE)

    loss_au = au.chunked_cross_entropy(
        h_au, w_au, targets_au, ignore_index, label_smoothing, 16
    )
    loss_au.backward()
    au.synchronize()

    torch.testing.assert_close(loss_au.detach().cpu().float(), loss_ref.detach(), atol=atol, rtol=rtol)
    assert h_au.grad is not None and w_au.grad is not None
    torch.testing.assert_close(h_au.grad.cpu().float(), h_ref.grad, atol=atol * 2, rtol=rtol * 2)
    torch.testing.assert_close(w_au.grad.cpu().float(), w_ref.grad, atol=atol * 2, rtol=rtol * 2)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_cross_entropy_devscale(reduction: str, dtype: torch.dtype) -> None:
    torch.manual_seed(302)
    atol, rtol = _tols(dtype)
    logits_ref = torch.randn(24, 128, dtype=dtype).float().requires_grad_(True)
    targets_cpu = torch.randint(0, 128, (24,), dtype=torch.long)
    targets_cpu[3] = -100

    loss_ref = F.cross_entropy(logits_ref, targets_cpu, reduction=reduction, label_smoothing=0.05)
    grad_out = torch.randn_like(loss_ref)
    loss_ref.backward(grad_out)

    logits_au = logits_ref.detach().to(device=DEVICE, dtype=dtype).requires_grad_(True)
    loss_au = F.cross_entropy(
        logits_au, targets_cpu.to(DEVICE), reduction=reduction, label_smoothing=0.05
    )
    loss_au.backward(grad_out.to(device=DEVICE, dtype=loss_au.dtype))
    au.synchronize()

    torch.testing.assert_close(loss_au.detach().cpu().float(), loss_ref.detach(), atol=atol, rtol=rtol)
    assert logits_au.grad is not None
    torch.testing.assert_close(
        logits_au.grad.cpu().float(), logits_ref.grad, atol=atol * 2, rtol=rtol * 2
    )


# ---------------------------------------------------------------------------
# 4. Mixed-dtype fused_residual_rms_norm
# ---------------------------------------------------------------------------

def _ref_residual_rms_norm(
    residual: torch.Tensor, addend: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    sum_out = residual.float() + addend.float()
    rstd = torch.rsqrt(sum_out.pow(2).mean(dim=-1, keepdim=True) + eps)
    norm_out = sum_out * rstd
    if weight is not None:
        norm_out = norm_out * weight.float()
    return norm_out, sum_out


@pytest.mark.parametrize("add_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_dsum_next", [True, False])
def test_fused_residual_rms_norm_mixed(add_dtype: torch.dtype, use_dsum_next: bool) -> None:
    if not hasattr(au, "fused_residual_rms_norm"):
        pytest.skip("fused_residual_rms_norm not enabled")

    torch.manual_seed(401)
    eps = 1e-6
    shape = (2, 19, 256)
    atol, rtol = _tols(add_dtype)

    res_cpu = torch.randn(shape, dtype=torch.float32)
    add_cpu = torch.randn(shape, dtype=add_dtype)
    w_cpu = torch.randn(shape[-1], dtype=torch.float32)
    dnorm_cpu = torch.randn(shape, dtype=add_dtype)
    dsum_cpu = torch.randn(shape, dtype=torch.float32)

    # FP32 CPU reference
    r_ref = res_cpu.clone().requires_grad_(True)
    a_ref = add_cpu.float().clone().requires_grad_(True)
    w_ref = w_cpu.clone().requires_grad_(True)
    norm_ref, sum_ref = _ref_residual_rms_norm(r_ref, a_ref, w_ref, eps)
    if use_dsum_next:
        torch.autograd.backward([norm_ref, sum_ref], [dnorm_cpu.float(), dsum_cpu])
    else:
        norm_ref.backward(dnorm_cpu.float())

    # Aurora mixed-dtype fused op
    r_au = res_cpu.to(DEVICE).requires_grad_(True)
    a_au = add_cpu.to(DEVICE).requires_grad_(True)
    w_au = w_cpu.to(DEVICE).requires_grad_(True)
    norm_au, sum_au = au.fused_residual_rms_norm(r_au, a_au, w_au, eps)

    assert sum_au.dtype == torch.float32
    assert norm_au.dtype == add_dtype

    if use_dsum_next:
        torch.autograd.backward(
            [norm_au, sum_au], [dnorm_cpu.to(DEVICE), dsum_cpu.to(DEVICE)]
        )
    else:
        norm_au.backward(dnorm_cpu.to(DEVICE))
    au.synchronize()

    assert r_au.grad is not None and a_au.grad is not None and w_au.grad is not None
    assert r_au.grad.dtype == torch.float32
    assert a_au.grad.dtype == add_dtype
    assert w_au.grad.dtype == torch.float32

    torch.testing.assert_close(sum_au.detach().cpu(), sum_ref.detach(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(norm_au.detach().cpu().float(), norm_ref.detach(), atol=atol, rtol=rtol)
    torch.testing.assert_close(r_au.grad.cpu(), r_ref.grad, atol=atol * 2, rtol=rtol * 2)
    torch.testing.assert_close(a_au.grad.cpu().float(), a_ref.grad, atol=atol * 2, rtol=rtol * 2)
    torch.testing.assert_close(w_au.grad.cpu(), w_ref.grad, atol=atol * 4, rtol=rtol * 4)


def test_fused_residual_rms_norm_autocast_and_same_dtype() -> None:
    if not hasattr(au, "fused_residual_rms_norm"):
        pytest.skip("fused_residual_rms_norm not enabled")

    torch.manual_seed(402)
    shape = (2, 16, 128)
    r_au = torch.randn(shape, dtype=torch.float32, device=DEVICE, requires_grad=True)
    a_au = torch.randn(shape, dtype=torch.float32, device=DEVICE, requires_grad=True)
    w_au = torch.randn(shape[-1], dtype=torch.float32, device=DEVICE, requires_grad=True)

    with torch.amp.autocast("aurora", dtype=torch.bfloat16):
        norm_au, sum_au = au.fused_residual_rms_norm(r_au, a_au, w_au, 1e-6)
    assert sum_au.dtype == torch.float32
    assert norm_au.dtype == torch.bfloat16
    (norm_au.float().sum() + sum_au.sum()).backward()
    au.synchronize()
    assert r_au.grad is not None and r_au.grad.dtype == torch.float32
    assert a_au.grad is not None and a_au.grad.dtype == torch.float32
    assert w_au.grad is not None and w_au.grad.dtype == torch.float32

    # Homogeneous BF16 fast path (with weight=None)
    rb_au = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
    ab_au = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
    norm_b, sum_b = au.fused_residual_rms_norm(rb_au, ab_au, None, 1e-6)
    assert norm_b.dtype == torch.bfloat16 and sum_b.dtype == torch.bfloat16
    (norm_b.float().sum() + sum_b.float().sum()).backward()
    au.synchronize()
    assert rb_au.grad is not None and ab_au.grad is not None


# ---------------------------------------------------------------------------
# 5. Fused torch.ops.aurora.lora_linear (fwd + bwd + autocast)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("x_req_grad", [True, False])
@pytest.mark.parametrize("scaling", [2.0, 0.0])
def test_lora_linear_fwd_bwd(
    dtype: torch.dtype, with_bias: bool, x_req_grad: bool, scaling: float
) -> None:
    if not (hasattr(torch.ops, "aurora") and hasattr(torch.ops.aurora, "lora_linear")):
        pytest.skip("torch.ops.aurora.lora_linear not registered")

    torch.manual_seed(501)
    bsz, seq, in_f, out_f, rank = 2, 17, 128, 192, 16
    atol, rtol = _tols(dtype)

    x_cpu = torch.randn(bsz, seq, in_f, dtype=dtype)
    bw_cpu = torch.randn(out_f, in_f, dtype=dtype) * (1.0 / math.sqrt(in_f))
    bb_cpu = torch.randn(out_f, dtype=dtype) if with_bias else None
    la_cpu = torch.randn(rank, in_f, dtype=dtype) * (1.0 / math.sqrt(in_f))
    lb_cpu = torch.randn(out_f, rank, dtype=dtype) * (1.0 / math.sqrt(rank))
    dy_cpu = torch.randn(bsz, seq, out_f, dtype=dtype)

    # CPU reference in native dtype (matches intermediate BF16/FP16 quantization)
    # and in FP32 (checks overall numerical accuracy).
    x_nat = x_cpu.clone().requires_grad_(x_req_grad)
    bw_nat = bw_cpu.clone().requires_grad_(False)
    bb_nat = bb_cpu.clone().requires_grad_(with_bias) if bb_cpu is not None else None
    la_nat = la_cpu.clone().requires_grad_(True)
    lb_nat = lb_cpu.clone().requires_grad_(True)
    y_nat = F.linear(x_nat, bw_nat, bb_nat) + F.linear(F.linear(x_nat, la_nat) * scaling, lb_nat)
    y_nat.backward(dy_cpu)

    x_ref = x_cpu.float().clone().requires_grad_(x_req_grad)
    bw_ref = bw_cpu.float().clone().requires_grad_(False)
    bb_ref = bb_cpu.float().clone().requires_grad_(with_bias) if bb_cpu is not None else None
    la_ref = la_cpu.float().clone().requires_grad_(True)
    lb_ref = lb_cpu.float().clone().requires_grad_(True)
    y_ref = F.linear(x_ref, bw_ref, bb_ref) + F.linear(F.linear(x_ref, la_ref) * scaling, lb_ref)
    y_ref.backward(dy_cpu.float())

    # Aurora fused lora_linear
    x_au = x_cpu.to(DEVICE).requires_grad_(x_req_grad)
    bw_au = bw_cpu.to(DEVICE).requires_grad_(False)
    bb_au = bb_cpu.to(DEVICE).requires_grad_(with_bias) if bb_cpu is not None else None
    la_au = la_cpu.to(DEVICE).requires_grad_(True)
    lb_au = lb_cpu.to(DEVICE).requires_grad_(True)

    y_au = torch.ops.aurora.lora_linear(x_au, bw_au, bb_au, la_au, lb_au, scaling)
    y_au.backward(dy_cpu.to(DEVICE))
    au.synchronize()

    # For 2-GEMM BF16 backward (|d_lora_a| ~ 30, 1 BF16 ULP = 0.25), check tight
    # match against native-dtype CPU eager reference plus FP32 sanity tolerance.
    nat_atol = 0.15 if dtype == torch.bfloat16 else atol * 3
    fp32_grad_atol = 0.35 if dtype == torch.bfloat16 else atol * 3
    fp32_grad_rtol = 0.06 if dtype == torch.bfloat16 else rtol * 3

    torch.testing.assert_close(y_au.detach().cpu().float(), y_ref.detach(), atol=atol, rtol=rtol)
    assert la_au.grad is not None and lb_au.grad is not None
    torch.testing.assert_close(la_au.grad.cpu().float(), la_nat.grad.float(), atol=nat_atol, rtol=rtol * 3)
    torch.testing.assert_close(lb_au.grad.cpu().float(), lb_nat.grad.float(), atol=nat_atol, rtol=rtol * 3)
    torch.testing.assert_close(la_au.grad.cpu().float(), la_ref.grad, atol=fp32_grad_atol, rtol=fp32_grad_rtol)
    torch.testing.assert_close(lb_au.grad.cpu().float(), lb_ref.grad, atol=fp32_grad_atol, rtol=fp32_grad_rtol)
    if x_req_grad:
        assert x_au.grad is not None
        torch.testing.assert_close(x_au.grad.cpu().float(), x_ref.grad, atol=fp32_grad_atol, rtol=fp32_grad_rtol)
    else:
        assert x_au.grad is None
    if with_bias:
        assert bb_au is not None and bb_au.grad is not None and bb_ref is not None
        torch.testing.assert_close(bb_au.grad.cpu().float(), bb_ref.grad, atol=fp32_grad_atol, rtol=fp32_grad_rtol)


def test_lora_linear_autocast_fp32_adapters() -> None:
    if not (hasattr(torch.ops, "aurora") and hasattr(torch.ops.aurora, "lora_linear")):
        pytest.skip("torch.ops.aurora.lora_linear not registered")

    torch.manual_seed(502)
    bsz, seq, in_f, out_f, rank = 2, 16, 128, 256, 16
    scaling = 2.0
    atol, rtol = _tols(torch.bfloat16)

    x_cpu = torch.randn(bsz, seq, in_f, dtype=torch.bfloat16)
    bw_cpu = torch.randn(out_f, in_f, dtype=torch.bfloat16) * (1.0 / math.sqrt(in_f))
    la_cpu = torch.randn(rank, in_f, dtype=torch.float32) * (1.0 / math.sqrt(in_f))
    lb_cpu = torch.randn(out_f, rank, dtype=torch.float32) * (1.0 / math.sqrt(rank))
    dy_cpu = torch.randn(bsz, seq, out_f, dtype=torch.bfloat16)

    # CPU reference
    x_ref = x_cpu.float().requires_grad_(True)
    la_ref = la_cpu.clone().requires_grad_(True)
    lb_ref = lb_cpu.clone().requires_grad_(True)
    y_ref = F.linear(x_ref, bw_cpu.float()) + F.linear(F.linear(x_ref, la_ref) * scaling, lb_ref)
    y_ref.backward(dy_cpu.float())

    # Aurora under BF16 autocast: frozen BF16 base, FP32 master adapters
    x_au = x_cpu.to(DEVICE).requires_grad_(True)
    bw_au = bw_cpu.to(DEVICE)
    la_au = la_cpu.to(DEVICE).requires_grad_(True)
    lb_au = lb_cpu.to(DEVICE).requires_grad_(True)

    with torch.amp.autocast("aurora", dtype=torch.bfloat16):
        y_au = torch.ops.aurora.lora_linear(x_au, bw_au, None, la_au, lb_au, scaling)
    assert y_au.dtype == torch.bfloat16
    y_au.backward(dy_cpu.to(DEVICE))
    au.synchronize()

    assert la_au.grad is not None and la_au.grad.dtype == torch.float32
    assert lb_au.grad is not None and lb_au.grad.dtype == torch.float32
    assert x_au.grad is not None and x_au.grad.dtype == torch.bfloat16

    torch.testing.assert_close(y_au.detach().cpu().float(), y_ref.detach(), atol=atol, rtol=rtol)
    torch.testing.assert_close(la_au.grad.cpu(), la_ref.grad, atol=0.35, rtol=0.06)
    torch.testing.assert_close(lb_au.grad.cpu(), lb_ref.grad, atol=0.35, rtol=0.06)
    torch.testing.assert_close(x_au.grad.cpu().float(), x_ref.grad, atol=0.35, rtol=0.06)


# ---------------------------------------------------------------------------
# 6. CapturePool graph capture VRAM reuse & replay parity
# ---------------------------------------------------------------------------

def test_capture_pool_vram_reuse_and_replay_parity() -> None:
    torch.manual_seed(601)
    n_layers = 32
    # 4 * 256 * 512 * 2 bytes = 1 MiB per transient tensor; 3 transients per layer
    # => ~96 MiB unpooled across 32 layers, vs <= ~6-8 MiB with CapturePool reuse.
    shape = (4, 256, 512)
    static_in = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
    scales = [
        torch.randn((1, 1, shape[-1]), dtype=torch.bfloat16, device=DEVICE) * 0.02 + 1.0
        for _ in range(n_layers)
    ]
    biases = [
        torch.randn((1, 1, shape[-1]), dtype=torch.bfloat16, device=DEVICE) * 0.02
        for _ in range(n_layers)
    ]

    def run_layers(x: torch.Tensor) -> torch.Tensor:
        h = x
        for s, b in zip(scales, biases):
            t1 = h * s + b
            t2 = F.silu(t1)
            h = h + t2 * 0.05
        return h

    # Warmup once so shaders compile before capture
    with torch.no_grad():
        _ = run_layers(static_in)
    au.synchronize()
    gc.collect()
    au.empty_cache()

    reserved_before = au.memory_reserved()
    graph = au.Graph()
    with torch.no_grad(), au.graph(graph):
        static_out = run_layers(static_in)
    au.synchronize()
    reserved_after = au.memory_reserved()

    # Unpooled 32 layers * 3 distinct 1 MiB tensors = 96 MiB.
    # CapturePool must reuse transient blocks across layers (< 32 MiB delta).
    tensor_bytes = math.prod(shape) * 2
    unpooled_estimate = n_layers * 3 * tensor_bytes
    delta_reserved = reserved_after - reserved_before
    assert delta_reserved < unpooled_estimate // 3, (
        f"CapturePool did not reuse transient blocks across layers: "
        f"reserved delta={delta_reserved / (1024**2):.1f} MiB vs "
        f"unpooled ~{unpooled_estimate / (1024**2):.1f} MiB"
    )

    # Verify exact replay parity across multiple fresh inputs
    for seed in (602, 603, 604):
        torch.manual_seed(seed)
        fresh = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        static_in.copy_(fresh)
        au.synchronize()

        graph.replay()
        au.synchronize()
        got = static_out.cpu().clone()

        with torch.no_grad():
            expected = run_layers(fresh).cpu()
        torch.testing.assert_close(got, expected, atol=0.0, rtol=0.0)

    # Dropping graph must release pinned blocks cleanly without leaking slab->live
    del static_out
    del graph
    gc.collect()
    au.empty_cache()
    assert au.memory_reserved() <= reserved_before + 4 * 1024 * 1024
