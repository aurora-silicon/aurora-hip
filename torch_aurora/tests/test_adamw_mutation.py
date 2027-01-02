"""Regression and positive tests for Aurora fused AdamW version accounting."""

import os
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(
    not au.is_available() or not hasattr(au, "fused_swiglu"),
    reason="requires Aurora HIP with libaurora_train",
)


def _call_fused_adamw(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    state_steps,
    *,
    lr=0.25,
    beta1=0.9,
    beta2=0.999,
    weight_decay=0.0,
    eps=1e-8,
    amsgrad=False,
    maximize=False,
    grad_scale=None,
    found_inf=None,
):
    with torch.no_grad():
        torch._fused_adamw_(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            [],
            state_steps,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            eps=eps,
            amsgrad=amsgrad,
            maximize=maximize,
            grad_scale=grad_scale,
            found_inf=found_inf,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused", [None, False, True])
@pytest.mark.parametrize("weight_decay", [0.0, 0.01])
def test_two_losses_detects_stale_parameter(dtype, fused, weight_decay):
    """Two losses sharing a parameter must fail backward after AdamW.step()."""
    before_fallbacks = au.cpu_fallback_count()
    p = nn.Parameter(torch.full((32,), 2.0, dtype=dtype, device="aurora"))
    opt = torch.optim.AdamW([p], lr=0.25, weight_decay=weight_decay, fused=fused)
    first = p.sum()
    second = p.square().sum()
    first.backward()
    p_ver = p._version
    with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused_op:
        opt.step()
    opt.zero_grad(set_to_none=True)

    assert p.detach().cpu()[0].item() != 2.0
    if fused is True:
        assert fused_op.call_count == 1
        assert p._version - p_ver == 1
    elif fused is None and hasattr(au, "_training"):
        assert fused_op.call_count == 1
        assert p._version - p_ver == 1
    else:
        assert p._version > p_ver

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        second.backward()
    assert au.cpu_fallback_count() == before_fallbacks


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused", [None, True])
def test_positive_normal_step_order_and_numerics(dtype, fused):
    """Standard forward-backward-step loops match CPU AdamW without false positives."""
    torch.manual_seed(701)
    before_fallbacks = au.cpu_fallback_count()
    init = torch.randn(48, 32, dtype=dtype)
    p_cpu = nn.Parameter(init.clone())
    p_gpu = nn.Parameter(init.to("aurora"))
    x_cpu = torch.randn(8, 48, dtype=dtype)
    x_gpu = x_cpu.to("aurora")

    opt_cpu = torch.optim.AdamW([p_cpu], lr=0.01, weight_decay=0.01, foreach=False)
    opt_gpu = torch.optim.AdamW([p_gpu], lr=0.01, weight_decay=0.01, fused=fused)
    expect_fused = fused is True or hasattr(au, "_training")

    for step in range(3):
        opt_cpu.zero_grad(set_to_none=True)
        opt_gpu.zero_grad(set_to_none=True)
        (x_cpu @ p_cpu).square().mean().backward()
        (x_gpu @ p_gpu).square().mean().backward()
        p_ver = p_gpu._version
        g_ver = p_gpu.grad._version
        m_ver = opt_gpu.state[p_gpu]["exp_avg"]._version if step > 0 else 0
        v_ver = opt_gpu.state[p_gpu]["exp_avg_sq"]._version if step > 0 else 0

        opt_cpu.step()
        with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused_op:
            opt_gpu.step()

        assert fused_op.call_count == int(expect_fused)
        if expect_fused:
            assert p_gpu._version - p_ver == 1
            assert opt_gpu.state[p_gpu]["exp_avg"]._version - m_ver == 1
            assert opt_gpu.state[p_gpu]["exp_avg_sq"]._version - v_ver == 1
        assert p_gpu.grad._version == g_ver

        atol, rtol = (2e-5, 2e-4) if dtype == torch.float32 else (3e-2, 3e-2)
        torch.testing.assert_close(p_gpu.detach().cpu(), p_cpu.detach(), atol=atol, rtol=rtol)

    assert au.cpu_fallback_count() == before_fallbacks


@pytest.mark.parametrize(
    "case",
    [
        "fp32_device_step",
        "fp32_cpu_step",
        "fp32_device_tensor_lr",
        "fp32_cpu_tensor_lr",
        "bf16_eager_cpu_step",
        "bf16_fallback_device_step_wd0",
        "bf16_fallback_device_step_wd",
        "fp16_fallback_device_step",
    ],
)
def test_direct_fused_adamw_exact_single_bumps_and_readonly_inputs(case):
    """Every native _fused_adamw_ branch bumps written tensors once and leaves read-only inputs untouched."""
    before_fallbacks = au.cpu_fallback_count()
    dtype = (
        torch.float32
        if case.startswith("fp32")
        else torch.bfloat16
        if case.startswith("bf16")
        else torch.float16
    )
    step_dev = "cpu" if "cpu_step" in case else "aurora"
    wd = 0.0 if case.endswith("wd0") else 0.01
    if case == "fp32_device_tensor_lr":
        lr = torch.tensor(0.25, dtype=torch.float32, device="aurora")
    elif case == "fp32_cpu_tensor_lr":
        lr = torch.tensor(0.25, dtype=torch.float32, device="cpu")
    else:
        lr = 0.25

    p = nn.Parameter(torch.full((32,), 2.0, dtype=dtype, device="aurora"))
    g = torch.ones_like(p)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    step = torch.tensor(1.0, dtype=torch.float32, device=step_dev)

    saved_loss = p.square().sum()
    p_ver, g_ver, m_ver, v_ver, step_ver = (
        p._version,
        g._version,
        m._version,
        v._version,
        step._version,
    )
    lr_ver = lr._version if isinstance(lr, torch.Tensor) else None

    _call_fused_adamw([p], [g], [m], [v], [step], lr=lr, weight_decay=wd)

    assert p._version - p_ver == 1
    assert m._version - m_ver == 1
    assert v._version - v_ver == 1
    assert g._version == g_ver
    assert step._version == step_ver
    if isinstance(lr, torch.Tensor):
        assert lr._version == lr_ver

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        saved_loss.backward()
    assert au.cpu_fallback_count() == before_fallbacks


def test_multibatch_and_mixed_cpu_steps_bump_all_written_tensors_once():
    """Multi-tensor batches exceeding AURORA_ADAMW_BATCH_MAX and mixed CPU step counts all bump once."""
    before_fallbacks = au.cpu_fallback_count()
    n = 36
    params = [nn.Parameter(torch.full((16 + i,), 2.0, device="aurora")) for i in range(n)]
    grads = [torch.ones_like(p) for p in params]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    steps = [torch.tensor(float((i % 3) + 1), device="cpu") for i in range(n)]

    losses = [p.square().sum() for p in params]
    before = [(p._version, g._version, m._version, v._version, st._version)
              for p, g, m, v, st in zip(params, grads, ms, vs, steps)]

    _call_fused_adamw(params, grads, ms, vs, steps, lr=0.1, weight_decay=0.01)

    for (p, g, m, v, st), (pv, gv, mv, vv, sv), loss in zip(
        zip(params, grads, ms, vs, steps), before, losses
    ):
        assert p._version - pv == 1
        assert m._version - mv == 1
        assert v._version - vv == 1
        assert g._version == gv
        assert st._version == sv
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()
    assert au.cpu_fallback_count() == before_fallbacks


@pytest.mark.parametrize("contiguous_view", [True, False])
def test_view_parameter_mutation_propagates_to_base_version(contiguous_view):
    """Updating a contiguous slice or non-contiguous transposed view invalidates saved base tensors."""
    before_fallbacks = au.cpu_fallback_count()
    base = torch.full((4, 8), 2.0, device="aurora", requires_grad=True)
    loss = base.square().sum()
    p = base[:2] if contiguous_view else base.t()
    assert p.is_contiguous() == contiguous_view
    g = torch.ones_like(p)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    step = torch.tensor(1.0, device="aurora")

    base_ver, p_ver, m_ver, v_ver = base._version, p._version, m._version, v._version
    _call_fused_adamw([p], [g], [m], [v], [step], lr=0.25, weight_decay=0.01)

    assert p._version - p_ver == 1
    assert base._version - base_ver == 1
    assert m._version - m_ver == 1
    assert v._version - v_ver == 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()
    assert au.cpu_fallback_count() == before_fallbacks


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused", [None, True])
def test_state_tensors_saved_for_backward_detect_mutation(dtype, fused):
    """Optimizer moment buffers (exp_avg, exp_avg_sq) must detect stale backward after step()."""
    before_fallbacks = au.cpu_fallback_count()
    p = nn.Parameter(torch.full((32,), 2.0, dtype=dtype, device="aurora"))
    opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.01, fused=fused)
    p.grad = torch.ones_like(p)
    opt.step()

    exp_avg = opt.state[p]["exp_avg"]
    exp_avg_sq = opt.state[p]["exp_avg_sq"]
    x1 = torch.ones_like(p, requires_grad=True)
    x2 = torch.ones_like(p, requires_grad=True)
    loss_m = (x1 * exp_avg).sum()
    loss_v = (x2 * exp_avg_sq).sum()

    m_ver, v_ver = exp_avg._version, exp_avg_sq._version
    p.grad = torch.full_like(p, 2.0)
    opt.step()

    expect_fused = fused is True or hasattr(au, "_training")
    if expect_fused:
        assert exp_avg._version - m_ver == 1
        assert exp_avg_sq._version - v_ver == 1
    else:
        assert exp_avg._version > m_ver
        assert exp_avg_sq._version > v_ver

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_m.backward()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_v.backward()
    assert au.cpu_fallback_count() == before_fallbacks


@pytest.mark.parametrize("fused", [None, True])
def test_frozen_and_skipped_params_unchanged_and_saved_frozen_mutated_detected(fused):
    """Frozen/skipped params without grads keep versions; mutated requires_grad=False params still bump."""
    before_fallbacks = au.cpu_fallback_count()
    active = nn.Parameter(torch.full((16,), 2.0, device="aurora"))
    skipped = nn.Parameter(torch.full((16,), 3.0, device="aurora"))
    frozen = nn.Parameter(torch.full((16,), 4.0, device="aurora"), requires_grad=False)
    opt = torch.optim.AdamW([active, skipped, frozen], lr=0.1, fused=fused)

    # Step 1: active and skipped receive grads; frozen is untouched.
    active.grad = torch.ones_like(active)
    skipped.grad = torch.ones_like(skipped)
    frozen_ver = frozen._version
    opt.step()
    assert frozen._version == frozen_ver
    assert frozen not in opt.state

    # Step 2: only active receives a grad; skipped retains state from step 1.
    opt.zero_grad(set_to_none=True)
    x = torch.ones(16, device="aurora", requires_grad=True)
    loss_untouched = (x * frozen + x * skipped).sum()
    loss_active = active.square().sum()

    active_ver = active._version
    skipped_ver = skipped._version
    skipped_m_ver = opt.state[skipped]["exp_avg"]._version
    skipped_v_ver = opt.state[skipped]["exp_avg_sq"]._version
    skipped_step_ver = opt.state[skipped]["step"]._version
    frozen_ver = frozen._version

    active.grad = torch.ones_like(active)
    opt.step()

    assert frozen._version == frozen_ver
    assert skipped._version == skipped_ver
    assert opt.state[skipped]["exp_avg"]._version == skipped_m_ver
    assert opt.state[skipped]["exp_avg_sq"]._version == skipped_v_ver
    assert opt.state[skipped]["step"]._version == skipped_step_ver
    assert active._version > active_ver

    # Saved untouched params still backprop cleanly; active raises mutation error.
    loss_untouched.backward()
    torch.testing.assert_close(x.grad.cpu(), (frozen + skipped).detach().cpu())
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_active.backward()

    # Step 3: all grads None -> no-op, no version changes.
    opt.zero_grad(set_to_none=True)
    active_ver = active._version
    opt.step()
    assert active._version == active_ver

    # Step 4: requires_grad=False param with an explicit grad still updates and bumps version.
    x2 = torch.ones(16, device="aurora", requires_grad=True)
    loss_frozen = (x2 * frozen).sum()
    frozen_ver = frozen._version
    frozen.grad = torch.ones_like(frozen)
    opt.step()
    assert frozen._version > frozen_ver
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_frozen.backward()

    assert au.cpu_fallback_count() == before_fallbacks


def test_empty_params_do_not_bump_versions():
    """Empty parameters perform no raw writes and keep their versions in both non-AMP and AMP."""
    before_fallbacks = au.cpu_fallback_count()
    for amp in (False, True):
        p_empty = nn.Parameter(torch.empty(0, device="aurora"))
        p_real = nn.Parameter(torch.full((16,), 2.0, device="aurora"))
        g_empty, g_real = torch.empty(0, device="aurora"), torch.ones(16, device="aurora")
        m_empty, m_real = torch.empty(0, device="aurora"), torch.zeros(16, device="aurora")
        v_empty, v_real = torch.empty(0, device="aurora"), torch.zeros(16, device="aurora")
        steps = [torch.tensor(1.0, device="aurora"), torch.tensor(1.0, device="aurora")]
        grad_scale = torch.tensor(4.0, device="aurora") if amp else None
        found_inf = torch.tensor(0.0, device="aurora") if amp else None

        before_empty = (p_empty._version, g_empty._version, m_empty._version, v_empty._version)
        before_real = (p_real._version, g_real._version, m_real._version, v_real._version)

        _call_fused_adamw(
            [p_empty, p_real],
            [g_empty, g_real],
            [m_empty, m_real],
            [v_empty, v_real],
            steps,
            lr=0.25,
            grad_scale=grad_scale,
            found_inf=found_inf,
        )

        assert (p_empty._version, g_empty._version, m_empty._version, v_empty._version) == before_empty
        assert p_real._version - before_real[0] == 1
        assert g_real._version - before_real[1] == (1 if amp else 0)
        assert m_real._version - before_real[2] == 1
        assert v_real._version - before_real[3] == 1

    # Also exercise empty param through torch.optim.AdamW(fused=True).
    p_empty = nn.Parameter(torch.empty(0, device="aurora"))
    p_empty.grad = torch.empty(0, device="aurora")
    opt = torch.optim.AdamW([p_empty], lr=0.1, fused=True)
    pv = p_empty._version
    opt.step()
    assert p_empty._version == pv
    assert opt.state[p_empty]["exp_avg"]._version == 0
    assert opt.state[p_empty]["exp_avg_sq"]._version == 0
    assert au.cpu_fallback_count() == before_fallbacks


@pytest.mark.parametrize("non_contiguous", [False, True])
@pytest.mark.parametrize("with_grad_scale", [True, False])
def test_amp_direct_scaled_adamw_versions_and_stale_detection(non_contiguous, with_grad_scale):
    """AMP scaled_adam writes p, g, m, v in-place (contiguous or strided) and bumps each once."""
    before_fallbacks = au.cpu_fallback_count()
    base = torch.full((4, 8), 2.0, device="aurora", requires_grad=True)
    p = base.t() if non_contiguous else base
    g = torch.full((4, 8), 4.0, device="aurora")
    g = g.t() if non_contiguous else g
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    step = torch.tensor(1.0, device="aurora")
    grad_scale = torch.tensor(2.0, device="aurora") if with_grad_scale else None
    found_inf = torch.tensor(0.0, device="aurora")

    loss_p = base.square().sum()
    x = torch.ones_like(g, requires_grad=True)
    loss_g = (x * g).sum()

    pv, gv, mv, vv = p._version, g._version, m._version, v._version
    sv, fiv = step._version, found_inf._version
    gsv = grad_scale._version if grad_scale is not None else None

    _call_fused_adamw(
        [p], [g], [m], [v], [step],
        lr=0.25, grad_scale=grad_scale, found_inf=found_inf,
    )

    assert p._version - pv == 1
    assert base._version - pv == 1
    assert g._version - gv == 1
    assert m._version - mv == 1
    assert v._version - vv == 1
    assert step._version == sv
    assert found_inf._version == fiv
    if grad_scale is not None:
        assert grad_scale._version == gsv
    expected_g = 2.0 if with_grad_scale else 4.0
    torch.testing.assert_close(g.cpu(), torch.full_like(g, expected_g).cpu())

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_p.backward()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss_g.backward()
    assert au.cpu_fallback_count() == before_fallbacks


def test_amp_grad_scaler_normal_overflow_and_graph_capture():
    """GradScaler + fused AdamW detects stale params, preserves overflow skip, and captures cleanly."""
    before_fallbacks = au.cpu_fallback_count()
    net = nn.Linear(4, 2, bias=True).to("aurora")
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, fused=True)
    scaler = torch.amp.GradScaler("aurora", init_scale=8.0, growth_interval=2)

    # Normal AMP step detects stale saved parameter.
    with torch.autocast("aurora", dtype=torch.float16):
        out = net(torch.ones(3, 4, device="aurora"))
        loss = out.sum()
    stale = net.weight.square().sum()
    scaler.scale(loss).backward()
    w_ver = net.weight._version
    g_ver = net.weight.grad._version
    scaler.step(opt)
    scaler.update()
    assert net.weight._version - w_ver == 1
    assert opt.state[net.weight]["exp_avg"]._version == 1
    assert opt.state[net.weight]["exp_avg_sq"]._version == 1
    assert net.weight.grad._version >= g_ver + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        stale.backward()

    # Overflow step leaves weights unchanged while conservatively bumping without host sync.
    opt.zero_grad(set_to_none=True)
    old_weight = net.weight.detach().cpu().clone()
    with torch.autocast("aurora", dtype=torch.float16):
        loss = net(torch.ones(3, 4, device="aurora")).sum()
    scaler.scale(loss).backward()
    net.bias.grad[0] = float("inf")
    w_ver = net.weight._version
    scaler.step(opt)
    scaler.update()
    assert torch.equal(old_weight, net.weight.detach().cpu())
    assert net.weight._version - w_ver == 1
    assert opt.state[net.weight]["step"].item() == 1.0
    assert scaler.get_scale() == 4.0

    # Verify zero host sync / D2H reads by capturing both non-AMP (device lr+step)
    # and AMP (device step+grad_scale+found_inf) launches in a HIP graph.
    if hasattr(au, "Graph"):
        p = torch.full((32,), 2.0, device="aurora")
        g = torch.ones_like(p)
        m = torch.zeros_like(p)
        v = torch.zeros_like(p)
        step = torch.tensor(1.0, device="aurora")
        lr_dev = torch.tensor(0.25, device="aurora")
        graph = au.Graph()
        with au.graph(graph):
            _call_fused_adamw([p], [g], [m], [v], [step], lr=lr_dev)
        graph.replay()
        assert p.cpu()[0].item() != 2.0

        p2 = torch.full((32,), 2.0, device="aurora")
        g2 = torch.full_like(p2, 4.0)
        m2 = torch.zeros_like(p2)
        v2 = torch.zeros_like(p2)
        step2 = torch.tensor(1.0, device="aurora")
        gs2 = torch.tensor(2.0, device="aurora")
        fi2 = torch.tensor(1.0, device="aurora")
        amp_graph = au.Graph()
        with au.graph(amp_graph):
            _call_fused_adamw([p2], [g2], [m2], [v2], [step2], lr=0.25, grad_scale=gs2, found_inf=fi2)
        amp_graph.replay()
        assert torch.equal(p2.cpu(), torch.full((32,), 2.0))
        fi2.zero_()
        amp_graph.replay()
        assert p2.cpu()[0].item() != 2.0

    assert au.cpu_fallback_count() == before_fallbacks


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inference_mode_and_failed_launch_version_accounting(dtype):
    """InferenceMode handles normal and inference tensors cleanly; failed launches do not bump."""
    before_fallbacks = au.cpu_fallback_count()

    # Normal tensor updated inside inference_mode still bumps once (no double count in fallback).
    p = nn.Parameter(torch.full((16,), 2.0, dtype=dtype, device="aurora"))
    g = torch.ones_like(p)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    step = torch.tensor(1.0, device="aurora")
    loss = p.square().sum()
    pv, mv, vv = p._version, m._version, v._version
    with torch.inference_mode():
        torch._fused_adamw_(
            [p], [g], [m], [v], [], [step],
            lr=0.25, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8,
            amsgrad=False, maximize=False,
        )
    assert p._version - pv == 1
    assert m._version - mv == 1
    assert v._version - vv == 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # Inference tensor is allowed inside inference_mode, rejected outside before mutating values.
    with torch.inference_mode():
        inf_p = torch.full((16,), 2.0, dtype=dtype, device="aurora")
        inf_g = torch.ones_like(inf_p)
        inf_m = torch.zeros_like(inf_p)
        inf_v = torch.zeros_like(inf_p)
        inf_step = torch.tensor(1.0, device="aurora")
        torch._fused_adamw_(
            [inf_p], [inf_g], [inf_m], [inf_v], [], [inf_step],
            lr=0.25, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8,
            amsgrad=False, maximize=False,
        )
        after_in_mode = inf_p.cpu().clone()
    assert after_in_mode[0].item() != 2.0
    with pytest.raises(RuntimeError, match="inference tensor"):
        _call_fused_adamw([inf_p], [inf_g], [inf_m], [inf_v], [inf_step], lr=0.25, weight_decay=0.01)
    assert torch.equal(inf_p.cpu(), after_in_mode)

    # Invalid hyperparameters rejected by native dispatch must not bump versions.
    p_bad = nn.Parameter(torch.full((16,), 2.0, device="aurora"))
    g_bad = torch.ones_like(p_bad)
    m_bad = torch.zeros_like(p_bad)
    v_bad = torch.zeros_like(p_bad)
    step_bad = torch.tensor(1.0, device="aurora")
    pv, mv, vv = p_bad._version, m_bad._version, v_bad._version
    with pytest.raises(RuntimeError):
        _call_fused_adamw([p_bad], [g_bad], [m_bad], [v_bad], [step_bad], lr=-1.0)
    assert (p_bad._version, m_bad._version, v_bad._version) == (pv, mv, vv)
    with pytest.raises(RuntimeError, match="amsgrad"):
        _call_fused_adamw([p_bad], [g_bad], [m_bad], [v_bad], [step_bad], amsgrad=True)
    assert (p_bad._version, m_bad._version, v_bad._version) == (pv, mv, vv)

    assert au.cpu_fallback_count() == before_fallbacks


def test_python_dispatch_and_fake_tensor_visibility():
    """Removing AutogradPrivateUse1 override lets TorchDispatchMode and FakeTensorMode see _fused_adamw_."""
    seen = []

    class _Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(str(func))
            return func(*args, **(kwargs or {}))

    p = nn.Parameter(torch.full((16,), 2.0, device="aurora"))
    g = torch.ones_like(p)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    step = torch.tensor(1.0, device="aurora")
    lr_dev = torch.tensor(0.25, device="aurora")
    with _Record():
        _call_fused_adamw([p], [g], [m], [v], [step], lr=0.25)
        _call_fused_adamw([p], [g], [m], [v], [step], lr=lr_dev)
    assert any("_fused_adamw_.default" in op for op in seen), seen
    assert any("_fused_adamw_.tensor_lr" in op for op in seen), seen

    with FakeTensorMode():
        fp = torch.empty(16, device="aurora")
        fg = torch.empty(16, device="aurora")
        fm = torch.empty(16, device="aurora")
        fv = torch.empty(16, device="aurora")
        fs = torch.empty((), device="aurora")
        flr = torch.empty((), device="aurora")
        _call_fused_adamw([fp], [fg], [fm], [fv], [fs], lr=0.25)
        _call_fused_adamw([fp], [fg], [fm], [fv], [fs], lr=flr)


def test_standalone_without_aurora_training_detects_mutation():
    """Explicit fused=True detects stale parameter mutation when aurora_training is absent."""
    code = """
import sys
sys.modules["aurora_training"] = None
import torch
import torch_aurora as au
assert sys.modules.get("aurora_training") is None
au.strict_mode(True)
for dtype in (torch.float32, torch.bfloat16):
    for option in (None, False, True):
        p = torch.nn.Parameter(torch.full((32,), 2.0, dtype=dtype, device="aurora"))
        opt = torch.optim.AdamW([p], lr=0.25, weight_decay=0.0, fused=option)
        first = p.sum()
        second = p.square().sum()
        first.backward()
        before = p._version
        opt.step()
        opt.zero_grad(set_to_none=True)
        assert p.detach().cpu()[0].item() != 2.0
        if option is True:
            assert p._version - before == 1, (dtype, option, p._version - before)
        else:
            assert p._version > before
        try:
            second.backward()
            raise AssertionError(f"missed stale mutation for {dtype} fused={option}")
        except RuntimeError as exc:
            if "modified by an inplace operation" not in str(exc):
                raise
        assert au.cpu_fallback_count() == 0
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=120)
