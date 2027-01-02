"""Fullgraph eager vs compiled standard cross-entropy tests on Aurora."""

import pytest
import torch
import torch.nn.functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")
_TOLS = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _sample(seed, rows, vocab, dtype, ignore, stride, unreduced):
    torch.manual_seed(seed)
    logits = (torch.randn(rows, vocab) * 0.25).to("aurora", dtype)
    target = torch.randint(1 if ignore == 0 else 0, vocab, (rows,), dtype=torch.long)
    target[::stride] = ignore
    grad = torch.randn((rows,) if unreduced else ()).to("aurora")
    return logits, target, grad


def _run(fn, logits, target, grad):
    x = logits.detach().requires_grad_()
    loss = fn(x, target)
    (dx,) = torch.autograd.grad(loss, x, grad.to(loss.dtype))
    return loss.detach().cpu(), dx.detach().cpu()


def _check_parity(fn, logits, target_cpu, grad, dtype, *, loss_dtype=None, equal_nan=False):
    target_au = target_cpu.to("aurora")
    ref_loss, ref_dx = _run(fn, logits, target_au, grad)
    compiled = torch.compile(fn, backend="aurora", fullgraph=True)
    before = au.cpu_fallback_count()
    _run(compiled, logits, target_au, grad)
    got_loss, got_dx = _run(compiled, logits, target_au, grad)
    assert au.cpu_fallback_count() == before
    assert got_loss.dtype == ref_loss.dtype == (loss_dtype or dtype)
    assert got_dx.dtype == ref_dx.dtype == dtype
    tol = _TOLS[dtype]
    torch.testing.assert_close(got_loss, ref_loss, rtol=tol, atol=tol, equal_nan=equal_nan)
    torch.testing.assert_close(got_dx, ref_dx, rtol=tol, atol=tol, equal_nan=equal_nan)
    return got_loss, got_dx


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("smoothing,ignore", [(0.0, -100), (0.1, 0)])
def test_f_cross_entropy_fullgraph(dtype, reduction, smoothing, ignore):
    logits, target, grad = _sample(901, 12, 31, dtype, ignore, 4, reduction == "none")
    fn = lambda x, t: F.cross_entropy(x * 0.5, t, ignore_index=ignore, reduction=reduction, label_smoothing=smoothing) * 0.5
    _, dx = _check_parity(fn, logits, target, grad, dtype)
    assert torch.equal(dx[target == ignore], torch.zeros_like(dx[target == ignore]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", [0, 1, 2])
def test_aten_cross_entropy_loss_fullgraph(dtype, reduction):
    logits, target, grad = _sample(902, 10, 23, dtype, -100, 3, reduction == 0)
    fn = lambda x, t: torch.ops.aten.cross_entropy_loss.default(x, t, None, reduction, -100, 0.05) + 0.25
    _, dx = _check_parity(fn, logits, target, grad, dtype)
    assert torch.equal(dx[target == -100], torch.zeros_like(dx[target == -100]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_all_ignored_fullgraph(dtype, reduction):
    logits, target, grad = _sample(903, 8, 19, dtype, -100, 1, reduction == "none")
    fn = lambda x, t: F.cross_entropy(x, t, reduction=reduction, label_smoothing=0.1)
    loss, dx = _check_parity(fn, logits, target, grad, dtype, equal_nan=True)
    assert torch.isnan(loss) if reduction == "mean" else torch.equal(loss, torch.zeros_like(loss))
    assert torch.equal(dx, torch.zeros_like(dx))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("reduction", ["mean", "none"])
@pytest.mark.parametrize("enabled,inside", [(False, False), (True, False), (True, True)])
def test_cross_entropy_autocast_fullgraph(dtype, reduction, enabled, inside):
    logits, target, grad = _sample(904, 10, 29, dtype, -100, 5, reduction == "none")

    def fn(x, t):
        if inside:
            with torch.amp.autocast("aurora", dtype=dtype, enabled=enabled):
                return F.cross_entropy(x, t, reduction=reduction, label_smoothing=0.1)
        return F.cross_entropy(x, t, reduction=reduction, label_smoothing=0.1)

    with torch.amp.autocast("aurora", dtype=dtype, enabled=(enabled and not inside)):
        _check_parity(fn, logits, target, grad, dtype, loss_dtype=torch.float32 if enabled else dtype)
