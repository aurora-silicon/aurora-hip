"""Integration tests for compiler-native Aurora RMSNorm forward and first-order backward."""

import gc
import pytest
import torch
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")


@pytest.fixture(scope="module", autouse=True)
def _release_graphs():
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _au(*shape, dtype=torch.float32, requires_grad=True):
    return (torch.randn(shape) * 0.25).to("aurora", dtype).requires_grad_(requires_grad)


def _run_grads(fn, inputs, targets, dy):
    y = fn(*inputs)
    return (y.detach().cpu(), *(g.detach().cpu() for g in torch.autograd.grad(y, targets, dy)))


def _verify(fn, inputs, targets, dy, x_dtype, has_dw=False, has_dx=True):
    expected = _run_grads(fn, inputs, targets, dy)
    compiled = torch.compile(fn, backend="aurora", fullgraph=True)
    before = au.cpu_fallback_count()
    actual = _run_grads(compiled, inputs, targets, dy)
    assert au.cpu_fallback_count() == before
    assert [t.dtype for t in actual] == [t.dtype for t in expected]
    # Forward and dX are deterministic; dW uses unordered cross-block atomics.
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    if has_dx:
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    if has_dw:
        tol = 1e-2 if x_dtype == torch.bfloat16 else (2e-3 if x_dtype == torch.float16 else 1e-5)
        torch.testing.assert_close(actual[-1], expected[-1], rtol=tol, atol=tol)


@pytest.mark.parametrize("entry", ["functional", "torch", "aten"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("weight_mode", ["none", "frozen", "trained"])
def test_rms_norm_entrypoints_and_weights(entry, dtype, weight_mode):
    torch.manual_seed(901)
    x = _au(6, 32, dtype=dtype)
    w = None if weight_mode == "none" else _au(32, dtype=dtype, requires_grad=weight_mode == "trained")
    dy = _au(6, 32, dtype=dtype, requires_grad=False)
    fn = {
        "functional": lambda a, wt: F.rms_norm(a, (32,), wt, eps=1e-5) + a * 0.25,
        "torch": lambda a, wt: torch.rms_norm(a, (32,), wt, 1e-5) + a * 0.25,
        "aten": lambda a, wt: torch.ops.aten.rms_norm.default(a, [32], wt, 1e-5) + a * 0.25,
    }[entry]
    targets = (x, w) if weight_mode == "trained" else (x,)
    _verify(fn, (x, w), targets, dy, dtype, has_dw=weight_mode == "trained")


@pytest.mark.parametrize("x_dtype,w_dtype,autocast", [
    (torch.bfloat16, torch.float32, False), (torch.bfloat16, torch.float32, True),
    (torch.float16, torch.float32, True), (torch.float32, torch.bfloat16, False),
    (torch.float32, torch.float32, True),
])
def test_rms_norm_mixed_dtype_autocast_and_default_eps(x_dtype, w_dtype, autocast):
    torch.manual_seed(902)
    x, w = _au(4, 8, 64, dtype=x_dtype), _au(64, dtype=w_dtype)
    dy = _au(4, 8, 64, dtype=x_dtype, requires_grad=False)
    ac_dtype = torch.float16 if x_dtype == torch.float16 else torch.bfloat16
    def model(a, wt):
        with torch.amp.autocast("aurora", dtype=ac_dtype, enabled=autocast):
            return F.rms_norm(a, (64,), wt, eps=None) + a * 0.5
    _verify(model, (x, w), (x, w), dy, x_dtype, has_dw=True)


def test_rms_norm_noncontig_and_1d_input():
    torch.manual_seed(903)
    x = _au(2, 8, 4, 32, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2).detach().requires_grad_()
    w = _au(64, dtype=torch.bfloat16, requires_grad=False)[::2].detach().requires_grad_()
    assert not x.is_contiguous() and not w.is_contiguous()
    dy = _au(*x.shape, dtype=torch.bfloat16, requires_grad=False)
    model = lambda a, wt: F.rms_norm(a, (32,), wt)  # noqa: E731
    _verify(model, (x, w), (x, w), dy, torch.bfloat16, has_dw=True)
    x1, w1, dy1 = _au(32, requires_grad=False), _au(32), _au(32, requires_grad=False)
    _verify(model, (x1, w1), (w1,), dy1, torch.float32, has_dw=True, has_dx=False)
