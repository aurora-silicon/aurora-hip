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


@pytest.fixture
def rms_calls(monkeypatch):
    """Observe the actual graph passed to AOT, including rejected expressions."""
    import importlib
    compiler = importlib.import_module("torch_aurora.compile")
    rewrite = compiler._rewrite_rms_norm
    calls = []

    def observe(gm):
        rewrite(gm)
        gm.graph.lint()
        calls.append(sum(n.target is torch.ops.aurora._rms_forward.default for n in gm.graph.nodes))

    monkeypatch.setattr(compiler, "_rewrite_rms_norm", observe)
    return calls


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_expanded_rms_norm_rounds_before_weight(dtype, rms_calls):
    def model(a, w):
        x = a.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        y = x * torch.rsqrt(variance + 1e-6)
        return w * y.to(a.dtype)

    def reference(a, w):
        return w * F.rms_norm(a.float(), (64,), None, 1e-6).to(a.dtype)

    torch.manual_seed(103)
    compiled = torch.compile(model, backend="aurora", fullgraph=True, dynamic=False,
                             options={"cudagraphs": True})
    before = au.cpu_fallback_count()
    for _ in range(4):
        a = _au(2, 3, 4, 64, dtype=torch.bfloat16)
        w = _au(64, dtype=dtype)
        dy = _au(*a.shape, dtype=dtype, requires_grad=False)
        expected = _run_grads(reference, (a, w), (a, w), dy)
        actual = _run_grads(compiled, (a, w), (a, w), dy)
        for result, ref in zip(actual, expected):
            torch.testing.assert_close(result, ref, atol=0, rtol=0)
    assert rms_calls == [1]
    assert au.cpu_fallback_count() == before


@pytest.mark.parametrize("case", ["axis", "power", "shared", "epsilon", "layout", "dtype"])
def test_expanded_rms_norm_rejects_other_expressions(case, rms_calls):
    def model(a):
        x = a.to(torch.float32)
        variance = x.pow(4 if case == "power" else 2).mean(
            -2 if case == "axis" else -1, keepdim=True)
        y = x * torch.rsqrt(variance + (0.0 if case == "epsilon" else 1e-6))
        out = y.to(torch.bfloat16)
        return (out, variance) if case == "shared" else out

    torch.manual_seed(104)
    a = _au(4, 32, dtype=torch.float32 if case == "dtype" else torch.bfloat16)
    if case == "layout":
        a = a.t()
    compiled = torch.compile(model, backend="aurora", fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(a), model(a), rtol=0.01, atol=1e-5)
    assert rms_calls == [0]


def test_expanded_rms_norm_dynamic_rows(rms_calls):
    """Reuse the native core across sequence lengths without enabling dynamic replay."""
    def model(a):
        x = a.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(variance + 1e-6)).to(a.dtype)

    def reference(a):
        return F.rms_norm(a.float(), (a.size(-1),), None, 1e-6).to(a.dtype)

    torch.manual_seed(105)
    compiled = torch.compile(model, backend="aurora", fullgraph=True, dynamic=True)
    before = au.cpu_fallback_count()
    for batch, length, width in [(2, 13, 96), (3, 17, 128), (2, 13, 96)]:
        a = _au(batch, length, width, dtype=torch.bfloat16)
        dy = _au(*a.shape, dtype=a.dtype, requires_grad=False)
        expected = _run_grads(reference, (a,), (a,), dy)
        actual = _run_grads(compiled, (a,), (a,), dy)
        for result, ref in zip(actual, expected):
            torch.testing.assert_close(result, ref, atol=0, rtol=0)
    assert rms_calls == [1]
    empty = _au(2, 0, 96, dtype=torch.bfloat16)
    assert compiled(empty).shape == empty.shape
    assert rms_calls == [1, 0]
    assert au.cpu_fallback_count() == before


def test_expanded_rms_norm_keeps_runtime_epsilon(rms_calls):
    def model(a, eps):
        x = a.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(variance + eps)).to(a.dtype)

    compiled = torch.compile(model, backend="aurora", fullgraph=True, dynamic=True)
    a = _au(3, 17, 96, dtype=torch.bfloat16)
    for epsilon in (1e-6, 0.5):
        eps = torch.tensor(epsilon, device="aurora")
        torch.testing.assert_close(compiled(a, eps), model(a, eps), rtol=0.01, atol=1e-5)
    assert rms_calls == [0]


def test_lifted_rms_epsilon_reuses_graph_and_checks_range(monkeypatch):
    """Changing a Python float should neither pin its first value nor retrace per value."""
    import importlib

    compiler = importlib.import_module("torch_aurora.compile")
    rewrite = compiler._rewrite_rms_norm
    hits = []

    def observe(gm):
        rewrite(gm)
        gm.graph.lint()
        hits.append(sum(str(n.target) == "aurora._rms_forward_cpu_eps.default" for n in gm.graph.nodes))

    monkeypatch.setattr(compiler, "_rewrite_rms_norm", observe)

    def model(a, eps):
        x = a.to(torch.float32)
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)).to(a.dtype)

    torch.manual_seed(106)
    compiled = torch.compile(model, backend="aurora", fullgraph=True, dynamic=True)
    before = au.cpu_fallback_count()
    for batch, eps in [(2, 1e-6), (3, 0.25), (4, 1.0), (2, 1e-5)]:
        a = _au(batch, 13, 96, dtype=torch.bfloat16)
        dy = _au(*a.shape, dtype=a.dtype, requires_grad=False)
        ref = F.rms_norm(a.float(), (96,), None, eps).to(a.dtype)
        y = compiled(a, eps)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(y, a, dy), torch.autograd.grad(ref, a, dy),
                                   atol=0, rtol=0)
    assert hits == [1]
    for eps in (0.0, -0.25, 2.0, 1e-50):
        torch.testing.assert_close(compiled(a, eps), model(a, eps), equal_nan=True, atol=1e-5, rtol=0.01)
    assert len(hits) > 1 and sum(hits) == 1
    assert au.cpu_fallback_count() == before


def test_rms_cpu_epsilon_rejects_device_and_differentiable_inputs():
    from torch_aurora._compiler_ops import is_capturable_aurora_op

    op = torch.ops.aurora._rms_forward_cpu_eps.default
    assert not is_capturable_aurora_op(op)
    x = _au(2, 32)
    for eps in (torch.tensor(0.25, device="aurora"), torch.tensor(0.25, dtype=torch.float64, requires_grad=True)):
        with pytest.raises(ValueError, match="scalar CPU float64"):
            op(x, None, eps)
