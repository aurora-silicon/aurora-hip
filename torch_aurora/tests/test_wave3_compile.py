"""Exercise the Dynamo boundary, compiler-native ops, and native training rewrites on Aurora."""

import pytest
import torch
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")


@pytest.fixture(autouse=True)
def reset_dynamo():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _input(*shape, dtype=torch.float32):
    return (torch.randn(shape) * 0.25).to("aurora", dtype).requires_grad_()


def _run(fn, inputs, dy):
    y = fn(*inputs)
    grads = torch.autograd.grad(y, tuple(x for x in inputs if x.requires_grad), dy)
    outputs = y if isinstance(y, tuple) else (y,)
    return tuple(t.detach().cpu() for t in (*outputs, *grads))


@pytest.mark.parametrize("overload", [False, True])
def test_lora_native_boundary(overload):
    def model(x, w, a, b):
        if overload:
            y = torch.ops.aurora.lora_linear.default(
                scaling=0.75, x=x, base_weight=w, base_bias=None, lora_a=a, lora_b=b
            )
        else:
            y = torch.ops.aurora.lora_linear(x, w, None, a, b, 0.75)
        return y + 1

    torch.manual_seed(33)
    inputs = (_input(8, 32), _input(48, 32), _input(16, 32), _input(48, 16))
    dy = _input(8, 48).detach()
    with pytest.raises(torch._dynamo.exc.Unsupported, match="Native Aurora autograd kernel"):
        torch.compile(model, backend="aurora", fullgraph=True)(*inputs)
    compiled = torch.compile(model, backend="aurora")
    torch.testing.assert_close(_run(compiled, inputs, dy), _run(model, inputs, dy), rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(au, "chunked_cross_entropy"), reason="requires libaurora_train")
def test_chunked_loss_still_requires_a_graph_break():
    x = _input(4, 16)
    lm_w = _input(16, 16)
    targets = torch.randint(0, 16, (4,)).to("aurora")
    with pytest.raises(torch._dynamo.exc.Unsupported, match="Native Aurora autograd kernel"):
        torch.compile(
            lambda h, wt, t: au.chunked_cross_entropy(h, wt, t) + 1.0,
            backend="aurora",
            fullgraph=True,
        )(x, lm_w, targets)


def _swiglu(gate, up):
    return F.silu(gate) * up


def _mlp(x, gate, up, down):
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def _residual_mlp(x, gate, up, down):
    return x + F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def _shared(gate, up):
    activation = F.silu(gate)
    return activation * up, activation


@pytest.mark.skipif(not hasattr(au, "fused_swiglu"), reason="requires libaurora_train")
@pytest.mark.parametrize(
    "case",
    [
        "activation",
        "mlp",
        "residual_mlp",
        "cudagraph",
        "disabled",
        "broadcast",
        "bf16",
        "shared",
        "dynamic",
        "strided",
    ],
)
def test_swiglu_dispatch_and_gradients(case):
    from torch_aurora import _compiler_ops

    torch.manual_seed(34)
    has_compiler_swiglu = _compiler_ops.has_compiler_op("fused_swiglu")
    if case in ("residual_mlp", "cudagraph") and not has_compiler_swiglu:
        pytest.skip("requires compiler-native aurora::fused_swiglu")

    dtype = torch.bfloat16 if case == "bf16" else torch.float32
    model = _swiglu
    inputs = (_input(8, 32, dtype=dtype), _input(1 if case == "broadcast" else 8, 32, dtype=dtype))
    dy = _input(8, 32, dtype=dtype).detach()
    if case == "mlp":
        model = _mlp
        inputs = (_input(8, 32), _input(48, 32), _input(48, 32), _input(32, 48))
    elif case in ("residual_mlp", "cudagraph"):
        model = _residual_mlp
        inputs = (_input(8, 32), _input(48, 32), _input(48, 32), _input(32, 48))
    elif case == "strided":
        inputs = (_input(32, 8).t(), inputs[1])
    elif case == "shared":
        model = _shared
        dy = (dy, -dy)

    options = {} if case == "disabled" else {"native_swiglu": True}
    if case == "cudagraph":
        options["cudagraphs"] = True

    compiled = torch.compile(
        model,
        backend="aurora",
        fullgraph=True,
        dynamic=case == "dynamic",
        options=options,
    )
    expected = _run(model, inputs, dy)
    before_fallbacks = au.cpu_fallback_count()
    before_stats = au.compile_stats()
    _run(compiled, inputs, dy)
    if case == "cudagraph":
        # Two warmups + capture + replay.
        _run(compiled, inputs, dy)
        _run(compiled, inputs, dy)
        after_capture = au.compile_stats()
        assert after_capture["graph_captures"] > before_stats["graph_captures"]
        actual = _run(compiled, inputs, dy)
        after_replay = au.compile_stats()
        assert after_replay["graph_replays"] > after_capture["graph_replays"]
    else:
        # Observe the dispatcher on a cached invocation, including MLPs where
        # the final projection hides the native activation's autograd node.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            actual = _run(compiled, inputs, dy)
        avgs = prof.key_averages()
        if has_compiler_swiglu:
            fwd_calls = sum(e.count for e in avgs if e.key == "aurora::fused_swiglu")
            bwd_calls = sum(e.count for e in avgs if e.key == "aurora::_fused_swiglu_backward")
            expect_native = int(case in ("activation", "mlp", "residual_mlp"))
            assert fwd_calls == expect_native
            assert bwd_calls == expect_native
        else:
            calls = sum(e.count for e in avgs if e.key == "torch_aurora::fused_swiglu")
            assert calls == int(case in ("activation", "mlp"))
    assert au.cpu_fallback_count() == before_fallbacks
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not hasattr(au, "fused_swiglu"), reason="requires libaurora_train")
def test_legacy_op_redirect_fullgraph():
    from torch_aurora import _compiler_ops

    if not (_compiler_ops.has_compiler_op("fused_swiglu") and _compiler_ops.has_compiler_op("fused_rope")):
        pytest.skip("requires compiler-native aurora ops")

    torch.manual_seed(36)
    g = _input(2, 4, 8, 64, dtype=torch.bfloat16)
    u = _input(2, 4, 8, 64, dtype=torch.bfloat16)
    cos = (torch.randn(8, 32) * 0.25).to("aurora", torch.bfloat16)
    sin = (torch.randn(8, 32) * 0.25).to("aurora", torch.bfloat16)
    dy = _input(2, 4, 8, 64, dtype=torch.bfloat16).detach()

    def legacy_fn(gate, up, c, s):
        act = torch.ops.torch_aurora.fused_swiglu(gate, up)
        return torch.ops.torch_aurora.fused_rope(act, c, s, interleaved=False, bshd=False) + gate

    expected = _run(legacy_fn, (g, u, cos, sin), dy)
    compiled = torch.compile(legacy_fn, backend="aurora", fullgraph=True)
    before = au.cpu_fallback_count()
    _run(compiled, (g, u, cos, sin), dy)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = _run(compiled, (g, u, cos, sin), dy)
    keys = {e.key: e.count for e in prof.key_averages()}
    assert keys.get("aurora::fused_swiglu", 0) == 1
    assert keys.get("aurora::_fused_swiglu_backward", 0) == 1
    assert keys.get("aurora::fused_rope", 0) == 1
    assert keys.get("aurora::_fused_rope_backward", 0) == 1
    assert au.cpu_fallback_count() == before
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["fp32", "bf16", "scaled", "disabled", "shared", "broadcast", "other_input"])
def test_plain_lora_dispatch_and_gradients(case):
    def model(x, w, a, b):
        base = F.linear(x, w)
        mid = F.linear(x + 1 if case == "other_input" else x, a)
        if case == "scaled":
            mid = mid * 2.0
        y = base + F.linear(mid, b)
        return (y, mid) if case == "shared" else y

    torch.manual_seed(111)
    dtype = torch.bfloat16 if case == "bf16" else torch.float32
    inputs = tuple(_input(*shape, dtype=dtype) for shape in (
        (64, 128), (128, 128), (16, 128), (1 if case == "broadcast" else 128, 16)
    ))
    dy = _input(64, 128, dtype=dtype).detach()
    if case == "shared":
        dy = (dy, _input(64, 16).detach())
    compiled = torch.compile(
        model, backend="aurora", fullgraph=True, dynamic=False,
        options={"native_lora": case != "disabled"},
    )
    expected = _run(model, inputs, dy)
    _run(compiled, inputs, dy)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = _run(compiled, inputs, dy)
    calls = sum(e.count for e in prof.key_averages() if e.key == "aurora::lora_linear")
    assert calls == int(case in ("fp32", "bf16", "scaled"))
    if dtype == torch.bfloat16:
        for got, ref in zip(actual, expected):
            assert (got.float() - ref.float()).norm() <= 0.008 * ref.float().norm()
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

def test_swiglu_does_not_move_past_gate_mutation():
    def model(g, up):
        gate = g.clone()
        act = F.silu(gate)
        gate.add_(1)
        return act * up + gate

    inputs = (_input(8, 32).detach(), _input(8, 32))
    dy = _input(8, 32).detach()
    compiled = torch.compile(model, backend="aurora", fullgraph=True,
                             options={"native_swiglu": True})
    torch.testing.assert_close(_run(compiled, inputs, dy), _run(model, inputs, dy))


def test_training_autocast_transitions():
    def model(x, t, q):
        return F.cross_entropy(x, t), F.scaled_dot_product_attention(q, q, q)

    x = _input(8, 16, dtype=torch.bfloat16)
    t = torch.arange(8).to("aurora")
    q = _input(1, 2, 8, 64)
    compiled = torch.compile(model, backend="aurora", fullgraph=True)
    for dtype in (None, torch.bfloat16, torch.float16, None):
        with torch.autocast("aurora", dtype=dtype or torch.bfloat16, enabled=dtype is not None):
            expected = model(x, t, q)
            actual = compiled(x, t, q)
        for got, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(got.cpu(), ref.cpu())


def test_weighted_ce_eager_boundary():
    def model(x, t, w):
        return F.cross_entropy(x + 1, t, weight=w) * 2

    inputs = (_input(8, 16), torch.arange(8).to("aurora"), torch.ones(16, device="aurora"))
    compiled = torch.compile(model, backend="aurora", fullgraph=False)
    torch.testing.assert_close(_run(compiled, inputs, None), _run(model, inputs, None))


def test_half_subnormal_rounding_between_fused_ops():
    # The product is halfway between FP16 subnormals. A single FMA rounds differently.
    x = torch.full((2048,), -503 * 2**-24, dtype=torch.float16).to("aurora")

    def model(a):
        return a + a * 0.5

    compiled = torch.compile(model, backend="aurora", fullgraph=True)
    torch.testing.assert_close(compiled(x).cpu(), model(x).cpu(), rtol=0, atol=0)


def test_fused_index_width():
    """A small logical grid can still address offsets that need 64 bits."""
    from torch_aurora.compile import _index

    row = torch.empty(768, device="meta")
    assert "unsigned(i)" in _index(row, (1024, 768), [], True)
    assert "unsigned(i)" not in _index(row, (2**23, 768), [], True)
    assert "unsigned(W)" in _index(row, (1024, 768), [], False)
    edge = torch.empty(65536, device="meta")
    assert "unsigned" not in _index(edge, (65536, 65536), [], False)
    # No physical allocation is needed to test the large stride case.
    view = torch.empty_strided((6, 768), (2**30, 1), device="meta")
    offset = _index(view, (6, 768), [], True)
    assert "I((unsigned(i)/768))*1073741824" in offset


@pytest.mark.parametrize("dynamic", [False, True])
def test_fused_index_coordinates(monkeypatch, dynamic):
    """Exercise non-power-of-two broadcasts and transposes in a real launch."""
    from importlib import import_module

    compiler = import_module("torch_aurora.compile")
    source = compiler._source
    kernels = []

    def record(*args, **kwargs):
        code = source(*args, **kwargs)
        kernels.append(code)
        return code

    monkeypatch.setattr(compiler, "_source", record)

    def mix(x, y, row):
        return (x + y) * row

    compiled = torch.compile(mix, backend="aurora", fullgraph=True, dynamic=dynamic)
    before = au.cpu_fallback_count()
    shapes = [(2, 64), (3, 96), (2, 64)] if dynamic else [(2, 64)] * 2
    for batch, width in shapes:
        x = _input(batch, 13, 21, width).transpose(1, 2)
        y = _input(batch, 21, 13, width)
        row = _input(width)
        actual = compiled(x, y, row)
        torch.testing.assert_close(actual.cpu(), mix(x, y, row).cpu(), atol=0, rtol=0)
    assert any("unsigned(i)" in code for code in kernels)
    if dynamic:
        assert any("unsigned(W)" in code and "unsigned(s" in code for code in kernels)
    assert au.cpu_fallback_count() == before
