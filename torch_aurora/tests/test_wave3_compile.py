"""Exercise the Dynamo boundary and native training rewrite on real Aurora tensors."""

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
    grads = torch.autograd.grad(y, inputs, dy)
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


def _swiglu(gate, up):
    return F.silu(gate) * up


def _mlp(x, gate, up, down):
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def _shared(gate, up):
    activation = F.silu(gate)
    return activation * up, activation


@pytest.mark.skipif(not hasattr(au, "fused_swiglu"), reason="requires libaurora_train")
@pytest.mark.parametrize(
    "case", ["activation", "mlp", "disabled", "broadcast", "bf16", "shared", "dynamic", "strided"]
)
def test_swiglu_dispatch_and_gradients(case):
    torch.manual_seed(34)
    dtype = torch.bfloat16 if case == "bf16" else torch.float32
    model = _swiglu
    inputs = (_input(8, 32, dtype=dtype), _input(1 if case == "broadcast" else 8, 32, dtype=dtype))
    dy = _input(8, 32, dtype=dtype).detach()
    if case == "mlp":
        model = _mlp
        inputs = (_input(8, 32), _input(48, 32), _input(48, 32), _input(32, 48))
    elif case == "strided":
        inputs = (_input(32, 8).t(), inputs[1])
    elif case == "shared":
        model = _shared
        dy = (dy, -dy)

    compiled = torch.compile(
        model,
        backend="aurora",
        fullgraph=True,
        dynamic=case == "dynamic",
        options={} if case == "disabled" else {"native_swiglu": True},
    )
    expected = _run(model, inputs, dy)
    _run(compiled, inputs, dy)
    # Observe the dispatcher on a cached invocation, including the MLP where
    # the final projection hides the native activation's autograd node.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = _run(compiled, inputs, dy)
    calls = sum(e.count for e in prof.key_averages() if e.key == "torch_aurora::fused_swiglu")
    assert calls == int(case in ("activation", "mlp"))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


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
