"""Check the installed Aurora schemas, autograd formulas and device kernels."""

import gc

import pytest
import torch
from torch.utils.checkpoint import checkpoint

_AU = pytest.importorskip("torch_aurora")
_AURORA_AVAILABLE = _AU.is_available()


@pytest.fixture(scope="module", autouse=True)
def _release_graphs():
    yield
    # AOT graph modules form reference cycles holding replay buffers. Release
    # them before other tests inspect the process-wide allocator.
    gc.collect()


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.skipif(not hasattr(_AU, "fused_swiglu"), reason="requires libaurora_train")
def test_meta_activation_shapes_strides_and_validation():
    # SwiGLU: non-contiguous inputs still produce contiguous output on meta.
    raw = torch.empty((4, 32), device="meta", dtype=torch.bfloat16, requires_grad=True)
    g, u = raw.chunk(2, dim=-1)
    assert not g.is_contiguous()
    y = torch.ops.aurora.fused_swiglu(g, u)
    assert y.shape == (4, 16) and y.dtype == torch.bfloat16 and y.is_contiguous()
    dg, du = torch.autograd.grad(y, (g, u), torch.empty_like(y))
    assert dg.shape == g.shape and dg.is_contiguous() and du.shape == u.shape and du.is_contiguous()

    with pytest.raises(RuntimeError):
        torch.ops.aurora.fused_swiglu(g, torch.empty((4, 8), device="meta", dtype=torch.bfloat16))
    with pytest.raises(RuntimeError):
        torch.ops.aurora.fused_swiglu(g, torch.empty((4, 16), device="meta", dtype=torch.float32))

    # RoPE: 2D and 4D tables, non-contiguous input.
    x = torch.empty((2, 8, 4, 64), device="meta", dtype=torch.float16).transpose(1, 2).requires_grad_()
    c2 = torch.empty((12, 32), device="meta", dtype=torch.float32, requires_grad=True)
    s2 = torch.empty((12, 32), device="meta", dtype=torch.float32, requires_grad=True)
    ry = torch.ops.aurora.fused_rope(x, c2, s2, False, False)
    assert ry.shape == x.shape and ry.dtype == torch.float16 and ry.is_contiguous()
    dx, dc, ds = torch.autograd.grad(ry, (x, c2, s2), torch.empty_like(ry))
    assert dx.shape == x.shape and dx.is_contiguous()
    assert dc.shape == c2.shape and dc.dtype == torch.float32
    assert ds.shape == s2.shape and ds.dtype == torch.float32

    with pytest.raises(RuntimeError):
        torch.ops.aurora.fused_rope(x, torch.empty((4, 32), device="meta", dtype=torch.float16), torch.empty((4, 32), device="meta", dtype=torch.float16))


@pytest.mark.skipif(not hasattr(_AU, "flash_attn_window"), reason="requires window attention")
def test_meta_window_shapes_strides_and_validation():
    # FlashWindow: GQA shapes and float32 LSE.
    q = torch.empty((2, 16, 4, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    k = torch.empty((2, 16, 2, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    v = torch.empty((2, 16, 2, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    out, lse = torch.ops.aurora._flash_attn_window_forward(q, k, v, 7, True, 0.125)
    assert out.shape == q.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    assert lse.shape == (2, 4, 16) and lse.dtype == torch.float32 and lse.is_contiguous()
    pub = torch.ops.aurora.flash_attn_window(q, k, v, 7, True, 0.125)
    dq, dk, dv = torch.autograd.grad(pub, (q, k, v), torch.empty_like(pub))
    assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
    assert dq.is_contiguous() and dk.is_contiguous() and dv.is_contiguous()

    with pytest.raises(RuntimeError):
        torch.ops.aurora.flash_attn_window(q, k, v, -1, False, 0.125)
    with pytest.raises(RuntimeError):
        torch.ops.aurora.flash_attn_window(q, k, v, 7, False, 0.0)
    with pytest.raises(RuntimeError):
        torch.ops.aurora.flash_attn_window(q.float(), k.float(), v.float(), 7, False, 0.125)


def _au_input(*shape, dtype=torch.float32, requires_grad=True):
    return (torch.randn(shape) * 0.25).to("aurora", dtype).requires_grad_(requires_grad)


def _au_run_with_grads(fn, inputs, grad_inputs, dy):
    y = fn(*inputs)
    grads = torch.autograd.grad(y, grad_inputs, dy)
    return tuple(t.detach().cpu() for t in (y, *grads))


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("noncontig", [False, True])
def test_aurora_fused_swiglu_fullgraph_and_gradients(dtype, noncontig):
    from torch_aurora import _compiler_ops

    if not _compiler_ops.has_compiler_op("fused_swiglu"):
        pytest.skip("requires compiler-native aurora::fused_swiglu")

    torch.manual_seed(801)
    if noncontig:
        base = _au_input(8, 64, dtype=dtype, requires_grad=False)
        g, u = base.chunk(2, dim=-1)
        g = g.detach().requires_grad_()
        u = u.detach().requires_grad_()
        assert not g.is_contiguous() and not u.is_contiguous()
    else:
        g = _au_input(8, 32, dtype=dtype)
        u = _au_input(8, 32, dtype=dtype)
    dy = _au_input(8, 32, dtype=dtype, requires_grad=False)

    def model(gate, up):
        return torch.ops.aurora.fused_swiglu(gate, up) + gate * 0.5

    def eager_ref(gate, up):
        return _AU._C.fused_swiglu(gate, up) + gate * 0.5

    expected = _au_run_with_grads(eager_ref, (g, u), (g, u), dy)
    before = _AU.cpu_fallback_count()

    # Eager torch.ops.aurora matches _C.fused_swiglu bit-for-bit.
    eager_aurora = _au_run_with_grads(model, (g, u), (g, u), dy)
    for got, want in zip(eager_aurora, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    # Fullgraph compiled forward + backward executes native aurora::fused_swiglu & _fused_swiglu_backward.
    compiled = torch.compile(model, backend="aurora", fullgraph=True)
    _au_run_with_grads(compiled, (g, u), (g, u), dy)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = _au_run_with_grads(compiled, (g, u), (g, u), dy)
    keys = {e.key: e.count for e in prof.key_averages()}
    assert keys.get("aurora::fused_swiglu", 0) == 1
    assert keys.get("aurora::_fused_swiglu_backward", 0) == 1
    assert _AU.cpu_fallback_count() == before
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("bshd", [False, True])
@pytest.mark.parametrize("table_kind", ["2d_frozen", "2d_padded_grad", "4d_grad"])
def test_aurora_fused_rope_fullgraph_and_gradients(dtype, interleaved, bshd, table_kind):
    from torch_aurora import _compiler_ops

    if not _compiler_ops.has_compiler_op("fused_rope"):
        pytest.skip("requires compiler-native aurora::fused_rope")

    torch.manual_seed(802)
    x = _au_input(2, 7 if bshd else 4, 4 if bshd else 7, 16, dtype=dtype)
    need_table_grad = table_kind != "2d_frozen"
    if table_kind == "4d_grad":
        cos = _au_input(1, 1, 9, 16, dtype=torch.float32, requires_grad=True)
        sin = _au_input(1, 1, 9, 16, dtype=torch.float32, requires_grad=True)
    elif table_kind == "2d_padded_grad":
        cos = _au_input(9, 6, dtype=dtype, requires_grad=True)
        sin = _au_input(9, 6, dtype=dtype, requires_grad=True)
    else:
        cos = _au_input(7, 8, dtype=dtype, requires_grad=False)
        sin = _au_input(7, 8, dtype=dtype, requires_grad=False)
    dy = _au_input(*x.shape, dtype=dtype, requires_grad=False)

    def model(a, c, s):
        return torch.ops.aurora.fused_rope(a, c, s, interleaved=interleaved, bshd=bshd) + a

    def eager_ref(a, c, s):
        return _AU._C.fused_rope(a, c, s, interleaved, bshd) + a

    grad_targets = (x, cos, sin) if need_table_grad else (x,)
    expected = _au_run_with_grads(eager_ref, (x, cos, sin), grad_targets, dy)

    compiled = torch.compile(model, backend="aurora", fullgraph=True)
    before = _AU.cpu_fallback_count()
    _au_run_with_grads(compiled, (x, cos, sin), grad_targets, dy)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = _au_run_with_grads(compiled, (x, cos, sin), grad_targets, dy)
    keys = {e.key: e.count for e in prof.key_averages()}
    assert keys.get("aurora::fused_rope", 0) == 1
    assert keys.get("aurora::_fused_rope_backward", 0) == 1
    assert _AU.cpu_fallback_count() == before
    # Output and dx run the exact same native RoPE kernels as eager.
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    if need_table_grad:
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
        for got, want in zip(actual[2:], expected[2:]):
            torch.testing.assert_close(got, want, rtol=tol, atol=tol)


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
def test_aurora_flash_attn_window_fullgraph_and_gradients(dtype, causal):
    from torch_aurora import _compiler_ops

    if not _compiler_ops.has_compiler_op("flash_attn_window"):
        pytest.skip("requires compiler-native aurora::flash_attn_window")

    torch.manual_seed(803)
    q = (torch.randn(2, 32, 4, 64) * 0.25).to("aurora", dtype).transpose(1, 2).detach().requires_grad_()
    k = (torch.randn(2, 32, 2, 64) * 0.25).to("aurora", dtype).transpose(1, 2).detach().requires_grad_()
    v = (torch.randn(2, 32, 2, 64) * 0.25).to("aurora", dtype).transpose(1, 2).detach().requires_grad_()
    dy = _au_input(2, 4, 32, 64, dtype=dtype, requires_grad=False)

    def model(qi, ki, vi):
        return torch.ops.aurora.flash_attn_window(qi, ki, vi, 7, causal, 0.09) + qi * 0.25

    def eager_ref(qi, ki, vi):
        return _AU._C.flash_attn_window(qi, ki, vi, 7, causal, 0.09) + qi * 0.25

    expected = _au_run_with_grads(eager_ref, (q, k, v), (q, k, v), dy)
    compiled = torch.compile(model, backend="aurora", fullgraph=True)
    before = _AU.cpu_fallback_count()
    _au_run_with_grads(compiled, (q, k, v), (q, k, v), dy)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = _au_run_with_grads(compiled, (q, k, v), (q, k, v), dy)
    keys = {e.key: e.count for e in prof.key_averages()}
    assert keys.get("aurora::_flash_attn_window_forward", 0) == 1
    assert keys.get("aurora::_flash_attn_window_backward", 0) == 1
    assert _AU.cpu_fallback_count() == before
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
@pytest.mark.parametrize("mode", ["static", "dynamic", "cudagraph", "checkpoint"])
def test_aurora_combined_block_fullgraph(mode):
    from torch_aurora import _compiler_ops

    needed = ("fused_swiglu", "fused_rope", "flash_attn_window")
    if not all(_compiler_ops.has_compiler_op(name) for name in needed):
        pytest.skip("requires all compiler-native aurora ops")

    torch.manual_seed(804)
    q = _au_input(2, 4, 32, 64, dtype=torch.bfloat16)
    k = _au_input(2, 2, 32, 64, dtype=torch.bfloat16)
    v = _au_input(2, 2, 32, 64, dtype=torch.bfloat16)
    cos = _au_input(32, 32, dtype=torch.bfloat16, requires_grad=False)
    sin = _au_input(32, 32, dtype=torch.bfloat16, requires_grad=False)
    gate = _au_input(2, 4, 32, 64, dtype=torch.bfloat16)
    up = _au_input(2, 4, 32, 64, dtype=torch.bfloat16)
    dy = _au_input(2, 4, 32, 64, dtype=torch.bfloat16, requires_grad=False)

    def block(qi, ki, vi, ci, si, gi, ui):
        qr = _AU.fused_rope(qi, ci, si, False, False)
        kr = _AU.fused_rope(ki, ci, si, False, False)
        attn = _AU.flash_attn_window(qr, kr, vi, 7, True, 0.125)
        mlp = _AU.fused_swiglu(gi, ui)
        return attn + mlp

    def target(qi, ki, vi, ci, si, gi, ui):
        if mode == "checkpoint":
            return checkpoint(block, qi, ki, vi, ci, si, gi, ui, use_reentrant=False)
        return block(qi, ki, vi, ci, si, gi, ui)

    inputs = (q, k, v, cos, sin, gate, up)
    grad_inputs = (q, k, v, gate, up)
    expected = _au_run_with_grads(block, inputs, grad_inputs, dy)

    compiled = torch.compile(
        target,
        backend="aurora",
        fullgraph=True,
        dynamic=mode == "dynamic",
        options={"cudagraphs": mode == "cudagraph"},
    )
    before_fallbacks = _AU.cpu_fallback_count()
    before_stats = _AU.compile_stats()
    _au_run_with_grads(compiled, inputs, grad_inputs, dy)
    if mode == "cudagraph":
        _au_run_with_grads(compiled, inputs, grad_inputs, dy)
        _au_run_with_grads(compiled, inputs, grad_inputs, dy)
        mid_stats = _AU.compile_stats()
        assert mid_stats["graph_captures"] > before_stats["graph_captures"]
        actual = _au_run_with_grads(compiled, inputs, grad_inputs, dy)
        assert _AU.compile_stats()["graph_replays"] > mid_stats["graph_replays"]
    else:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            actual = _au_run_with_grads(compiled, inputs, grad_inputs, dy)
        keys = {e.key: e.count for e in prof.key_averages()}
        assert keys.get("aurora::fused_swiglu", 0) >= 1
        assert keys.get("aurora::_fused_swiglu_backward", 0) == 1
        assert keys.get("aurora::fused_rope", 0) >= 2
        assert keys.get("aurora::_fused_rope_backward", 0) == 2
        assert keys.get("aurora::_flash_attn_window_forward", 0) >= 1
        assert keys.get("aurora::_flash_attn_window_backward", 0) == 1
    assert _AU.cpu_fallback_count() == before_fallbacks
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
def test_aurora_eager_wrappers_keep_native_fast_path():
    from torch_aurora import _compiler_ops

    if not _compiler_ops.has_compiler_op("fused_swiglu"):
        pytest.skip("requires compiler-native aurora ops")

    torch.manual_seed(805)
    g = _au_input(8, 32, dtype=torch.bfloat16)
    u = _au_input(8, 32, dtype=torch.bfloat16)
    dy = _au_input(8, 32, dtype=torch.bfloat16, requires_grad=False)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        y = _AU.fused_swiglu(g, u)
        torch.autograd.grad(y, (g, u), dy)
    keys = {e.key: e.count for e in prof.key_averages()}
    # Eager call goes straight to the zero-overhead C++ torch_aurora::fused_swiglu fast path.
    assert keys.get("torch_aurora::fused_swiglu", 0) == 1
    assert keys.get("aurora::fused_swiglu", 0) == 0


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
def test_aurora_native_opcheck():
    from torch_aurora import _compiler_ops

    def check(op, inputs):
        # PyTorch's autograd registration checker lacks PrivateUse1 support.
        # Exercise real backward kernels and autograd above.
        torch.library.opcheck(op, inputs, test_utils=("test_schema", "test_faketensor"))

    torch.manual_seed(806)
    if _compiler_ops.has_compiler_op("fused_swiglu"):
        g = _au_input(4, 16, dtype=torch.float32)
        u = _au_input(4, 16, dtype=torch.float32)
        check(torch.ops.aurora.fused_swiglu.default, (g, u))
    if _compiler_ops.has_compiler_op("fused_rope"):
        x = _au_input(2, 4, 8, 16, dtype=torch.float32)
        c = _au_input(8, 8, dtype=torch.float32, requires_grad=False)
        s = _au_input(8, 8, dtype=torch.float32, requires_grad=False)
        check(torch.ops.aurora.fused_rope.default, (x, c, s, False, False))
    if _compiler_ops.has_compiler_op("flash_attn_window"):
        q = _au_input(2, 4, 16, 64, dtype=torch.bfloat16)
        k = _au_input(2, 2, 16, 64, dtype=torch.bfloat16)
        v = _au_input(2, 2, 16, 64, dtype=torch.bfloat16)
        check(
            torch.ops.aurora.flash_attn_window.default, (q, k, v, 5, True, 0.125)
        )
