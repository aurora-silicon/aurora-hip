"""Regression tests for native ATen allocation and launch fast paths in _C.jit_plan."""

from __future__ import annotations

import gc
import shutil
import subprocess
import weakref

import pytest
import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")

_MIXED_KERNEL = """
using I = long long;
__device__ inline unsigned short bf(float x) {
    unsigned u = __float_as_uint(x);
    return (u & 0x7fffffff) > 0x7f800000 ? 0x7fc0 : (u + 32767 + ((u >> 16) & 1)) >> 16;
}
extern "C" __global__ void jit_plan_mixed(
    float* a, float* b, float* out_f32, unsigned short* out_bf16,
    unsigned char* out_bool, I n, float scale) {
    I i = I(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        float v = a[i] * scale + b[i];
        out_f32[i] = v;
        out_bf16[i] = bf(v);
        out_bool[i] = v > 0.f;
    }
}
"""

_SCALE_KERNEL = """
using I = long long;
extern "C" __global__ void jit_plan_scale(float* x, float* y, I n, float alpha) {
    I i = I(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        y[i] = x[i] * alpha + 1.0f;
    }
}
"""

_ZERO_OUT_KERNEL = """
using I = long long;
extern "C" __global__ void jit_plan_inplace_bump(float* x, I n, float delta) {
    I i = I(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        x[i] = x[i] + delta;
    }
}
"""

_SCALAR_OUT_KERNEL = """
extern "C" __global__ void jit_plan_scalar_out(float* x, float* out, float bias) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = x[0] + bias;
    }
}
"""


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch.compiler.reset()
    yield
    torch.compiler.reset()
    gc.collect()


class _EmptyCallRecorder(TorchFunctionMode):
    def __init__(self) -> None:
        self.empty_calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.empty:
            self.empty_calls += 1
        return func(*args, **(kwargs or {}))


class _AtenEmptyObserver(TorchDispatchMode):
    def __init__(self) -> None:
        self.empty_calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten.empty.memory_format:
            self.empty_calls += 1
        return func(*args, **(kwargs or {}))


def _blocks(n: int) -> int:
    return max(1, (n + 255) // 256)


def test_jit_plan_avoids_python_torch_empty_and_preserves_values(monkeypatch):
    handle = au._C.jit_compile(_MIXED_KERNEL, "jit_plan_mixed")
    torch.manual_seed(1701)
    n = 512
    a = torch.randn(4, 128, dtype=torch.float32).to("aurora")
    b = torch.randn(4, 128, dtype=torch.float32).to("aurora")
    out_f32 = torch.empty((4, 128), device="aurora", dtype=torch.float32)
    out_bf16 = torch.empty((4, 128), device="aurora", dtype=torch.bfloat16)
    out_bool = torch.empty((4, 128), device="aurora", dtype=torch.bool)
    scale = 2.5

    au._C.jit_launch(
        handle,
        (_blocks(n), 1, 1),
        (256, 1, 1),
        0,
        [a, b, out_f32, out_bf16, out_bool, n, scale],
    )

    a2 = torch.randn(4, 128, dtype=torch.float32).to("aurora")
    b2 = torch.randn(4, 128, dtype=torch.float32).to("aurora")

    def _forbid_empty(*args, **kwargs):
        raise AssertionError("jit_plan must not dispatch through Python torch.empty")

    fn_mode = _EmptyCallRecorder()
    disp_mode = _AtenEmptyObserver()
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _forbid_empty)
        plan = au._C.jit_plan(
            handle,
            _blocks(n),
            (a, b),
            [out_f32, out_bf16, out_bool],
            [n, scale],
            True,
        )
        with fn_mode, disp_mode:
            values = plan((a2, b2))

    assert fn_mode.empty_calls == 0
    assert disp_mode.empty_calls == 3
    assert isinstance(values, tuple) and len(values) == 3

    expected = a2.cpu() * scale + b2.cpu()
    torch.testing.assert_close(values[0].cpu(), expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(values[1].cpu(), expected.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(values[2].cpu(), expected > 0.0, rtol=0, atol=0)


def test_jit_plan_output_metadata_modes_and_zero_dim():
    handle = au._C.jit_compile(_MIXED_KERNEL, "jit_plan_mixed")
    n = 64
    a = torch.randn(2, 32, dtype=torch.float32).to("aurora")
    b = torch.randn(2, 32, dtype=torch.float32).to("aurora")
    # Pass an example output with requires_grad=True; plan outputs must still be
    # detached leaf tensors matching torch.empty(shape, device=..., dtype=...).
    ex_f32 = torch.empty((2, 32), device="aurora", dtype=torch.float32, requires_grad=True)
    ex_bf16 = torch.empty((2, 32), device="aurora", dtype=torch.bfloat16)
    ex_bool = torch.empty((2, 32), device="aurora", dtype=torch.bool)
    plan = au._C.jit_plan(
        handle,
        _blocks(n),
        (a, b),
        [ex_f32, ex_bf16, ex_bool],
        [n, 1.25],
        False,
    )

    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.device("cpu"), torch.amp.autocast("aurora", dtype=torch.bfloat16):
            outs = plan((a, b))
    finally:
        torch.set_default_dtype(prev_dtype)

    assert isinstance(outs, tuple) and len(outs) == 3
    for out, expected_dtype in zip(outs, (torch.float32, torch.bfloat16, torch.bool), strict=True):
        assert type(out) is torch.Tensor
        assert out.shape == (2, 32)
        assert out.stride() == (32, 1)
        assert out.is_contiguous()
        assert out.dtype == expected_dtype
        assert out.device == torch.device("aurora", 0)
        assert out.layout == torch.strided
        assert out.storage_offset() == 0
        assert not out.requires_grad
        assert out.grad_fn is None
        assert out.is_leaf
        assert not out.is_inference()
        assert out._version == 0

    with torch.inference_mode():
        inf_outs = plan((a, b))
    assert all(t.is_inference() and not t.requires_grad for t in inf_outs)

    after_inf = plan((a, b))
    assert all(not t.is_inference() for t in after_inf)

    # 0-D scalar output tensor metadata and value.
    scalar_h = au._C.jit_compile(_SCALAR_OUT_KERNEL, "jit_plan_scalar_out")
    sx = torch.tensor([3.5], dtype=torch.float32).to("aurora")
    sy = torch.empty((), device="aurora", dtype=torch.float32)
    scalar_plan = au._C.jit_plan(scalar_h, 1, (sx,), [sy], [1.5], False)
    (s_out,) = scalar_plan((sx,))
    assert s_out.shape == () and s_out.stride() == () and s_out.is_contiguous()
    assert s_out.device == torch.device("aurora", 0)
    torch.testing.assert_close(s_out.cpu(), torch.tensor(5.0))

    # Zero-output kernel returns an empty tuple.
    zero_h = au._C.jit_compile(_ZERO_OUT_KERNEL, "jit_plan_inplace_bump")
    zx = torch.ones(16, dtype=torch.float32).to("aurora")
    zero_plan = au._C.jit_plan(zero_h, 1, (zx,), [], [16, 2.0], False)
    z_res = zero_plan((zx,))
    assert z_res == ()
    torch.testing.assert_close(zx.cpu(), torch.full((16,), 3.0))


def test_jit_plan_autograd_and_compile_fast_path(monkeypatch):
    handle = au._C.jit_compile(_SCALE_KERNEL, "jit_plan_scale")
    n = 128
    x = torch.randn(n, dtype=torch.float32).to("aurora").requires_grad_(True)
    p = torch.nn.Parameter(torch.randn(n, dtype=torch.float32).to("aurora"))
    y = torch.empty((n,), device="aurora", dtype=torch.float32)
    plan = au._C.jit_plan(handle, _blocks(n), (x,), [y], [n, 3.0], False)

    ver_before = x._version
    (out,) = plan((x,))
    assert x.requires_grad and x.grad_fn is None and x._version == ver_before
    assert not out.requires_grad and out.grad_fn is None and not out.is_inference()
    # Downstream autograd can save and differentiate through expressions using out.
    loss = (out * x).sum()
    loss.backward()
    torch.testing.assert_close(x.grad.cpu(), out.cpu(), rtol=1e-6, atol=1e-6)

    # nn.Parameter must hit the fast path cleanly.
    (p_out,) = plan((p,))
    torch.testing.assert_close(p_out.cpu(), p.detach().cpu() * 3.0 + 1.0, rtol=1e-6, atol=1e-6)

    # End-to-end torch.compile forward + backward: cached steps use jit_plan
    # without calling Python torch.empty, and preserve multiple live outputs.
    def fused_block(a, g, w):
        z = a * torch.rsqrt((a * a).mean(-1, keepdim=True) + 1e-5)
        return a + F.silu(z * w) * g

    compiled = torch.compile(fused_block, backend="aurora", fullgraph=True)
    torch.manual_seed(1702)
    w_ref = torch.randn(64, dtype=torch.float32).to("aurora").requires_grad_(True)
    w_cmp = w_ref.detach().clone().requires_grad_(True)

    # Warm up once to build forward and backward plans with contiguous upstream grad.
    x0 = torch.randn(16, 64, dtype=torch.float32).to("aurora").requires_grad_(True)
    g0 = torch.randn(16, 64, dtype=torch.float32).to("aurora").requires_grad_(True)
    dy0_warm = torch.randn(16, 64, dtype=torch.float32).to("aurora")
    compiled(x0, g0, w_cmp).backward(dy0_warm)
    w_cmp.grad = None

    before_stats = au.compile_stats()
    before_fallbacks = au.cpu_fallback_count()

    # Keep two forwards live before running backward on both with matching
    # contiguous upstream gradients so both forward and backward hit jit_plan.
    xs = [torch.randn(16, 64, dtype=torch.float32).to("aurora") for _ in range(2)]
    gs = [torch.randn(16, 64, dtype=torch.float32).to("aurora") for _ in range(2)]
    dys = [torch.randn(16, 64, dtype=torch.float32).to("aurora") for _ in range(2)]
    x_ref = [t.clone().requires_grad_(True) for t in xs]
    g_ref = [t.clone().requires_grad_(True) for t in gs]
    x_cmp = [t.clone().requires_grad_(True) for t in xs]
    g_cmp = [t.clone().requires_grad_(True) for t in gs]

    y_ref = [fused_block(a, g, w_ref) for a, g in zip(x_ref, g_ref, strict=True)]
    grads_ref = torch.autograd.grad(y_ref, (*x_ref, *g_ref, w_ref), dys)

    def _forbid_empty(*args, **kwargs):
        raise AssertionError("cached compiled jit_plan step must not call Python torch.empty")

    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", _forbid_empty)
        y_cmp = [compiled(a, g, w_cmp) for a, g in zip(x_cmp, g_cmp, strict=True)]
        grads_cmp = torch.autograd.grad(y_cmp, (*x_cmp, *g_cmp, w_cmp), dys)

    after_stats = au.compile_stats()
    assert after_stats["cache_hits"] > before_stats["cache_hits"]
    assert au.cpu_fallback_count() == before_fallbacks
    for got, ref in zip(y_cmp, y_ref, strict=True):
        torch.testing.assert_close(got.detach().cpu(), ref.detach().cpu(), rtol=1e-5, atol=1e-5)
    for got, ref in zip(grads_cmp, grads_ref, strict=True):
        torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=1e-5, atol=1e-5)


def test_jit_plan_guards_cross_device_alignment_and_validation():
    handle = au._C.jit_compile(_SCALE_KERNEL, "jit_plan_scale")
    n = 64
    x = torch.randn(4, 16, dtype=torch.float32).to("aurora")
    y = torch.empty((4, 16), device="aurora", dtype=torch.float32)

    # Validation at plan creation time.
    with pytest.raises(RuntimeError, match="Invalid Aurora kernel handle"):
        au._C.jit_plan(0, 1, (x,), [y], [n, 2.0], False)
    with pytest.raises(RuntimeError, match="Expected 4 kernel arguments"):
        au._C.jit_plan(handle, 1, (x,), [y], [n], False)
    with pytest.raises(RuntimeError, match="Expected an Aurora tensor"):
        au._C.jit_plan(handle, 1, (x.cpu(),), [y], [n, 2.0], False)
    with pytest.raises(RuntimeError, match="Expected an Aurora tensor"):
        au._C.jit_plan(handle, 1, (x,), [y.cpu()], [n, 2.0], False)
    with pytest.raises(RuntimeError, match="Expected integer kernel argument"):
        au._C.jit_plan(handle, 1, (x,), [y], [2.5, 2.0], False)

    packed_plan = au._C.jit_plan(handle, _blocks(n), (x,), [y], [n, 2.0], True)
    unpacked_plan = au._C.jit_plan(handle, _blocks(n), (x,), [y], [n, 2.0], False)

    # Mismatches must return None cleanly without launching.
    assert packed_plan(()) is None
    assert packed_plan((x, x)) is None
    assert packed_plan((123,)) is None
    assert packed_plan((None,)) is None
    assert packed_plan((x.cpu(),)) is None
    assert packed_plan((x.to(torch.float16),)) is None
    assert packed_plan((x[:2],)) is None
    assert packed_plan((x.t().contiguous().t(),)) is None
    assert packed_plan((x._neg_view(),)) is None

    # FakeTensor on aurora must not dereference storage; return None.
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fake_x = torch.empty((4, 16), device="aurora", dtype=torch.float32)
        assert packed_plan((fake_x,)) is None

    # Unaligned slice (offset by 1 float = 4 bytes) must miss packed_plan, hit unpacked_plan.
    big = torch.randn(4 * 16 + 4, dtype=torch.float32).to("aurora")
    unaligned = big[1 : 1 + n].view(4, 16)
    assert unaligned.data_ptr() % 16 != 0
    assert packed_plan((unaligned,)) is None
    (out_unaligned,) = unpacked_plan((unaligned,))
    torch.testing.assert_close(
        out_unaligned.cpu(), unaligned.cpu() * 2.0 + 1.0, rtol=1e-6, atol=1e-6
    )

    # Dispatch mode returning a FakeTensor from aten.empty must abort before launch.
    class _ReturnFakeEmpty(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.empty.memory_format:
                with FakeTensorMode():
                    return torch.empty((4, 16), device="aurora", dtype=torch.float32)
            return func(*args, **(kwargs or {}))

    with _ReturnFakeEmpty():
        assert unpacked_plan((x,)) is None


def test_jit_plan_streams_and_graph_capture():
    handle = au._C.jit_compile(_SCALE_KERNEL, "jit_plan_scale")
    n = 256
    x = torch.randn(n, dtype=torch.float32).to("aurora")
    y = torch.empty((n,), device="aurora", dtype=torch.float32)
    plan = au._C.jit_plan(handle, _blocks(n), (x,), [y], [n, 2.0], True)

    # Non-default stream execution and ordering.
    s = au.Stream()
    with au.stream(s):
        src = torch.arange(n, dtype=torch.float32).to("aurora")
        (mid,) = plan((src,))
        (final,) = plan((mid,))
    s.synchronize()
    expected = (torch.arange(n, dtype=torch.float32) * 2.0 + 1.0) * 2.0 + 1.0
    torch.testing.assert_close(final.cpu(), expected, rtol=1e-5, atol=1e-5)

    # Direct HIP graph capture and replay.
    static_x = torch.zeros(n, dtype=torch.float32).to("aurora")
    g = au.Graph()
    with au.graph(g):
        (captured_y,) = plan((static_x,))

    au.synchronize()
    mallocs_before = au.hip_malloc_count()
    for val in (1.5, -3.25, 7.0):
        static_x.fill_(val)
        g.replay()
        au.synchronize()
        torch.testing.assert_close(
            captured_y.cpu(), torch.full((n,), val * 2.0 + 1.0), rtol=1e-6, atol=1e-6
        )
    assert au.hip_malloc_count() == mallocs_before

    # Compiled graph capture + replay exercising jit_plan during capture.
    def fused_fn(a, b):
        return F.silu(a * 0.5 + b) * a

    compiled = torch.compile(
        fused_fn, backend="aurora", fullgraph=True, options={"cudagraphs": True}
    )
    before = au.compile_stats()
    for step_idx in range(4):
        torch.manual_seed(1710 + step_idx)
        a_in = torch.randn(8, 32, dtype=torch.float32).to("aurora").requires_grad_(True)
        b_in = torch.randn(8, 32, dtype=torch.float32).to("aurora").requires_grad_(True)
        dy_in = torch.randn(8, 32, dtype=torch.float32).to("aurora")
        y_ref = fused_fn(a_in, b_in)
        g_ref = torch.autograd.grad(y_ref, (a_in, b_in), dy_in)
        y_cmp = compiled(a_in, b_in)
        g_cmp = torch.autograd.grad(y_cmp, (a_in, b_in), dy_in)
        torch.testing.assert_close(y_cmp.detach().cpu(), y_ref.detach().cpu(), rtol=1e-5, atol=1e-5)
        for got, ref in zip(g_cmp, g_ref, strict=True):
            torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=1e-5, atol=1e-5)
    after = au.compile_stats()
    assert after["graph_captures"] > before["graph_captures"]
    assert after["graph_replays"] > before["graph_replays"]


def test_jit_plan_lifetime_aliasing_and_no_memory_leak():
    handle = au._C.jit_compile(_SCALE_KERNEL, "jit_plan_scale")
    n = 2048
    ex_x = torch.randn(n, dtype=torch.float32).to("aurora")
    ex_y = torch.empty((n,), device="aurora", dtype=torch.float32)
    plan = au._C.jit_plan(handle, _blocks(n), (ex_x,), [ex_y], [n, 0.5], True)

    # Drop the example tensors and compile additional kernels to grow the kernel table.
    del ex_x, ex_y
    gc.collect()
    for idx in range(8):
        au._C.jit_compile(
            f'extern "C" __global__ void jit_pad_{idx}(float* p) {{ if (threadIdx.x == 0) p[0] = {idx}.f; }}',
            f"jit_pad_{idx}",
        )

    x1 = torch.full((n,), 2.0, dtype=torch.float32).to("aurora")
    x2 = torch.full((n,), 10.0, dtype=torch.float32).to("aurora")
    (y1,) = plan((x1,))
    (y2,) = plan((x2,))
    assert y1.data_ptr() != y2.data_ptr()
    torch.testing.assert_close(y1.cpu(), torch.full((n,), 2.0), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(y2.cpu(), torch.full((n,), 6.0), rtol=1e-6, atol=1e-6)

    # Verify immediate refcount release and steady allocated bytes.
    ref = weakref.ref(y1)
    del y1, y2
    assert ref() is None

    au.synchronize()
    gc.collect()
    base_bytes = au.memory_allocated()
    for _ in range(100):
        (tmp,) = plan((x1,))
        del tmp
    au.synchronize()
    gc.collect()
    assert au.memory_allocated() == base_bytes


def test_extension_has_no_libtorch_python_dependency():
    readelf = shutil.which("readelf")
    if readelf is None:
        pytest.skip("readelf not available")
    out = subprocess.check_output([readelf, "-d", au._C.__file__], text=True)
    needed = [line for line in out.splitlines() if "(NEEDED)" in line]
    assert needed, "expected ELF NEEDED entries on _C extension"
    assert not any("libtorch_python" in line for line in needed), needed


def test_jit_plan_rotating_shapes(monkeypatch):
    """Warm layouts must reuse native plans with fresh input storage and bounded eviction."""
    torch.manual_seed(1763)
    launch = au._C.jit_launch
    misses = 0

    def count_launch(*args):
        nonlocal misses
        misses += 1
        return launch(*args)

    monkeypatch.setattr(au._C, "jit_launch", count_launch)

    def mix(x, y, row):
        return (x + y) * row

    f = torch.compile(mix, backend="aurora", fullgraph=True, dynamic=True)
    before = au.cpu_fallback_count()

    def run(b, length):
        x = torch.randn(b, 5, length, 64).to("aurora").transpose(1, 2)
        y = torch.randn(b, length, 5, 64).to("aurora")
        row = torch.randn(64).to("aurora")
        torch.testing.assert_close(f(x, y, row), mix(x, y, row), rtol=0, atol=0)

    shapes = [(2, 128), (4, 64), (8, 32), (3, 76)]
    for shape in shapes:
        run(*shape)
    assert misses == 4
    for shape in shapes:
        run(*shape)
    assert misses == 4
    run(6, 38)
    assert misses == 5
    run(*shapes[0])
    assert misses == 6
    assert au.cpu_fallback_count() == before
