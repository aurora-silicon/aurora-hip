"""Ownership, aliasing, stale-update, and copy-elimination tests for HIP graph replay."""

from __future__ import annotations

import gc

import pytest
import torch
from torch._functorch import config as functorch_config
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")


@pytest.fixture(autouse=True)
def _reset_compiler():
    torch.compiler.reset()
    gc.collect()
    yield
    torch.compiler.reset()
    gc.collect()


def _au_tensor(*shape, dtype=torch.float32, requires_grad=False, seed=None, scale=0.25):
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    t = (torch.randn(shape, generator=gen) * scale).to("aurora", dtype)
    return t.requires_grad_(requires_grad)


def _mlp(x, w1, w2, w3):
    h = F.silu(F.linear(x, w1))
    h = h + F.linear(h, w2)
    return F.linear(h, w3)


def _step_mlp(fn, x, w1, w2, w3, dy):
    y = fn(x, w1, w2, w3)
    grads = torch.autograd.grad(y, (x, w1, w2, w3), dy)
    return y.detach(), *grads


def _assert_close_tuple(actual, expected, *, rtol=1e-4, atol=1e-5):
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=rtol, atol=atol)


def _profile_copy_and_clone_counts(thunk):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        out = thunk()
    counts = {e.key: e.count for e in prof.key_averages()}
    return out, counts.get("aten::copy_", 0), counts.get("aten::clone", 0)


def _decoder(x, norm, wq, wk, wv, wo, gate, up, down, head, cos, sin, labels):
    batch, seq, width = x.shape
    h = F.rms_norm(x, (width,), norm, 1e-6)
    q = F.linear(h, wq).view(batch, seq, -1, 64).transpose(1, 2)
    k = F.linear(h, wk).view(batch, seq, -1, 64).transpose(1, 2)
    v = F.linear(h, wv).view(batch, seq, -1, 64).transpose(1, 2)
    q, k = au.fused_rope(q, cos, sin), au.fused_rope(k, cos, sin)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    x = x + F.linear(a.transpose(1, 2).reshape(batch, seq, width), wo)
    h = F.rms_norm(x, (width,), eps=1e-6)
    y = au.fused_swiglu(F.linear(h, gate), F.linear(h, up))
    x = x + F.linear(y, down)
    logits = F.linear(x, head).flatten(0, 1).float()
    return F.cross_entropy(logits, labels)


def _decoder_sample(batch, seq, width, vocab, seed=147):
    rng = torch.Generator().manual_seed(seed)

    def param(m, n):
        return (torch.randn(m, n, generator=rng) / n**0.5).to("aurora", torch.bfloat16).requires_grad_()

    inputs = (
        torch.randn(batch, seq, width, generator=rng).to("aurora", torch.bfloat16).requires_grad_(),
        torch.ones(width, device="aurora", dtype=torch.bfloat16, requires_grad=True),
        param(width, width), param(width // 2, width), param(width // 2, width),
        param(width, width), param(2 * width, width), param(2 * width, width),
        param(width, 2 * width), param(vocab, width),
    )
    theta = torch.randn(seq, 32, generator=rng)
    return (
        *inputs,
        theta.cos().to("aurora", torch.bfloat16),
        theta.sin().to("aurora", torch.bfloat16),
        torch.randint(vocab, (batch * seq,), generator=rng).to("aurora"),
    )


def _decoder_step(fn, inputs):
    loss = fn(*inputs)
    return loss.detach(), *torch.autograd.grad(loss, inputs[:-3])


def test_replay_positive_proof_copy_elimination_direct_inputs():
    """Positive proof via stats and profiler that DIRECT inputs skip input copy_."""
    before_fb = au.cpu_fallback_count()
    x = _au_tensor(8, 32, seed=10)
    w1 = _au_tensor(32, 32, seed=11)
    w2 = _au_tensor(32, 32, seed=12)
    w3 = _au_tensor(16, 32, seed=13)
    compiled = torch.compile(_mlp, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})

    # Two warmups + capture on stable inputs -> all 4 inputs DIRECT.
    for _ in range(3):
        compiled(x, w1, w2, w3)

    before = au.compile_stats()
    actual, copies, clones = _profile_copy_and_clone_counts(lambda: compiled(x, w1, w2, w3))
    after = au.compile_stats()

    # Compare against an identical compiled graph forced into COPY mode (fresh inputs every call).
    torch.compiler.reset()
    compiled_copy = torch.compile(_mlp, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})
    for i in range(3):
        compiled_copy(
            _au_tensor(8, 32, seed=210 + i),
            _au_tensor(32, 32, seed=220 + i),
            _au_tensor(32, 32, seed=230 + i),
            _au_tensor(16, 32, seed=240 + i),
        )
    before_copy = au.compile_stats()
    _, copy_copies, copy_clones = _profile_copy_and_clone_counts(lambda: compiled_copy(x, w1, w2, w3))
    after_copy = au.compile_stats()

    assert after["graph_captures"] == before["graph_captures"]
    assert after["graph_replays"] == before["graph_replays"] + 1
    assert after["graph_input_copies"] == before["graph_input_copies"]
    assert after["graph_input_copies_skipped"] == before["graph_input_copies_skipped"] + 4
    assert after_copy["graph_input_copies"] == before_copy["graph_input_copies"] + 4
    assert after_copy["graph_input_copies_skipped"] == before_copy["graph_input_copies_skipped"]
    assert copy_clones == clones
    assert copy_copies - copies == 4, (
        f"expected 4 eliminated aten::copy_ calls: direct={copies}, copy={copy_copies}"
    )
    assert copies <= clones
    torch.testing.assert_close(actual.cpu(), _mlp(x, w1, w2, w3).cpu(), rtol=1e-4, atol=1e-5)
    assert au.cpu_fallback_count() == before_fb


@pytest.mark.skipif(not hasattr(au, "fused_rope"), reason="requires Aurora training")
def test_replay_positive_proof_decoder_training_skips_stable_inputs():
    """Synthetic decoder training skips stable FW/BW weight & input copies."""
    before_fb = au.cpu_fallback_count()
    inputs = _decoder_sample(2, 32, 128, 256, seed=201)
    expected = _decoder_step(_decoder, inputs)
    compiled = torch.compile(
        _decoder, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True}
    )

    # Two warmups + capture.
    for _ in range(3):
        _decoder_step(compiled, inputs)

    before = au.compile_stats()
    actual, stable_copies, stable_clones = _profile_copy_and_clone_counts(lambda: _decoder_step(compiled, inputs))
    after = au.compile_stats()

    # Compare against an identical decoder forced into COPY mode (fresh samples every step).
    torch.compiler.reset()
    compiled_copy = torch.compile(
        _decoder, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True}
    )
    for i in range(3):
        _decoder_step(compiled_copy, _decoder_sample(2, 32, 128, 256, seed=300 + i))
    _, copy_copies, copy_clones = _profile_copy_and_clone_counts(lambda: _decoder_step(compiled_copy, inputs))

    assert after["graph_captures"] == before["graph_captures"]
    assert after["graph_replays"] == before["graph_replays"] + 2
    skipped_delta = after["graph_input_copies_skipped"] - before["graph_input_copies_skipped"]
    copied_delta = after["graph_input_copies"] - before["graph_input_copies"]
    # All 13 FW inputs + BW's saved weights/tables (transposed views sharing weight storage) are DIRECT.
    assert skipped_delta >= 20, (skipped_delta, copied_delta)
    assert copy_clones == stable_clones
    assert copy_copies - stable_copies == skipped_delta, (copy_copies, stable_copies, skipped_delta)
    _assert_close_tuple(actual, expected, rtol=0.016, atol=1e-4)
    assert au.cpu_fallback_count() == before_fb


def test_replay_stable_weights_changing_inputs_and_inplace_updates():
    """Stable weights stay DIRECT across changing inputs and in-place updates."""
    before_fb = au.cpu_fallback_count()
    w1 = _au_tensor(32, 32, requires_grad=True, seed=20)
    w2 = _au_tensor(32, 32, requires_grad=True, seed=21)
    w3 = _au_tensor(16, 32, requires_grad=True, seed=22)
    dy = _au_tensor(8, 16, seed=23)
    compiled = torch.compile(_mlp, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})

    # Fresh x on every call -> x is COPY, while w1/w2/w3/dy are DIRECT.
    for i in range(4):
        x = _au_tensor(8, 32, requires_grad=True, seed=100 + i)
        actual = _step_mlp(compiled, x, w1, w2, w3, dy)
        expected = _step_mlp(_mlp, x, w1, w2, w3, dy)
        _assert_close_tuple(actual, expected)

    before = au.compile_stats()
    # Apply standard in-place, .data (no version bump), and detached-alias (no version bump) updates.
    with torch.no_grad():
        w1.add_(0.25)
    w2.data.mul_(-1.25)
    w3_alias = w3.detach()
    w3_alias.add_(0.35)

    x_next = _au_tensor(8, 32, requires_grad=True, seed=200)
    actual, copies, clones = _profile_copy_and_clone_counts(
        lambda: _step_mlp(compiled, x_next, w1, w2, w3, dy)
    )
    after = au.compile_stats()

    assert after["graph_captures"] == before["graph_captures"]
    assert after["graph_recaptures"] == before["graph_recaptures"]
    assert after["graph_replays"] == before["graph_replays"] + 2
    # 3 FW weights + 3 BW weights + dy are all DIRECT (at least 6 skipped input copies).
    skipped_delta = after["graph_input_copies_skipped"] - before["graph_input_copies_skipped"]
    copied_delta = after["graph_input_copies"] - before["graph_input_copies"]
    assert skipped_delta >= 6
    assert copied_delta >= 1
    assert copies <= clones + copied_delta
    _assert_close_tuple(actual, _step_mlp(_mlp, x_next, w1, w2, w3, dy))
    assert au.cpu_fallback_count() == before_fb


def test_replay_changed_parameters_demote_without_mutating_old_buffers():
    """Replacing a DIRECT input or parameter demotes it without corrupting the old tensor."""
    before_fb = au.cpu_fallback_count()
    x0 = _au_tensor(8, 32, requires_grad=True, seed=30)
    w1 = _au_tensor(32, 32, requires_grad=True, seed=31)
    w2 = _au_tensor(32, 32, requires_grad=True, seed=32)
    w3 = _au_tensor(16, 32, requires_grad=True, seed=33)
    dy = _au_tensor(8, 16, seed=34)
    x0_snap = x0.detach().cpu().clone()
    w1_snap = w1.detach().cpu().clone()

    compiled = torch.compile(_mlp, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})
    for _ in range(3):
        _step_mlp(compiled, x0, w1, w2, w3, dy)

    # Swap activation x0 -> x1 while keeping x0 alive.
    s1 = au.compile_stats()
    x1 = _au_tensor(8, 32, requires_grad=True, seed=35)
    actual = _step_mlp(compiled, x1, w1, w2, w3, dy)
    _assert_close_tuple(actual, _step_mlp(_mlp, x1, w1, w2, w3, dy))
    assert torch.equal(x0.detach().cpu(), x0_snap), "old DIRECT input buffer was mutated"
    s2 = au.compile_stats()
    assert s2["graph_recaptures"] > s1["graph_recaptures"]

    # Another new activation x2 must replay with 0 new recaptures while weights stay DIRECT.
    x2 = _au_tensor(8, 32, requires_grad=True, seed=36)
    actual2 = _step_mlp(compiled, x2, w1, w2, w3, dy)
    _assert_close_tuple(actual2, _step_mlp(_mlp, x2, w1, w2, w3, dy))
    s3 = au.compile_stats()
    assert s3["graph_recaptures"] == s2["graph_recaptures"]
    assert s3["graph_input_copies_skipped"] > s2["graph_input_copies_skipped"]

    # Swap parameter w1 -> w1_new while keeping old w1 alive.
    w1_new = _au_tensor(32, 32, requires_grad=True, seed=37)
    actual3 = _step_mlp(compiled, x2, w1_new, w2, w3, dy)
    _assert_close_tuple(actual3, _step_mlp(_mlp, x2, w1_new, w2, w3, dy))
    assert torch.equal(w1.detach().cpu(), w1_snap), "old DIRECT parameter buffer was mutated"

    # Further parameter swaps on w1 now use COPY with 0 recaptures.
    s4 = au.compile_stats()
    w1_next = _au_tensor(32, 32, requires_grad=True, seed=38)
    actual4 = _step_mlp(compiled, x2, w1_next, w2, w3, dy)
    _assert_close_tuple(actual4, _step_mlp(_mlp, x2, w1_next, w2, w3, dy))
    assert au.compile_stats()["graph_recaptures"] == s4["graph_recaptures"]
    assert au.cpu_fallback_count() == before_fb


def test_replay_stale_updates_and_allocator_pointer_reuse():
    """Never serve stale data on unchanged pointers or ABA allocator reuse, and never retain DIRECT inputs."""
    before_fb = au.cpu_fallback_count()

    def scale_shift(a, b):
        return a * 2.0 + b

    # Part A: COPY slot mutated in-place (including .data and detached alias) and ABA reused.
    compiled_copy = torch.compile(
        scale_shift, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True}
    )
    b = _au_tensor(16, 32, seed=40)
    compiled_copy(_au_tensor(16, 32, seed=41), b)
    compiled_copy(_au_tensor(16, 32, seed=42), b)
    a = _au_tensor(16, 32, seed=43)
    torch.testing.assert_close(compiled_copy(a, b).cpu(), scale_shift(a, b).cpu())

    a_ptr = a.data_ptr()
    a.add_(3.0)
    assert a.data_ptr() == a_ptr
    torch.testing.assert_close(compiled_copy(a, b).cpu(), scale_shift(a, b).cpu())

    a.data.mul_(-1.5)
    assert a.data_ptr() == a_ptr
    torch.testing.assert_close(compiled_copy(a, b).cpu(), scale_shift(a, b).cpu())

    a.detach().fill_(0.75)
    assert a.data_ptr() == a_ptr
    torch.testing.assert_close(compiled_copy(a, b).cpu(), scale_shift(a, b).cpu())

    del a
    gc.collect()
    a_reused = _au_tensor(16, 32, seed=44)
    torch.testing.assert_close(compiled_copy(a_reused, b).cpu(), scale_shift(a_reused, b).cpu())

    # Part B: DIRECT slot dropped -> weakref must expire (no retained input) and ABA reuse stays exact.
    torch.compiler.reset()
    compiled_direct = torch.compile(
        scale_shift, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True}
    )
    x = _au_tensor(16, 32, seed=45)
    for _ in range(3):
        compiled_direct(x, b)
    x_ref = StorageWeakRef(x.untyped_storage())
    del x
    gc.collect()
    assert x_ref.expired(), "DIRECT replay slot retained a strong reference to caller input"

    x_aba = _au_tensor(16, 32, seed=46)
    torch.testing.assert_close(compiled_direct(x_aba, b).cpu(), scale_shift(x_aba, b).cpu())
    assert au.cpu_fallback_count() == before_fb


def test_replay_two_live_forwards_and_backward():
    """Multiple live forwards before backward preserve independent activations."""
    before_fb = au.cpu_fallback_count()
    w1 = _au_tensor(32, 32, requires_grad=True, seed=50)
    w2 = _au_tensor(32, 32, requires_grad=True, seed=51)
    w3 = _au_tensor(16, 32, requires_grad=True, seed=52)
    compiled = torch.compile(_mlp, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})

    # Warm up and capture through single steps first.
    dy = _au_tensor(8, 16, seed=53)
    for i in range(3):
        _step_mlp(compiled, _au_tensor(8, 32, requires_grad=True, seed=54 + i), w1, w2, w3, dy)

    before = au.compile_stats()
    x1 = _au_tensor(8, 32, requires_grad=True, seed=60)
    x2 = _au_tensor(8, 32, requires_grad=True, seed=61)
    y1 = compiled(x1, w1, w2, w3)
    y2 = compiled(x2, w1, w2, w3)
    loss = (y1 * 1.3).sum() + (y2 * -0.7).sum()
    actual_grads = torch.autograd.grad(loss, (x1, x2, w1, w2, w3))

    y1_ref = _mlp(x1, w1, w2, w3)
    y2_ref = _mlp(x2, w1, w2, w3)
    loss_ref = (y1_ref * 1.3).sum() + (y2_ref * -0.7).sum()
    expected_grads = torch.autograd.grad(loss_ref, (x1, x2, w1, w2, w3))

    assert au.compile_stats()["graph_replays"] >= before["graph_replays"] + 4
    torch.testing.assert_close(y1.cpu(), y1_ref.cpu(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(y2.cpu(), y2_ref.cpu(), rtol=1e-4, atol=1e-5)
    _assert_close_tuple(actual_grads, expected_grads)

    assert au.cpu_fallback_count() == before_fb


@functorch_config.patch(donated_buffer=False)
def test_retained_backward():
    # AOTAutograd requires donated buffers to be off for retain_graph.
    # Keep its normal defaults in the independent two-forward test.
    before_fb = au.cpu_fallback_count()
    x1, x2 = [_au_tensor(8, 32, requires_grad=True, seed=i) for i in (60, 61)]
    w1, w2, w3 = [_au_tensor(*shape, requires_grad=True, seed=50 + i) for i, shape in enumerate(
        ((32, 32), (32, 32), (16, 32)))]
    compiled = torch.compile(_mlp, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})
    dy = _au_tensor(8, 16, seed=53)
    for _ in range(3):
        _step_mlp(compiled, x1, w1, w2, w3, dy)
    before = au.compile_stats()
    # Interleave retain_graph=True with another live forward.
    y3 = compiled(x1, w1, w2, w3)
    g3_a = torch.autograd.grad(y3.sum(), (x1, w1), retain_graph=True)
    y4 = compiled(x2, w1, w2, w3)
    g3_b = torch.autograd.grad(y3.sum(), (x1, w1))
    _assert_close_tuple(g3_a, g3_b)
    assert au.compile_stats()["graph_replays"] >= before["graph_replays"] + 2
    torch.testing.assert_close(y4.cpu(), _mlp(x2, w1, w2, w3).cpu(), rtol=1e-4, atol=1e-5)
    assert au.cpu_fallback_count() == before_fb


def test_replay_aliasing_subviews_and_output_storage_resize():
    """Aliased inputs, nonzero storage offsets, and public output resize_() keep eager semantics."""
    before_fb = au.cpu_fallback_count()

    def aliased(a, b):
        return a * 2.0 + b, b.t(), a

    compiled = torch.compile(aliased, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})
    x = _au_tensor(8, 8, seed=70)
    # Capture while both inputs alias x, then diverge to (x, y).
    for _ in range(3):
        out = compiled(x, x)
        _assert_close_tuple(out, aliased(x, x))
    y = _au_tensor(8, 8, seed=71)
    out_div = compiled(x, y)
    _assert_close_tuple(out_div, aliased(x, y))
    assert out_div[1].untyped_storage()._cdata == y.untyped_storage()._cdata
    assert out_div[2].untyped_storage()._cdata == x.untyped_storage()._cdata

    # Resizing a returned public output's storage must not corrupt future replays.
    out_div[0].untyped_storage().resize_(0)
    out_after = compiled(x, y)
    _assert_close_tuple(out_after, aliased(x, y))

    # Nonzero storage_offset subviews (both DIRECT and COPY) returning a nested subview.
    torch.compiler.reset()

    def subview_fn(v):
        return v + 1.0, v[2:6]

    compiled_sv = torch.compile(
        subview_fn, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True}
    )
    base = _au_tensor(32, seed=72)
    sv0 = base[8:20]
    for _ in range(4):
        got = compiled_sv(sv0)
        ref = subview_fn(sv0)
        _assert_close_tuple(got, ref)
        assert got[1].storage_offset() == ref[1].storage_offset()
    sv1 = base[12:24]
    got1 = compiled_sv(sv1)
    ref1 = subview_fn(sv1)
    _assert_close_tuple(got1, ref1)
    assert got1[1].storage_offset() == ref1[1].storage_offset()
    assert au.cpu_fallback_count() == before_fb


def test_replay_inference_tensors_and_mode_transitions():
    """Inference tensors and inference_mode transitions replay safely without touching _version."""
    before_fb = au.cpu_fallback_count()
    compiled = torch.compile(_mlp, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})

    with torch.inference_mode():
        w1 = _au_tensor(32, 32, seed=80)
        w2 = _au_tensor(32, 32, seed=81)
        w3 = _au_tensor(16, 32, seed=82)
        x = _au_tensor(8, 32, seed=83)
        for _ in range(3):
            out = compiled(x, w1, w2, w3)
            assert out.is_inference()
        before = au.compile_stats()
        x.add_(0.5)
        w1.mul_(0.75)
        out2 = compiled(x, w1, w2, w3)
        after = au.compile_stats()
        assert out2.is_inference()
        assert after["graph_replays"] == before["graph_replays"] + 1
        assert after["graph_input_copies_skipped"] == before["graph_input_copies_skipped"] + 4
        torch.testing.assert_close(out2.cpu(), _mlp(x, w1, w2, w3).cpu(), rtol=1e-4, atol=1e-5)

    # Transitioning outside inference_mode must not fail or return inference tensors for normal inputs.
    nx = _au_tensor(8, 32, requires_grad=True, seed=84)
    nw1 = _au_tensor(32, 32, requires_grad=True, seed=85)
    nw2 = _au_tensor(32, 32, requires_grad=True, seed=86)
    nw3 = _au_tensor(16, 32, requires_grad=True, seed=87)
    ny = compiled(nx, nw1, nw2, nw3)
    assert not ny.is_inference()
    torch.testing.assert_close(ny.cpu(), _mlp(nx, nw1, nw2, nw3).cpu(), rtol=1e-4, atol=1e-5)
    g_nx, = torch.autograd.grad(ny.sum(), (nx,))
    g_ref, = torch.autograd.grad(_mlp(nx, nw1, nw2, nw3).sum(), (nx,))
    torch.testing.assert_close(g_nx.cpu(), g_ref.cpu(), rtol=1e-4, atol=1e-5)
    assert au.cpu_fallback_count() == before_fb


def test_replay_bounded_recaptures():
    """Repeated distinct slot swaps hit a hard recapture cap and settle cleanly into COPY."""
    before_fb = au.cpu_fallback_count()

    def sum6(a, b, c, d, e, f):
        return a + b + c + d + e + f

    compiled = torch.compile(sum6, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})
    tensors = [_au_tensor(8, 16, seed=90 + i) for i in range(6)]
    for _ in range(3):
        compiled(*tensors)

    before = au.compile_stats()
    for i in range(6):
        tensors[i] = _au_tensor(8, 16, seed=110 + i)
        torch.testing.assert_close(compiled(*tensors).cpu(), sum6(*tensors).cpu(), rtol=1e-5, atol=1e-6)
    mid = au.compile_stats()
    assert mid["graph_recaptures"] - before["graph_recaptures"] <= 4

    # Further swaps across all slots incur 0 additional recaptures.
    for i in range(6):
        tensors[i] = _au_tensor(8, 16, seed=130 + i)
        torch.testing.assert_close(compiled(*tensors).cpu(), sum6(*tensors).cpu(), rtol=1e-5, atol=1e-6)
    assert au.compile_stats()["graph_recaptures"] == mid["graph_recaptures"]
    assert au.cpu_fallback_count() == before_fb


@pytest.mark.parametrize("reason", ["stride", "capture_error"])
def test_capture_fallback_preserves_grad_mode(reason):
    from torch_aurora._replay import replay

    def fn(x):
        if reason == "capture_error" and not torch.is_grad_enabled():
            raise RuntimeError("cannot capture")
        return (x * 2,)

    stats = {}
    run = replay(fn, stats)
    with torch.enable_grad():
        for _ in range(3):
            x = _au_tensor(16)
            if reason == "stride":
                # A fresh sliced view needs a copy whose clone loses its stride.
                x = x[::2]
            x.requires_grad_()
            (y,) = run(x)
            (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
            torch.testing.assert_close(dx.cpu(), torch.full(x.shape, 2.0))
    assert stats["graph_captures"] == 0
