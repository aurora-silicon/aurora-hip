"""Fullgraph integration tests for compiled F.scaled_dot_product_attention on Aurora."""

import gc
import pytest
import torch
import torch.nn.functional as F

_AU = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not _AU.is_available(), reason="requires Aurora HIP")


@pytest.fixture(scope="module", autouse=True)
def _release_graphs():
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _au(*shape, dtype=torch.bfloat16, requires_grad=True, bshd=False):
    t = (torch.randn(shape) * 0.25).to("aurora", dtype)
    return (t.transpose(1, 2).detach() if bshd else t).requires_grad_(requires_grad)


def _eval(fn, inputs, dy, ac_dtype=None):
    with torch.autocast("aurora", dtype=ac_dtype or torch.bfloat16, enabled=ac_dtype is not None):
        y = fn(*inputs)
    grads = torch.autograd.grad(y, tuple(t for t in inputs if t.requires_grad), dy)
    return tuple(t.detach().cpu() for t in (y, *grads))


def _check(fn, inputs, dy, *, tol=0, ac_dtype=None):
    expected = _eval(fn, inputs, dy, ac_dtype)
    compiled = torch.compile(fn, backend="aurora", fullgraph=True)
    before = _AU.cpu_fallback_count()
    actual = _eval(compiled, inputs, dy, ac_dtype)
    assert _AU.cpu_fallback_count() == before
    for got, want in zip(actual, expected):
        assert got.dtype == want.dtype and torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=tol, atol=tol)
    return actual


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal,gqa,scale,dim", [
    (False, False, None, 64), (True, True, None, 64), (True, True, 0.09, 128),
])
def test_flash_sdpa_fullgraph(dtype, causal, gqa, scale, dim):
    torch.manual_seed(901)
    kv = 2 if gqa else 4
    q, k, v = _au(2, 32, 4, dim, dtype=dtype, bshd=True), _au(2, 32, kv, dim, dtype=dtype, bshd=True), _au(2, 32, kv, dim, dtype=dtype, bshd=True)
    dy = _au(2, 4, 32, dim, dtype=dtype, requires_grad=False)
    fn = lambda qi, ki, vi: F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=scale, enable_gqa=gqa) + qi * 0.25
    _check(fn, (q, k, v), dy)


def test_autocast_sdpa_fullgraph():
    torch.manual_seed(902)
    q, k, v = _au(2, 4, 32, 64, dtype=torch.float32), _au(2, 2, 32, 64, dtype=torch.float32), _au(2, 2, 32, 64, dtype=torch.float32)
    dy = _au(2, 4, 32, 64, dtype=torch.bfloat16, requires_grad=False)
    fn = lambda qi, ki, vi: F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=True)
    out, *grads = _check(fn, (q, k, v), dy, ac_dtype=torch.bfloat16)
    assert out.dtype == torch.bfloat16 and all(g.dtype == torch.float32 for g in grads)


@pytest.mark.parametrize("kind", ["fp32_causal_gqa", "bool_masked", "additive_masked"])
def test_math_and_masked_sdpa_fullgraph(kind):
    torch.manual_seed(903)
    if kind == "fp32_causal_gqa":
        q, k, v = _au(2, 4, 16, 32, dtype=torch.float32), _au(2, 2, 16, 32, dtype=torch.float32), _au(2, 2, 16, 32, dtype=torch.float32)
        dy = _au(2, 4, 16, 32, dtype=torch.float32, requires_grad=False)
        fn = lambda qi, ki, vi: F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=0.15, enable_gqa=True)
        _check(fn, (q, k, v), dy, tol=1e-5)
        return
    dtype, dim, tol = (torch.bfloat16, 64, 1e-2) if kind == "bool_masked" else (torch.float32, 32, 1e-5)
    q, k, v = _au(2, 4, 12, dim, dtype=dtype), _au(2, 4, 12, dim, dtype=dtype), _au(2, 4, 12, dim, dtype=dtype)
    dy = _au(2, 4, 12, dim, dtype=dtype, requires_grad=False)
    mask = torch.ones(2, 1, 12, 12, dtype=torch.bool).tril() if kind == "bool_masked" else torch.randn(2, 1, 12, 12) * 0.1
    mask[:, :, 3, :] = False if kind == "bool_masked" else float("-inf")
    mask = mask.to("aurora").requires_grad_(kind == "additive_masked")
    out, *_ = _check(lambda qi, ki, vi, mi: F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mi), (q, k, v, mask), dy, tol=tol)
    assert torch.equal(out[:, :, 3, :], torch.zeros_like(out[:, :, 3, :]))


def test_clear_expanded_mask_column():
    """Clearing a key must also work after AOT rewrites the view mutation."""
    def attend(q, k, v, valid):
        mask = valid.clone().expand(2, 1, 32, 32)
        mask[:, :, :, 0] = False
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    torch.manual_seed(904)
    q, k, v = (_au(2, 2, 32, 64) for _ in range(3))
    dy = _au(2, 2, 32, 64, requires_grad=False)
    mask = torch.ones(2, 1, 32, 32, dtype=torch.bool).tril().to("aurora")
    out, _, _, dv = _check(attend, (q, k, v, mask), dy, tol=1e-2)
    assert torch.count_nonzero(out[:, :, 0]) == 0
    assert torch.count_nonzero(dv[:, :, 0]) == 0


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kind", ["dense", "padding", "packed", "window", "offset", "modified"])
def test_transformers_mask_causality(kind, batch):
    hf = pytest.importorskip("transformers", minversion="5.27.1")
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    torch.manual_seed(905)
    cfg = hf.Qwen3Config(hidden_size=128, num_attention_heads=2, num_key_value_heads=2,
                        num_hidden_layers=1, head_dim=64, attn_implementation="sdpa")
    if kind == "window":
        cfg.sliding_window = 8
        cfg.layer_types = ["sliding_attention"]
    build = create_sliding_window_causal_mask if kind == "window" else create_causal_mask

    def attend(q, k, v, positions, padding):
        if positions is None:
            positions = (torch.arange(q.shape[2], device=q.device) + (3 if kind == "offset" else 0)).unsqueeze(0)
        mask = build(config=cfg, inputs_embeds=q[:, 0], attention_mask=padding,
                     cache=None, position_ids=positions, allow_is_causal_skip=kind != "modified")
        if kind == "modified":
            mask[:, :, :, 0] = False
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.09)

    run = torch.compile(attend, backend="aurora", fullgraph=True, dynamic=False, options={"cudagraphs": True})
    q, k, v = (_au(batch, 2, 32, 64) for _ in range(3))
    dy = _au(batch, 2, 32, 64, requires_grad=False)
    before = _AU.compile_stats()
    fallback = _AU.cpu_fallback_count()
    for i in range(4):
        split = 10 + i
        positions = padding = None
        if kind == "packed":
            positions = torch.arange(32)
            positions[split:] -= split
            positions = positions.unsqueeze(0).to("aurora")
        if kind == "padding":
            padding = torch.ones(batch, 32, dtype=torch.long)
            padding[0, :split] = 0
            padding = padding.to("aurora")
        # The causal reference avoids the eager mask factory's SDPA skip.
        if kind in ("dense", "offset"):
            def ref(a, b, c):
                return F.scaled_dot_product_attention(a, b, c, is_causal=True, scale=0.09)
        else:
            def ref(a, b, c):
                return attend(a, b, c, positions, padding)
        want = _eval(ref, (q, k, v), dy)
        got = _eval(lambda a, b, c: run(a, b, c, positions, padding), (q, k, v), dy)
        tol = 0 if kind == "dense" else 1e-2
        for actual, expected in zip(got, want, strict=True):
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    assert _AU.cpu_fallback_count() == fallback
    if kind == "dense":
        assert _AU.compile_stats()["graph_replays"] == before["graph_replays"] + 4


@pytest.mark.parametrize("batch", [1, 2])
def test_ordinary_compile_generated_positions(batch):
    """Ordinary compilation must not split the graph to read static positions."""
    hf = pytest.importorskip("transformers", minversion="5.27.1")
    pytest.importorskip("aurora_training")
    from transformers.masking_utils import create_causal_mask

    cfg = hf.LlamaConfig(hidden_size=128, num_attention_heads=2, num_key_value_heads=2,
                         num_hidden_layers=1, head_dim=64, attn_implementation="sdpa")

    def attend(q, k, v, positions):
        if positions is None:
            positions = (torch.arange(q.shape[2], device=q.device) + 0).unsqueeze(0)
        mask = create_causal_mask(config=cfg, inputs_embeds=q[:, 0], attention_mask=None,
                                  cache=None, position_ids=positions)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)

    torch.manual_seed(906)
    inputs = tuple(_au(batch, 2, 32, 64) for _ in range(3))
    dy = _au(batch, 2, 32, 64, requires_grad=False)
    run = torch.compile(attend, backend="aurora", dynamic=False, options={"cudagraphs": True})
    before = _AU.compile_stats()
    fallback = _AU.cpu_fallback_count()
    for _ in range(4):
        actual = _eval(lambda *xs: run(*xs, None), inputs, dy)
        ref = _eval(lambda *xs: F.scaled_dot_product_attention(*xs, is_causal=True), inputs, dy)
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert _AU.compile_stats()["graph_captures"] - before["graph_captures"] == 2
    assert _AU.compile_stats()["graph_replays"] - before["graph_replays"] == 4

    # Exercise the default compiler on changing user-provided boundaries.
    # Dynamo 2.15 retains graph-break continuations after reset, including
    # their device buffers if replay is enabled for this second callable.
    torch.compiler.reset()
    run = torch.compile(attend, backend="aurora", dynamic=False)
    for split in (32, 7, 12, 32):
        positions = torch.arange(32)
        positions[split:] -= split
        ids = positions.unsqueeze(0).to("aurora")
        actual = _eval(lambda *xs: run(*xs, ids), inputs, dy)
        ref = _eval(lambda *xs: attend(*xs, ids), inputs, dy)
        tol = 0 if split == 32 else 1e-2
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    assert _AU.cpu_fallback_count() == fallback


def test_ordinary_compile_shifted_chunk_positions():
    """A write through a view changes which keys belong to the first chunk."""
    hf = pytest.importorskip("transformers", minversion="5.27.1")
    pytest.importorskip("aurora_training")
    from transformers.masking_utils import create_chunked_causal_mask

    cfg = hf.LlamaConfig(attn_implementation="sdpa")
    cfg.attention_chunk_size = 4

    def build(x):
        pos = (torch.arange(8, device=x.device) + 0).unsqueeze(0)
        pos[:, :].add_(1)
        return create_chunked_causal_mask(config=cfg, inputs_embeds=x, attention_mask=None,
                                          cache=None, position_ids=pos)

    x = _au(1, 8, 64, requires_grad=False)
    expected = build(x).cpu()
    assert expected[0, 0, 3, 0]
    actual = torch.compile(build, backend="aurora", dynamic=False)(x)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("kind,fullgraph", [
    ("positional", False), ("autocast", False), ("long", False),
    ("positional", True), ("autocast", True), ("long", True), ("offset", True),
    ("expanded", False), ("window", False), ("restricted", False), ("chunk", False), ("break", False),
])
def test_generated_mask_lowering(kind, fullgraph, monkeypatch):
    """Observe the forward operator. Offset positions have identical causal numerics."""
    hf = pytest.importorskip("transformers", minversion="5.27.1")
    pytest.importorskip("aurora_training")
    from importlib import import_module
    from transformers.masking_utils import (
        create_causal_mask, create_chunked_causal_mask, create_sliding_window_causal_mask,
    )

    compiler = import_module("torch_aurora.compile")

    cfg = hf.LlamaConfig(attn_implementation="sdpa")
    build = create_causal_mask
    if kind in ("window", "restricted"):
        cfg = hf.MistralConfig(sliding_window=8 if kind == "restricted" else 4096, attn_implementation="sdpa")
        build = create_sliding_window_causal_mask
    if kind == "chunk":
        cfg.attention_chunk_size = 64
        build = create_chunked_causal_mask
    targets = set()
    lower = compiler._lower

    def observe(gm, *args, **kwargs):
        targets.update(n.target for n in gm.graph.nodes if n.op == "call_function")
        return lower(gm, *args, **kwargs)

    monkeypatch.setattr(compiler, "_lower", observe)

    def attend(q, k, v):
        if kind == "long":
            ids = torch.arange(q.shape[2], device=q.device, dtype=torch.long)
        else:
            ids = torch.arange(q.shape[2], device=q.device)
        pos = (ids + (3 if kind == "offset" else 0)).unsqueeze(0)
        if kind == "expanded":
            pos = pos.expand(q.shape[0], -1)
        mask = build(config=cfg, inputs_embeds=q[:, 0], attention_mask=None, cache=None, position_ids=pos)
        if kind == "break":
            torch._dynamo.graph_break()
        if kind == "positional":
            return F.scaled_dot_product_attention(q, k, v, mask, is_causal=mask is None)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)

    # Ordinary compilation uses a runtime packing check for offset positions.
    # Fullgraph keeps the explicit mask so we can test its rejection directly.
    run = torch.compile(attend, backend="aurora", dynamic=False, fullgraph=fullgraph)
    dtype = torch.float32 if kind == "autocast" else torch.bfloat16
    xs = tuple(_au(2, 2, 32, 64, dtype=dtype, requires_grad=False) for _ in range(3))
    with torch.autocast("aurora", dtype=torch.bfloat16, enabled=kind == "autocast"):
        expected = attend(*xs) if kind == "restricted" else F.scaled_dot_product_attention(*xs, is_causal=True)
        actual = run(*xs)
    assert targets
    masked = kind in ("offset", "restricted")
    assert (torch.ops.aurora._sdpa_forward.default in targets) == (not masked)
    tol = 1e-2 if masked else 0
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=tol, rtol=tol)


def test_causal_mask_scale_underflow():
    """An explicit scale rounding to zero is not the native default-scale sentinel."""
    hf = pytest.importorskip("transformers", minversion="5.27.1")
    from transformers.masking_utils import create_causal_mask

    cfg = hf.LlamaConfig(attn_implementation="sdpa")

    def attend(q, k, v):
        ids = (torch.arange(q.shape[2], device=q.device) + 0).unsqueeze(0)
        mask = create_causal_mask(config=cfg, inputs_embeds=q[:, 0], attention_mask=None,
                                  cache=None, position_ids=ids)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1e-50)

    def reference(q, k, v):
        scores = (q @ k.transpose(-1, -2)).float() * 1e-50
        blocked = torch.ones(2, 2, device=q.device, dtype=torch.bool).triu(1)
        return scores.masked_fill(blocked, -torch.inf).softmax(-1).to(q.dtype) @ v

    q = torch.ones(1, 1, 2, 64, dtype=torch.bfloat16, device="aurora")
    k = q.clone()
    k[:, :, 0] = 0
    xs = tuple(t.requires_grad_() for t in (q, k, k.clone()))
    dy = torch.ones_like(q)
    expected = _eval(reference, xs, dy)
    assert expected[0][0, 0, 1, 0] == 0.5
    actual = _eval(torch.compile(attend, backend="aurora", fullgraph=True, dynamic=False), xs, dy)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
