"""Compiler checks for the BF16 split-half rotation and its transpose."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora HIP")


@pytest.fixture(autouse=True)
def calls(monkeypatch):
    from torch_aurora import _rotary

    torch.compiler.reset()
    seen = []
    run = _rotary._run

    def count(x, c, s, backward):
        seen.append(backward)
        return run(x, c, s, backward)

    monkeypatch.setattr(_rotary, "_run", count)
    yield seen
    torch.compiler.reset()


def _rotate(x, c, s):
    c, s = c.unsqueeze(1), s.unsqueeze(1)
    base = x * c
    lo, hi = x[..., :32], x[..., 32:]
    return base + torch.cat((-hi, lo), dim=-1) * s


def _inputs(batch, seq):
    def sample(*shape):
        # Include both signs of zero and independent left and right tables.
        t = torch.randn(shape) * torch.randint(0, 2, shape)
        return t.to("aurora", torch.bfloat16)

    x = sample(batch, seq, 3, 64).transpose(1, 2).requires_grad_()
    c, s = sample(1, seq, 128)[..., ::2], sample(1, seq, 64)
    dy = sample(batch, 3, seq, 128)[..., ::2]
    return x, c, s, dy


def _check(f, ref, x, c, s, dy):
    def evaluate(fn):
        out = fn(x, c, s)
        inputs = tuple(t for t in (x, c, s) if t.requires_grad)
        return (out, *torch.autograd.grad(out, inputs, dy))

    for a, b in zip(evaluate(f), evaluate(ref)):
        assert torch.equal(a.detach().cpu().contiguous().view(torch.int16),
                           b.detach().cpu().contiguous().view(torch.int16))


def test_split_rotary_dynamic(calls):
    torch.manual_seed(291)

    def heads(x, c, s):
        return _rotate(x.reshape(x.shape[0], 3, x.shape[2], 64), c, s)

    f = torch.compile(heads, backend="aurora", dynamic=True, fullgraph=True)
    before = au.cpu_fallback_count()
    for batch, seq in ((2, 17), (4, 11), (3, 16)):
        args = _inputs(batch, seq)
        for t in args[:3]:
            torch._dynamo.mark_static(t, t.ndim - 1)
        _check(f, heads, *args)
    assert calls == [False, True] * 3
    assert au.cpu_fallback_count() == before


@pytest.mark.parametrize("case", ["train_table", "batch_table", "reversed", "shared"])
def test_keep_other_rotations(calls, case):
    x, c, s, dy = _inputs(2, 13)
    ref = _rotate
    if case == "train_table":
        s.requires_grad_()
    elif case == "batch_table":
        c = torch.cat((c, -c), dim=0)
    elif case == "reversed":
        def ref(x, c, s):
            return x * c.unsqueeze(1) + torch.cat((x[..., :32], -x[..., 32:]), dim=-1) * s.unsqueeze(1)
    else:
        def ref(x, c, s):
            c, s = c.unsqueeze(1), s.unsqueeze(1)
            base = x * c
            lo, hi = x[..., :32], x[..., 32:]
            out = base + torch.cat((-hi, lo), dim=-1) * s
            return out + base

    f = torch.compile(ref, backend="aurora", dynamic=False, fullgraph=True)
    _check(f, ref, x, c, s, dy)
    assert calls == []


def test_split_rotary_wide_indices(monkeypatch, calls):
    from torch_aurora import _rotary

    # Exercise the wide shader on real tensors without a multi-GiB allocation.
    kernel = _rotary._kernel
    monkeypatch.setattr(_rotary, "_kernel", lambda wide: kernel(True))
    f = torch.compile(_rotate, backend="aurora", dynamic=False, fullgraph=True)
    _check(f, _rotate, *_inputs(3, 7))
    assert calls == [False, True]


@pytest.mark.parametrize("reuse", [False, True])
def test_split_rotary_replay(calls, reuse):
    """Replay both directions with fresh inputs and changing table values."""
    torch.manual_seed(259)
    f = torch.compile(_rotate, backend="aurora", dynamic=False, fullgraph=True,
                      options={"cudagraphs": True})
    before = au.cpu_fallback_count()
    for i in range(7):
        x, c, s, dy = _inputs(2, 17)
        if reuse and i:
            saved_c.copy_(c)
            saved_s.copy_(s)
        else:
            saved_c, saved_s = c.contiguous(), s
        _check(f, _rotate, x, saved_c, saved_s, dy.contiguous())
        if i == 2:
            warmed = au.compile_stats()
            assert set(calls) == {False, True}
            calls.clear()
    assert not calls
    assert au.compile_stats()["graph_replays"] - warmed["graph_replays"] == 8
    assert au.cpu_fallback_count() == before
