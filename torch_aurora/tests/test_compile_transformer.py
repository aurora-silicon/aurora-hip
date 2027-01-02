"""One native training graph across normalization, attention, MLP and loss."""

import gc

import pytest
import torch
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(
    not au.is_available() or not hasattr(au, "fused_rope"), reason="requires Aurora training"
)


def decoder(x, norm, wq, wk, wv, wo, gate, up, down, head, cos, sin, labels):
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


def sample(batch, seq, width, vocab, seed=147):
    rng = torch.Generator().manual_seed(seed)

    def param(m, n):
        return (torch.randn(m, n, generator=rng) / n**0.5).to("aurora", torch.bfloat16).requires_grad_()

    inputs = (torch.randn(batch, seq, width, generator=rng).to("aurora", torch.bfloat16).requires_grad_(),
              torch.ones(width, device="aurora", dtype=torch.bfloat16, requires_grad=True),
              param(width, width), param(width // 2, width), param(width // 2, width),
              param(width, width), param(2 * width, width), param(2 * width, width),
              param(width, 2 * width), param(vocab, width))
    theta = torch.randn(seq, 32, generator=rng)
    return (*inputs, theta.cos().to("aurora", torch.bfloat16), theta.sin().to("aurora", torch.bfloat16),
            torch.randint(vocab, (batch * seq,), generator=rng).to("aurora"))


def step(fn, inputs):
    loss = fn(*inputs)
    return loss.detach(), *torch.autograd.grad(loss, inputs[:-3])


@pytest.mark.parametrize("capture", [False, True])
def test_decoder_training_fullgraph(capture):
    torch.compiler.reset()
    try:
        before = au.cpu_fallback_count()
        stats = au.compile_stats()
        compiled = torch.compile(decoder, backend="aurora", fullgraph=True, dynamic=False,
                                 options={"cudagraphs": capture})
        for i in range(4 if capture else 2):
            # Change parameters, activations, and labels across warmup, capture and replay.
            inputs = sample(2, 32, 128, 256, seed=147 + i)
            expected = step(decoder, inputs)
            actual = step(compiled, inputs)
            for result, ref in zip(actual, expected, strict=True):
                torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0.016, atol=1e-4)
            if capture and i == 2:
                mid = au.compile_stats()
                assert mid["graph_captures"] > stats["graph_captures"], (mid, stats)
        if capture:
            assert au.compile_stats()["graph_replays"] > mid["graph_replays"]
        assert au.cpu_fallback_count() == before
    finally:
        torch.compiler.reset()
        gc.collect()
