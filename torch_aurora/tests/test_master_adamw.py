"""Check the benchmark's BF16 update against separate FP32 AdamW and weight casts."""

import importlib.util
from pathlib import Path

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(
    not au.is_available() or not hasattr(torch.ops.torch_aurora, "_master_adamw_"),
    reason="requires Aurora training support",
)


@pytest.mark.parametrize("clip", [0.0, 1.0])
@pytest.mark.parametrize("capture", [False, True])
def test_master_update(monkeypatch, clip, capture):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    from train_hf_peft_aurora import _MasterAdamW

    rng = torch.Generator().manual_seed(419)
    # Exercise two descriptor batches and the vectorized and scalar tails.
    seeds = [torch.randn(13 + i, generator=rng) for i in range(35)]
    params = [torch.nn.Parameter(x.to("aurora")) for x in seeds]
    refs = [torch.nn.Parameter(x.clone()) for x in seeds]
    opt = _MasterAdamW(params, .0003, .01)
    cpu = torch.optim.AdamW(refs, lr=.0003, betas=(.9, .95), weight_decay=.01, foreach=False)
    for actual, seed in zip(opt.masters, seeds):
        torch.testing.assert_close(actual.cpu(), seed, rtol=0, atol=0)
    before = au.cpu_fallback_count()
    if capture:
        counter = torch.zeros((), device="aurora")
        for p in params:
            p.grad = torch.zeros_like(p)
        graph = au.Graph()
        with au.graph(graph):
            opt.step(clip, counter=counter)
    for step in range(1, 5):
        for x, y in zip(params, refs):
            g = torch.randn(y.shape, generator=rng).bfloat16()
            # Alternate clipped and unclipped gradients on the same replay.
            if step % 2 == 0:
                g = (g.float() * .001).bfloat16()
            if capture:
                x.grad.copy_(g)
            else:
                x.grad = g.to("aurora")
            y.grad = g.float()
        if clip:
            torch.nn.utils.clip_grad_norm_(refs, clip)
        if capture:
            graph.replay()
            assert counter.cpu().item() == step
        else:
            opt.step(clip)
            assert opt.steps == step
        cpu.step()
        for i, (x, y) in enumerate(zip(params, refs)):
            assert torch.equal(x.detach().cpu(), opt.masters[i].cpu().bfloat16())
            for a, b in [(opt.masters[i], y), (opt.first[i], cpu.state[y]["exp_avg"]),
                         (opt.second[i], cpu.state[y]["exp_avg_sq"])]:
                torch.testing.assert_close(a.cpu(), b.detach(), rtol=2e-5, atol=1e-6)
    assert au.cpu_fallback_count() == before
    opt.zero_grad(set_to_none=True)
    with pytest.raises(ValueError, match="gradient"):
        opt.step(clip)
    assert opt.steps == (0 if capture else 4)


@pytest.mark.skipif(
    importlib.util.find_spec("aurora_training") is None,
    reason="requires aurora-training",
)
def test_graph_replaces_gradients_after_weight_and_batch_changes(monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    monkeypatch.setenv("AURORA_HIP_TRAIN_CE_LOGITS", "1")
    import train_hf_peft_aurora as hf

    rt = hf.DeviceRuntime("aurora")
    model, meta = hf.build_hf_model(
        "qwen3", "tiny", None, "pretrain", "bf16", "sdpa", 16, 32., 0., False, 42, 128,
    )
    model.to(rt.device).train()
    au.patch_hf(model)
    params = list(model.parameters())
    opt = hf._MasterAdamW(params, .0003, .01)
    xs = [hf.make_synthetic_input_ids(2, 128, meta["vocab_size"], i, rt.device) for i in range(4)]
    hf.run_hf_step(model, opt, rt, xs[:1], "bf16", 1., dense_causal=True)
    rt.synchronize()
    captured = hf._CapturedBackward(model, opt, xs[0])
    buffers = [p.grad for p in params]
    for x in xs[1:]:
        # Compare both paths at identical weights. Poison the graph's
        # previous results to catch an additive update or a stale buffer.
        for g in buffers:
            g.fill_(float("nan"))
        loss = captured.replay(x).cpu()
        opt.zero_grad(set_to_none=True)
        ref = model(input_ids=x, labels=x, use_cache=False).loss
        ref.backward()
        torch.testing.assert_close(loss, ref.detach().cpu(), rtol=1e-5, atol=1e-5)
        for p, g in zip(params, buffers):
            torch.testing.assert_close(g.cpu(), p.grad.cpu(), rtol=.01, atol=1e-5)
            p.grad = g
        opt.step(1.)
    assert opt.steps == 4


def test_packed_qkv_training_matches_separate_projections(monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import train_hf_peft_aurora as hf

    model, _ = hf.build_hf_model(
        "qwen3", "tiny", None, "pretrain", "bf16", "sdpa", 16, 32., 0., False, 42, 128,
    )
    attn = model.model.layers[0].self_attn
    packed = hf._PackedQKV(attn)
    attn.to("aurora", dtype=torch.bfloat16)
    packed.to("aurora", dtype=torch.bfloat16)
    before = au.cpu_fallback_count()
    x = torch.randn(2, 128, 256, dtype=torch.bfloat16).to("aurora").requires_grad_()
    angle = torch.randn(2, 128, attn.head_dim)
    tables = tuple(t.bfloat16().to("aurora") for t in (angle.cos(), angle.sin()))
    ref = attn(x, position_embeddings=tables, attention_mask=None)[0]
    out = packed(x, position_embeddings=tables, attention_mask=None)[0]
    g = torch.randn_like(ref)
    inputs = (x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight)
    dx, *dw = torch.autograd.grad(ref, inputs, g)
    gx, gw = torch.autograd.grad(out, (x, packed.weight), g)
    for a, b in ((out, ref), (gx, dx), (gw, torch.cat(dw))):
        # A single dX GEMM rounds once instead of accumulating three BF16 terms.
        cosine = torch.nn.functional.cosine_similarity(
            a.detach().cpu().float().flatten(), b.detach().cpu().float().flatten(), dim=0,
        )
        assert cosine > .999
        torch.testing.assert_close(a.float().norm().cpu(), b.float().norm().cpu(), rtol=.01, atol=1e-6)
    assert au.cpu_fallback_count() == before
