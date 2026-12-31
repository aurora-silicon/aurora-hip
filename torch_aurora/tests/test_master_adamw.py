"""Check the benchmark's BF16 update against separate FP32 AdamW and weight casts."""

from pathlib import Path

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(
    not au.is_available() or not hasattr(torch.ops.torch_aurora, "_master_adamw_"),
    reason="requires Aurora training support",
)


@pytest.mark.parametrize("clip", [0.0, 1.0])
def test_master_update(monkeypatch, clip):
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
    for step in range(1, 5):
        for x, y in zip(params, refs):
            g = torch.randn(y.shape, generator=rng).bfloat16()
            x.grad = g.to("aurora")
            y.grad = g.float()
        if clip:
            torch.nn.utils.clip_grad_norm_(refs, clip)
        opt.step(clip)
        cpu.step()
        assert opt.steps == step
        for i, (x, y) in enumerate(zip(params, refs)):
            assert torch.equal(x.detach().cpu(), opt.masters[i].cpu().bfloat16())
            for a, b in [(opt.masters[i], y), (opt.first[i], cpu.state[y]["exp_avg"]),
                         (opt.second[i], cpu.state[y]["exp_avg_sq"])]:
                torch.testing.assert_close(a.cpu(), b.detach(), rtol=2e-5, atol=1e-6)
    assert au.cpu_fallback_count() == before
    opt.zero_grad(set_to_none=True)
    with pytest.raises(ValueError, match="gradient"):
        opt.step(clip)
    assert opt.steps == 4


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
