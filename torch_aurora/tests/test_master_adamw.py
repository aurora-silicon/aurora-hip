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
