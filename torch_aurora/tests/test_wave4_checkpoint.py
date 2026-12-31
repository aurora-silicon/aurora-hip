"""Count real decoder replays and compare gradients with saved activations."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

# Register PrivateUse1 before the first CPU backward initializes autograd.
try:
    import torch_aurora as au
except ImportError:
    au = None


@pytest.fixture
def native(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import train_llm_aurora

    return train_llm_aurora


@pytest.mark.parametrize("stride", [0, -1])
def test_invalid_checkpoint_stride(native, stride):
    with pytest.raises(ValueError, match="must be positive"):
        native.AuroraLLM(native.PRESETS["tiny"], checkpoint_every=stride)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("mode", ["pretrain", "lora"])
def test_layer_replays(native, fused, mode):
    device = "cpu"
    if fused:
        if not hasattr(au, "fused_residual_rms_norm") or not au.is_available():
            pytest.skip("requires the Aurora training library")
        device = "aurora"
    cfg = replace(native.PRESETS["tiny"], n_layers=4)
    ids = torch.arange(64).view(1, -1).to(device)

    def run(stride=None, full=False, training=True):
        model = native.build_model(
            cfg, mode, "fp32", 4, 8.0, 0.0, True, full, 42, checkpoint_every=stride
        ).to(device).train(training)
        if fused:
            model.set_fused_ops(
                native.FusedRopeAdapter(au.fused_rope), au.fused_swiglu, au.fused_residual_rms_norm
            )
        hits = []
        for i, layer in enumerate(model.layers):
            layer.attn.q_proj.register_forward_pre_hook(lambda _, args, i=i: hits.append(i))
        output = model.forward_hidden(ids)
        output.float().mean().backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert grads
        print("replay", device, mode, stride, full, training, hits)
        return hits, output.detach().cpu(), torch.cat([g.flatten() for g in grads]).cpu()

    forward = [0, 1, 2, 3]
    hits, ref, grad = run()
    assert hits == forward
    for stride, full, training, expected in [
        (None, True, True, [3, 2, 1, 0]),
        (1, False, True, [3, 2, 1, 0]),
        (2, False, True, [2, 0]),
        (3, True, True, [3, 0]),
        (5, False, True, [0]),
        (2, False, False, []),
    ]:
        hits, got, actual = run(stride, full, training)
        assert hits == forward + expected
        torch.testing.assert_close(got, ref)
        torch.testing.assert_close(actual, grad, rtol=1e-4, atol=1e-6)
