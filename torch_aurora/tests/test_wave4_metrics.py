"""Exercise real training updates and count the scalar reads they queue."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def training(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import train_trl_sft_grpo_aurora

    return train_trl_sft_grpo_aurora


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, input_ids, labels=None, use_cache=False):
        if labels is not None:
            return SimpleNamespace(loss=self.weight * labels)
        logits = self.weight * torch.linspace(-1, 1, 11)
        return SimpleNamespace(logits=logits.expand(*input_ids.shape, -1))


def observe(monkeypatch, optimizer):
    events = []
    optimizer.register_step_post_hook(lambda *_: events.append("step"))
    cpu = torch.Tensor.cpu

    def read(tensor, *args, **kwargs):
        if tensor.ndim == 0:
            events.append("read")
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", read)
    return events


@pytest.mark.parametrize("count", [1, 4])
def test_sft_update_order(monkeypatch, training, count):
    model = Policy()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    events = observe(monkeypatch, opt)
    batches = [(None, torch.tensor(float(i + 2))) for i in range(count)]
    loss = training.run_sft_step(model, opt, training.DeviceRuntime("cpu"), batches, "fp32", 1.0)
    assert events == ["read"] * (count - 1) + ["step", "read"]
    assert loss == count + 3
    assert model.weight.item() == pytest.approx(1.5)


@pytest.mark.parametrize("epochs", [1, 4])
def test_grpo_final_metrics(monkeypatch, training, epochs):
    model = Policy()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    args = training.parse_args([
        "--task", "grpo", "--mode", "pretrain", "--steps", "1", "--batch-size", "1",
        "--prompt-len", "2", "--completion-len", "2", "--group-size", "2",
        "--dtype", "fp32", "--grpo-epochs", str(epochs),
    ])
    monkeypatch.setattr(training, "make_optimizer", lambda *a: opt)
    ids = torch.tensor([[4, 5, 6, 7], [4, 5, 8, 10]])
    monkeypatch.setattr(training, "generate_grpo_completions", lambda *a, **kw: ids)
    readings = []
    original = training.grpo_surrogate_loss

    def track(*a):
        loss, kl = original(*a)
        readings.append((loss.detach(), kl))
        return loss, kl

    monkeypatch.setattr(training, "grpo_surrogate_loss", track)
    events = observe(monkeypatch, opt)
    result = training.run_grpo_train(
        model, training.DeviceRuntime("cpu"), args, {"vocab_size": 11, "model_label": "test"}
    )
    # Loss, KL and mean reward are the only host metrics per rollout.
    assert events == ["step"] * epochs + ["read"] * 3
    assert len(readings) == epochs
    assert result["history"][0]["loss"] == readings[-1][0].item()
    assert result["history"][0]["kl"] == readings[-1][1].item()


def test_cached_scores_stay_fixed_until_next_rollout(monkeypatch, training):
    ids = torch.tensor([[4, 5, 6, 7], [4, 5, 8, 10]])
    monkeypatch.setattr(training, "generate_grpo_completions", lambda *a, **kw: ids)
    original = training.grpo_surrogate_loss

    def run(cached):
        model = Policy()
        calls = []
        scores = []

        def count(layer, inputs):
            if layer is model:
                calls.append(torch.is_grad_enabled())

        def track(current, old, *rest):
            assert current.requires_grad and not old.requires_grad
            scores.append((current.detach().clone(), old.clone()))
            return original(current, old, *rest)

        model.register_forward_pre_hook(count)
        monkeypatch.setattr(training, "grpo_surrogate_loss", track)
        args = training.parse_args([
            "--task", "grpo", "--mode", "pretrain", "--steps", "2", "--batch-size", "1",
            "--prompt-len", "2", "--completion-len", "2", "--group-size", "2",
            "--dtype", "fp32", "--grpo-epochs", "3", "--lr", "0.05",
        ])
        args.rollout_cache = cached
        training.run_grpo_train(
            model, training.DeviceRuntime("cpu"), args, {"vocab_size": 11, "model_label": "test"}
        )
        assert calls == (([] if cached else [False]) + [True] * 3) * 2
        assert not torch.equal(scores[0][0], scores[3][0])
        for i, (_, old) in enumerate(scores):
            assert torch.equal(old, scores[i - i % 3][0])
        return model.weight.detach(), model.weight.grad

    for expected, got in zip(run(False), run(True)):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
