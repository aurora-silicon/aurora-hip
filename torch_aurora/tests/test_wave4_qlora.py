"""Check update ordering and accumulation in the QLoRA example."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("count,clip", [(1, 0.0), (4, 1.0)])
def test_update_precedes_last_loss_read(monkeypatch, count, clip):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import train_70b_qlora_aurora as qlora

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, input_ids, labels, use_cache):
            return SimpleNamespace(loss=self.weight * input_ids)

    model = Model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    events = []
    optimizer.register_step_post_hook(lambda *_: events.append("step"))
    cpu = torch.Tensor.cpu

    def read(tensor, *args, **kwargs):
        events.append("read")
        return cpu(tensor, *args, **kwargs)

    batches = [torch.tensor(float(i + 2)) for i in range(count)]
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", read)
        loss = qlora.run_qlora_step(
            model, optimizer, qlora.DeviceRuntime("cpu"), batches, "fp32", clip
        )
    assert events == ["read"] * (count - 1) + ["step", "read"]
    mean = (count + 3) / 2
    assert loss == 2 * mean
    assert model.weight.item() == pytest.approx(2 - 0.5 * (clip or mean))
