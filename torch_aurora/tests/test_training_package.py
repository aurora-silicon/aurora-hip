"""Exercise real device registration in fresh interpreters for each import order."""

import importlib
import importlib.metadata
import importlib.util
import os
import pickle
import subprocess
import sys
from unittest.mock import patch

import pytest


def _check_imports(first, standalone, enabled):
    if standalone:
        # Block just the optional package before torch can autoload the backend.
        sys.modules["aurora_training"] = None
    importlib.import_module(first)
    import torch

    if first == "torch" and os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "1":
        assert "torch_aurora" in sys.modules
    import torch_aurora as backend
    from torch.optim import adam

    assert torch.aurora is backend
    assert "transformers" not in sys.modules
    backend.strict_mode(True)
    x = torch.arange(8, dtype=torch.float32).to("aurora").requires_grad_()
    x.square().sum().backward()
    torch.testing.assert_close(x.grad.cpu(), 2 * torch.arange(8, dtype=torch.float32))
    assert backend.cpu_fallback_count() == 0

    active = enabled and not standalone and hasattr(torch.ops.torch_aurora, "_can_swiglu_down")
    assert hasattr(backend, "_training") == active
    assert getattr(torch.nn.Module.to, "_aurora_training", False) == active
    assert getattr(adam.adam, "_aurora_training", False) == active

    if standalone:
        with pytest.raises(AttributeError, match="install|Install"):
            backend.patch_hf
        return

    # Checking before the explicit import catches lost plugin discovery.
    assert "aurora_training" in sys.modules
    import aurora_training as training

    for name in ("patch_hf", "unpatch_hf", "modernbert_attention", "QloraLinear", "AdamW8bit"):
        assert getattr(backend, name) is getattr(training, name)
    for name in ("hf_patch", "modernbert", "optim", "qlora"):
        assert importlib.import_module(f"torch_aurora.{name}") is importlib.import_module(
            f"aurora_training.{name}"
        )

    for name in ("ane", "fp8"):
        native = importlib.import_module(f"torch_aurora.{name}")
        policy = importlib.import_module(f"aurora_training.{name}")
        assert native is not policy
        for attr in policy.__all__:
            assert attr in native.__all__
            assert getattr(native, attr) is getattr(policy, attr)

    # Protocol 0 GLOBAL references produced by the combined package.
    for module, name in (("hf_patch", "patch_hf"), ("optim", "AdamW8bit"),
                         ("qlora", "QloraLinear"), ("modernbert", "modernbert_attention")):
        legacy = f"ctorch_aurora.{module}\n{name}\n.".encode()
        assert pickle.loads(legacy) is getattr(training, name)

    # Calling the entry point again must not add wrappers or import hooks.
    before = torch.nn.Module.to, torch.nn.Module.aurora, adam.adam, list(sys.meta_path)
    backend._autoload()
    assert before == (torch.nn.Module.to, torch.nn.Module.aurora, adam.adam, sys.meta_path)
    if active:
        p = torch.nn.Parameter(torch.ones(16, device="aurora"))
        p.grad = torch.ones_like(p)
        with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
            torch.optim.AdamW([p]).step()
            assert fused.call_count == 1


@pytest.mark.parametrize("first,mode", [
    ("torch", "autoload"),
    ("torch_aurora", "autoload"),
    ("aurora_training", "autoload"),
    ("aurora_training", "explicit"),
    ("torch", "optout"),
    ("torch_aurora", "standalone"),
])
def test_training_package(first, mode):
    backend = pytest.importorskip("torch_aurora")
    if not backend.is_available():
        pytest.skip("requires Aurora HIP")
    if mode != "standalone" and not importlib.util.find_spec("aurora_training"):
        pytest.skip("requires the training package")
    entry = any(ep.value == "torch_aurora:_autoload"
                for ep in importlib.metadata.entry_points(group="torch.backends"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path),
               TORCH_DEVICE_BACKEND_AUTOLOAD="1" if entry and mode != "explicit" else "0",
               TORCH_AURORA_AUTO_TRAINING="0" if mode == "optout" else "1")
    subprocess.run([sys.executable, __file__, first, mode], check=True, env=env, timeout=120)


if __name__ == "__main__":
    _check_imports(sys.argv[1], sys.argv[2] == "standalone", sys.argv[2] != "optout")
