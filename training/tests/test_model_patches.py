"""Regression tests for relocated aurora_training.patch_hf(fp8/ane), unpatch_hf, and helpers."""

from __future__ import annotations

import importlib
import importlib.util
import sys

import pytest
import torch
from torch import nn


def _load_packages():
    if importlib.util.find_spec("torch_aurora") is None:
        pytest.skip("requires torch-aurora")
    if importlib.util.find_spec("aurora_training") is None:
        pytest.skip("requires aurora-training")
    backend = importlib.import_module("torch_aurora")
    training = importlib.import_module("aurora_training")
    return backend, training


class Qwen3MoeExperts(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim)


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.experts = Qwen3MoeExperts(dim)


def _tiny_patch_model(in_features: int, out_features: int, *, with_moe: bool = False) -> nn.Module:
    model = nn.Module()
    model.q_proj = nn.Linear(in_features, out_features)
    model.other = nn.Linear(out_features, out_features)
    if with_moe:
        model.moe = Qwen3MoeSparseMoeBlock(out_features)
    model.q_proj.bias.requires_grad_(False)
    return model


def test_patch_api_aliases():
    backend, training = _load_packages()
    backend_fp8 = importlib.import_module("torch_aurora.fp8")
    backend_ane = importlib.import_module("torch_aurora.ane")

    assert training.patch_hf.__module__ == "aurora_training.hf_patch"
    assert training.unpatch_hf.__module__ == "aurora_training.hf_patch"
    assert backend.patch_hf is training.patch_hf
    assert backend.unpatch_hf is training.unpatch_hf
    assert backend.hf_patch is training.hf_patch

    assert backend_fp8 is not training.fp8
    assert training.convert_model_fp8.__module__ == "aurora_training.fp8"
    assert backend.convert_model_fp8 is training.convert_model_fp8
    assert backend_fp8.convert_model_fp8 is training.fp8.convert_model_fp8
    assert backend_fp8.fp8_lora_state_dict is training.fp8.fp8_lora_state_dict
    assert backend_fp8.DEFAULT_FP8_TARGET_MODULES == training.fp8.DEFAULT_FP8_TARGET_MODULES

    assert backend_ane is not training.ane
    assert training.patch_model_ane.__module__ == "aurora_training.ane"
    assert training.unpatch_model_ane.__module__ == "aurora_training.ane"
    assert backend.patch_model_ane is training.patch_model_ane
    assert backend.unpatch_model_ane is training.unpatch_model_ane
    assert backend_ane.patch_model_ane is training.ane.patch_model_ane
    assert backend_ane.unpatch_model_ane is training.ane.unpatch_model_ane
    assert backend_ane.DEFAULT_ANE_TARGET_MODULES == training.ane.DEFAULT_ANE_TARGET_MODULES


def test_patch_hf_validation_and_missing_backend_modules(monkeypatch):
    _, training = _load_packages()
    model = _tiny_patch_model(128, 16)

    with pytest.raises(ValueError, match="mutually exclusive"):
        training.patch_hf(model, fp8=True, qlora=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        training.patch_hf(model, ane=True, fp8=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        training.patch_hf(model, ane=True, qlora=True)
    with pytest.raises(ValueError, match="Unsupported ane_mode"):
        training.patch_hf(model, ane=True, ane_mode="auto")

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "torch_aurora.fp8", None)
        with pytest.raises(ImportError, match="torch_aurora.fp8"):
            training.patch_hf(model, fp8=True)

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "torch_aurora.ane", None)
        with pytest.raises(ImportError, match="torch_aurora.ane"):
            training.patch_hf(model, ane=True)

    noop = training.unpatch_hf(model)
    assert "fp8" not in noop and "ane" not in noop
    assert noop["rms_norm"] == 0 and noop["qlora"] == 0 and not noop["rope"]


@pytest.mark.parametrize("mode", ["lora", "pretrain"])
def test_patch_hf_fp8_roundtrip_and_repatch(monkeypatch, mode):
    backend, training = _load_packages()
    if not backend.is_available():
        pytest.skip("requires Aurora HIP")

    backend_fp8 = importlib.import_module("torch_aurora.fp8")
    real_convert = training.fp8.convert_model_fp8
    convert_calls = 0

    def tracked_convert(*args, **kwargs):
        nonlocal convert_calls
        convert_calls += 1
        return real_convert(*args, **kwargs)

    monkeypatch.setattr(training.fp8, "convert_model_fp8", tracked_convert)

    torch.manual_seed(703)
    model = _tiny_patch_model(128, 16).to("aurora")
    model.eval()
    model.other.train()
    orig_flags = {name: p.requires_grad for name, p in model.named_parameters()}

    patch_kwargs = dict(
        rms_norm=False,
        rope=False,
        swiglu=False,
        chunked_ce=False,
        moe=False,
        fp8=True,
        fp8_mode=mode,
        fp8_r=4,
        fp8_alpha=8.0,
        fp8_block_size=128,
    )
    summary = training.patch_hf(model, **patch_kwargs)
    assert convert_calls == 1
    assert summary["fp8"] == 1
    assert isinstance(model.q_proj, backend_fp8.FP8Linear)
    assert type(model.other) is nn.Linear
    assert not model.q_proj.training
    assert model.other.training
    assert model.other.weight.requires_grad == (mode == "pretrain")
    lora_keys = set(training.fp8.fp8_lora_state_dict(model))
    assert lora_keys == ({"q_proj.lora_A", "q_proj.lora_B"} if mode == "lora" else set())

    x = torch.randn(4, 128).to("aurora")
    with torch.no_grad():
        out = model.q_proj(x)
    assert out.shape == (4, 16)
    assert torch.isfinite(out.cpu()).all()

    if mode == "lora":
        with torch.no_grad():
            model.q_proj.lora_B.fill_(0.125)
    expected = model.q_proj.to_linear()

    # Unpatch via the torch_aurora alias to verify shared patch records.
    unpatched = backend.unpatch_hf(model)
    assert unpatched["fp8"] == 1
    assert type(model.q_proj) is nn.Linear
    assert not model.q_proj.training
    assert model.other.training
    assert {name: p.requires_grad for name, p in model.named_parameters()} == orig_flags
    torch.testing.assert_close(model.q_proj.weight.cpu(), expected.weight.cpu())
    torch.testing.assert_close(model.q_proj.bias.cpu(), expected.bias.cpu())
    assert "fp8" not in training.unpatch_hf(model)

    # Idempotent re-patch across alias and canonical APIs.
    assert backend.patch_hf(model, **patch_kwargs)["fp8"] == 1
    assert training.patch_hf(model, **patch_kwargs)["fp8"] == 1
    assert convert_calls == 3
    assert isinstance(model.q_proj, backend_fp8.FP8Linear)
    assert training.unpatch_hf(model)["fp8"] == 1
    assert type(model.q_proj) is nn.Linear
    assert not model.q_proj.training
    assert model.other.training
    assert {name: p.requires_grad for name, p in model.named_parameters()} == orig_flags


@pytest.mark.parametrize("mode", ["inference", "lora"])
def test_patch_hf_ane_roundtrip_and_repatch(monkeypatch, mode):
    backend, training = _load_packages()
    backend_ane = importlib.import_module("torch_aurora.ane")
    real_patch = training.ane.patch_model_ane
    real_unpatch = training.ane.unpatch_model_ane
    patch_calls = 0
    unpatch_calls = 0

    def tracked_patch(*args, **kwargs):
        nonlocal patch_calls
        patch_calls += 1
        return real_patch(*args, **kwargs)

    def tracked_unpatch(*args, **kwargs):
        nonlocal unpatch_calls
        unpatch_calls += 1
        return real_unpatch(*args, **kwargs)

    monkeypatch.setattr(training.ane, "patch_model_ane", tracked_patch)
    monkeypatch.setattr(training.ane, "unpatch_model_ane", tracked_unpatch)

    device = "aurora" if backend.is_available() else "cpu"
    torch.manual_seed(709)
    model = _tiny_patch_model(32, 32, with_moe=True).to(device)
    model.eval()
    model.other.train()
    orig_flags = {name: p.requires_grad for name, p in model.named_parameters()}

    patch_kwargs = dict(
        rms_norm=False,
        rope=False,
        swiglu=False,
        chunked_ce=False,
        moe=False,
        ane=True,
        ane_mode=mode,
        ane_lora_r=4,
        ane_lora_alpha=8.0,
        ane_shared_surfaces=True,
    )
    summary = training.patch_hf(model, **patch_kwargs)
    expected_cls = backend_ane.AneFrozenLoraLinear if mode == "lora" else backend_ane.AneLinear
    assert patch_calls == 1
    assert unpatch_calls == 0
    assert summary["ane"] == 1
    assert isinstance(model.q_proj, expected_cls)
    assert type(model.other) is nn.Linear
    assert type(model.moe.experts.gate_proj) is nn.Linear
    assert not model.q_proj.training
    assert model.other.training

    x = torch.randn(4, 32).to(device)
    with torch.no_grad():
        out = model.q_proj(x)
    assert out.shape == (4, 32)
    assert torch.isfinite(out.cpu()).all()

    if mode == "lora":
        with torch.no_grad():
            model.q_proj.lora_B.fill_(0.125)
        expected = model.q_proj.merge_to_linear()
    else:
        expected = model.q_proj.to_linear()

    # Unpatch via the torch_aurora alias and confirm relocated unpatch_model_ane lookup.
    unpatched = backend.unpatch_hf(model)
    assert unpatch_calls == 1
    assert unpatched["ane"] == 1
    assert type(model.q_proj) is nn.Linear
    assert not model.q_proj.training
    assert model.other.training
    assert {name: p.requires_grad for name, p in model.named_parameters()} == orig_flags
    torch.testing.assert_close(model.q_proj.weight.cpu(), expected.weight.cpu())
    torch.testing.assert_close(model.q_proj.bias.cpu(), expected.bias.cpu())
    assert "ane" not in training.unpatch_hf(model)

    # Idempotent re-patch triggers implicit unpatch_hf -> aurora_training.ane.unpatch_model_ane.
    assert backend.patch_hf(model, **patch_kwargs)["ane"] == 1
    assert training.patch_hf(model, **patch_kwargs)["ane"] == 1
    assert patch_calls == 3
    assert unpatch_calls == 2
    assert isinstance(model.q_proj, expected_cls)
    assert training.unpatch_hf(model)["ane"] == 1
    assert unpatch_calls == 3
    assert type(model.q_proj) is nn.Linear
    assert not model.q_proj.training
    assert model.other.training
    assert {name: p.requires_grad for name, p in model.named_parameters()} == orig_flags


def test_direct_relocated_fp8_and_ane_helpers():
    backend, training = _load_packages()
    backend_fp8 = importlib.import_module("torch_aurora.fp8")
    backend_ane = importlib.import_module("torch_aurora.ane")

    # Direct FP8 model conversion and LoRA state-dict extraction on CPU.
    fp8_model = _tiny_patch_model(128, 16)
    training.convert_model_fp8(
        fp8_model, mode="lora", r=4, lora_alpha=8.0, block_size=128,
        compute_dtype=torch.float32, device="cpu", release_temp_cache=False,
    )
    assert isinstance(fp8_model.q_proj, backend_fp8.FP8Linear)
    assert type(fp8_model.other) is nn.Linear
    assert set(backend_fp8.fp8_lora_state_dict(fp8_model)) == {"q_proj.lora_A", "q_proj.lora_B"}

    # Direct ANE model patch/unpatch with auto mode, exclude predicate, and validation.
    ane_model = _tiny_patch_model(32, 32)
    ane_model.k_proj = nn.Linear(32, 32)
    ane_model.v_proj = nn.Linear(32, 32)
    ane_model.q_proj.train()
    ane_model.k_proj.eval()
    summary, restores = training.patch_model_ane(
        ane_model,
        mode="auto",
        lora_r=4,
        shared_surfaces=False,
        exclude_predicate=lambda _parent, name, _mod: name == "v_proj",
    )
    assert summary["replaced"] == 2
    assert isinstance(ane_model.q_proj, backend_ane.AneFrozenLoraLinear)
    assert isinstance(ane_model.k_proj, backend_ane.AneLinear)
    assert type(ane_model.v_proj) is nn.Linear
    assert backend.unpatch_model_ane(restores) == 2
    assert type(ane_model.q_proj) is nn.Linear and type(ane_model.k_proj) is nn.Linear

    with pytest.raises(ValueError, match="Unsupported ANE patch mode"):
        training.patch_model_ane(ane_model, mode="invalid")
    with pytest.raises(ValueError, match="LoRA rank"):
        training.patch_model_ane(ane_model, mode="lora", lora_r=0)
