"""Stock PEFT dispatch tests. Only the native parity test requires Aurora."""

import importlib
import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F

peft = pytest.importorskip("peft")


def _config(**kwargs):
    return peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=["0"], init_lora_weights=False, **kwargs
    )


def _model(*, bias=True, **kwargs):
    torch.manual_seed(81)
    model = peft.get_peft_model(nn.Sequential(nn.Linear(32, 16, bias=bias)), _config(**kwargs))
    return model, model.get_base_model()[0]


@pytest.fixture
def cpu_patch(monkeypatch):
    if importlib.util.find_spec("aurora_training") and importlib.util.find_spec("torch_aurora"):
        hf_patch = importlib.import_module("aurora_training.hf_patch")
    else:
        # Exercise the policy on CPU without loading the native extension.
        path = Path(__file__).resolve().parents[2] / "training/aurora_training/hf_patch.py"
        spec = importlib.util.spec_from_file_location("aurora_training.hf_patch", path)
        hf_patch = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, hf_patch)
        spec.loader.exec_module(hf_patch)

    calls = []

    def reference(x, weight, bias, a, b, scale):
        calls.append((a, b, scale))
        return F.linear(x, weight, bias) + F.linear(F.linear(x, a) * scale, b)

    monkeypatch.setattr(torch.ops.aurora, "lora_linear", reference, raising=False)
    monkeypatch.setattr(hf_patch, "_PEFT_DEVICE", "cpu")
    return hf_patch, calls


def _values_and_grads(model, x, dy, amp):
    with torch.amp.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        y = model(x)
    grads = torch.autograd.grad(y, [x, *(p for p in model.parameters() if p.requires_grad)], dy)
    return [t.detach().cpu() for t in (y, *grads)]


@pytest.mark.parametrize("amp", [False, True])
def test_dispatch_gradients_and_restore(cpu_patch, amp):
    hf, calls = cpu_patch
    model, layer = _model()
    layer.base_layer.requires_grad_(True)
    if amp:
        layer.base_layer.bfloat16()
    dtype = torch.bfloat16 if amp else torch.float32
    x = torch.randn(2, 7, 32, dtype=dtype, requires_grad=True)
    dy = torch.randn(2, 7, 16, dtype=dtype)
    expected = _values_and_grads(model, x, dy, amp)
    params = dict(model.named_parameters())
    for _ in range(2):
        assert hf.patch_hf(model)["peft_lora"] == 1
    actual = _values_and_grads(model, x, dy, amp)
    assert len(calls) == 1
    for result, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, ref, atol=0.02 if amp else 1e-6, rtol=0.02 if amp else 1e-5)
    assert hf.unpatch_hf(model)["peft_lora"] == 1
    assert "forward" not in vars(layer)
    assert dict(model.named_parameters()) == params
    assert "peft_lora" not in hf.patch_hf(model, peft_lora=False)
    model(x)
    assert len(calls) == 1


def test_adapter_state_is_live(cpu_patch):
    hf, calls = cpu_patch
    model, layer = _model(bias=False)
    x = torch.randn(3, 32)
    stock = layer.forward
    hf.patch_hf(model)
    model.add_adapter("alt", _config())
    for name in ("alt", "default"):
        model.set_adapter(name)
        layer.set_scale(name, 0.75)
        torch.testing.assert_close(layer(x), stock(x))
        a, b, scale = calls.pop()
        assert a is layer.lora_A[name].weight and b is layer.lora_B[name].weight
        assert scale == layer.scaling[name]

    layer.set_adapter(["default", "alt"])
    torch.testing.assert_close(layer(x), stock(x))
    layer.set_adapter("default")
    names = ["alt", "__base__", "default"]
    torch.testing.assert_close(layer(x, adapter_names=names), stock(x, adapter_names=names))
    before = layer.base_layer(x)
    with model.disable_adapter():
        torch.testing.assert_close(layer(x), before)
    layer.merge()
    torch.testing.assert_close(layer(x), stock(x))
    with model.disable_adapter():
        torch.testing.assert_close(layer(x), before)
    assert not layer.merged and not calls
    torch.testing.assert_close(layer(x), stock(x))
    assert len(calls) == 1


def test_hf_causal_lm_and_partial_adapter(cpu_patch):
    from transformers import LlamaConfig, LlamaForCausalLM

    hf, calls = cpu_patch
    config = LlamaConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=32, use_cache=False,
    )
    model = peft.get_peft_model(
        LlamaForCausalLM(config),
        peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                        task_type="CAUSAL_LM", init_lora_weights=False),
    )
    model.add_adapter("query", peft.LoraConfig(
        r=4, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM",
        init_lora_weights=False,
    ))
    model.set_adapter("query")
    x = torch.tensor([[1, 2, 3, 4]])
    expected = model(x).logits
    assert hf.patch_hf(model)["peft_lora"] == 2
    torch.testing.assert_close(model(x).logits, expected)
    assert len(calls) == 1  # v_proj lacks the selected adapter.
    query = model.get_base_model().model.layers[0].self_attn.q_proj
    query.lora_A["query"] = nn.Linear(32, 4, bias=False)
    model(x)
    assert calls[-1][0] is query.lora_A["query"].weight
    assert hf.unpatch_hf(model.get_base_model())["peft_lora"] == 2


def test_training_dropout_and_eval(cpu_patch):
    hf, calls = cpu_patch
    model, layer = _model(lora_dropout=0.5)
    stock = layer.forward
    hf.patch_hf(model)
    x = torch.randn(4, 32)
    torch.manual_seed(0)
    expected = stock(x)
    torch.manual_seed(0)
    torch.testing.assert_close(layer(x), expected)
    assert not calls
    model.eval()
    torch.testing.assert_close(layer(x), stock(x))
    assert len(calls) == 1


@pytest.mark.parametrize("child", ["base_layer", "lora_A", "lora_B", "lora_dropout"])
def test_late_hooks(cpu_patch, child):
    hf, calls = cpu_patch
    model, layer = _model()
    stock = layer.forward
    hf.patch_hf(model)
    x = torch.randn(4, 32, requires_grad=True)
    mod = getattr(layer, child)
    if child != "base_layer":
        mod = mod["default"]
    with mod.register_forward_hook(lambda m, args, y: y * 2):
        torch.testing.assert_close(layer(x), stock(x))
    seen = []
    with mod.register_full_backward_pre_hook(lambda m, grads: seen.append(m)):
        layer(x).sum().backward()
    assert seen == [mod]
    with nn.modules.module.register_module_forward_pre_hook(lambda m, args: seen.append(m)):
        layer(x)
    assert mod in seen[1:] and not calls
    layer(x)
    assert len(calls) == 1


@pytest.mark.parametrize("case", ["dora", "adapter_bias", "override", "precision", "scale", "cpu"])
def test_unsupported_paths_preserve_peft(cpu_patch, case, monkeypatch):
    hf, calls = cpu_patch
    model, layer = _model(use_dora=case == "dora")
    x = torch.randn(4, 32)
    if case == "adapter_bias":
        layer.lora_B["default"].bias = nn.Parameter(torch.randn(16))
    elif case == "override":
        layer.base_layer.forward = lambda x: x[:, :16] + 3
    elif case == "precision":
        layer.base_layer.bfloat16()
        x = x.bfloat16()
    elif case == "scale":
        layer.scaling["default"] = torch.tensor(0.75, requires_grad=True)
    elif case == "cpu":
        monkeypatch.setattr(hf, "_PEFT_DEVICE", "aurora")
    expected = model(x)
    hf.patch_hf(model)
    result = model(x)
    torch.testing.assert_close(result, expected)
    if case == "scale":
        result.sum().backward()
        assert layer.scaling["default"].grad is not None
    assert not calls


def test_skip_custom_forward_and_missing_operator(cpu_patch, monkeypatch):
    hf, calls = cpu_patch
    model, layer = _model()
    layer.forward = lambda x: x
    assert "peft_lora" not in hf.patch_hf(model)
    hf.unpatch_hf(model)
    x = torch.randn(1, 32)
    assert model(x) is x
    del layer.forward
    monkeypatch.setattr(torch.ops.aurora, "lora_linear", None)
    assert "peft_lora" not in hf.patch_hf(model)
    assert "forward" not in vars(layer) and not calls


@pytest.mark.parametrize("amp", [False, True])
def test_native_peft_parity(monkeypatch, amp):
    au = pytest.importorskip("torch_aurora")
    if not hasattr(au, "is_available") or not au.is_available():
        pytest.skip("Requires the Aurora extension and device")
    if importlib.util.find_spec("aurora_training") is None:
        pytest.skip("requires aurora-training")
    model, layer = _model(bias=not amp)
    if amp:
        layer.base_layer.bfloat16()  # Keep FP32 master adapters.
    else:
        layer.base_layer.requires_grad_(True)
    model.to("aurora")
    dtype = torch.bfloat16 if amp else torch.float32
    x = torch.randn(2, 7, 32, dtype=dtype).to("aurora").requires_grad_()
    dy = torch.randn(2, 7, 16, dtype=dtype).to("aurora")
    expected = _values_and_grads(model, x, dy, amp)
    native = torch.ops.aurora.lora_linear
    hits = []

    def counted(*args):
        hits.append(args[3])
        return native(*args)

    monkeypatch.setattr(torch.ops.aurora, "lora_linear", counted)
    assert au.patch_hf(model)["peft_lora"] == 1
    actual = _values_and_grads(model, x, dy, amp)
    assert len(hits) == 1 and hits[0] is layer.lora_A["default"].weight
    assert au.unpatch_hf(model)["peft_lora"] == 1
    for result, ref in zip(actual, expected, strict=True):
        tol = 0.04 if amp else 1e-4
        torch.testing.assert_close(result, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("arch", ["Llama", "Qwen3"])
def test_checkpoint_replays_patched_decoder(arch):
    """Transformers can wrap forward itself. Count real projection replays."""
    au = pytest.importorskip("torch_aurora")
    if not au.is_available():
        pytest.skip("requires Aurora")
    if importlib.util.find_spec("aurora_training") is None:
        pytest.skip("requires aurora-training")
    hf = pytest.importorskip("transformers")
    config = getattr(hf, arch + "Config")(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, use_cache=False,
    )
    torch.manual_seed(481)
    model = getattr(hf, arch + "ForCausalLM")(config).train().to("aurora")
    ids = torch.arange(16, device="aurora").view(1, 16)
    visits = []
    layer = model.model.layers[0]
    assert au.patch_hf(model)["residual_rms_norm"] == 1
    try:
        def run():
            model.zero_grad(set_to_none=True)
            visits.clear()
            loss = model(input_ids=ids, labels=ids).loss
            assert len(visits) == 1
            loss.backward()
            return loss.detach().cpu(), layer.self_attn.q_proj.weight.grad.cpu()

        with layer.self_attn.q_proj.register_forward_pre_hook(lambda *_: visits.append(1)):
            reference = run()
            assert len(visits) == 1
            if hasattr(model, "activation_checkpointing_enable"):
                model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs={"use_reentrant": False}
                )
            else:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            actual = run()
            assert len(visits) == 2
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
    finally:
        au.unpatch_hf(model)
