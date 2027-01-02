"""CPU checks for the HF example's policy and real training data contract."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import pytest
import torch


@pytest.fixture
def hf(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import train_hf_peft_aurora
    return train_hf_peft_aurora


@pytest.mark.parametrize("flags", [
    ["--no-auto-fast-path"], ["--check-parity"], ["--grad-accum", "2"],
    ["--grad-checkpoint"], ["--device", "cpu"], ["--dtype", "fp32"],
    ["--warmup", "1"], ["--mode", "lora"], ["--master-adamw"],
    ["--graph"], ["--dense-causal"], ["--steps", str(2**24)],
])
def test_manual_and_ineligible_modes_skip_probe(hf, flags):
    args = hf.parse_args(["--mode", "pretrain", *flags])
    assert not hf._can_auto_train(args, None, None, None)


def test_reject_non_dense_attention(hf):
    cfg = SimpleNamespace(model_type="qwen3", _attn_implementation="sdpa",
                          layer_types=["full_attention"], num_hidden_layers=1,
                          attention_dropout=0., attention_bias=False, hidden_act="silu")
    model = SimpleNamespace(config=cfg)
    args = hf.parse_args([])
    assert hf._dense_qwen3(model, args)
    for name, bad in (("layer_types", ["sliding_attention"]), ("attention_bias", True),
                      ("attention_dropout", .1), ("model_type", "llama"),
                      ("_attn_implementation", "eager"), ("hidden_act", "gelu")):
        saved = getattr(cfg, name)
        setattr(cfg, name, bad)
        assert not hf._dense_qwen3(model, args)
        setattr(cfg, name, saved)


def test_cache_budget_and_overrides(hf, monkeypatch):
    for key in ("AURORA_HIP_TRAIN_CE_LOGITS", "AURORA_HIP_HEAD_WIDE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AURORA_HIP_TRAIN_CE_WIDE", "0")
    stats = SimpleNamespace(total_params=1_000_000_000)
    runtime = SimpleNamespace(ta_mod=SimpleNamespace(mem_get_info=lambda: (free, 100 << 30)))
    for free in [1 << 30, 90 << 30]:
        with pytest.raises(RuntimeError, match="capture"):
            with hf._training_settings(True, {"head_dim": 64}, runtime, stats):
                assert os.getenv("AURORA_HIP_TRAIN_CE_WIDE") == "0"
                assert os.getenv("AURORA_HIP_HEAD_WIDE") == "1"
                assert os.getenv("AURORA_HIP_TRAIN_CE_LOGITS") == ("1" if free > 2 << 30 else None)
                raise RuntimeError("capture")
        assert "AURORA_HIP_HEAD_WIDE" not in os.environ
        assert "AURORA_HIP_TRAIN_CE_LOGITS" not in os.environ


@pytest.mark.parametrize("rows", [[[0, -1]], [[0, 4]], [[0., 1.]], [[0]], [1, 2], []])
def test_token_bounds(hf, tmp_path, rows):
    path = tmp_path / "rows.npy"
    np.save(path, rows)
    with pytest.raises(ValueError):
        hf._token_rows(path, {"seq_len": 2, "vocab_size": 4}, "cpu")


def test_real_rows_and_wall_time(hf, tmp_path):
    pytest.importorskip("transformers")
    train, valid, output = [tmp_path / f for f in ("train.npy", "valid.npy", "out.json")]
    np.save(train, np.arange(8 * 5, dtype=np.int32).reshape(5, 8))
    np.save(valid, np.arange(40, 48, dtype=np.int32).reshape(1, 8))
    args = ["--device", "cpu", "--dtype", "fp32", "--mode", "pretrain",
            "--train-tokens", str(train), "--validation-tokens", str(valid),
            "--seq-len", "8", "--batch-size", "1", "--warmup", "1", "--steps", "4",
            "--validate-every", "1", "--json", str(output)]
    assert hf.main([*args, "--seconds", "0.000001"]) == 0
    data = json.loads(output.read_text())
    assert not data["auto_fast_path"]
    result = data["benchmark"]
    assert result["steps"] == 1 and result["input"] == "tokens"
    assert [x["updates"] for x in result["validation"]] == [0, 2]
    with pytest.raises(ValueError, match="including warmup"):
        hf.main([*args, "--steps", "5"])


def test_checkpoint_selection_and_update_counts(hf, tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen3Config(
        vocab_size=128, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
        head_dim=64, num_hidden_layers=1, intermediate_size=256,
        tie_word_embeddings=True, use_cache=False,
    )
    checkpoint = tmp_path / "model"
    transformers.Qwen3ForCausalLM(cfg).save_pretrained(checkpoint)
    # Use the real checkpoint loader and CPU training for the data contract.
    train, valid, result = [tmp_path / f for f in ("rows.npy", "eval.npy", "metrics.json")]
    np.save(train, np.arange(64, dtype=np.int32).reshape(8, 8))
    np.save(valid, np.arange(64, 80, dtype=np.int32).reshape(2, 8))
    seen = []
    step = hf.run_hf_step

    def observed(model, optimizer, runtime, batches, *args):
        assert model.training
        assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
        seen.extend(batch.tolist() for batch in batches)
        return step(model, optimizer, runtime, batches, *args)

    monkeypatch.setattr(hf, "run_hf_step", observed)
    hf.main(["--device", "cpu", "--mode", "pretrain", "--model", str(checkpoint),
             "--dtype", "fp32", "--train-tokens", str(train), "--validation-tokens", str(valid),
             "--seq-len", "8", "--batch-size", "1", "--grad-accum", "2",
             "--validate-every", "2", "--warmup", "1", "--steps", "3", "--json", str(result)])
    assert seen == np.load(train).reshape(8, 1, 8).tolist()
    metrics = json.loads(result.read_text())["benchmark"]
    assert [x["updates"] for x in metrics["validation"]] == [0, 3, 4]
    assert metrics["tokens_per_sec"] == pytest.approx(48 / metrics["training_seconds"])


def test_automatic_graph_on_eligible_gpu(hf, tmp_path):
    pytest.importorskip("transformers")
    au = pytest.importorskip("torch_aurora")
    if not hasattr(au, "is_available") or not au.is_available():
        pytest.skip("requires an Aurora device")
    if not hasattr(torch.ops.torch_aurora, "_swiglu_down_backward"):
        pytest.skip("requires Aurora training support")
    x = torch.zeros((256, 256), dtype=torch.bfloat16, device="aurora")
    fused = torch.ops.torch_aurora._swiglu_down_backward(x, x, x, x)[2]
    fused = fused and importlib.util.find_spec("aurora_training") is not None
    output = tmp_path / "metrics.json"
    hf.main(["--mode", "pretrain", "--size", "tiny", "--fresh-batches", "--strict",
             "--warmup", "2", "--steps", "3", "--json", str(output)])
    result = json.loads(output.read_text())
    assert result["auto_fast_path"] == fused
    for field in ("graph", "graph_step", "packed_qkv", "master_adamw", "fused_swiglu_down"):
        assert result["benchmark"][field] == fused
