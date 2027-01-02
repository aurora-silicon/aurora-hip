"""GRPO suffix selection must preserve the causal shift and policy gradients."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.fixture
def grpo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import train_trl_sft_grpo_aurora

    return train_trl_sft_grpo_aurora


class FullHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(37, 8)
        self.head = nn.Linear(8, 37, bias=False)

    def forward(self, input_ids, labels=None, use_cache=False, **kwargs):
        assert not kwargs
        return SimpleNamespace(logits=self.head(self.embed(input_ids)))


class SuffixHead(FullHead):
    def forward(self, input_ids, labels=None, use_cache=False, logits_to_keep=0):
        return SimpleNamespace(logits=self.head(self.embed(input_ids)[:, -logits_to_keep:]))


@pytest.mark.parametrize("suffix", [False, True])
@pytest.mark.parametrize("prompt,completion", [(1, 1), (7, 3)])
def test_completion_scores(grpo, suffix, prompt, completion):
    torch.manual_seed(709)
    model = SuffixHead() if suffix else FullHead()
    ids = torch.randint(37, (2, prompt + completion))
    lengths = []
    model.head.register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
    scores = grpo.compute_per_token_logps(model, ids, prompt, grpo.DeviceRuntime("cpu"), "fp32")
    assert lengths == [completion + 1 if suffix else ids.shape[1]]
    full = model(input_ids=ids).logits
    expected = F.log_softmax(full[:, prompt - 1:-1], dim=-1).gather(
        -1, ids[:, prompt:, None]
    ).squeeze(-1)
    torch.testing.assert_close(scores, expected)
    params = tuple(model.parameters())
    for got, ref in zip(torch.autograd.grad(scores.sum(), params),
                        torch.autograd.grad(expected.sum(), params)):
        torch.testing.assert_close(got, ref)


@pytest.mark.parametrize("cache", [False, True])
def test_peft_rollout(grpo, cache):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    torch.manual_seed(19)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=37, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
    ))
    if not grpo._logits_kwargs(model, 1):
        pytest.skip("Transformers version lacks logits_to_keep")
    wrapped = peft.get_peft_model(model, peft.LoraConfig(
        r=4, target_modules=["q_proj"], task_type="CAUSAL_LM"
    )).eval()
    lengths = []
    model.lm_head.register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
    ids = torch.randint(4, 37, (2, 7))
    inputs = []
    model.model.embed_tokens.register_forward_pre_hook(lambda _, args: inputs.append(args[0].shape[1]))
    for _ in range(2):
        got = grpo.generate_grpo_completions(
            wrapped, ids, 2, 3, 0.0, grpo.DeviceRuntime("cpu"), "fp32", rollout_cache=cache
        )
    assert lengths == [1] * 6
    assert inputs == ([7, 1, 1] if cache else [7, 8, 9]) * 2
    ref = ids.repeat_interleave(2, dim=0)
    for _ in range(3):
        logits = wrapped(input_ids=ref, use_cache=False).logits
        ref = torch.cat([ref, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(got, ref)


def test_legacy_cache(grpo):
    class Legacy(FullHead):
        def forward(self, input_ids, labels=None, use_cache=False, past_key_values=None):
            assert use_cache
            if past_key_values is not None:
                assert input_ids.shape[1] == 1
                input_ids = torch.cat([past_key_values, input_ids], dim=1)
            lengths.append(input_ids.shape[1])
            result = super().forward(input_ids)
            result.past_key_values = input_ids
            return result

    ids = torch.tensor([[2, 3, 4]])
    lengths = []
    rt = grpo.DeviceRuntime("cpu")
    grpo.generate_grpo_completions(Legacy(), ids, 1, 3, 0.0, rt, "fp32", rollout_cache=True)
    assert lengths == [3, 4, 5]
    lengths.clear()
    policy = Legacy()
    grouped = grpo.generate_grpo_completions(policy, ids, 3, 3, 0.0, rt, "fp32", rollout_cache=True)
    assert lengths == [3, 3, 4, 5]
    assert torch.equal(grouped, grouped[:1].expand(3, -1))
    with pytest.raises(RuntimeError, match="KV cache"):
        grpo.generate_grpo_completions(FullHead(), ids, 1, 3, 0.0, rt, "fp32", rollout_cache=True)


@pytest.mark.parametrize("mode", ["pretrain", "lora"])
def test_grpo_reference_before_hf_patch(grpo, mode):
    au = pytest.importorskip("torch_aurora")
    if not au.is_available():
        pytest.skip("requires Aurora HIP")
    if importlib.util.find_spec("aurora_training") is None:
        pytest.skip("requires aurora-training")
    pytest.importorskip("transformers")
    if mode == "lora":
        pytest.importorskip("peft")
    args = grpo.parse_args(["--task", "grpo", "--mode", mode, "--size", "tiny", "--patch-hf"])
    rt = grpo.DeviceRuntime("aurora")
    model, _ = grpo.build_hf_model(
        "qwen3", "tiny", None, mode, "bf16", 16, 32.0, 0.0, False, 42, None
    )
    model.to(rt.device)
    ref, patch = grpo._prepare_grpo_policy(model, rt, args)
    assert patch["rms_norm"] > 0
    if mode == "lora":
        assert ref is None
        return
    assert not ref.training
    ids = torch.tensor([[4, 5, 6]], device=rt.device)
    with torch.no_grad():
        before = ref(input_ids=ids, use_cache=False).logits.detach().cpu()
        model.get_output_embeddings().weight.zero_()
        after = ref(input_ids=ids, use_cache=False).logits.detach().cpu()
        policy = model(input_ids=ids, use_cache=False).logits.detach().cpu()
    assert torch.count_nonzero(before) > 0
    torch.testing.assert_close(after, before)
    assert torch.count_nonzero(policy) == 0


@pytest.mark.parametrize("completion", [1, 4])
def test_group_rollout_shares_prompt_but_samples_independently(grpo, completion):
    class Cache:
        def __init__(self, tokens):
            self.tokens = tokens

        def batch_repeat_interleave(self, repeats):
            self.tokens = self.tokens.repeat_interleave(repeats, dim=0)

    class Policy(FullHead):
        def forward(self, input_ids, labels=None, use_cache=False, cache=None):
            shapes.append(tuple(input_ids.shape))
            ids = input_ids if cache is None else torch.cat([cache.tokens, input_ids], dim=1)
            out = super().forward(ids)
            # Make each prediction depend on the prompt and the sampled prefix.
            out.logits = out.logits.cumsum(dim=1)
            out.cache = Cache(ids)
            return out

    torch.manual_seed(17)
    model = Policy()
    ids = torch.tensor([[4, 7, 1], [2, 1, 9]])
    rt = grpo.DeviceRuntime("cpu")
    shapes = []
    torch.manual_seed(559)
    expected = grpo.generate_grpo_completions(model, ids, 4, completion, 1.0, rt, "fp32")
    shapes.clear()
    torch.manual_seed(559)
    got = grpo.generate_grpo_completions(
        model, ids, 4, completion, 1.0, rt, "fp32", rollout_cache=True
    )
    assert shapes == [(2, 3)] + [(8, 1)] * (completion - 1)
    assert torch.equal(got, expected)
    assert got[:4, 3].unique().numel() > 1


def test_autocast_is_scoped_to_one_rollout(grpo, monkeypatch):
    rt = grpo.DeviceRuntime("cpu")
    model = FullHead()
    ids = torch.tensor([[2, 7]])
    scopes = []
    autocast = rt.autocast_context

    def track(dtype):
        scopes.append(dtype)
        return autocast(dtype)

    monkeypatch.setattr(rt, "autocast_context", track)
    # Changing the winning token between calls catches stale cached weights.
    with torch.no_grad():
        model.embed.weight.fill_(1)
        for token in [3, 5]:
            model.head.weight.zero_()
            model.head.weight[token].fill_(1)
            out = grpo.generate_grpo_completions(model, ids, 1, 4, 0.0, rt, "bf16")
            assert torch.equal(out[:, 2:], torch.full((1, 4), token))
    assert scopes == ["bf16", "bf16"]


@pytest.mark.parametrize("arch", ["qwen3", "llama"])
def test_checkpointed_rollout_restores_training(grpo, arch):
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    args = grpo.parse_args([
        "--task", "grpo", "--arch", arch, "--size", "tiny", "--device", "cpu",
        "--grad-checkpoint", "--rollout-cache", "--dtype", "fp32", "--steps", "1",
        "--prompt-len", "3", "--completion-len", "3", "--group-size", "2",
        "--batch-size", "1", "--grpo-epochs", "1", "--lr", "0.0001",
    ])
    model, meta = grpo.build_hf_model(
        arch, "tiny", None, "lora", "fp32", 4, 8.0, 0.0, True, 42, None
    )
    seen = []
    model.register_forward_pre_hook(
        lambda m, a, kw: seen.append((kw.get("use_cache"), m.training, torch.is_grad_enabled())),
        with_kwargs=True,
    )
    grpo.run_grpo_train(model, grpo.DeviceRuntime("cpu"), args, meta)
    assert seen[:3] == [(True, False, False)] * 3
    assert (False, True, True) in seen
    assert model.training and model.is_gradient_checkpointing


@pytest.mark.parametrize("kind", ["module", "attention"])
def test_cached_policy_rejects_dropout(grpo, kind):
    args = grpo.parse_args(["--task", "grpo", "--mode", "lora", "--rollout-cache"])
    model = FullHead()
    if kind == "module":
        model.dropout = nn.Dropout(0.1)
    else:
        model.config = SimpleNamespace(attention_dropout=0.1)
    with pytest.raises(ValueError, match="dropout"):
        grpo._prepare_grpo_policy(model, grpo.DeviceRuntime("cpu"), args)
    args.rollout_cache = False
    grpo._prepare_grpo_policy(model, grpo.DeviceRuntime("cpu"), args)


def test_cache_error_restores_mixed_modes(grpo):
    model = FullHead()
    model.head.eval()
    states = [module.training for module in model.modules()]
    with pytest.raises(RuntimeError, match="KV cache"):
        grpo.generate_grpo_completions(
            model, torch.tensor([[4, 7]]), 2, 3, 0.0, grpo.DeviceRuntime("cpu"), "fp32",
            rollout_cache=True, checkpointed=True,
        )
    assert [module.training for module in model.modules()] == states


@pytest.mark.parametrize("arch", ["Llama", "Qwen3"])
@pytest.mark.parametrize("completion", [1, 4])
@pytest.mark.parametrize("packed", [False, True])
def test_grouped_scores_and_prompt_gradients(grpo, arch, completion, packed, monkeypatch):
    monkeypatch.setenv("AURORA_HIP_GRPO_PACKED", "1" if packed else "0")
    hf = pytest.importorskip("transformers")
    torch.manual_seed(107)
    config = getattr(hf, arch + "Config")(
        vocab_size=37, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    model = getattr(hf, arch + "ForCausalLM")(config).train()
    runtime = grpo.DeviceRuntime("cpu")
    # Distinct prompts, divergent branches, and nonuniform weights exercise
    # the sum of gradients through the shared prefix K/V at each layer.
    prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])
    tails = torch.randint(7, 37, (6, completion))
    ids = torch.cat((prompts.repeat_interleave(3, dim=0), tails), dim=1)
    weights = torch.randn(6, completion)
    expected = grpo.compute_per_token_logps(model, ids, 3, runtime, "fp32")
    shapes = []
    model.get_input_embeddings().register_forward_pre_hook(
        lambda _, args: shapes.append(tuple(args[0].shape))
    )
    got = grpo.compute_per_token_logps(model, ids, 3, runtime, "fp32", 3)
    if packed:
        assert shapes == [(2, 3 + 3 * completion)]
    else:
        assert shapes == [(2, 3)] + ([(6, completion)] if completion > 1 else [])
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=1e-5)
    params = tuple(model.parameters())
    for actual, ref in zip(torch.autograd.grad(got, params, weights),
                           torch.autograd.grad(expected, params, weights)):
        torch.testing.assert_close(actual, ref, atol=3e-6, rtol=1e-4)


@pytest.mark.parametrize("extra,reason", [
    ([], "--rollout-cache"),
    (["--rollout-cache", "--group-size", "1"], "two completions"),
    (["--rollout-cache", "--grad-checkpoint"], "checkpointing"),
    (["--rollout-cache"], "Llama and Qwen3"),
])
def test_grouped_scoring_guards(grpo, extra, reason):
    args = grpo.parse_args(["--task", "grpo", "--share-prompt-scores", *extra])
    with pytest.raises(ValueError, match=reason):
        grpo._prepare_grpo_policy(FullHead(), grpo.DeviceRuntime("cpu"), args)


def test_grouped_scoring_rejects_dynamic_positions_and_sft(grpo):
    args = grpo.parse_args(["--task", "grpo", "--share-prompt-scores", "--rollout-cache"])
    model = FullHead()
    model.config = SimpleNamespace(model_type="llama", rope_scaling={"rope_type": "dynamic"})
    with pytest.raises(ValueError, match="position scaling"):
        grpo._prepare_grpo_policy(model, grpo.DeviceRuntime("cpu"), args)
    with pytest.raises(ValueError, match="--task grpo"):
        grpo.main(["--task", "sft", "--share-prompt-scores"])


def test_fp32_scores_preserve_unclipped_ratio(grpo):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(1, 2, 4096, dtype=torch.bfloat16))

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.logits)

    head = Head()
    ids = torch.zeros(1, 2, dtype=torch.long)
    rt = grpo.DeviceRuntime("cpu")

    def score(precise):
        return grpo.compute_per_token_logps(head, ids, 1, rt, "fp32", fp32_logps=precise)

    old = score(True).detach()
    rounded_old = score(False).detach()
    with torch.no_grad():
        head.logits[0, 0, 0] = 0.18
    current = score(True)
    # Rounding the two scores independently moves this ratio past 1.2.
    assert (score(False) - rounded_old).exp().item() > 1.2
    assert 1.19 < (current - old).exp().item() < 1.2
    loss, _ = grpo.grpo_surrogate_loss(current, old, old, torch.ones_like(old), 0.2, 0.0)
    loss.backward()
    assert head.logits.grad[0, 0, 0] < -1


def test_suffix_attention_uses_only_its_own_mask(grpo):
    torch.manual_seed(116)
    q = torch.randn(2, 4, 3, 64, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 4, 8, 64, dtype=q.dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    pos = torch.arange(8)
    mask = (pos[5:, None] >= pos[None, :])[None, None]
    other = mask.clone()
    other[..., 0] = False
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    ordinary = F.scaled_dot_product_attention(q, k, v, attn_mask=other)
    mode = grpo._SuffixAttention(5, mask)
    with mode:
        actual = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        sliced = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[..., :8])
        unchanged = F.scaled_dot_product_attention(q, k, v, attn_mask=other)
    assert mode.calls == 2
    torch.testing.assert_close(sliced, expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(unchanged, ordinary, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    for got, ref in zip(torch.autograd.grad(actual, (q, k, v), grad),
                        torch.autograd.grad(expected, (q, k, v), grad), strict=True):
        torch.testing.assert_close(got, ref)


def test_packed_attention_rejects_changed_mask_and_dropout(grpo):
    q = torch.randn(1, 2, 5, 8)
    mask = torch.ones(1, 1, 1, 1, dtype=torch.bool)
    with grpo._PackedAttention(1, 2, 2, mask):
        with pytest.raises(ValueError, match="unmodified"):
            F.scaled_dot_product_attention(q, q, q, attn_mask=mask.clone())
        with pytest.raises(ValueError, match="dropout"):
            F.scaled_dot_product_attention(q, q, q, attn_mask=mask, dropout_p=0.1)
