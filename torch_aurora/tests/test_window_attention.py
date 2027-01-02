"""Compare local attention and all three gradients with explicit FP32 masks."""

import pytest
import torch
import torch.nn.functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(
    not au.is_available() or not hasattr(au, "flash_attn_window"), reason="requires Aurora FlashAttention"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("length,radius,causal", [
    (1, 0, False), (32, 0, True), (64, 7, False), (97, 12, True),
    (128, 1, False), (192, 64, False), (256, 63, True), (257, 64, False), (63, 99, False),
])
def test_window(dtype, length, radius, causal):
    gen = torch.Generator().manual_seed(181)
    q, k, v, dy = [
        torch.randn((2, length, h, 64), generator=gen).to(dtype).transpose(1, 2)
        for h in (4, 2, 2, 4)
    ]
    x = [t.float().requires_grad_() for t in (q, k, v)]
    y = [t.to("aurora").requires_grad_() for t in (q, k, v)]
    i = torch.arange(length)
    mask = (i[:, None] - i).abs() <= radius
    if causal:
        mask = mask.tril()
    ref = F.scaled_dot_product_attention(
        x[0], x[1].repeat_interleave(2, 1), x[2].repeat_interleave(2, 1), mask, scale=0.09
    )
    before = au.cpu_fallback_count()
    out = au.flash_attn_window(*y, radius, causal, 0.09)
    ref.backward(dy.float())
    out.backward(dy.to("aurora"))
    for a, b in zip([out, *[t.grad for t in y]], [ref, *[t.grad for t in x]]):
        torch.testing.assert_close(a.float().cpu(), b, atol=0.025 if dtype == torch.bfloat16 else 0.004,
                                   rtol=0.025 if dtype == torch.bfloat16 else 0.004)
    assert au.cpu_fallback_count() == before


def test_inclusive_edges():
    q = torch.zeros(1, 1, 256, 64, dtype=torch.bfloat16, device="aurora")
    v = torch.zeros_like(q, device="cpu")
    v[0, 0, [63, 64, 192, 193], :4] = torch.eye(4, dtype=v.dtype)
    row = au.flash_attn_window(q, q, v.to("aurora"), 64)[0, 0, 128, :4]
    torch.testing.assert_close(row.float().cpu(), torch.tensor([0., 1., 1., 0.]) / 129,
                               rtol=0.005, atol=0)


def test_invalid_inputs():
    x = torch.zeros(1, 1, 32, 64, dtype=torch.bfloat16, device="aurora")
    for args in [(x, x, x, -1), (x, x, x, 1, False, 0.), (x, x, x.half(), 1),
                 (x, x[:, :, :-1], x, 1), (x, x, x.cpu(), 1)]:
        with pytest.raises(RuntimeError):
            au.flash_attn_window(*args)


def test_modernbert_backend(monkeypatch):
    pytest.importorskip("aurora_training")
    pytest.importorskip("transformers")
    from transformers import ModernBertConfig, ModernBertModel

    torch.manual_seed(124)
    config = ModernBertConfig(vocab_size=300, pad_token_id=0, cls_token_id=1, sep_token_id=2,
                              bos_token_id=1, eos_token_id=2, hidden_size=128, intermediate_size=192,
                              num_attention_heads=2, num_hidden_layers=2, local_attention=128,
                              attn_implementation="sdpa")
    model = ModernBertModel(config).eval().to("aurora")
    ids = torch.randint(300, (2, 192)).to("aurora")
    pad = torch.ones_like(ids, device="cpu")
    pad[0, -22:] = 0
    masks = [None, torch.ones_like(pad).to("aurora"), pad.to("aurora"),
             {"sliding_attention": None, "full_attention": None}]
    calls = []
    real = torch.ops.torch_aurora.flash_attn_window

    def trace(q, k, v, radius, *args):
        calls.append(radius)
        return real(q, k, v, radius, *args)

    monkeypatch.setattr(torch.ops.torch_aurora, "flash_attn_window", trace)
    with torch.no_grad(), torch.autocast("aurora", dtype=torch.bfloat16):
        refs = [model(ids, attention_mask=m).last_hidden_state.cpu() for m in masks]
        model.set_attn_implementation(au.modernbert_attention())
        for mask, ref, count in zip(masks, refs, [1, 2, 2, 2]):
            out = model(ids, attention_mask=mask).last_hidden_state.cpu()
            torch.testing.assert_close(out, ref, atol=0.025, rtol=0.025)
            assert calls == [64] * count


def _config(num_hidden_layers=2, **kwargs):
    from transformers import ModernBertConfig

    return ModernBertConfig(
        vocab_size=300, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        bos_token_id=1, eos_token_id=2, hidden_size=128, intermediate_size=192,
        num_attention_heads=2, num_hidden_layers=num_hidden_layers, local_attention=128, **kwargs,
    )


@pytest.mark.skipif(not hasattr(au, "_training"), reason="automatic training disabled")
def test_automatic_pretrained_window(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from transformers import AutoModelForMaskedLM, ModernBertForMaskedLM

    torch.manual_seed(184)
    ModernBertForMaskedLM(_config()).save_pretrained(tmp_path)
    model = AutoModelForMaskedLM.from_pretrained(tmp_path).train()
    assert model.config._attn_implementation == "sdpa"
    model.to("aurora").to(device=torch.device("aurora"))
    assert model.config._attn_implementation == "aurora_modernbert"
    ids = torch.randint(300, (1, 192)).to("aurora")
    real = torch.ops.torch_aurora.flash_attn_window
    calls = []

    def trace(q, k, v, radius, *args):
        calls.append(radius)
        return real(q, k, v, radius, *args)

    monkeypatch.setattr(torch.ops.torch_aurora, "flash_attn_window", trace)
    before = au.cpu_fallback_count()
    with torch.autocast("aurora", dtype=torch.bfloat16):
        loss = model(ids, labels=ids).loss
    loss.backward()
    assert calls == [64]
    assert model.model.layers[1].attn.Wqkv.weight.grad.cpu().norm() > 0
    assert au.cpu_fallback_count() == before

    # A deliberate backend change survives subsequent transfers.
    model.set_attn_implementation("sdpa")
    model.to("aurora")
    assert model.config._attn_implementation == "sdpa"
    with torch.no_grad(), torch.autocast("aurora", dtype=torch.bfloat16):
        ref = model(ids, labels=ids).loss
    assert calls == [64]
    torch.testing.assert_close(loss.detach().cpu(), ref.cpu(), atol=0.005, rtol=0.005)


@pytest.mark.parametrize("choice", [None, "eager", "sdpa"])
def test_attention_selection_on_transfer(choice):
    pytest.importorskip("transformers")
    from transformers import ModernBertModel

    model = ModernBertModel(_config(attn_implementation=choice))
    assert model.config._attn_implementation == (choice or "sdpa")
    model.aurora()
    auto = hasattr(au, "_training")
    assert model.config._attn_implementation == (choice or ("aurora_modernbert" if auto else "sdpa"))


def test_explicit_sdpa_before_transfer():
    pytest.importorskip("transformers")
    from transformers import ModernBertModel

    model = ModernBertModel(_config())
    model.set_attn_implementation("sdpa")
    model.to("aurora")
    assert model.config._attn_implementation == "sdpa"


@pytest.mark.skipif(not hasattr(au, "compile"), reason="requires the Aurora compiler")
def test_compiled_window():
    # Dynamo must graph-break before the native op touches FakeTensor storage.
    def local(x):
        return au.flash_attn_window(x, x, x, 7)

    x = torch.randn(1, 2, 32, 64).bfloat16().to("aurora").requires_grad_()
    ref = local(x)
    out = au.compile(local)(x)
    torch.testing.assert_close(out.cpu(), ref.cpu())
    dy = torch.ones_like(out)
    grad, = torch.autograd.grad(out, x, dy)
    expected, = torch.autograd.grad(ref, x, dy)
    torch.testing.assert_close(grad.cpu(), expected.cpu())


@pytest.mark.skipif(not hasattr(au, "_training"), reason="automatic training disabled")
def test_fp32_mask_reused(monkeypatch):
    pytest.importorskip("transformers")
    from transformers import ModernBertModel, masking_utils

    model = ModernBertModel(_config(num_hidden_layers=3)).eval().to("aurora")
    assert model.config._attn_implementation == "aurora_modernbert"
    assert model.config.layer_types.count("sliding_attention") == 2
    masks = []
    real = masking_utils.sdpa_mask

    def trace(**kwargs):
        mask = real(**kwargs)
        if kwargs.get("local_size") is not None:
            masks.append(mask)
        return mask

    monkeypatch.setattr(masking_utils, "sdpa_mask", trace)
    with torch.no_grad():
        for step in (1, 2):
            ids = torch.randint(300, (1, 192)).to("aurora")
            model(ids)
            assert len(masks) == step
            assert masks[-1] is not None
