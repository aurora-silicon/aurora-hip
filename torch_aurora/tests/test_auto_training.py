"""Exercise automatic selection through public PyTorch operations."""

import copy
import gc
import weakref
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(
    not au.is_available() or not hasattr(au, "_training"),
    reason="requires automatic Aurora training",
)


class Gated(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(256, 512, bias=False)
        self.up_proj = nn.Linear(256, 512, bias=False)
        self.down_proj = nn.Linear(512, 256, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Functional(Gated):
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _RenamedLocalGated(Gated):
    def forward(self, x):
        out = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return out


class _RenamedLocalFunctional(Gated):
    def forward(self, x):
        result = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return result


class _RMSBase(nn.Module):
    def __init__(self, dim=256, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps


class _RenamedLocalRMS(_RMSBase):
    def forward(self, hidden_states):
        orig_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        var = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(var + self.variance_epsilon)
        return self.weight * hidden_states.to(orig_dtype)


class _SeparateLocalRMS(_RMSBase):
    def forward(self, hidden_states):
        orig_dtype = hidden_states.dtype
        fp32 = hidden_states.to(torch.float32)
        var = fp32.pow(2).mean(-1, keepdim=True)
        fp32 = fp32 * torch.rsqrt(var + self.variance_epsilon)
        return self.weight * fp32.to(orig_dtype)


class Residual(Gated):
    def forward(self, x):
        return x + self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _eligible():
    return torch.ops.torch_aurora._can_swiglu_down(512, 256, 256)


def _capture_dx():
    ops = torch.ops.torch_aurora
    return patch.object(ops, "_swiglu_down_backward", wraps=ops._swiglu_down_backward)


@pytest.mark.parametrize("layer", [Gated, Functional, _RenamedLocalGated, _RenamedLocalFunctional])
def test_ordinary_mlp(layer):
    torch.manual_seed(191)
    model = layer().bfloat16()
    assert "forward" not in vars(model)
    model.to(device=torch.device("aurora"))
    original = model.forward
    model.to("aurora")
    assert model.forward is original
    x = torch.randn(2, 128, 256).bfloat16().to("aurora").requires_grad_()
    ref = layer.forward(model, x)
    y = model(x=x)
    dy = torch.randn_like(y)
    assert torch.equal(y.cpu(), ref.cpu())
    inputs = (x, *model.parameters())
    with _capture_dx() as op:
        actual = torch.autograd.grad(y, inputs, dy)
        assert op.call_count == int(_eligible())
        if op.called:
            assert op.call_args.kwargs["eager"]
    for a, b in zip(actual, torch.autograd.grad(ref, inputs, dy)):
        assert torch.equal(a.cpu(), b.cpu())
    gate, up = model.gate_proj(x), model.up_proj(x)
    for n in (256, 255):
        g, u = [t.detach().view(256, 512)[:n].requires_grad_() for t in (gate, up)]
        w = model.down_proj.weight
        grad = dy.view(256, 256)[:n]
        dg, du, fused = torch.ops.torch_aurora._swiglu_down_backward(grad, w, g, u, True)
        assert fused == (n == 256 and _eligible())
        expected = torch.autograd.grad(F.silu(g) * u, (g, u), grad @ w)
        for a, b in zip((dg, du), expected):
            assert torch.equal(a.cpu(), b.cpu())


def test_dynamic_exclusions():
    x = torch.randn(256, 256).bfloat16().to("aurora")
    model = Gated().bfloat16().to(x)
    seen = []
    with _capture_dx() as op:
        with model.act_fn.register_forward_hook(lambda *args: seen.append(True)):
            model(x).sum().backward()
        assert seen == [True]
        with model.down_proj.register_full_backward_hook(lambda *args: seen.append(True)):
            model(x).sum().backward()
        assert seen == [True, True]
        model(x[:255]).sum().backward()
        model.act_fn = nn.ReLU()
        model(x).sum().backward()
        residual = Residual().to(x)
        assert "forward" not in vars(residual)
        residual(x).sum().backward()
        model.act_fn = nn.SiLU()
        model.down_proj.forward = lambda z: z[:, :256]
        assert torch.equal(model(x).cpu(), Gated.forward(model, x).cpu())
        op.assert_not_called()
    cpu = copy.deepcopy(residual).float().cpu()
    assert cpu(torch.ones(2, 256)).device.type == "cpu"


@pytest.mark.parametrize("name", ["llama", "qwen3"])
def test_stock_transformers(name):
    hf = pytest.importorskip("transformers")
    config = hf.AutoConfig.for_model(
        name, hidden_size=256, head_dim=64, intermediate_size=512, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=1024, use_cache=False,
    )
    torch.manual_seed(455)
    model = hf.AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    model = model.train().bfloat16().to("aurora")
    norm = model.model.norm
    x = torch.randn(2, 128, 256).bfloat16().to("aurora").requires_grad_()
    for dtype in (torch.bfloat16, torch.float32):
        norm.to(dtype)
        y = norm(hidden_states=x)
        ref = type(norm).forward(norm, x)
        assert y.dtype == ref.dtype
        torch.testing.assert_close(y.cpu(), ref.cpu(), atol=0.002, rtol=0.01)
        dy = torch.randn_like(y)
        actual = torch.autograd.grad(y, (x, norm.weight), dy)
        expected = torch.autograd.grad(ref, (x, norm.weight), dy)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=0.005, rtol=0.02)
    norm.bfloat16()
    ids = torch.randint(0, 1024, (2, 128)).to("aurora")
    before = au.cpu_fallback_count()
    with _capture_dx() as op, patch.object(F, "rms_norm", wraps=F.rms_norm) as rms:
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        assert rms.call_count >= 3
        assert op.call_count == int(_eligible())
    assert out.logits.shape == (2, 128, 1024)
    assert out.loss.cpu().isfinite()
    assert au.cpu_fallback_count() == before


def test_default_adamw_checkpoint_and_skipped_gradients():
    torch.manual_seed(332)
    cpu = [nn.Parameter(torch.randn(33, 51)) for _ in range(36)]
    gpu = [nn.Parameter(p.detach().to("aurora")) for p in cpu]
    ref = torch.optim.AdamW(cpu, maximize=True, foreach=False)
    opt = torch.optim.AdamW(gpu, maximize=True)
    with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
        for step in range(5):
            if step == 3:
                state = copy.deepcopy(opt.state_dict())
                assert state["param_groups"][0]["fused"] is None
                opt = torch.optim.AdamW(gpu)
                opt.load_state_dict(state)
            for i, (p, q) in enumerate(zip(cpu, gpu)):
                p.grad = None if i == step else torch.randn_like(p)
                q.grad = p.grad.to("aurora") if p.grad is not None else None
            saved = gpu[-1].square().sum()
            ref.step()
            opt.step()
            assert fused.call_count == step + 1
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                saved.backward()
    for p, q in zip(cpu, gpu):
        torch.testing.assert_close(p, q.cpu(), atol=3e-6, rtol=2e-5)
        assert opt.state[q]["step"].is_cpu
        for name, value in ref.state[p].items():
            torch.testing.assert_close(value, opt.state[q][name].cpu(), atol=2e-6, rtol=3e-5)


def test_explicit_adamw_options_and_other_devices():
    with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
        for device, opts in [("cpu", {}), ("aurora", {"fused": False}),
                             ("aurora", {"foreach": False})]:
            p = nn.Parameter(torch.ones(4, device=device))
            p.grad = torch.ones_like(p)
            torch.optim.AdamW([p], **opts).step()
        fused.assert_not_called()


@pytest.mark.parametrize("betas,wd", [((0.9, 0.999), 0.01), ((0.85, 0.95), 0.0)])
def test_bf16_adamw_eager_rounding(betas, wd):
    torch.manual_seed(332)
    init = torch.randn(513, 65).bfloat16().to("aurora")
    p, q = nn.Parameter(init.clone()), nn.Parameter(init.clone())
    opts = dict(lr=0.003, betas=betas, maximize=True, weight_decay=wd)
    eager = torch.optim.AdamW([p], **opts, fused=False, foreach=True)
    auto = torch.optim.AdamW([q], **opts)
    with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
        for step in range(10):
            q.grad = p.grad = torch.randn_like(p)
            eager.step()
            auto.step()
            assert fused.call_count == step + 1
            for name in ("exp_avg", "exp_avg_sq", "step"):
                assert torch.equal(auto.state[q][name].cpu(), eager.state[p][name].cpu()), name
            assert torch.equal(q.cpu(), p.cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_autocast(dtype):
    model = Gated().aurora()
    x = torch.randn(256, 256).to("aurora").requires_grad_()
    with torch.autocast("aurora", dtype=dtype):
        y = model(x)
        ref = Gated.forward(model, x)
    assert torch.equal(y.cpu(), ref.cpu())
    inputs = (x, *model.parameters())
    dy = torch.randn_like(y)
    with _capture_dx() as op:
        actual = torch.autograd.grad(y, inputs, dy)
        assert op.call_count == int(dtype == torch.bfloat16 and _eligible())
    for a, b in zip(actual, torch.autograd.grad(ref, inputs, dy)):
        assert torch.equal(a.cpu(), b.cpu())


def test_second_gradients():
    hf = pytest.importorskip("transformers")
    config = hf.LlamaConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=1,
                            num_attention_heads=4, num_key_value_heads=2, vocab_size=1024)
    model = hf.LlamaForCausalLM(config).to("aurora")
    mod = model.model.norm
    x = torch.randn(32, 256).to("aurora").requires_grad_()

    def second(y):
        grad, = torch.autograd.grad(y.sum(), x, create_graph=True)
        return torch.autograd.grad(grad.sum(), x)[0].cpu()

    torch.testing.assert_close(second(mod(x)), second(type(mod).forward(mod, x)),
                               atol=2e-5, rtol=2e-5)


def test_pretrained_train_eval_roundtrip(tmp_path):
    hf = pytest.importorskip("transformers")
    pytest.importorskip("kernels")
    if not hasattr(hf.PreTrainedModel, "reset_kernels"):
        pytest.skip("Transformers predates Hub kernel reset")
    config = hf.Qwen3Config(hidden_size=256, head_dim=64, intermediate_size=512,
                            num_hidden_layers=1, num_attention_heads=4,
                            num_key_value_heads=2, vocab_size=1024, use_cache=False)
    hf.Qwen3ForCausalLM(config).save_pretrained(tmp_path)
    model = hf.AutoModelForCausalLM.from_pretrained(tmp_path, local_files_only=True)
    if not model.use_kernels:
        pytest.skip("Hub kernels are disabled upstream")
    model.to("cpu")
    assert model.use_kernels
    model.to("aurora")
    assert not model.use_kernels
    ids = torch.arange(256, device="aurora").view(1, -1)
    model.train()
    with torch.autocast("aurora", dtype=torch.bfloat16):
        out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    model.eval()
    with torch.no_grad():
        assert model(input_ids=ids).logits.shape == (1, 256, 1024)


def test_transfer_lifetime_and_copy():
    model = Gated().bfloat16().to("aurora")
    clone = copy.deepcopy(model)
    ref = weakref.ref(model)
    enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert ref() is None
    finally:
        if enabled:
            gc.enable()
    x = torch.randn(256, 256).bfloat16().to("aurora")
    assert torch.equal(clone(x=x).cpu(), Gated.forward(clone, x).cpu())


def test_gated_second_derivatives():
    torch.manual_seed(812)
    model = Gated().bfloat16().to("aurora")
    x = torch.randn(256, 256).bfloat16().to("aurora").requires_grad_()

    def second(y):
        grad, = torch.autograd.grad(y.sum(), x, create_graph=True)
        return torch.autograd.grad(grad.sum(), x)[0].cpu()

    out = model(x)
    if _eligible():
        assert "_DownBackward" in type(out.grad_fn).__name__
    torch.testing.assert_close(second(out), second(Gated.forward(model, x)),
                               rtol=0.02, atol=0.005)


@pytest.mark.parametrize("option,value", [("lr", -1e-12), ("weight_decay", -0.1),
                                           ("eps", -1e-6), ("betas", (float("nan"), 0.9))])
def test_mutated_adamw_options(option, value):
    p = nn.Parameter(torch.ones(128, device="aurora"))
    q = nn.Parameter(p.detach().clone())
    opt = torch.optim.AdamW([p])
    ref = torch.optim.AdamW([q], foreach=True)
    p.grad = q.grad = torch.ones_like(p)
    with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
        for optimizer in (opt, ref):
            optimizer.param_groups[0][option] = value
            optimizer.step()
        fused.assert_not_called()
    torch.testing.assert_close(p.cpu(), q.cpu(), equal_nan=True)


def test_autocast_bf16_weights_and_frozen_inputs():
    model = Gated().bfloat16().to("aurora")
    x = torch.randn(256, 256).bfloat16().to("aurora")
    with torch.autocast("aurora", dtype=torch.bfloat16):
        out = model(x)
    assert ("_DownBackward" in type(out.grad_fn).__name__) == _eligible()
    with torch.autocast("aurora", dtype=torch.float16):
        out.sum().backward()
    # The fused gradient uses the saved BF16 inputs. On unsupported devices
    # stock linear backward instead follows the active autocast context.
    with torch.autocast("aurora", dtype=torch.bfloat16):
        ref = Gated.forward(model, x)
    with torch.autocast("aurora", dtype=torch.float16, enabled=not _eligible()):
        expected, = torch.autograd.grad(ref.sum(), model.down_proj.weight)
    assert torch.equal(model.down_proj.weight.grad.cpu(), expected.cpu())
    model.gate_proj.requires_grad_(False)
    model.up_proj.requires_grad_(False)
    with _capture_dx() as op:
        model(x).sum().backward()
        op.assert_not_called()


def test_recognition_rejects_false_positives():
    called = []

    class RenamedParamMLP(Gated):
        def forward(self, hidden_states):
            out = self.down_proj(self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))
            return out

    class RenamedParamRMS(_RMSBase):
        def forward(self, x):
            orig_dtype = x.dtype
            x = x.to(torch.float32)
            var = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(var + self.variance_epsilon)
            return self.weight * x.to(orig_dtype)

    class SideEffectMLP(Gated):
        def forward(self, x):
            called.append(True)
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class FloatPowRMS(_RMSBase):
        def forward(self, hidden_states):
            orig_dtype = hidden_states.dtype
            hidden_states = hidden_states.to(torch.float32)
            var = hidden_states.pow(2.0).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(var + self.variance_epsilon)
            return self.weight * hidden_states.to(orig_dtype)

    for cls in (RenamedParamMLP, RenamedParamRMS, SideEffectMLP, FloatPowRMS):
        mod = cls()
        au._training._prepare(mod)
        assert "forward" not in vars(mod)
    assert not called


@pytest.mark.parametrize("layer", [_RenamedLocalRMS, _SeparateLocalRMS])
def test_renamed_local_rms_fuses_on_aurora(layer):
    torch.manual_seed(203)
    norm = layer().to("aurora")
    assert "forward" in vars(norm)
    x = torch.randn(2, 128, 256).bfloat16().to("aurora").requires_grad_()
    for dtype in (torch.bfloat16, torch.float32):
        norm.to(dtype)
        with patch.object(F, "rms_norm", wraps=F.rms_norm) as rms:
            y = norm(hidden_states=x)
            assert rms.call_count == 1
        ref = layer.forward(norm, x)
        assert y.dtype == ref.dtype
        torch.testing.assert_close(y.cpu(), ref.cpu(), atol=0.002, rtol=0.01)
        dy = torch.randn_like(y)
        for a, b in zip(torch.autograd.grad(y, (x, norm.weight), dy),
                        torch.autograd.grad(ref, (x, norm.weight), dy)):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=0.005, rtol=0.02)
