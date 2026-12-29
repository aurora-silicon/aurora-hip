"""Run with PYTHONPATH=<cmake-build> python tests/test_privateuse1.py."""

import copy
import os
import statistics
import time
import unittest

import torch
from torch import nn
from torch.nn import functional as F

import torch_aurora as au

VOCAB = 64
WIDTH = 32
HEADS = 4
KV = 2
DIM = WIDTH // HEADS
LENGTH = 12


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.RMSNorm(WIDTH, eps=1e-5)
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        self.kv = nn.Linear(WIDTH, 2 * KV * DIM, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.post = nn.LayerNorm(WIDTH)
        self.up = nn.Linear(WIDTH, 4 * WIDTH)
        self.down = nn.Linear(2 * WIDTH, WIDTH)

    def forward(self, x, phase):
        h = self.pre(x)
        shape = (*h.shape[:2], -1, DIM)
        q = self.q(h).view(shape).transpose(1, 2)
        k, v = self.kv(h).view(shape).transpose(1, 2).chunk(2, 1)
        cos, sin = phase.cos().to(q.dtype), phase.sin().to(q.dtype)
        y = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True, enable_gqa=True
        )
        x = x + self.out(y.transpose(1, 2).reshape_as(x))
        gate, up = self.up(self.post(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, WIDTH)
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.register_buffer("freq", 10000 ** (-torch.arange(0, DIM, 2).float() / DIM))

    def forward(self, tokens):
        x = self.embed(tokens)
        pos = torch.arange(tokens.size(1), device=x.device, dtype=torch.float32)
        phase = pos[:, None] * self.freq
        for layer in self.blocks:
            x = layer(x, phase)
        return self.head(x)


def inputs():
    tokens = torch.randint(VOCAB, (2, LENGTH))
    return tokens, tokens.roll(-1, 1)


def backward(model, data, dtype=None):
    tokens, targets = data
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(tokens.device.type, dtype=dtype, enabled=dtype is not None):
        logits = model(tokens)
        if dtype is not None:
            assert logits.dtype == dtype, logits.dtype
        loss = F.cross_entropy(logits.view(-1, VOCAB), targets.view(-1))
        assert loss.dtype == torch.float32
    loss.backward()
    return loss.detach()


class AuroraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        au.strict_mode(True)
        assert au.is_available()

    def setUp(self):
        torch.manual_seed(1234)
        au.empty_cache()

    def tearDown(self):
        self.assertEqual(au.cpu_fallback_count(), 0)

    def train_steps(self, dtype):
        ref = Transformer()
        gpu = copy.deepcopy(ref).to("aurora")
        data = inputs()
        device_data = tuple(t.to("aurora") for t in data)
        opt = torch.optim.AdamW(gpu.parameters(), lr=3e-4)
        cpu_opt = torch.optim.AdamW(ref.parameters(), lr=3e-4)
        losses, calls = [], []
        errors = dict(loss=0., grad=0., weight=0.)

        def compare(kind, actual, expected, atol):
            actual = actual.detach().cpu()
            expected = expected.detach()
            errors[kind] = max(errors[kind], (actual - expected).abs().max().item())
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=atol)

        for _ in range(5):
            before = au.memory_stats()["hip_malloc_calls"]
            loss = backward(gpu, device_data, dtype)
            losses.append(loss.item())
            if dtype is None:
                cpu_loss = backward(ref, data)
                compare("loss", loss, cpu_loss, 2e-5)
                for p, q in zip(gpu.parameters(), ref.parameters()):
                    compare("grad", p.grad, q.grad, 2e-5)
                nn.utils.clip_grad_norm_(ref.parameters(), 1.)
                cpu_opt.step()
            norm = nn.utils.clip_grad_norm_(gpu.parameters(), 1.)
            self.assertTrue(torch.isfinite(norm.cpu()))
            opt.step()
            if dtype is None:
                for p, q in zip(gpu.parameters(), ref.parameters()):
                    compare("weight", p, q, 3e-5)
            calls.append(au.memory_stats()["hip_malloc_calls"] - before)
        print(dtype or torch.float32, "losses", losses, "hipMalloc", calls,
              "fallbacks", au.cpu_fallback_count(), "max abs" if dtype is None else "",
              errors if dtype is None else "", flush=True)
        self.assertTrue(all(b < a for a, b in zip(losses, losses[1:])))
        self.assertEqual(calls[1:], [0] * 4)

    def test_float(self):
        self.train_steps(None)

    def test_bfloat(self):
        self.train_steps(torch.bfloat16)

    def test_half(self):
        self.train_steps(torch.float16)

    def test_graph(self):
        model = Transformer().to("aurora")
        x, y = (t.to("aurora") for t in inputs())
        backward(model, (x, y))
        g = au.Graph()
        with au.graph(g):
            loss = backward(model, (x, y))
        grads = [p.grad for p in model.parameters()]
        for _ in range(2):
            x.copy_(torch.randint(VOCAB, x.shape))
            g.replay()
            actual = loss.cpu()
            saved = [v.cpu() for v in grads]
            expected = backward(model, (x, y))
            torch.testing.assert_close(actual, expected.cpu())
            for a, p in zip(saved, model.parameters()):
                torch.testing.assert_close(a, p.grad.cpu(), atol=2e-6, rtol=1e-5)
            print("replayed loss", actual.item(), "eager", expected.item())

    def test_dense_vectors(self):
        dtypes = (torch.float32, torch.float16, torch.bfloat16)
        for dtype in dtypes:
            for offset, size in ((0, 1024), (0, 1031), (1, 1027), (0, 3)):
                a = torch.randn(size + offset).to(dtype)
                b = (torch.rand_like(a) + 1).to(dtype)
                x, y = a.aurora()[offset:], b.aurora()[offset:]
                a, b = a[offset:], b[offset:]
                for out_type in dtypes:
                    out = torch.full((size + 2 * offset,), -9, device="aurora", dtype=out_type)
                    out.narrow(0, offset, size).copy_(x)
                    expected = torch.full(out.shape, -9, dtype=out_type)
                    expected.narrow(0, offset, size).copy_(a)
                    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
                for fn in (lambda u, v: u + v, lambda u, v: u - v, lambda u, v: u * v,
                           lambda u, v: u / v, lambda u, v: -u, lambda u, v: u * 0.125,
                           lambda u, v: torch.lerp(u, v, 0.25),
                           lambda u, v: torch.addcmul(u, v, u, value=0.5),
                           lambda u, v: torch.addcdiv(u, u, v, value=0.5)):
                    torch.testing.assert_close(fn(x, y).cpu(), fn(a, b))
                for fn in (F.relu, F.silu, F.gelu, lambda v: F.gelu(v, approximate="tanh")):
                    x.requires_grad_()
                    a.requires_grad_()
                    torch.testing.assert_close(fn(x).cpu(), fn(a))
                    grad = torch.autograd.grad(fn(x), x, y)[0]
                    ref = torch.autograd.grad(fn(a), a, b)[0]
                    torch.testing.assert_close(grad.cpu(), ref)
                x.detach().fill_(3)
                torch.testing.assert_close(x.cpu(), torch.full_like(a, 3))
        for dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
            cpu = torch.arange(1031).to(dtype)
            torch.testing.assert_close(cpu.aurora().clone().cpu(), cpu)

    @unittest.skipUnless(os.getenv("AURORA_TEST_BANDWIDTH"), "optional bandwidth measurement")
    def test_bandwidth(self):
        x = torch.randn(4096, 4096, device="aurora")
        y = torch.empty_like(x, dtype=torch.bfloat16)
        z = torch.randn_like(x)
        for name, op, width in (("cast", lambda: y.copy_(x), 6),
                                ("add", lambda: z.add_(x), 12),
                                ("copy", lambda: z.copy_(x), 8)):
            for _ in range(10):
                op()
            au.synchronize()
            samples = []
            for _ in range(9):
                start = time.perf_counter()
                for _ in range(40):
                    op()
                au.synchronize()
                elapsed = time.perf_counter() - start
                samples.append(40 * x.numel() * width / elapsed / 1e9)
            print(f"{name} effective GB/s {statistics.median(samples):.1f}", flush=True)
        torch.testing.assert_close(y.cpu(), x.cpu().bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(z.cpu(), x.cpu(), rtol=0, atol=0)

    @unittest.skipUnless(hasattr(au, "fused_rope"), "requires libaurora_train")
    def test_native_autocast(self):
        for dtype in (torch.bfloat16, torch.float16):
            tol = 0.02 if dtype == torch.bfloat16 else 0.003
            for enabled in (False, True):
                for norm in ("rms", "layer", "unweighted"):
                    x = torch.randn(7, 32).to(dtype).float().requires_grad_()
                    w, b = [torch.randn(32, requires_grad=True) for _ in range(2)]
                    a = x.detach().to("aurora", dtype).requires_grad_()
                    u, v = [z.detach().aurora().requires_grad_() for z in (w, b)]

                    def apply(t, weight, bias):
                        if norm == "layer":
                            return F.layer_norm(t, (32,), weight, bias)
                        return F.rms_norm(t, (32,), weight if norm == "rms" else None, eps=1e-5)

                    with torch.amp.autocast("aurora", dtype=dtype, enabled=enabled):
                        actual = apply(a, u, v)
                    self.assertEqual(actual.dtype, dtype)
                    ref = apply(x, w.to(dtype).float(), b.to(dtype).float())
                    dy = torch.randn_like(a)
                    actual.backward(dy)
                    ref.backward(dy.cpu().float())
                    for got, expected in ((actual, ref), (a.grad, x.grad),
                                          (u.grad, w.grad), (v.grad, b.grad)):
                        if expected is not None:
                            torch.testing.assert_close(got.cpu().float(), expected, atol=tol, rtol=tol)
                    for param in (u, v):
                        if param.grad is not None:
                            self.assertEqual(param.grad.dtype, torch.float32)
                for reduction in ("sum", "none", "mean"):
                    ids = torch.tensor([3, 7, -100, 0, 1])
                    x = torch.randn(5, 21).to(dtype).float().requires_grad_()
                    a = x.detach().to("aurora", dtype).requires_grad_()
                    ref = F.cross_entropy(x, ids, reduction=reduction, label_smoothing=0.1)
                    with torch.amp.autocast("aurora", dtype=dtype, enabled=enabled):
                        loss = F.cross_entropy(a, ids.aurora(), reduction=reduction,
                                               label_smoothing=0.1)
                    self.assertEqual(loss.dtype, torch.float32 if enabled else dtype)
                    grad = torch.rand_like(loss)
                    loss.backward(grad)
                    ref.backward(grad.cpu().float())
                    self.assertEqual(a.grad.dtype, dtype)
                    torch.testing.assert_close(loss.cpu().float(), ref, atol=tol, rtol=tol)
                    torch.testing.assert_close(a.grad.cpu().float(), x.grad, atol=tol, rtol=tol)

    @unittest.skipUnless(hasattr(au, "fused_rope"), "requires libaurora_train")
    def test_fused_rope_swiglu(self):
        for bshd in (False, True):
            for pairs in (False, True):
                for full in (False, True):
                    x = torch.randn(2, 3, 7, 12)
                    if bshd:
                        x = x.transpose(1, 2)
                    phase = torch.randn((1, 1, 9, 12) if full else (7, 4))
                    args = [a.requires_grad_() for a in (x, phase.cos(), phase.sin())]
                    gpu = [a.detach().aurora().requires_grad_() for a in args]
                    out = au.fused_rope(*gpu, interleaved=pairs, bshd=bshd)
                    c, s = [t[0, 0, :7, :6] if full else t for t in args[1:]]
                    if bshd:
                        c, s = c[:, None], s[:, None]
                    n = 2 * c.size(-1)
                    if pairs:
                        a, b = x[..., :n:2], x[..., 1:n:2]
                        rot = torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)
                    else:
                        rot = rotate(x[..., :n], c, s)
                    ref = torch.cat((rot, x[..., n:]), -1)
                    dy = torch.randn_like(ref)
                    out.backward(dy.aurora())
                    ref.backward(dy)
                    torch.testing.assert_close(out.cpu(), ref)
                    for actual, expected in zip(gpu, args):
                        torch.testing.assert_close(actual.grad.cpu(), expected.grad)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            a = torch.randn(17, 34, dtype=dtype).requires_grad_()
            x = a.detach().aurora().requires_grad_()
            out = au.fused_swiglu(*x.chunk(2, -1))
            gate, up = a.float().chunk(2, -1)
            ref = (F.silu(gate) * up).to(dtype)
            dy = torch.randn_like(ref)
            out.backward(dy.aurora())
            ref.backward(dy)
            torch.testing.assert_close(out.cpu(), ref)
            torch.testing.assert_close(x.grad.cpu(), a.grad)

    @unittest.skipUnless(hasattr(au, "chunked_cross_entropy"), "requires libaurora_train")
    def test_chunked_loss(self):
        for train_weight in (False, True):
            for smoothing in (0., 0.15):
                for dtype in (torch.float32, torch.float16, torch.bfloat16):
                    x = torch.randn(19, 13).to(dtype).float().requires_grad_()
                    w = torch.randn(37, 13).to(dtype).float().requires_grad_(train_weight)
                    a = x.detach().to("aurora", dtype).requires_grad_()
                    b = w.detach().to("aurora", dtype).requires_grad_(train_weight)
                    ids = torch.randint(37, (19,))
                    ids[::3] = -100
                    out = au.chunked_cross_entropy(a, b, ids.aurora(), chunk_size=6,
                                                   label_smoothing=smoothing)
                    ref = F.cross_entropy((x @ w.T).to(dtype).float(), ids, label_smoothing=smoothing)
                    (out * 0.7).backward()
                    (ref * 0.7).backward()
                    tol = {torch.float32: 1e-5, torch.float16: 0.001, torch.bfloat16: 0.01}[dtype]
                    for got, want in ((out, ref), (a.grad, x.grad), (b.grad, w.grad)):
                        if want is None:
                            self.assertIsNone(got)
                        else:
                            torch.testing.assert_close(got.cpu().float(), want, rtol=tol, atol=tol)

    @unittest.skipUnless(hasattr(au, "chunked_cross_entropy"), "requires libaurora_train")
    def test_fused_graph(self):
        x = torch.randn(1, 2, 7, 16, device="aurora", requires_grad=True)
        w = torch.randn(32, 8, device="aurora", requires_grad=True)
        ids = torch.arange(14, device="aurora")
        cos, sin = (torch.randn(7, 4, device="aurora") for _ in range(2))

        def step():
            y = au.fused_rope(au.fused_swiglu(*x.chunk(2, -1)), cos, sin)
            loss = au.chunked_cross_entropy(y.flatten(0, 2), w, ids, chunk_size=5)
            return loss, *torch.autograd.grad(loss, (x, w))

        step()
        g = au.Graph()
        with au.graph(g):
            captured = step()
        for ignored in (3, 14):
            ids[:ignored].fill_(-100)
            x.detach().copy_(torch.randn_like(x))
            g.replay()
            got = [z.cpu() for z in captured]
            for actual, expected in zip(got, step()):
                torch.testing.assert_close(actual, expected.cpu(), equal_nan=True)
            if ignored == 14:
                self.assertTrue(got[0].isnan())
                for grad in got[1:]:
                    self.assertEqual(grad.count_nonzero().item(), 0)

    def test_foreach(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            cpu = [torch.randn(n, dtype=dtype) for n in (0, 1, 17, 1001)]
            gpu = [x.aurora() for x in cpu]
            for a, b in zip(torch._foreach_norm(gpu), torch._foreach_norm(cpu)):
                torch.testing.assert_close(a.cpu(), b)
            for op, args in ((torch._foreach_mul_, [0.25]), (torch._foreach_mul_, [torch.tensor(2.)]),
                             (torch._foreach_add_, [0.5]), (torch._foreach_sub_, [1.]),
                             (torch._foreach_zero_, [])):
                op(gpu, *(x.aurora() if torch.is_tensor(x) else x for x in args))
                op(cpu, *args)
                for a, b in zip(gpu, cpu):
                    torch.testing.assert_close(a.cpu(), b)

    def test_mask_and_position_ops(self):
        x = torch.tensor([-float("inf"), -3.5, -2.5, -0.5, 0., 1.5, float("inf"), float("nan")])
        y = torch.full_like(x, 2.0)
        for fn in (torch.isnan, torch.isinf, torch.isfinite, torch.floor, torch.ceil,
                   torch.round, torch.trunc):
            torch.testing.assert_close(fn(x.aurora()).cpu(), fn(x), equal_nan=True)
        for fn in (torch.maximum, torch.minimum, torch.fmod, torch.remainder,
                   torch.logical_and, torch.logical_or):
            torch.testing.assert_close(fn(x.aurora(), y.aurora()).cpu(), fn(x, y), equal_nan=True)
        ids = torch.arange(2**35, 2**35 + 24).view(3, 8)
        for op in (lambda a: a & 7, lambda a: a | 3, lambda a: a % 7,
                   lambda a: a.cumsum(1), lambda a: a.cumsum(0),
                   lambda a: (a % 2 == 0).cumsum(-1),
                   lambda a: (a % 2 == 0).all(), lambda a: (a % 2 == 1).any(1)):
            torch.testing.assert_close(op(ids.aurora()).cpu(), op(ids))
        rows, cols = torch.tensor([[0], [-1]]), torch.tensor([2, 0, -1])
        torch.testing.assert_close(ids.aurora()[rows.aurora(), cols.aurora()].cpu(), ids[rows, cols])
        bias, a, b = torch.randn(5), torch.randn(3, 4, 6), torch.randn(3, 6, 5)
        out = torch.baddbmm(bias.aurora(), a.aurora(), b.aurora(), alpha=0.5, beta=2)
        torch.testing.assert_close(out.cpu(), torch.baddbmm(bias, a, b, alpha=0.5, beta=2))

    @unittest.skipUnless(hasattr(au, "chunked_cross_entropy"), "requires libaurora_train")
    def test_chunked_workspace(self):
        rows, vocab, width, chunk = 257, 4096, 16, 32
        x = torch.randn(rows, width, device="aurora", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(vocab, width, device="aurora", dtype=torch.bfloat16)
        ids = torch.arange(rows, device="aurora")
        au.reset_peak_memory_stats()
        base = au.memory_allocated()
        with torch.amp.autocast("aurora", dtype=torch.bfloat16):
            loss = au.chunked_cross_entropy(x, w, ids, chunk_size=chunk)
        loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss.cpu()))
        # One [chunk,V] buffer, plus small losses, scalars and dx.
        self.assertLess(au.max_memory_allocated() - base, 2 * chunk * vocab * x.element_size())

    def test_huggingface_peft(self):
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM, LlamaConfig, LlamaForCausalLM
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            self.skipTest(str(exc))
        for config, model in ((Qwen3Config, Qwen3ForCausalLM), (LlamaConfig, LlamaForCausalLM)):
            cfg = config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         max_position_embeddings=64, use_cache=False)
            adapter = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
            net = get_peft_model(model(cfg), adapter).to("aurora")
            tokens = torch.randint(128, (2, 16)).aurora()
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            losses = []
            for _ in range(3):
                opt.zero_grad()
                loss = net(input_ids=tokens, labels=tokens).loss
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                losses.append(loss.item())
            self.assertLess(losses[-1], losses[0])
            self.assertEqual(au.cpu_fallback_count(), 0)

    def test_views_and_indexing(self):
        cpu = torch.randn(2, 3, 4)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            gpu = cpu.to("aurora", dtype=dtype)
            dest = torch.empty(2, 4, 3, device="aurora").transpose(-2, -1)
            dest.copy_(gpu)
            expected = cpu.to(dtype).float()
            torch.testing.assert_close(dest.cpu(), expected)
            torch.testing.assert_close(dest[:, :, 1:].contiguous().cpu(), expected[:, :, 1:])
            idx = torch.tensor([2, 0, 2], dtype=torch.int32)
            torch.testing.assert_close(dest[:, idx].cpu(), expected[:, idx])
            torch.testing.assert_close(dest.index_select(1, idx.aurora()).cpu(),
                                       expected.index_select(1, idx))
            mask = (dest > 0).logical_not()
            actual = torch.where(mask, -dest, dest).clamp(max=1)
            torch.testing.assert_close(actual.cpu(), expected.abs().clamp(max=1))
            dest.add_(torch.arange(4, device="aurora").float())
            torch.testing.assert_close(dest.cpu(), expected + torch.arange(4))
        base = torch.arange(8, device="aurora")
        base.resize_(4096)
        torch.testing.assert_close(base[:8].cpu(), torch.arange(8))

    def test_gradients_and_reductions(self):
        x = torch.randn(3, 4, 5, requires_grad=True)
        y = x.detach().aurora().requires_grad_()
        for fn in (F.relu, F.silu, F.gelu, torch.tanh, torch.sigmoid,
                   lambda z: z.softmax(1), lambda z: z.log_softmax(1)):
            g = torch.randn_like(x)
            expected = torch.autograd.grad(fn(x), x, g)[0]
            actual = torch.autograd.grad(fn(y), y, g.aurora())[0]
            torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=2e-5)
        for fn in (lambda z: z.sum((0, 2)), lambda z: z.mean((0, 1), True),
                   lambda z: z.amax((0, 2)), lambda z: z.amin(1),
                   lambda z: z.max(1).indices, lambda z: z.min(-1).values,
                   lambda z: z.argmax(0), lambda z: torch.linalg.vector_norm(z, dim=1)):
            torch.testing.assert_close(fn(y).cpu(), fn(x))
        out = F.dropout(torch.ones(1024, device="aurora", requires_grad=True), p=0.5)
        self.assertEqual(set(out.cpu().tolist()), {0., 2.})
        out.sum().backward()

    def test_embedding_and_ignore(self):
        ids = torch.tensor([1, 3, 1, 0, 1], dtype=torch.int32)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            table = nn.Embedding(5, 8, padding_idx=0, dtype=dtype, device="aurora")
            for index_type in (torch.int32, torch.int64):
                table.zero_grad(set_to_none=True)
                out = table(ids.to("aurora", index_type))
                torch.testing.assert_close(out.cpu(), table.weight.detach().cpu()[ids])
                out.sum().backward()
                expected = torch.tensor([0, 3, 0, 1, 0], dtype=dtype)
                torch.testing.assert_close(table.weight.grad.cpu(), expected[:, None].expand(5, 8))
        logits = torch.randn(4, 7, requires_grad=True)
        gpu = logits.detach().aurora().requires_grad_()
        ids = torch.tensor([1, 0, -100, 3])
        weight = torch.rand(7)
        ref = F.cross_entropy(logits, ids, weight)
        pred = F.cross_entropy(gpu, ids.aurora(), weight.aurora())
        ref.backward()
        pred.backward()
        torch.testing.assert_close(pred.cpu(), ref)
        torch.testing.assert_close(gpu.grad.cpu(), logits.grad)

    def test_large_reductions_and_addresses(self):
        x = torch.randn(65539)
        y = x.aurora()
        for op in (torch.sum, torch.mean, torch.linalg.vector_norm):
            torch.testing.assert_close(op(y).cpu(), op(x), atol=1e-4, rtol=2e-5)
        ids = torch.arange(2**33, 2**33 + 4, device="aurora")
        torch.testing.assert_close(ids.cpu(), torch.arange(2**33, 2**33 + 4))

    def test_attention_mask(self):
        x = torch.randn(1, 2, 5, 8, requires_grad=True)
        y = x.detach().aurora().requires_grad_()
        mask = torch.ones(5, 5, dtype=torch.bool).tril()
        mask[2] = False
        expected = F.scaled_dot_product_attention(x, x, x, mask)
        actual = F.scaled_dot_product_attention(y, y, y, mask.aurora())
        torch.testing.assert_close(actual.cpu(), expected)
        expected.sum().backward()
        actual.sum().backward()
        torch.testing.assert_close(y.grad.cpu(), x.grad)

    @unittest.skipUnless(hasattr(au, "fused_swiglu"), "requires libaurora_train")
    def test_fused_adamw(self):
        ref = Transformer()
        gpu = copy.deepcopy(ref).to("aurora")
        data = inputs()
        device_data = tuple(t.to("aurora") for t in data)
        cpu_opt = torch.optim.AdamW(ref.parameters(), lr=3e-4, weight_decay=0.01)
        gpu_opt = torch.optim.AdamW(gpu.parameters(), lr=3e-4, weight_decay=0.01, fused=True)
        for _ in range(3):
            backward(ref, data)
            backward(gpu, device_data)
            cpu_opt.step()
            gpu_opt.step()
            for p, q in zip(gpu.parameters(), ref.parameters()):
                torch.testing.assert_close(p.detach().cpu(), q.detach(), rtol=1e-4, atol=3e-5)

    def test_tied_weights_to_aurora(self):
        embed = nn.Embedding(16, 8)
        head = nn.Linear(8, 16, bias=False)
        head.weight = embed.weight
        mod = nn.ModuleList([embed, head]).to("aurora")
        self.assertIs(mod[0].weight, mod[1].weight)
        self.assertEqual(mod[0].weight.device.type, "aurora")
        self.assertEqual(len(list(mod.parameters())), 1)

    def test_strict_rejects_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "Aurora strict mode"):
            torch.atan(torch.ones(2, device="aurora"))

    @unittest.skipUnless(os.getenv("AURORA_TEST_LARGE_BDA"), "requires >4 GiB per buffer")
    def test_large_bda(self):
        a = torch.empty(2**30 + 4096, device="aurora")
        a[:2].fill_(1)
        a[-2:].fill_(7)
        torch.testing.assert_close(a[:2].cpu(), torch.ones(2))
        torch.testing.assert_close(a[-2:].cpu(), torch.full((2,), 7.))

    def test_stream_rng_and_cache(self):
        s, e = au.Stream(), au.Event()
        with au.stream(s):
            self.assertEqual(au.current_stream(), s)
            state = au.get_rng_state()
            a = torch.randn(32, device="aurora")
            au.set_rng_state(state)
            b = torch.randn_like(a)
            e.record(s)
        e.wait(au.current_stream())
        a.record_stream(au.current_stream())
        b.record_stream(au.current_stream())
        torch.testing.assert_close(a.cpu(), b.cpu())
        au.synchronize()
        self.assertTrue(e.query())
        self.assertGreaterEqual(au.max_memory_allocated(), au.memory_allocated())
        del a, b
        au.empty_cache()
        self.assertEqual(au.memory_reserved(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
