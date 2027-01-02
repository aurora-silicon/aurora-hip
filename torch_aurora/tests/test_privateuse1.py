"""Run with PYTHONPATH=<cmake-build> python tests/test_privateuse1.py."""

import copy
import importlib.util
import io
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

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

    def test_cross_attention(self):
        mask = torch.ones(2, 1, 1, 5, dtype=torch.bool)
        mask[0, ..., -2:] = False
        self.compare_grad(lambda q, k, v, m: F.scaled_dot_product_attention(q, k, v, m),
                          torch.randn(2, 3, 9, 8), torch.randn(2, 3, 5, 8),
                          torch.randn(2, 3, 5, 8), mask)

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

    def test_device_properties(self):
        free, total = au._C.mem_get_info()
        props = au._C.device_properties()
        self.assertEqual(set(props), {"name", "total_memory", "multi_processor_count",
                                      "major", "minor", "warp_size", "gcn_arch_name"})
        self.assertTrue(0 <= free <= total and total > 0)
        self.assertTrue(props["name"] and props["warp_size"] > 0 and props["total_memory"] > 0)
        self.assertTrue(au._C.is_bf16_supported())

    def test_accelerator_allocator(self):
        accelerator = torch.accelerator
        accelerator.empty_cache()
        baseline = accelerator.memory_allocated()
        x = torch.ones(32, device="aurora")
        self.assertEqual(accelerator.memory_allocated(), baseline + x.nbytes)
        self.assertEqual(accelerator.memory_reserved(), au.memory_reserved())
        accelerator.reset_peak_memory_stats()
        self.assertEqual(accelerator.max_memory_allocated(), au.memory_allocated())
        self.assertEqual(accelerator.get_memory_info()[1], au._C.mem_get_info()[1])
        del x
        accelerator.empty_cache()
        self.assertEqual(accelerator.memory_allocated(), baseline)

    def test_event_and_peak_stats(self):
        self.assertEqual(au.default_stream(), au.current_stream())
        start, stop = au.Event(enable_timing=True), au.Event(enable_timing=True)
        au.reset_peak_memory_stats()
        before = au.memory_stats()
        start.record()
        x = torch.ones(1024, device="aurora")
        stop.record(au.current_stream())
        stop.synchronize()
        self.assertTrue(start.query() and stop.query())
        self.assertGreaterEqual(start.elapsed_time(stop), 0)
        self.assertEqual(au.memory_allocated(), before["active_bytes"] + x.nbytes)
        self.assertEqual(au.memory_reserved(), au.max_memory_reserved())
        del x
        after = au.memory_stats()
        self.assertEqual(after["active_bytes"], before["active_bytes"])
        self.assertEqual(after["peak_active_bytes"], au.max_memory_allocated())
        self.assertGreater(after["num_allocs"], before["num_allocs"])
        self.assertGreater(after["num_frees"], before["num_frees"])
        au.empty_cache()
        au.reset_peak_memory_stats()
        self.assertEqual(au.max_memory_reserved(), au.memory_reserved())

    def test_explicit_pinning(self):
        x = torch.arange(16)
        self.assertTrue(x.pin_memory("aurora").is_pinned("aurora"))
        loader = torch.utils.data.DataLoader(x, batch_size=4, pin_memory=True,
                                            pin_memory_device="aurora", num_workers=1,
                                            multiprocessing_context="spawn")
        for batch, expected in zip(loader, x.chunk(4), strict=True):
            self.assertTrue(batch.is_pinned())
            torch.testing.assert_close(batch.to("aurora", non_blocking=True).cpu(), expected)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "requires PyTorch with Gloo")
    def test_gloo_ddp(self):
        script = Path(__file__).resolve().parents[2] / "examples/train_ecosystem_trl_diffusers.py"
        subprocess.run([sys.executable, str(script), "--suite", "ddp", "--strict", "--json"],
                       check=True, timeout=120)

    def test_pinned_loader(self):
        x = torch.arange(64).view(8, 8)
        loader = torch.utils.data.DataLoader(x, batch_size=4, pin_memory=True)
        for i, batch in enumerate(loader):
            self.assertTrue(batch.is_pinned())
            gpu = batch.to("aurora", non_blocking=True)
            host = torch.empty_like(batch, pin_memory=True)
            host.copy_(gpu, non_blocking=True)
            au.synchronize()
            torch.testing.assert_close(host, x[4*i:4*i+4])
            for src in (batch.t(), batch.clone()):
                gpu = src.to("aurora", dtype=torch.float32, non_blocking=True)
                target = torch.empty(src.size(1), src.size(0), dtype=src.dtype, pin_memory=True).t()
                target.copy_(gpu, non_blocking=True)
                torch.testing.assert_close(target, src)

    def test_save_load(self):
        x = torch.randn(4, 7)
        stream = io.BytesIO()
        torch.save({"param": x.aurora()}, stream)
        stream.seek(0)
        y = torch.load(stream, map_location="aurora", weights_only=True)["param"]
        self.assertEqual(y.device.type, "aurora")
        torch.testing.assert_close(y.cpu(), x)

    def test_grad_scaler(self):
        for fused in (False, True):
            net = nn.Linear(4, 2).aurora()
            opt = torch.optim.AdamW(net.parameters(), lr=0.01, fused=fused)
            sc = torch.amp.GradScaler("aurora", init_scale=8., growth_interval=2)
            for expected, overflow in ((8., False), (16., False), (8., True), (8., False)):
                opt.zero_grad()
                old = net.weight.detach().cpu()
                with torch.autocast("aurora", dtype=torch.float16):
                    out = net(torch.ones(3, 4, device="aurora"))
                    self.assertEqual(out.dtype, torch.float16)
                    loss = out.sum()
                sc.scale(loss).backward()
                if overflow:
                    net.bias.grad[0] = float("inf")
                sc.step(opt)
                sc.update()
                self.assertEqual(sc.get_scale(), expected)
                self.assertEqual(torch.equal(old, net.weight.detach().cpu()), overflow)
            self.assertEqual(opt.state[net.weight]["step"].item(), 3)
        found = torch.zeros((), device="aurora")
        inv = torch.full((), .25, device="aurora")
        xs = [torch.tensor([[4., 8.], [0., float("nan")]], dtype=dt).aurora().t()
              for dt in (torch.float16, torch.bfloat16, torch.float32)]
        torch._amp_foreach_non_finite_check_and_unscale_(xs, found, inv)
        self.assertEqual(found.item(), 1.)
        for x in xs:
            self.assertEqual(x[1, 0].item(), 2.)

    def test_amp_graph(self):
        grad = torch.ones(10, device="aurora", dtype=torch.float16)
        inv = torch.full((), .5, device="aurora")
        scale = torch.full((), 8., device="aurora")
        found = torch.zeros((), device="aurora")
        tracker = torch.zeros((), dtype=torch.int32, device="aurora")
        graph = au.Graph()
        with au.graph(graph):
            torch._amp_foreach_non_finite_check_and_unscale_([grad], found, inv)
            torch._amp_update_scale_(scale, tracker, found, 2., .5, 2)
        graph.replay()
        self.assertEqual((scale.item(), grad[0].item(), tracker.item(), found.item()), (8., .5, 1, 0.))
        grad[0] = float("inf")
        graph.replay()
        self.assertEqual((scale.item(), tracker.item(), found.item()), (4., 0, 1.))

    def test_padded_qwen(self):
        try:
            from transformers import Qwen3Config, Qwen3ForCausalLM
        except ImportError as exc:
            self.skipTest(str(exc))
        cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=16, max_position_embeddings=64, use_cache=False)
        ref = Qwen3ForCausalLM(cfg)
        net = copy.deepcopy(ref).aurora()
        tokens = torch.randint(1, 128, (2, 16))
        mask = torch.ones_like(tokens)
        mask[0, -3:] = 0
        mask[1, -1:] = 0
        targets = tokens.masked_fill(mask == 0, -100)
        loss = net(input_ids=tokens.aurora(), attention_mask=mask.aurora(),
                   labels=targets.aurora()).loss
        loss.backward()
        expected = ref(input_ids=tokens, attention_mask=mask, labels=targets).loss
        torch.testing.assert_close(loss.detach().cpu(), expected.detach(), atol=2e-5, rtol=2e-5)
        self.assertTrue(torch.isfinite(net.lm_head.weight.grad).all().item())

    def compare_grad(self, fn, *inputs):
        def run(device):
            xs = [x.to(device).detach().requires_grad_(x.is_floating_point()) for x in inputs]
            y = fn(*xs)
            grad = torch.arange(y.numel(), dtype=torch.float32).reshape(y.shape) / max(1, y.numel())
            y.backward(grad.to(device, dtype=y.dtype))
            return [y.detach().cpu()] + [x.grad.cpu() for x in xs if x.requires_grad]
        ref, gpu = run("cpu"), run("aurora")
        for actual, expected in zip(gpu, ref, strict=True):
            torch.testing.assert_close(actual, expected)

    def test_advanced_index(self):
        x = torch.randn(3, 4, 5, 6)
        i = torch.tensor([[0], [-1]])
        j = torch.tensor([2, 1, 0])
        self.compare_grad(lambda a, b, c: a[b, :, c], x, i, j)
        self.compare_grad(lambda a, b, c: a[:, b, c], x, i, j)
        self.compare_grad(lambda a, b, c: a[b, c, b, c], x, i, j)
        self.compare_grad(lambda a, b: a[b], x, torch.tensor([True, False, True]))

    def test_gather_scatter(self):
        x = torch.randn(3, 5)
        ids = torch.tensor([[0, 1], [4, 0], [2, 1]])
        src = torch.randn(3, 2)
        self.compare_grad(lambda a, b: a.gather(-1, b), x, ids)
        self.compare_grad(lambda a, b, c: a.clone().scatter_(1, b, c), x, ids, src)
        self.compare_grad(lambda a, b, c: a.clone().scatter_add_(1, b, c), x, ids * 0, src)
        self.compare_grad(lambda a, b, c: a.clone().index_add_(1, b, c, alpha=2.),
                          x, torch.tensor([3, 3]), src)
        for accum in (False, True):
            self.compare_grad(lambda a, b, c, d: a.clone().index_put_((b, c), d, accumulate=accum),
                              x, torch.tensor([0, 0 if accum else 1]), torch.tensor([2, 2]), src[0])
        self.compare_grad(lambda a, b: a.gather(-1, b), x.bfloat16(), ids * 0)
        wide = torch.tensor([2**40, 2**34, -5, -2**40])
        target = torch.zeros(2, dtype=torch.long)
        idx = torch.tensor([0, 0, 1, 0])
        torch.testing.assert_close(target.aurora().scatter_add_(0, idx.aurora(), wide.aurora()).cpu(),
                                   target.scatter_add_(0, idx, wide))

    def test_routing(self):
        x = torch.randperm(105).view(3, 5, 7)
        for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64):
            a = x.to(dt)
            if dt == torch.int64:
                a = a + 2**40
            for dim in (0, 1, -1):
                for descending in (True, False):
                    top = a.aurora().topk(2, dim, largest=descending, sorted=False)
                    ref = a.topk(2, dim, largest=descending)
                    torch.testing.assert_close(top.values.cpu().sort(dim).values,
                                               ref.values.sort(dim).values)
                    vals, ids = a.aurora().sort(dim, descending=descending)
                    expected = a.sort(dim, descending=descending)
                    torch.testing.assert_close(vals.cpu(), expected.values)
                    torch.testing.assert_close(ids.cpu(), expected.indices)
                    torch.testing.assert_close(a.aurora().argsort(dim, descending=descending).cpu(),
                                               expected.indices)
        self.compare_grad(lambda a: a.topk(1, -1).values, x.float())
        self.compare_grad(lambda a: a.topk(2, 1).values, x.float())
        self.compare_grad(lambda a: a.sort(-1).values, x.float())
        ties = torch.tensor([1., 1., float("nan"), 0., 0.])
        torch.testing.assert_close(ties.aurora().argsort(stable=True).cpu(),
                                   ties.argsort(stable=True))

    def test_sampling(self):
        p = torch.tensor([[0., 1., 3., 0.], [1., 0., 0., 1.]])
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            probs = p.to(dtype).aurora()
            gen = torch.Generator(device="aurora").manual_seed(12)
            samples = torch.multinomial(probs, 2, generator=gen)
            self.assertTrue(torch.all(p.gather(1, samples.cpu()) > 0))
            self.assertTrue(torch.all(samples.cpu()[:, 0] != samples.cpu()[:, 1]))
            gen.manual_seed(12)
            repeated = torch.multinomial(probs, 2, generator=gen)
            torch.testing.assert_close(samples.cpu(), repeated.cpu())
            draws = torch.multinomial(probs[0], 2048, replacement=True)
            bins = torch.bincount(draws, minlength=5)
            torch.testing.assert_close(bins.cpu(), torch.bincount(draws.cpu(), minlength=5))
            self.assertTrue(0.70 < bins[2].item() / 2048 < 0.80)
            torch.testing.assert_close(probs.cpu(), p.to(dtype))
        vocab = torch.zeros(2, 151936)
        vocab[:, -2] = 1.
        gpu_vocab = vocab.aurora()
        torch.testing.assert_close(torch.multinomial(gpu_vocab, 1).cpu(),
                                   torch.full((2, 1), vocab.size(1) - 2))
        torch.testing.assert_close(gpu_vocab.cpu(), vocab)
        wide = torch.tensor([2**40, 2**40 + 1], device="aurora")
        self.assertEqual(wide.max(0).values.item(), 2**40 + 1)
        ids, wt = torch.tensor([2, 0, 2]), torch.tensor([1., .5, 4.])
        torch.testing.assert_close(torch.bincount(ids.aurora(), wt.aurora()).cpu(),
                                   torch.bincount(ids, wt))

    def test_scan_and_mask(self):
        x = torch.randn(35, 37)
        mask = torch.rand(1, 37) > .4
        self.compare_grad(lambda a, b: a.masked_select(b), x, mask)
        self.compare_grad(lambda a: a.flip((0, 1)), x)
        self.compare_grad(lambda a: a.cumprod(1), torch.randn(3, 4))
        self.compare_grad(lambda a: a.nan_to_num(), torch.tensor([float("inf"), 3., float("nan")]))
        for a in (x > 0, x.t() > 0, torch.zeros(2, 4), torch.empty(0), torch.tensor(1)):
            torch.testing.assert_close(a.aurora().nonzero().cpu(), a.nonzero())
        for a in (torch.randn(4, 5), torch.arange(20).view(4, 5)):
            torch.testing.assert_close(a.aurora().cumprod(0).cpu(), a.cumprod(0))
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            a = torch.tensor([float("inf"), -float("inf"), float("nan"), 1.], dtype=dt)
            torch.testing.assert_close(a.aurora().nan_to_num().cpu(), a.nan_to_num())
            torch.testing.assert_close(a.aurora().nan_to_num_(3, 4, -4).cpu(), a.nan_to_num(3, 4, -4))

    def check_module(self, ref, shape, dtype, autocast=False):
        cpu = torch.randn(shape).to(dtype).float().requires_grad_()
        if not autocast:
            ref.to(dtype).float()
        gpu = copy.deepcopy(ref).to("aurora", dtype=torch.float32 if autocast else dtype)
        x = cpu.detach().to("aurora", dtype=torch.float32 if autocast else dtype).requires_grad_()
        y = ref(cpu)
        with torch.autocast("aurora", dtype=dtype, enabled=autocast):
            z = gpu(x)
        self.assertEqual(z.dtype, dtype)
        grad = torch.randn_like(y).to(dtype).float()
        y.backward(grad)
        z.backward(grad.to("aurora", dtype=dtype))
        tol = {torch.float32: 3e-5, torch.float16: .01, torch.bfloat16: .08}[dtype]
        for a, b in [(z, y), (x.grad, cpu.grad)] + [
                (p.grad, q.grad) for p, q in zip(gpu.parameters(), ref.parameters(), strict=True)]:
            torch.testing.assert_close(a.detach().cpu().float(), b.detach(), atol=tol, rtol=tol)

    def test_convolutions(self):
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            self.check_module(nn.Conv1d(4, 6, 3, stride=2, padding=1), (2, 4, 17), dt)
            self.check_module(nn.Conv1d(4, 4, 4, padding=3, groups=4, bias=False), (2, 4, 11), dt)
            self.check_module(nn.Conv2d(4, 6, (2, 3), stride=(2, 1), padding=(0, 2),
                                        dilation=(1, 2), groups=2), (2, 4, 8, 9), dt)
            if dt != torch.float32:
                self.check_module(nn.Conv1d(4, 6, 3), (2, 4, 13), dt, autocast=True)
                self.check_module(nn.Conv2d(3, 8, 4, 4), (2, 3, 8, 8), dt, autocast=True)

    @unittest.skipUnless(hasattr(torch.ops.aurora, "fp8_caps"), "requires libaurora_fp8")
    def test_fp8_codec(self):
        ops = torch.ops.aurora
        caps = ops.fp8_caps()
        self.assertEqual(len(caps), 4)
        self.assertTrue(all(bit in (0, 1) for bit in caps[:3]))
        self.assertGreaterEqual(caps[3], 0)
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            src = torch.randn(5, 259).to(dt)
            src[0].zero_()
            for block in (128, 0):
                with self.subTest(dtype=dt, block=block):
                    packed, scales = ops.fp8_quantize_e4m3(src.aurora(), block)
                    self.assertEqual(packed.dtype, torch.uint8)
                    self.assertEqual(packed.shape, src.shape)
                    self.assertEqual(scales.dtype, torch.float32)
                    self.assertEqual(scales.shape, (5, 3 if block else 1))
                    groups = src.float().split(block or src.size(1), dim=1)
                    ref = torch.stack([g.abs().amax(1) / 448 for g in groups], dim=1)
                    ref[0].fill_(1)
                    torch.testing.assert_close(scales.cpu(), ref, atol=1e-9, rtol=1e-6)
                    scale = ref.repeat_interleave(block or src.size(1), 1)[:, :src.size(1)]
                    # The codec rounds the exact ratio. Dividing in FP32 first
                    # can move values just beside a midpoint onto the tie.
                    lut = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
                    mid = (lut[1:] + lut[:-1]) * .5
                    mag = src.double().abs() / scale.double()
                    code = torch.bucketize(mag, mid)
                    tie = mag == mid[code.clamp_max(125)]
                    code += tie & (code % 2 == 1)
                    expected = (code + src.signbit().long() * 128).byte()
                    torch.testing.assert_close(packed.cpu(), expected)
                    dense = ops.fp8_dequantize_e4m3(packed, scales, dt, block)
                    decoded = expected.view(torch.float8_e4m3fn).float() * scale
                    torch.testing.assert_close(dense.cpu(), decoded.to(dt))
        with self.assertRaises(RuntimeError):
            ops.fp8_quantize_e4m3(src.aurora(), 64)
        with self.assertRaises(RuntimeError):
            ops.fp8_dequantize_e4m3(packed, scales, torch.float32, 128)

    @unittest.skipUnless(hasattr(torch.ops.aurora, "fp8_linear"), "requires libaurora_fp8")
    def test_fp8_linear(self):
        ops = torch.ops.aurora
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            for block, shape in [(0, (131,)), (128, (2, 6, 131))]:
                x = torch.randn(shape).aurora().requires_grad_()
                w = (torch.randn(17, 131) * .1).aurora().requires_grad_()
                b = torch.randn(17).aurora().requires_grad_()
                packed, scales = ops.fp8_quantize_e4m3(w.detach().to(dt), block)
                dense = ops.fp8_dequantize_e4m3(packed, scales, dt, block).cpu().float()
                for train in (False, True):
                    with self.subTest(dtype=dt, train=train, shape=shape):
                        with torch.amp.autocast("aurora", dtype=dt, enabled=dt != torch.float32):
                            y = (ops.fp8_linear_train(x, w, b, block) if train else
                                 ops.fp8_linear(x, packed, scales, b, block))
                        self.assertEqual(y.dtype, dt)
                        self.assertEqual(y.shape, (*shape[:-1], 17))
                        dy = torch.randn_like(y.cpu())
                        grads = torch.autograd.grad(y, (x, b, w) if train else (x, b), dy.aurora())
                        xc = x.detach().cpu().to(dt).float()
                        bc = b.detach().cpu().to(dt).float()
                        expected = [F.linear(xc, dense, bc), dy.float() @ dense,
                                    dy.float().reshape(-1, 17).sum(0)]
                        if train:
                            expected.append(dy.float().reshape(-1, 17).t() @ xc.reshape(-1, 131))
                        tol = {torch.float32: 1e-5, torch.float16: .003, torch.bfloat16: .02}[dt]
                        for actual, ref in zip((y, *grads), expected, strict=True):
                            torch.testing.assert_close(actual.detach().cpu().float(), ref,
                                                       atol=tol, rtol=tol)
                        self.assertTrue(all(g.dtype == torch.float32 for g in grads))
        with self.assertRaises(RuntimeError):
            ops.fp8_linear(x, packed, scales, b[:-1], block)
        # The gradient must use the packed weight from forward even if the
        # master parameter changes before backward.
        y = ops.fp8_linear_train(x, w, None, 128)
        with torch.no_grad():
            w.zero_()
        dx, = torch.autograd.grad(y, (x,), torch.ones_like(y))
        self.assertGreater(dx.cpu().abs().max().item(), 0.)

    @unittest.skipUnless(hasattr(torch.ops.aurora, "fp8_linear_train"), "requires libaurora_fp8")
    def test_fp8_graph(self):
        x = torch.randn(16, 128).aurora().requires_grad_()
        w = torch.randn(32, 128).aurora().requires_grad_()
        dy = torch.randn(16, 32).aurora()

        def step():
            y = torch.ops.aurora.fp8_linear_train(x, w, None, 128)
            return (y, *torch.autograd.grad(y, (x, w), dy))

        step()
        graph = au.Graph()
        with au.graph(graph):
            captured = step()
        for _ in range(2):
            with torch.no_grad():
                w.copy_(torch.randn(w.shape))
                x.copy_(torch.randn(x.shape))
            graph.replay()
            for actual, expected in zip(captured, step(), strict=True):
                torch.testing.assert_close(actual.cpu(), expected.cpu())

    @unittest.skipIf(importlib.util.find_spec("aurora_training") is None, "requires aurora-training")
    def test_fp8_patch_hf(self):
        model = nn.Module()
        model.q_proj = nn.Linear(128, 16)
        model.other = nn.Linear(16, 16)
        model.q_proj.bias.requires_grad_(False)
        model.aurora().eval()
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            au.patch_hf(model, fp8=True, qlora=True)
        with patch.dict(sys.modules, {"torch_aurora.fp8": None}):
            with self.assertRaisesRegex(ImportError, "torch_aurora.fp8"):
                au.patch_hf(model, fp8=True)
        try:
            from torch_aurora.fp8 import FP8Linear
        except ModuleNotFoundError:
            return
        for mode in ("lora", "pretrain"):
            summary = au.patch_hf(model, fp8=True, fp8_mode=mode, fp8_r=4,
                                  fp8_alpha=8., fp8_block_size=0)
            self.assertEqual(summary["fp8"], 1)
            self.assertIsInstance(model.q_proj, FP8Linear)
            self.assertFalse(model.q_proj.training)
            if mode == "lora":
                with torch.no_grad():
                    model.q_proj.lora_B.fill_(.125)
            expected = model.q_proj.to_linear()
            self.assertEqual(au.unpatch_hf(model)["fp8"], 1)
            self.assertIs(type(model.q_proj), nn.Linear)
            self.assertFalse(model.q_proj.training)
            self.assertFalse(model.q_proj.bias.requires_grad)
            self.assertTrue(model.other.weight.requires_grad)
            torch.testing.assert_close(model.q_proj.weight.cpu(), expected.weight.cpu())

    def test_conv3d(self):
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dt):
                self.check_module(nn.Conv3d(4, 6, (2, 3, 2), stride=(2, 1, 2), padding=(1, 2, 1),
                                            dilation=(2, 2, 1), groups=2), (2, 4, 5, 6, 7), dt)
                self.check_module(nn.Conv3d(3, 8, (2, 4, 4), stride=(2, 4, 4), bias=False),
                                  (2, 3, 2, 8, 8), dt, autocast=dt != torch.float32)
        self.compare_grad(lambda x, w: F.conv3d(x, w, padding=1, groups=3),
                          torch.randn(2, 3, 4, 5, 6).transpose(-2, -1), torch.randn(3, 1, 3, 3, 3))

    def test_group_norm(self):
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            self.check_module(nn.GroupNorm(3, 6), (2, 6, 4, 5), dt)
        self.check_module(nn.GroupNorm(2, 4, affine=False), (2, 4, 11), torch.float32)

    def test_interpolation(self):
        for mode, align in [("nearest", None), ("bilinear", False), ("bilinear", True)]:
            for shape, size in [((2, 3, 4, 5), (8, 10)), ((1, 2, 5, 3), (2, 7)),
                                ((2, 1, 1, 8), (7, 1))]:
                with self.subTest(mode=mode, align=align, size=size):
                    self.compare_grad(lambda x: F.interpolate(x, size=size, mode=mode,
                                                             align_corners=align),
                                      torch.randn(shape).transpose(2, 3))
            self.compare_grad(lambda x: F.interpolate(x, scale_factor=(1.7, 2.3), mode=mode,
                                                      align_corners=align),
                              torch.randn(2, 3, 4, 6))

    def test_video_and_bicubic_interpolation(self):
        for mode, align in [("nearest", None), ("trilinear", False), ("trilinear", True),
                            ("bicubic", False), ("bicubic", True)]:
            dims = 2 if mode == "bicubic" else 3
            for spatial, size in [((3, 4, 5), (6, 8, 10)), ((5, 7, 4), (2, 3, 9)),
                                  ((1, 1, 3), (5, 7, 1)), ((3, 2, 1), (1, 4, 3))]:
                with self.subTest(mode=mode, align=align, spatial=spatial):
                    self.compare_grad(lambda x: F.interpolate(x, size=size[-dims:], mode=mode,
                                                             align_corners=align),
                                      torch.randn(2, 3, *spatial[-dims:]).transpose(-2, -1))
            # Explicit scales may round to unchanged or doubled dimensions.
            for factors in ((1.2, 1.1, 1.1), (2.1, 1.4, 2.1)):
                self.compare_grad(lambda x: F.interpolate(x, scale_factor=factors[-dims:],
                                                         mode=mode, align_corners=align),
                                  torch.randn(1, 2, *(4, 5, 6)[-dims:]))
            factors = (1.6, 1.7, 2.3)[-dims:]
            for dt in (torch.float32, torch.float16, torch.bfloat16):
                with self.subTest(mode=mode, align=align, dtype=dt):
                    # CPU low-precision interpolation rounds the coefficients.
                    # Aurora accumulates in FP32 and rounds only the result.
                    def interpolate(x):
                        src = x.float() if x.is_cpu else x
                        return F.interpolate(src, scale_factor=factors, mode=mode,
                                             align_corners=align).to(x.dtype)

                    self.compare_grad(interpolate, torch.randn(1, 2, *(4, 5, 6)[-dims:], dtype=dt))

    def test_video_and_bicubic_out(self):
        for name, args in [("nearest3d", []), ("trilinear3d", [False]), ("bicubic2d", [True])]:
            dims = int(name[-2])
            x = torch.randn(1, 2, *(4, 3, 5)[-dims:], requires_grad=True)
            size = (2, 5, 7)[-dims:]
            fwd = getattr(torch.ops.aten, f"upsample_{name}")
            bwd = getattr(torch.ops.aten, f"upsample_{name}_backward")
            expected = fwd(x, size, *args)
            out = torch.empty_like(expected.transpose(-2, -1), device="aurora",
                                   memory_format=torch.contiguous_format).transpose(-2, -1)
            fwd.out(x.detach().aurora(), size, *args, out=out)
            torch.testing.assert_close(out.cpu(), expected.detach())
            grad = torch.randn_like(expected)
            dx = torch.empty(0, device="aurora")
            bwd.grad_input(grad.aurora(), size, x.shape, *args, grad_input=dx)
            torch.testing.assert_close(dx.cpu(), torch.autograd.grad(expected, x, grad)[0])

    def test_training_out_variants(self):
        x = torch.randn(1, 2, 4, 5, requires_grad=True)
        out = torch.empty(1, 2, 7, 8, device="aurora").transpose(2, 3)
        for mode, align in [("nearest", None), ("bilinear", False)]:
            fwd = getattr(torch.ops.aten, f"upsample_{mode}2d")
            bwd = getattr(torch.ops.aten, f"upsample_{mode}2d_backward")
            args = [] if align is None else [align]
            expected = F.interpolate(x, size=(8, 7), mode=mode, align_corners=align)
            fwd.out(x.detach().aurora(), [8, 7], *args, out=out)
            torch.testing.assert_close(out.cpu(), expected.detach())
            grad = torch.randn_like(expected)
            dx = torch.empty_like(x, device="aurora")
            bwd.grad_input(grad.aurora(), [8, 7], x.shape, *args, grad_input=dx)
            torch.testing.assert_close(dx.cpu(), torch.autograd.grad(expected, x, grad)[0])
        src = torch.randn(3, 4)
        lo = torch.randn(4)
        result = torch.empty_like(src, device="aurora")
        torch.clamp_min(src.aurora(), lo.aurora(), out=result)
        torch.testing.assert_close(result.cpu(), torch.clamp_min(src, lo))
        torch.ops.aten.mse_loss.out(src.aurora(), src.aurora(), 0, out=result)
        torch.testing.assert_close(result.cpu(), torch.zeros_like(src))
        dx = torch.empty_like(result)
        torch.ops.aten.mse_loss_backward.grad_input(src.aurora(), src.aurora(), result,
                                                    0, grad_input=dx)
        torch.testing.assert_close(dx.cpu(), 2 * src.square())

    def test_diffusion_losses(self):
        for reduction in ("none", "sum", "mean"):
            self.compare_grad(lambda x, y: F.mse_loss(x, y, reduction=reduction),
                              torch.randn(2, 4, 6, 6), torch.randn(2, 4, 6, 6))
        self.compare_grad(lambda x: F.layer_norm(x, (16,)), torch.randn(2, 7, 16))

    def test_trl_chunked_loss_ops(self):
        x = torch.tensor([-60., -2., -1e-7, 0., 1e-6, 3., 7., 60.])
        self.compare_grad(lambda t: F.softplus(t, beta=1.5, threshold=9), x)
        self.compare_grad(torch.expm1, x[:-1])
        a, b = torch.randn(4, 5), torch.randn(6, 5)
        tile = torch.zeros(4, 9, device="aurora")[:, :6]
        torch.mm(a.aurora(), b.aurora().t(), out=tile)
        torch.testing.assert_close(tile.cpu(), a @ b.t())
        tile.addmm_(a.aurora(), b.aurora().t(), alpha=2, beta=0.5)
        torch.testing.assert_close(tile.cpu(), 2.5 * (a @ b.t()))
        torch.mul(tile, torch.tensor(0.5), out=tile)
        torch.testing.assert_close(tile.cpu(), 1.25 * (a @ b.t()))

    def test_generation_and_reward_ops(self):
        cache = torch.randn(2, 3, 4, 5)
        joined = torch.cat((torch.empty(0, device="aurora"), cache.aurora()), dim=-2)
        torch.testing.assert_close(joined.cpu(), cache)
        tokens = torch.tensor([[1, 5, 2**40], [4, 2**40 + 1, 0]])
        for stop in (torch.tensor([2**40 + 1, 1]), torch.empty(0, dtype=torch.long)):
            for invert in (False, True):
                actual = torch.isin(tokens.aurora(), stop.aurora(), invert=invert)
                torch.testing.assert_close(actual.cpu(), torch.isin(tokens, stop, invert=invert))
        x = torch.tensor([-7, 8, -2, 3, 2**40 + 1])
        y = torch.tensor([3, -3, -3, 2, 5])
        torch.testing.assert_close((x.aurora() // y.aurora()).cpu(), x // y)
        torch.testing.assert_close((x.aurora() // -3).cpu(), x // -3)
        values = torch.tensor([1., -1., 0., .4, -.4])
        torch.testing.assert_close((values.aurora() // 0.1).cpu(), values // 0.1)
        found = torch.empty_like(tokens, device="aurora", dtype=torch.bool)
        torch.isin(tokens.aurora(), y.aurora(), out=found)
        torch.testing.assert_close(found.cpu(), torch.isin(tokens, y))
        rewards = torch.tensor([[1., 2.], [float("nan"), -5.]])
        for fn in (torch.nansum, torch.nanmean):
            torch.testing.assert_close(fn(rewards.aurora(), 1).cpu(), fn(rewards, 1))
        for fn in (torch.min, torch.max):
            torch.testing.assert_close(fn(y.aurora()).cpu(), fn(y))

    def test_grpo_step(self):
        net = nn.Linear(16, 64).aurora()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, fused=True)
        before = net.weight.detach().cpu()
        x = torch.randn(12, 16, device="aurora")
        with torch.no_grad():
            logits = net(x)
            tokens = torch.multinomial(logits.softmax(-1), 1)
            old = logits.log_softmax(-1).gather(-1, tokens)
            ref = old + .01
        logp = net(x).log_softmax(-1).gather(-1, tokens)
        ratio = (logp - old).exp()
        advantage = torch.randn_like(old)
        kl = (ref - logp).exp() - (ref - logp) - 1
        surrogate = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
        loss = (.04 * kl - surrogate).mean()
        loss.backward()
        opt.step()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertFalse(torch.equal(net.weight.detach().cpu(), before))

    @unittest.skipUnless(hasattr(au, "fused_swiglu"), "requires libaurora_train")
    @patch.dict(os.environ, ACCELERATE_TORCH_DEVICE="aurora")
    def test_trainer_step(self):
        try:
            import accelerate  # noqa: F401
            from transformers import Qwen3Config, Qwen3ForCausalLM, Trainer, TrainingArguments
        except ImportError as exc:
            self.skipTest(str(exc))
        cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=16, max_position_embeddings=64, use_cache=False)
        rows = []
        for length in (12, 14, 10, 11):
            tokens = torch.randint(1, 128, (16,))
            mask = torch.arange(16) < length
            rows.append(dict(input_ids=tokens, attention_mask=mask.long(),
                             labels=tokens.masked_fill(~mask, -100)))
        with TemporaryDirectory() as output:
            args = TrainingArguments(output_dir=output, max_steps=1, per_device_train_batch_size=2,
                                     report_to="none", save_strategy="no", optim="adamw_torch_fused",
                                     dataloader_pin_memory=True, disable_tqdm=True)
            trainer = Trainer(model=Qwen3ForCausalLM(cfg), args=args, train_dataset=rows)
            self.assertEqual(trainer.args.device.type, "aurora")
            result = trainer.train()
            self.assertEqual(result.global_step, 1)
            self.assertTrue(0 < result.training_loss < float("inf"))
            self.assertEqual(trainer.model.lm_head.weight.device.type, "aurora")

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
