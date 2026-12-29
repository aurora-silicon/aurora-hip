"""Run with PYTHONPATH=<cmake-build> python tests/test_privateuse1.py."""

import copy
import os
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
            table(ids.aurora()).sum().backward()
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
