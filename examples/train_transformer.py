"""Train a causal transformer to predict the next symbol of a cyclic sequence."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from aurora_backend import backend
from aurora_conv import _miopen
from aurora_torch import _backend


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(11, 24)
        self.pre = nn.RMSNorm(24)
        self.qkv = nn.Linear(24, 72, bias=False)
        self.merge = nn.Linear(24, 24, bias=False)
        self.post = nn.LayerNorm(24)
        self.up = nn.Linear(24, 48, bias=False)
        self.gate = nn.Linear(24, 48, bias=False)
        self.down = nn.Linear(48, 24, bias=False)
        self.logits = nn.Linear(24, 11, bias=False)

    def forward(self, tokens):
        batch, length = tokens.shape
        x = self.embedding(tokens)
        packed = self.qkv(self.pre(x)).view(batch, length, 3, 3, 8)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        heads = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.merge(heads.transpose(1, 2).reshape(batch, length, 24))
        norm = self.post(x)
        x = x + self.down(F.silu(self.gate(norm)) * self.up(norm))
        return self.logits(x)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(820)
    cpu = Decoder()
    model = deepcopy(cpu)
    run = torch.compile(model, backend=backend, fullgraph=True)
    opts = [torch.optim.SGD(net.parameters(), lr=.18, momentum=.55) for net in (cpu, model)]
    steps = 18
    worst = 0.

    def compare(a, b):
        nonlocal worst
        torch.testing.assert_close(a, b, atol=2.e-5, rtol=5.e-5)
        worst = max(worst, (a.detach() - b.detach()).abs().max().item())

    def batch(size, length):
        start = torch.randint(11, (size, 1))
        # Direction changes between sequences. After the first token, previous
        # tokens disambiguate the two possible successors of the current one.
        direction = 2 * torch.randint(2, (size, 1)) - 1
        seq = (start + direction * torch.arange(length + 1)) % 11
        return seq[:, :-1], seq[:, 1:]

    def loss(logits, labels):
        return F.cross_entropy(logits[:, 1:].reshape(-1, 11), labels[:, 1:].reshape(-1))

    held, target = batch(16, 9)
    with torch.no_grad():
        initial = loss(cpu(held), target).item()
    with ExitStack() as stack:
        calls = {}
        for obj, names in [(_backend(), ('gemm', 'batched')),
                           (_miopen(), ('rms_forward', 'rms_backward', 'ln_forward', 'ln_backward',
                                        'activate', 'dactivate', 'softmax', 'dsoftmax'))]:
            for name in names:
                calls[name] = stack.enter_context(patch.object(obj, name, wraps=getattr(obj, name)))
        for _ in range(steps):
            tokens, labels = batch(12, 9)
            results = []
            for opt, net in zip(opts, (cpu, run)):
                opt.zero_grad(set_to_none=True)
                logits = net(tokens)
                error = loss(logits, labels)
                error.backward()
                opt.step()
                results.append((logits, error))
            for a, b in zip(*results):
                compare(a, b)
            for a, b in zip(cpu.parameters(), model.parameters()):
                compare(a.grad, b.grad)
                compare(a, b)
        with torch.no_grad():
            logits = run(held)
            compare(logits, cpu(held))
            final = loss(logits, target).item()
            accuracy = (logits[:, 1:].argmax(-1) == target[:, 1:]).float().mean().item()
        counts = {name: op.call_count for name, op in calls.items()}
        expected = dict(gemm=18 * steps + 6, batched=7 * steps + 2,
                        rms_forward=steps + 1, rms_backward=steps, ln_forward=steps + 1,
                        ln_backward=steps, activate=steps + 1, dactivate=steps,
                        softmax=2 * steps + 1, dsoftmax=steps)
        if counts != expected or final >= initial * .5:
            raise AssertionError((initial, final, counts))
    print(f'{steps} updates, evaluation loss {initial:.6f} to {final:.6f}, '
          f'accuracy {accuracy:.2%}, max CPU difference {worst:.3g}, {counts}')


if __name__ == '__main__':
    main()
