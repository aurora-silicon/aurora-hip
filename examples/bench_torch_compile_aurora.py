#!/usr/bin/env python3
"""Compare interleaved eager and compiled Aurora training steps, including SGD."""

import argparse
import json
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

import torch_aurora as ta


class GatedResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x, gate):
        z = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5)
        return x + F.silu(z * self.weight) * gate


class DeltaGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rate = nn.Parameter(torch.full((width,), 0.5))

    def forward(self, state, x):
        dt = F.softplus(x + self.rate)
        decay = torch.exp(-dt)
        delta = torch.sigmoid(x) * (x - state)
        y = decay * state + (1.0 - decay) * delta
        return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + 1e-5)


class Huber(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width))

    def forward(self, x, target):
        residual = torch.tanh(F.silu(x) * self.scale + 0.1 * x) - target
        # Smooth pseudo-Huber loss, reduced independently per training example.
        return (torch.sqrt(1.0 + residual * residual) - 1.0).mean(-1)


def compare(a, b, dtype):
    errors = []
    for x, y in zip(a, b, strict=True):
        x, y = x.cpu().float(), y.cpu().float()
        errors.append((x - y).abs().max().item())
        atol, rtol = (3e-5, 2e-4) if dtype == torch.float32 else (0.025, 0.04)
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol)
    return max(errors)


def bench(model, dtype, repeats, steps):
    rows, width = (4096 if model is Huber else 1024), 1024
    before = ta.compile_stats()
    fallback = ta.cpu_fallback_count()
    modules = [model(width).to("aurora", dtype) for _ in range(2)]
    compiled = torch.compile(modules[1], backend="aurora")
    funcs = [modules[0], compiled]
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.01, foreach=False) for m in modules]
    values = [torch.randn(rows, width).to("aurora", dtype) for _ in range(2)]
    inputs = [[t.detach().requires_grad_() for t in values] for _ in funcs]
    grad_shape = (rows,) if model is Huber else (rows, width)
    upstream = (torch.randn(grad_shape) * 0.03125).to("aurora", dtype)

    def step(k):
        optimizers[k].zero_grad(set_to_none=True)
        for t in inputs[k]:
            t.grad = None
        y = funcs[k](*inputs[k])
        y.backward(upstream)
        optimizers[k].step()
        return y.detach()

    result = [step(k) for k in (0, 1)]
    forward = compare(result[:1], result[1:], dtype)
    grads = [[t.grad for t in (*inputs[k], *modules[k].parameters())] for k in (0, 1)]
    backward = compare(*grads, dtype)
    update = compare(modules[0].parameters(), modules[1].parameters(), dtype)
    after = ta.compile_stats()
    assert after["fused_graphs"] >= before["fused_graphs"] + 2, "Expected forward and backward fusion"
    assert after["ops_fused"] > before["ops_fused"]
    # New outer length exercises Dynamo's transition to a symbolic batch.
    shorter = [t[:-7].detach().requires_grad_() for t in values]
    compiled(*shorter).backward(upstream[:-7])
    cached = ta.compile_stats()
    assert cached["fused_kernels_compiled"] == after["fused_kernels_compiled"], (after, cached)
    assert cached["cache_hits"] > after["cache_hits"]
    for k in (0, 1):
        step(k)
        step(k)
    timings = [[], []]
    for i in range(repeats):
        for k in (i % 2, 1 - i % 2):
            ta.synchronize()
            start = time.perf_counter()
            for _ in range(steps):
                step(k)
            ta.synchronize()
            timings[k].append(1000 * (time.perf_counter() - start) / steps)

    eager, jit = map(statistics.median, timings)
    fallbacks = ta.cpu_fallback_count() - fallback
    assert fallbacks == 0, fallbacks
    # Effective I/O counts each activation, result and gradient once. It
    # excludes parameters, intermediate traffic and allocator bookkeeping.
    io_bytes = 2 * sum(t.numel() * t.element_size() for t in [*values, result[0]])
    return {
        "model": model.__name__,
        "dtype": str(dtype).split(".")[-1],
        "elements": rows * width,
        "eager_ms": eager,
        "compiled_ms": jit,
        "speedup": eager / jit,
        "eager_GBs": io_bytes / eager / 1e6,
        "compiled_GBs": io_bytes / jit / 1e6,
        "kernels": after["fused_kernels_compiled"] - before["fused_kernels_compiled"],
        "ops_fused": after["ops_fused"] - before["ops_fused"],
        "cache_hits": cached["cache_hits"] - after["cache_hits"],
        "max_fwd": forward,
        "max_grad": backward,
        "max_step": update,
        "cpu_fallbacks": fallbacks,
        "samples_ms": {"eager": timings[0], "compiled": timings[1]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Raise on the first CPU fallback")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if min(args.repeats, args.steps) < 1:
        parser.error("--repeats and --steps must be positive")
    torch.manual_seed(2026)
    ta.strict_mode(args.strict)
    results = []
    if not args.json:
        print(
            "model          dtype     eager ms   JIT ms  speedup  kernels  max fwd  max grad  max step  GB/s (eager/JIT)  cpu_fallbacks"
        )
    for model in (GatedResidual, DeltaGate, Huber):
        for dtype in (torch.float32, torch.bfloat16):
            row = bench(model, dtype, args.repeats, args.steps)
            results.append(row)
            if not args.json:
                print(
                    (
                        "{model:14} {dtype:9} {eager_ms:8.3f} {compiled_ms:8.3f} {speedup:7.2f}x "
                        "{kernels:7} {max_fwd:9.2g} {max_grad:9.2g} {max_step:9.2g} "
                        "{eager_GBs:7.1f}/{compiled_GBs:<7.1f}  cpu_fallbacks={cpu_fallbacks}"
                    ).format(**row),
                    flush=True,
                )
    if args.json:
        print(json.dumps({"device": ta.get_device_name(), "stats": ta.compile_stats(), "results": results}))


if __name__ == "__main__":
    main()
