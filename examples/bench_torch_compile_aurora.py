#!/usr/bin/env python3
"""Compare interleaved eager and compiled Aurora training steps, including SGD or AdamW."""

import argparse
import copy
import importlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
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
    result_times = time_steps(step, repeats, steps)
    eager, jit = result_times["eager_ms"], result_times["compiled_ms"]
    fallbacks = ta.cpu_fallback_count() - fallback
    assert fallbacks == 0, fallbacks
    # Effective I/O counts each activation, result and gradient once. It
    # excludes parameters, intermediate traffic and allocator bookkeeping.
    io_bytes = 2 * sum(t.numel() * t.element_size() for t in [*values, result[0]])
    return {
        "model": model.__name__,
        "dtype": str(dtype).split(".")[-1],
        "elements": rows * width,
        **result_times,
        "eager_GBs": io_bytes / eager / 1e6,
        "compiled_GBs": io_bytes / jit / 1e6,
        "kernels": after["fused_kernels_compiled"] - before["fused_kernels_compiled"],
        "ops_fused": after["ops_fused"] - before["ops_fused"],
        "cache_hits": cached["cache_hits"] - after["cache_hits"],
        "max_fwd": forward,
        "max_grad": backward,
        "max_step": update,
        "cpu_fallbacks": fallbacks,
    }


def time_steps(step, repeats, steps):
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
    return {
        "eager_ms": eager,
        "compiled_ms": jit,
        "speedup": eager / jit,
        "samples_ms": {"eager": timings[0], "compiled": timings[1]},
    }


def exact(a, b, *, atol=1e-5, rtol=1e-2):
    for x, y in zip(a, b, strict=True):
        xc, yc = x.detach().cpu(), y.detach().cpu()
        torch.testing.assert_close(xc, yc, atol=atol, rtol=rtol)


def transformer(size, repeats, steps, lora=False, patched=False, hf_mask=False):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    before = ta.compile_stats()
    fallback = ta.cpu_fallback_count()
    layers, width, ff, heads, kv, vocab = {
        "tiny": (2, 256, 768, 4, 2, 2048),
        "125m": (12, 768, 2048, 12, 4, 32000),
    }[size]
    config = Qwen3Config(
        num_hidden_layers=layers,
        hidden_size=width,
        intermediate_size=ff,
        num_attention_heads=heads,
        num_key_value_heads=kv,
        head_dim=64,
        vocab_size=vocab,
        max_position_embeddings=1024,
        use_cache=False,
        tie_word_embeddings=size == "tiny",
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).train()
    if lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    models = [m.to("aurora") for m in (model, copy.deepcopy(model))]
    if patched:
        for m in models:
            ta.patch_hf(m)
    funcs = [models[0], torch.compile(models[1], backend="aurora", fullgraph=False)]
    params = [[p for p in m.parameters() if p.requires_grad] for m in models]
    optimizers = [torch.optim.AdamW(ps, lr=1e-4, foreach=False) for ps in params]
    ids = torch.randint(vocab, (2, 128)).to("aurora")
    # These batches are unpadded and unpacked. Specify causal SDPA directly
    # unless measuring HF's additional data-dependent packing check.
    mask = None if hf_mask else {"full_attention": None}

    def step(k):
        optimizers[k].zero_grad(set_to_none=True)
        out = funcs[k](input_ids=ids, labels=ids, attention_mask=mask)
        out.loss.backward()
        optimizers[k].step()
        return out.loss.detach()

    def parity(strict=True):
        losses = [step(k) for k in (0, 1)]
        exact(losses[:1], losses[1:], atol=1e-4 if strict else 2e-3, rtol=1e-4 if strict else 2e-3)
        tol = (1e-5, 1e-2) if strict else (2e-2, 5e-2)
        exact(*([p.grad for p in ps] for ps in params), atol=tol[0], rtol=tol[1])
        exact(*params, atol=tol[0], rtol=tol[1])
        return losses[0].item()

    loss = parity(strict=True)
    for k in (0, 1):
        step(k)
        step(k)
    result = time_steps(step, repeats, steps)
    final_loss = parity(strict=False)
    stats = ta.compile_stats()
    fallbacks = ta.cpu_fallback_count() - fallback
    assert not fallbacks and stats["ops_fused"] > before["ops_fused"], (fallbacks, stats)
    if patched:
        for m in models:
            ta.unpatch_hf(m)
    return {
        "model": f"Qwen3-{size}",
        "dtype": "bfloat16",
        "lora": lora,
        "patched": patched,
        "hf_mask": hf_mask,
        "loss": loss,
        "final_loss": final_loss,
        "exact": True,
        "cpu_fallbacks": fallbacks,
        "ops_fused": stats["ops_fused"] - before["ops_fused"],
        **result,
    }


class ReplayBlock(nn.Module):
    """Small residual projections expose dispatch time without large GEMMs."""

    def forward(self, x, weight):
        for _ in range(8):
            x = x + F.relu(x @ weight) * 0.125
        return x


def replay_block(repeats, steps):
    before = ta.compile_stats()
    fallback = ta.cpu_fallback_count()
    block = ReplayBlock()
    funcs = [block, ta.compile(block, mode="reduce-overhead")]
    weight = (torch.randn(64, 64) * 0.125).to("aurora", torch.bfloat16)
    inputs = [torch.randn(64, 64).to("aurora", torch.bfloat16) for _ in range(2)]

    def step(k):
        x = inputs[0].detach().requires_grad_()
        out = funcs[k](x, weight)
        out.backward(inputs[1])
        return out.detach(), x.grad

    for _ in range(5):
        inputs[0].copy_(torch.randn_like(inputs[0]))
        exact(step(0), step(1))
    mallocs = ta.hip_malloc_count()
    result = time_steps(step, repeats, steps)
    stats = ta.compile_stats()
    fallbacks = ta.cpu_fallback_count() - fallback
    assert not fallbacks and stats["graph_replays"] > before["graph_replays"], (fallbacks, stats)
    assert ta.hip_malloc_count() == mallocs
    return {
        "model": "ReplayBlock",
        "dtype": "bfloat16",
        "exact": True,
        "cpu_fallbacks": fallbacks,
        "graph_captures": stats["graph_captures"] - before["graph_captures"],
        "graph_replays": stats["graph_replays"] - before["graph_replays"],
        "steady_hip_mallocs": ta.hip_malloc_count() - mallocs,
        **result,
    }


def restart():
    # Measure module loading alone, excluding Python import and device startup.
    source = next(iter(importlib.import_module("torch_aurora.compile")._cache))
    probe = """
import json, sys, time, torch, torch_aurora as ta
source = sys.stdin.read()
ta.synchronize()
start = time.perf_counter()
ta._C.jit_compile(source, "fused")
elapsed = 1000 * (time.perf_counter() - start)
print(json.dumps({"ms": elapsed, **ta._C.jit_cache_stats()}))
"""
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, AURORA_JIT_CACHE_DIR=cache, AURORA_JIT_CACHE="1")
        cold, warm = [
            json.loads(
                subprocess.check_output(
                    [sys.executable, "-c", probe],
                    input=source,
                    text=True,
                    env=env,
                )
            )
            for _ in range(2)
        ]
    assert cold["disk_cache_misses"] == 1 and cold["disk_cache_hits"] == 0, cold
    assert warm["disk_cache_hits"] == 1 and warm["disk_cache_misses"] == 0, warm
    assert warm["ms"] < 5, warm
    return {"model": "JIT restart", "cold": cold, "warm": warm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Raise on the first CPU fallback")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--all", action="store_true", help="Run the six blocks and full Transformer checks")
    parser.add_argument("--full-transformer", action="store_true", help="Run Qwen3, graph and restart checks")
    parser.add_argument("--size", choices=("tiny", "125m"), default="tiny")
    parser.add_argument("--lora", action="store_true", help="Train PEFT LoRA adapters on Qwen3")
    parser.add_argument("--patch-hf", action="store_true", help="Use patch_hf on both Qwen3 models")
    parser.add_argument(
        "--hf-mask", action="store_true", help="Include HF's automatic packed-sequence detection"
    )
    args = parser.parse_args()
    if min(args.repeats, args.steps) < 1:
        parser.error("--repeats and --steps must be positive")
    torch.manual_seed(2026)
    ta.strict_mode(args.strict)
    if args.patch_hf:
        # Native RMSNorm otherwise accumulates weight gradients via atomics.
        torch.use_deterministic_algorithms(True)
    results = []
    blocks = args.all or not args.full_transformer
    if blocks and not args.json:
        print(
            "model          dtype     eager ms   JIT ms  speedup  kernels  max fwd  max grad  max step  GB/s (eager/JIT)  cpu_fallbacks"
        )
    for model in (GatedResidual, DeltaGate, Huber) if blocks else ():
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
    if args.all or args.full_transformer:
        for check in (
            lambda: transformer(args.size, args.repeats, args.steps, args.lora, args.patch_hf, args.hf_mask),
            lambda: replay_block(args.repeats, args.steps),
            restart,
        ):
            row = check()
            results.append(row)
            if not args.json:
                print(json.dumps(row), flush=True)
    if args.json:
        print(json.dumps({"device": ta.get_device_name(), "stats": ta.compile_stats(), "results": results}))


if __name__ == "__main__":
    main()
