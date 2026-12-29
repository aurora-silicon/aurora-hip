#!/usr/bin/env python3
"""Exercise real HF MoE training and FSDP2 on Aurora. Run with --suite all --strict."""

import argparse
import copy
from datetime import timedelta
import json
import os
import socket
import statistics
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn import functional as F

import torch_aurora as au


def qwen_moe(experts_impl, large=False):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(123)
    dim, ff, experts, k, seq = (2048, 768, 128, 8, 1024) if large else (128, 128, 8, 2, 64)
    config = Qwen3MoeConfig(
        vocab_size=512, hidden_size=dim, intermediate_size=2 * dim, num_hidden_layers=2,
        num_attention_heads=16 if large else 4, num_key_value_heads=2, num_experts=experts,
        num_experts_per_tok=k, moe_intermediate_size=ff, use_cache=False,
        attn_implementation="sdpa", experts_implementation=experts_impl,
    )
    dtype = torch.bfloat16 if large else torch.float32
    model = Qwen3MoeForCausalLM(config).train().to(device="aurora", dtype=dtype)
    ids = torch.randint(0, config.vocab_size, (1, seq)).to("aurora")
    return model, ids


def moe_step(model, ids, *, check=False):
    model.zero_grad(set_to_none=True)
    hidden = model.get_input_embeddings()(ids)
    if check:
        hidden.retain_grad()
    loss = model(inputs_embeds=hidden, labels=ids).loss
    loss.backward()
    if check:
        result = {"loss": loss.detach().cpu(), "dHidden": hidden.grad.cpu()}
        for i, layer in enumerate(model.model.layers):
            result[f"dRouter.{i}"] = layer.mlp.gate.weight.grad.cpu()
            for name, p in layer.mlp.experts.named_parameters():
                result[f"dExpert.{i}.{name}"] = p.grad.cpu()
        return result


def patch_moe(model):
    summary = au.patch_hf(model, moe=True)
    if summary.get("moe") != 2:
        raise RuntimeError(f"Expected two fused MoE blocks. Check libaurora_moe support. {summary}")


def moe(args):
    au.strict_mode(args.strict)
    start_fallbacks = au.cpu_fallback_count()
    model, ids = qwen_moe(args.hf_experts)
    expected = moe_step(model, ids, check=True)
    patch_moe(model)
    actual = moe_step(model, ids, check=True)
    errors = {}
    for name, value in expected.items():
        # Grouped GEMMs and fused softmax use different FP32 reduction orders.
        torch.testing.assert_close(actual[name], value, atol=2e-7, rtol=1e-5, msg=name)
        key = name.split(".")[0]
        errors[key] = max(errors.get(key, 0), (actual[name] - value).abs().max().item())
    restored = au.unpatch_hf(model)
    assert restored["moe"] == 2
    if args.preset == "qwen3-moe-bench":
        model, ids = qwen_moe(args.hf_experts, large=True)
    # Interleave warm runs on the same parameters. Time only forward + backward,
    # excluding patching, synchronization before each run, and parity readbacks.
    samples = {"hf": [], "patched": []}
    for repeat in range(args.repeats + 1):
        for variant in (("hf", "patched") if repeat % 2 == 0 else ("patched", "hf")):
            if variant == "patched":
                patch_moe(model)
            else:
                au.unpatch_hf(model)
            au.synchronize()
            start = time.perf_counter()
            moe_step(model, ids)
            au.synchronize()
            elapsed = time.perf_counter() - start
            if repeat:
                samples[variant].append(elapsed)
    au.unpatch_hf(model)
    rates = {name: ids.numel() / statistics.median(times) for name, times in samples.items()}
    fallbacks = au.cpu_fallback_count() - start_fallbacks
    if args.strict:
        assert fallbacks == 0
    return dict(preset=args.preset, hf_experts=args.hf_experts, tiny_fp32_max_abs=errors,
                tiny_losses=[expected["loss"].item(), actual["loss"].item()],
                repeats=args.repeats, tokens_per_second=rates, speedup=rates["patched"] / rates["hf"],
                cpu_fallbacks=fallbacks)


class Block(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ff = nn.Sequential(nn.RMSNorm(dim, eps=1e-6), nn.Linear(dim, 2 * dim),
                                nn.SiLU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, s, 3, 4, d // 4).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, s, d))
        return x + self.ff(x)


def fsdp_rank(rank, port, queue):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    au.strict_mode(True)
    torch.use_deterministic_algorithms(True)
    au.register_distributed_backend()
    if not hasattr(au, "is_initialized"):  # Older backends predate DTensor's FakeTensor check.
        au.is_initialized = au.is_available
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, "aurora")
        torch.manual_seed(123)
        model = nn.Sequential(Block(), Block(), nn.RMSNorm(128, eps=1e-6), nn.Linear(128, 32))
        ref = copy.deepcopy(model).to("aurora")
        model.to("aurora")
        for unit in (model[0], model[1], model):
            fully_shard(unit, mesh=mesh, reshard_after_forward=True)
            # Gloo uses SUM. Let FSDP apply the world-size division on Aurora.
            unit.set_force_sum_reduction_for_comms(True)
        assert all(isinstance(p, DTensor) for p in model.parameters())
        local_bytes = sum(p.to_local().untyped_storage().nbytes() for p in model.parameters())
        full_bytes = sum(p.nbytes for p in ref.parameters())
        assert local_bytes * 2 == full_bytes, (local_bytes, full_bytes)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        baseline = torch.optim.AdamW(ref.parameters(), lr=1e-3, foreach=False)
        losses = []
        for _ in range(3):
            # Match the reduction order of the two distinct local microbatches.
            x = torch.randn(2, 2, 32, 128).to("aurora")
            y = torch.randn(2, 2, 32, 32).to("aurora")
            baseline.zero_grad(set_to_none=True)
            expected = []
            for i in range(2):
                loss = F.mse_loss(ref(x[i]), y[i])
                expected.append(loss.detach().cpu())
                (loss / 2).backward()
            baseline.step()
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x[rank]), y[rank])
            loss.backward()
            opt.step()
            torch.testing.assert_close(loss.detach().cpu(), expected[rank], atol=0, rtol=0)
            losses.append(torch.stack(expected).mean().item())
            for p, ref_p in zip(model.parameters(), ref.parameters(), strict=True):
                full = p.detach().full_tensor().cpu()
                torch.testing.assert_close(full, ref_p.detach().cpu(), atol=0, rtol=0)
                peers = [torch.empty_like(full) for _ in range(2)]
                dist.all_gather(peers, full)
                assert torch.equal(peers[0].view(torch.uint8), peers[1].view(torch.uint8))
        assert au.cpu_fallback_count() == 0
        if rank == 0:
            queue.put(dict(ranks=2, steps=3, loss=losses, rank_identical=True,
                           local_bytes=local_bytes, full_bytes=full_bytes,
                           shard_ratio=local_bytes / full_bytes, cpu_fallbacks=0))
    finally:
        dist.destroy_process_group()


def fsdp2():
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    queue = mp.get_context("spawn").SimpleQueue()
    mp.spawn(fsdp_rank, args=(port, queue), nprocs=2)
    return queue.get()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("moe", "fsdp2", "all"), default="all")
    parser.add_argument("--preset", choices=("tiny-moe", "qwen3-moe-bench"), default="tiny-moe")
    parser.add_argument("--hf-experts", choices=("auto", "eager"), default="auto")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    results = {}
    if args.suite in ("all", "moe"):
        results["moe"] = moe(args)
    if args.suite in ("all", "fsdp2"):
        results["fsdp2"] = fsdp2()
    print(json.dumps(results, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
