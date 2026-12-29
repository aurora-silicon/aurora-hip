"""Offline, one-step upstream training checks on Aurora.

Install torch-aurora and the optional trl, datasets, peft and diffusers packages.
Run python examples/train_ecosystem_trl_diffusers.py --suite all --strict --json.
All models, data and tokenizer vocabulary are generated locally.
"""

import argparse
import contextlib
import json
import math
import os
import socket
import sys
import tempfile
from datetime import timedelta

import torch
import torch_aurora as au


def trainable(model):
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all(p.device.type == "aurora" for p in params)
    return params, [p.detach().clone() for p in params]


def verify_step(snapshot, loss):
    params, old = snapshot
    assert math.isfinite(loss)
    delta = torch.cat([(p.detach() - q).flatten().float() for p, q in zip(params, old)])
    change = delta.abs().amax().item()
    assert 0 < change < float("inf"), change
    return {"loss": loss, "max_update": change}


def diffusion(dit):
    from diffusers import DDPMScheduler, DiTTransformer2DModel, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model

    if dit:
        net = DiTTransformer2DModel(
            sample_size=8, patch_size=2, in_channels=4, out_channels=4,
            num_layers=1, num_attention_heads=4, attention_head_dim=8,
            num_embeds_ada_norm=32, norm_type="ada_norm_zero",
        )
        kwargs = {"class_labels": torch.tensor([1, 2], device="aurora")}
    else:
        net = UNet2DConditionModel(
            sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
            block_out_channels=(16, 32), norm_num_groups=4, cross_attention_dim=16,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), attention_head_dim=4,
        )
        kwargs = {"encoder_hidden_states": torch.randn(2, 5, 16, device="aurora"),
                  "encoder_attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1]*5], device="aurora")}
    model = get_peft_model(net, LoraConfig(r=4, target_modules=["to_q", "to_v"])).aurora().train()
    snapshot = trainable(model)
    optimizer = torch.optim.AdamW(snapshot[0], lr=0.001)
    scheduler = DDPMScheduler(num_train_timesteps=32)
    latents = torch.randn(2, 4, 8, 8, device="aurora")
    noise = torch.randn_like(latents)
    steps = torch.tensor([3, 7], device="aurora")
    noisy = scheduler.add_noise(latents, noise, steps)
    pred = model(noisy, timestep=steps, **kwargs).sample
    loss = torch.nn.functional.mse_loss(pred, noise)
    loss.backward()
    optimizer.step()
    return verify_step(snapshot, loss.item())


def language(grpo):
    from datasets import Dataset
    from peft import LoraConfig
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    vocab = ["<pad>", "<eos>", "<unk>"] + [str(i) for i in range(125)]
    raw = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token=vocab[0],
                                        eos_token=vocab[1], unk_token=vocab[2])
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
        pad_token_id=0, eos_token_id=1, bos_token_id=2, use_cache=grpo,
    ))
    lora = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    with tempfile.TemporaryDirectory() as output:
        common = dict(output_dir=output, max_steps=1, per_device_train_batch_size=2,
                      activation_checkpointing=False, report_to="none", save_strategy="no",
                      learning_rate=0.001, optim="adamw_torch", disable_tqdm=True,
                      dataloader_pin_memory=True, bf16=False)
        # Transformers' constructor checks a fixed list of GPU names. Accelerate
        # supports PrivateUse1 autocast through its mixed-precision setting.
        if grpo:
            args = GRPOConfig(**common, num_generations=2, max_completion_length=4,
                              top_p=0.95, loss_type="grpo", beta=0.01)
            dataset = Dataset.from_dict({"prompt": ["3 4 5", "6 7"]})

            def reward(completion_ids, **kwargs):
                return [float(sum(ids)) for ids in completion_ids]

            extra = dict(reward_funcs=reward)
        else:
            args = SFTConfig(**common, max_length=32, packing=False)
            dataset = Dataset.from_dict({"input_ids": [[3, 4, 5, 1], [7, 8, 9, 10, 11, 12, 1]]})
            extra = {}
        args.bf16 = True
        trainer = (GRPOTrainer if grpo else SFTTrainer)(
            model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
            peft_config=lora, **extra,
        )
        assert trainer.accelerator.device.type == "aurora"
        assert trainer.accelerator.mixed_precision == "bf16" and trainer.accelerator.native_amp
        snapshot = trainable(trainer.model)
        # Check a real projection during the training forward, independently
        # of the trainer's configuration and FP32 output conversion.
        observed = set()

        def check_precision(module, inputs, output):
            if torch.is_grad_enabled():
                observed.add((output.device.type, output.dtype))

        handle = model.model.layers[0].self_attn.k_proj.register_forward_hook(check_precision)
        try:
            result = trainer.train()
        finally:
            handle.remove()
        assert observed == {("aurora", torch.bfloat16)}, observed
        assert result.global_step == 1
        return {**verify_step(snapshot, result.training_loss), "projection_dtype": "bf16"}


def rank_step(rank, port, strict, queue):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    au.strict_mode(strict)
    au.register_distributed_backend()
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=2, timeout=timedelta(seconds=45))
    try:
        t = torch.tensor([rank + 1.0], device="aurora")
        work = dist.all_reduce(t, async_op=True)
        work.wait()
        assert t.item() == 3
        with au.stream(au.Stream()):
            value = torch.tensor([rank + 1.0], device="aurora")
            collected = torch.empty(2, device="aurora")
            dist.all_gather_into_tensor(collected, value, async_op=True).wait()
            torch.testing.assert_close(collected.cpu(), torch.tensor([1.0, 2.0]))
            dist.reduce_scatter_tensor(value, collected)
            assert value.item() == 2 * (rank + 1)
        t.fill_(rank + 5)
        dist.broadcast(t, src=1)
        assert t.item() == 6
        parts = [torch.full_like(t, i + rank) for i in range(2)]
        dist.reduce_scatter(t, parts)
        assert t.item() == 2 * rank + 1

        # Different initializations test DDP's broadcast. The reference takes
        # a single step with both minibatches accumulated at half weight.
        torch.manual_seed(42)
        reference = torch.nn.Linear(4, 2)
        torch.manual_seed(42 + rank)
        model = DistributedDataParallel(torch.nn.Linear(4, 2).aurora())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        batches = torch.arange(24).view(2, 3, 4).float() / 24
        for x in batches:
            (reference(x).square().mean() / 2).backward()
        ref_optimizer.step()
        model(batches[rank].aurora()).square().mean().backward()
        optimizer.step()
        error = 0.0
        for p, expected in zip(model.parameters(), reference.parameters(), strict=True):
            peers = [torch.empty_like(p) for _ in range(2)]
            dist.all_gather(peers, p.detach())
            torch.testing.assert_close(peers[0].cpu(), peers[1].cpu(), atol=0, rtol=0)
            actual = p.detach().cpu()
            torch.testing.assert_close(actual, expected.detach())
            error = max(error, (actual - expected.detach()).abs().max().item())
        if strict:
            assert au.cpu_fallback_count() == 0
        queue.put((error, au.cpu_fallback_count()))
    finally:
        dist.destroy_process_group()


def distributed(strict):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    queue = torch.multiprocessing.get_context("spawn").SimpleQueue()
    torch.multiprocessing.spawn(rank_step, args=(port, strict, queue), nprocs=2)
    ranks = [queue.get() for _ in range(2)]
    return {"max_reference_error": max(r[0] for r in ranks),
            "rank_fallbacks": [r[1] for r in ranks]}


SUITES = ("trl-sft", "trl-grpo", "diffusers-unet", "diffusers-dit", "ddp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    os.environ["ACCELERATE_TORCH_DEVICE"] = "aurora"
    os.environ["ACCELERATE_MIXED_PRECISION"] = "bf16"
    au.strict_mode(args.strict)
    results = {}
    with contextlib.redirect_stdout(sys.stderr if args.json else sys.stdout):
        for suite in SUITES if args.suite == "all" else [args.suite]:
            torch.manual_seed(42)
            if suite == "ddp":
                results[suite] = distributed(args.strict)
            elif suite.startswith("trl"):
                results[suite] = language(suite == "trl-grpo")
            else:
                results[suite] = diffusion(suite == "diffusers-dit")
            ranks = results[suite].get("rank_fallbacks", [])
            results[suite]["cpu_fallbacks"] = au.cpu_fallback_count() + sum(ranks)
            if args.strict:
                assert au.cpu_fallback_count() == 0
    print(json.dumps(results, indent=None if args.json else 2, allow_nan=False))


if __name__ == "__main__":
    main()
