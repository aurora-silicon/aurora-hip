# Apple Silicon ML Training Stack Comparison: Aurora HIP (Linux) vs. macOS MLX & PyTorch MPS

This document compares Aurora HIP's verified Apple M5 Max Linux training stack
(from [`docs/training-stack.md`](training-stack.md) and
[`docs/ultra-hip.md`](ultra-hip.md)) against **publicly
published** macOS MLX and PyTorch MPS benchmarks and architectural tracking
issues on Apple Silicon.

> **Methodological integrity notice:** All Aurora HIP numbers below were
> measured directly on `ewb-m5` (Apple M5 Max 40-core G17C, 128 GB unified
> memory, Aurora Linux / Mesa Borealis, maxed fans, `strict_mode(True)` with
> zero CPU fallbacks). All external MLX and PyTorch MPS numbers come strictly
> from cited public sources; **zero** external numbers are fabricated or
> silently extrapolated across chips, models, sequence lengths, or precision
> modes. Whenever an external benchmark uses a different chip, model, batch
> size, sequence length, or quantization than Aurora HIP's M5 Max suite, the
> configuration differences are stated explicitly.

---

## 1. Apple M5 Max Hardware Baseline

Apple announced the M5 Pro and M5 Max on March 3, 2026 using its dual-die
Fusion Architecture ([Apple Newsroom, Mar 2026](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/)):

| Parameter | Apple M5 Max (40-Core GPU) | Source / Notes |
| --- | --- | --- |
| CPU | 18-core (6 super cores + 12 performance cores) | [Apple Newsroom (Mar 2026)](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/) |
| GPU | Up to 40-core GPU with a dedicated **Neural Accelerator (NAX)** in every GPU core | [Apple Newsroom (Mar 2026)](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/); [Apple ML Research (Nov 2025)](https://machinelearning.apple.com/research/exploring-llms-mlx-m5) |
| Unified Memory | Up to **128 GB** LPDDR5X (~103 GiB usable GPU working set on Linux) | [Apple Newsroom (Mar 2026)](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/); [`docs/training-stack.md`](training-stack.md) |
| Peak Memory Bandwidth | Up to **614 GB/s** (40-core Max); 307 GB/s on M5 Pro | [Apple Newsroom (Mar 2026)](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/) |
| AI Matrix Compute Scaling | "Over 4× the peak GPU compute for AI" vs. M4 Max (>6× vs. M1 Max) | [Apple Newsroom (Mar 2026)](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/) |
| Measured Linux Borealis Ceilings (`ewb-m5`) | **58.64 TFLOP/s** wall (**62.8 TFLOP/s** GPU) `4096³` FP16 GEMM; **58.4 / 56.6 / 50.5 / 59.2 TFLOP/s** `4096³` BF16 GEMM (`NN`/`NT`/`TN`/`TT`); **533 GB/s** sustained FP32 triad | [`docs/training-stack.md`](training-stack.md); [`docs/ultra-hip.md`](ultra-hip.md) |

---

## 2. Dense GEMM & Kernel Efficiency: Aurora HIP (Linux) vs. MLX (macOS)

On macOS ≥ 26.2, MLX ≥ 0.30 dispatches M5 GPU Neural Accelerators automatically
through Metal 4 Tensor Operations and Metal Performance Primitives (`is_nax_available()`
in `mlx/backend/metal/device.cpp`, added in
[`ml-explore/mlx#2772`](https://github.com/ml-explore/mlx/pull/2772)). On Linux,
Aurora HIP drives the exact same M5 GPU matrix units through Mesa Borealis via
Vulkan `VK_NV_cooperative_matrix2` / `VK_KHR_cooperative_matrix`.

| Stack & Hardware | Precision & Problem Size | Measured Throughput | Bandwidth / Accuracy Notes | Source |
| --- | --- | ---: | --- | --- |
| **Aurora HIP** (`aurora_hipblas`, **M5 Max 40-core**, 614 GB/s, Linux / Borealis) | **BF16 → BF16**, `4096³` (`NN`/`NT`/`TN`/`TT`) | **58.4 / 56.6 / 50.5 / 59.2 TFLOP/s** | 84–99% of 60 TF ceiling; zero-barrier `bfb_coop_dir` | [`docs/training-stack.md`](training-stack.md) |
| **Aurora HIP** (`aurora_hipblas`, **M5 Max 40-core**, 614 GB/s, Linux / Borealis) | **FP16 → FP16**, `4096³` | **58.64 TFLOP/s** wall (**62.8** GPU) | 1.47 TF/s wall (1.57 TF/s GPU) per GPU core | [`docs/ultra-hip.md`](ultra-hip.md) |
| **Aurora HIP** (`aurora_hipblas`, **M5 Max 40-core**, 614 GB/s, Linux / Borealis) | **IEEE FP32**, `4096³` | **14.31 TFLOP/s** | True IEEE FP32 (no silent TF32 truncation) | [`docs/ultra-hip.md`](ultra-hip.md) |
| **Aurora HIP** (`torch_aurora` / `aurora_moe`, **M5 Max 40-core**, Linux / Borealis) | `4096²` FP32→BF16 cast; `AdamW8bit` (16.8M params) | **490.1 GB/s** / **526.63 GB/s** | 92% / 98.8% of 533 GB/s triad ceiling (80–86% of 614 GB/s spec) | [`docs/training-stack.md`](training-stack.md) |
| **Apple MLX 0.32.4** (**M5 Pro 20-core** `applegpu_g17s`, 48 GB, 307 GB/s, macOS 26.4) | **FP16 / BF16**, `8192³` | **30.7 TFLOP/s** | ~1.54 TF/s per GPU core on half the cores/BW of M5 Max; session noted intermittent AC power throttling (table reports unthrottled runs) | [BioEmu2-MLX M5 Kernel Report](https://huggingface.co/bios-labs/BioEmu2-MLX/raw/main/research/02_mlx_kernels_m5.md) |
| **Apple MLX 0.32.4** (**M5 Pro 20-core**, macOS 26.4) | **FP32 default (`MLX_ENABLE_TF32=1`)** vs **IEEE FP32 (`MLX_ENABLE_TF32=0`)**, `8192³` | **21 TFLOP/s** (TF32) / **6.8 TFLOP/s** (IEEE FP32) | Default FP32 uses TF32 silently (`7.5e-4–9e-4` max rel err vs `6.9e-7` true FP32); `mx.fast.layer_norm` hits ~225–250 GB/s (~80% of 307 GB/s) | [BioEmu2-MLX M5 Kernel Report](https://huggingface.co/bios-labs/BioEmu2-MLX/raw/main/research/02_mlx_kernels_m5.md) |

**Key takeaway on M5 silicon utilization:** Normalized per GPU core, Aurora
HIP's Linux/Borealis `VK_NV_cooperative_matrix2` GEMM (**58.6–59.2 TFLOP/s**
wall / **62.8 TFLOP/s** GPU on 40-core M5 Max, i.e., **1.47–1.57 TFLOP/s/core**)
matches macOS Metal 4 NAX utilization reported for MLX 0.32.4 on 20-core M5 Pro
(**30.7 TFLOP/s**, i.e., **1.54 TFLOP/s/core**). Both stacks still face active
GEMM kernel tuning on M5: for instance, MLX merged a dedicated Split-K NAX
kernel ([`ml-explore/mlx#3018`](https://github.com/ml-explore/mlx/pull/3018))
after observing high variance on large-$K$ BF16 GEMMs (improving
`4096×4096×12288` from 844.15 ms to 659.48 ms, 1.28×, and `4096×6144×21504` from
2,807.22 ms to 1,734.34 ms, 1.62×), while independent Metal 4 inference work
([BaseRT, arXiv:2607.19438](https://arxiv.org/html/2607.19438v1)) demonstrated
up to 3.9× higher prefill throughput than MLX on M5 Pro using hand-tuned Metal 4
NAX dense/MoE and flash-attention kernels.

---

## 3. End-to-End LLM Training & LoRA Fine-Tuning Benchmarks

### 3.1 Aurora HIP Verified Results on Apple M5 Max (40-Core, 128 GB, Linux / Borealis)

All rows below are copied verbatim from
[`docs/training-stack.md`](training-stack.md) (`strict_mode(True)`, **0 CPU
fallbacks**, **0 steady-state `hipMalloc` calls**, maxed fans):

| Workload | Precision & Config | Throughput | Achieved TFLOP/s | MFU / Utilization | Peak Memory / Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `125M` Pretrain (`--fused-ops --chunked-ce`) | BF16, `B=8, S=1024` | **21,987 tok/s** | **15.69 TFLOP/s** | **26.15%** | 4.65 GiB peak |
| `1B` Pretrain (`--fused-ops --chunked-ce`) | BF16, `B=8, S=1024` | **4,049 tok/s** | **27.93 TFLOP/s** | **46.55%** | 28.45 GiB peak |
| `7B-LoRA` (151,936 vocab, no ckpt) | BF16, `B=2, S=2048` | **949.5 tok/s** | **27.51 TFLOP/s** | **45.84%** | 29.72 GiB peak |
| `7B-LoRA` (151,936 vocab, no ckpt) | BF16, `B=4, S=2048` | **962.1 tok/s** | **27.87 TFLOP/s** | **46.45%** | 45.58 GiB peak |
| `32B-LoRA` (30.88B, 151,936 vocab) | BF16, `B=1, S=2048`, `--grad-checkpoint` | **164.2 tok/s** | **21.12 TFLOP/s** | **35.20% MFU** (~53% HFU) | **60.72 GiB peak** on 128 GB M5 Max |
| `32B-QLoRA` NF4 (`QloraLinear`, 30.75B) | BF16 + NF4 (`bs=64`), `B=1, S=2048`, `AdamW8bit`, ckpt | **160.8 tok/s** | **20.70 TFLOP/s** | **34.50% MFU** (~52% HFU) | **20.82 GiB peak** (**2.92×** less VRAM than BF16 LoRA) |
| **`70B-QLoRA` NF4 (`Llama-3-70B`, 70.55B)** | BF16 + NF4 (`bs=64`), `B=1, S=1024`, `AdamW8bit`, ckpt | **78.9 tok/s** | **22.66 TFLOP/s** | **37.77% MFU** (~57% HFU) | **42.58 GiB peak** (35.86 GiB NF4 vs 127.5 GiB BF16 = 3.56×), 1,120-tensor `safetensors` PASS |
| Real HF `Qwen3-1B` + `peft` LoRA (`patch_hf`) | `transformers 5.27.1`, `peft 0.22.0`, BF16, `B=4, S=1024` | **3,349 tok/s** (up from 1,914 unpatched, **1.75×**) | **16.24 TFLOP/s** | **27.06%** | **9.25 GiB peak** (-25% vs unpatched), 0 CPU fallbacks |
| Real HF `Qwen3-7B` + `peft` LoRA (`patch_hf`) | `transformers 5.27.1`, `peft 0.22.0`, BF16, `B=2, S=2048`, 151,936 vocab | **853.0 tok/s** | **24.71 TFLOP/s** | **41.18%** | **34.03 GiB peak**, 0 CPU fallbacks, 448-tensor `safetensors` PASS |
| 70B-scale QLoRA NF4 (`aurora_qlora`) | BF16, `28672×8192`, `T=2048`, `bs=64` | **18.5 / 17.6 ms** (Fwd / Bwd) | **51.95 / 54.57 TFLOP/s** | 86–223% of dense GEMM | 126 MiB packed+scales vs 448 MiB dense ($\le 32\text{ MiB}$ slab) |
| `Qwen3-30B-A3B` GPU-Driven Grouped MoE (`aurora_moe`) | FP16 / BF16, `T=2048`, `E=128`, `topK=8`, `d=2048`, `ff=768` | **16.40 / 20.25 ms** (total) | **28.28 / 22.91 TFLOP/s** | **4.18× FP16 / 3.27× BF16** | Single-dispatch GPU grouped CoopMat GEMM, $\le 8.7\text{ KiB}$ SRAM |
| Packed `varlen` FA2 (`cu_seqlens`) | BF16 causal, `[64, 128, 256, 1024]` vs `4×1024`, `H=32/8`, `D=128` | **3.21 vs 8.87 ms** | — | **2.76× faster** | Zero padding FLOPs, GPU-resident `cuSeqlens` |

### 3.2 Publicly Published macOS MLX (`mlx_lm.lora` / `mlx-examples`) Training Numbers

As of December 2026, Apple has published M5 **inference** speedups for MLX
([Apple ML Research, Nov 2025](https://machinelearning.apple.com/research/exploring-llms-mlx-m5):
**3.33×–4.06×** faster 4,096-token prompt TTFT on base M5 24 GB vs. M4 24 GB
across Qwen3-1.7B/8B BF16, Qwen3-8B/14B 4-bit, `gpt-oss-20b` MXFP4, and
Qwen3-30B-A3B 4-bit, with 1.19×–1.27× faster bandwidth-bound decode), but no
official M5 Max 40-core `mlx_lm.lora` BF16 `B=2, S=2048` training table has
been published in `ml-explore/mlx-lm`. Publicly reported MLX LoRA training
measurements on earlier Apple Silicon chips are listed below with their exact
configurations and comparability caveats:

| Source & Chip | Model & Training Config | Published Training Throughput | Config Differences vs. Aurora HIP M5 Max |
| --- | --- | ---: | --- |
| [`ml-explore/mlx-examples` LoRA README](https://github.com/ml-explore/mlx-examples/blob/main/lora/README.md) — **M2 Ultra** (800 GB/s, pre-NAX) | Llama 7B LoRA on WikiSQL (`lora.py` defaults) | **~475 tok/s** | Older M2 Ultra (no GPU Neural Accelerators, higher 800 GB/s BW vs. 614 GB/s); WikiSQL short sequences & older `lora.py` defaults (`16` LoRA layers) vs. Aurora HIP's full 32-layer BF16 `S=2048` (`949.5–962.1 tok/s` / `853.0 tok/s` HF Qwen3-7B). |
| [InsiderLLM Mac LoRA Guide (updated Nov 2026)](https://insiderllm.com/guides/fine-tuning-mac-lora-mlx/) — **M1 Max 32 GB / M2 Pro 16 GB / M3 Max 48 GB / M4 Max 128 GB / M2 Ultra 192 GB** | Rough reference speeds for `mlx_lm.lora` on an 8B model (guide discusses `--batch-size 2`, `--num-layers 16`) | **~250 / ~200 / ~320 / ~380 / ~475 tok/s** | Approximate community guide figures across pre-M5 chips (no Neural Accelerators); dataset length and exact rank/quantization are not fixed per row. Do **not** extrapolate these linearly to M5 Max without measuring macOS `mlx_lm.lora` directly on M5 Max. |
| [`ml-explore/mlx-examples#1076`](https://github.com/ml-explore/mlx-examples/issues/1076) — **M3 Max 128 GB** (pre-NAX) | `Meta-Llama-3.1-8B-Instruct` LoRA via `mlx_lm.lora`, 83.89M trainable params (1.045%), variable long sequences truncated to 8,192 tokens | **81.7–130.0 tok/s** (iters 10–100; 121.55 GB peak mem before leak/OOM) | Pre-M5 M3 Max, 4× longer max sequence length (`8,192` vs. `2,048`), and affected by a reported memory-growth bug. |

### 3.3 Publicly Published macOS PyTorch MPS vs. MLX Fine-Tuning Comparison

A controlled head-to-head SFT comparison on macOS was published by Harshit
Kumar Gupta on Hugging Face
([*Fine-Tuning Coding Agents on a 16GB Mac: PyTorch MPS vs. Apple MLX*, Sep 27, 2026](https://huggingface.co/blog/harshitkgupta/fine-tuning-coding-agents-on-mac-pytorch-mps-mlx)).
Both backends fine-tuned Qwen 2.5 models on multi-turn coding-agent traces with
LoRA (`r=16, alpha=32`, all 7 linear projections `q/k/v/o/gate/up/down`),
learning rate `1e-4`, and effective batch size 4 (micro-batch 1 × 4
gradient-accumulation steps). Hardware was a **16 GB Apple Silicon Mac** (exact
chip generation not stated in the post). Optimizer/schedule differed by default
(PyTorch MPS used `AdamW` with cosine decay; `mlx_lm.lora` used default `Adam`
with constant LR):

| Model & Context | Backend & Precision | Reported Speed | Reported Peak Memory | Key Observation from Source |
| --- | --- | ---: | ---: | --- |
| Qwen 0.5B, `S=2048` | **PyTorch MPS** (FP16, HF TRL) | **5.35 it/s** | 1,061 MB | 5.7× faster than MLX 4-bit, 4.1× faster than MLX 16-bit |
| Qwen 0.5B, `S=2048` | **Apple MLX** (4-bit QLoRA / 16-bit LoRA) | **0.94 it/s** / **1.30 it/s** | 3,523 MB / 4,532 MB | Removing 4-bit dequant closes only 1.38× of the gap |
| Qwen 1.5B, `S=2048` | **PyTorch MPS** (FP16, HF TRL) | **2.23 it/s** | 3,180 MB | 4.8× faster than MLX 4-bit (eval loss 0.4623 vs. 0.4780) |
| Qwen 1.5B, `S=2048` | **Apple MLX** (4-bit QLoRA / 16-bit LoRA) | **0.46 it/s** / **0.49 it/s** | 4,396 MB / 7,117 MB | Removing 4-bit dequant closes only 1.07× at 1.5B |
| Qwen 1.5B, `S=4096` | **PyTorch MPS** (FP16, HF TRL) | **0.99 it/s** | 3,180 MB\* (+ Metal/swap) | **-55.6% throughput drop** from 2k → 4k; Metal + swap exceeded allocator ceiling |
| Qwen 1.5B, `S=4096` | **Apple MLX** (4-bit QLoRA) | **0.46 it/s** | 4,451 MB | Flat memory scaling (+109 MB from 1k → 4k ctx) |
| Qwen 3B, `S=2048` | **PyTorch MPS** (FP16) vs. **Apple MLX** (4-bit) | OOM / **0.28 it/s** | — / 5,494 MB | PyTorch MPS capped out around ~1.5B on 16 GB; MLX fit 3B cleanly |

*\*In the 4k run, `3,180 MB` is PyTorch's reported allocator ceiling (`torch.mps.current_allocated_memory()`); the author noted Metal driver allocations and macOS swap grew well beyond that to hold the 4k activation graph.*

**Why this matters for Aurora HIP:** That public study illustrates the exact
macOS dilemma Aurora HIP was built to eliminate on Apple Silicon Linux:
PyTorch MPS offers unmodified Hugging Face / TRL / PEFT compatibility but hits
$O(N^2)$ attention memory cliffs and allocator ceilings as context or model
size grows, whereas MLX scales memory cleanly via native 4-bit QLoRA but
requires leaving the PyTorch / Hugging Face ecosystem. On 128 GB M5 Max Linux,
Aurora HIP runs **unmodified** Hugging Face `transformers` + `peft` (`Qwen3-7B`
at **853.0 tok/s**, 41.18% MFU, 34.03 GiB peak; `32B-LoRA` at **164.2 tok/s**,
60.72 GiB peak) with $O(N)$ FlashAttention-2 backward, chunked cross-entropy,
native NF4 QLoRA, and 8-bit `AdamW8bit`.

---

## 4. Documented PyTorch MPS Architectural Limitations

Upstream PyTorch issue trackers document four structural gaps in macOS PyTorch
MPS that directly affect LLM training and fine-tuning:

1. **No dedicated SDPA / FlashAttention-2 backward pass:**
   In [`pytorch/pytorch#179294`](https://github.com/pytorch/pytorch/issues/179294)
   (*"[MPS] `scaled_dot_product_attention` (SDPA) improvements"*, open as of
   Dec 28, 2026), PyTorch maintainers note explicitly:
   > *"Currently we don't have a dedicated MPS impl of the backward pass.
   > Instead, the backward pass is implemented using implicit composite autograd
   > from the device-agnostic 'math' backend function `_scaled_dot_product_attention_math`.
   > The forward pass has to call `_scaled_dot_product_attention_math` in order
   > to build the graph for the backward pass."*
   As a result, any MPS training run requiring attention gradients loses even
   the dedicated MPS forward SDPA path and materializes $O(N^2)$ attention
   intermediates. Separate indexing/buffer overflow issues at large
   batch × sequence lengths were also reported in
   [`pytorch/pytorch#179352`](https://github.com/pytorch/pytorch/issues/179352).
   In contrast, Aurora HIP's `aurora_miopen` provides a fused $O(N)$-memory
   FlashAttention-2 forward + backward kernel (causal, GQA, and packed `varlen`
   `cu_seqlens`) fitting in $\le 30,976\text{ B}$ shared memory with zero
   $O(N^2)$ scratch buffers.
2. **4 GiB / `INT_MAX` ($2^{31}$–$2^{32}$) single-tensor and indexing limits:**
   Umbrella issue [`pytorch/pytorch#149325`](https://github.com/pytorch/pytorch/issues/149325)
   (*"MPS support for large tensors"*, open) tracks ATen ops failing with
   `Error: total bytes of NDArray > 2**32` or 32-bit element index overflows
   (including `scaled_dot_product_attention` in `#149261`). Aurora HIP uses
   64-bit `VK_KHR_buffer_device_address` (`PhysicalStorageBuffer64`) pointers
   natively across its runtime, caching allocator, and training kernels.
3. **CPU fallback ambiguity (`PYTORCH_ENABLE_MPS_FALLBACK`):**
   Unsupported MPS operators either raise `NotImplementedError` or silently
   bounce to CPU when `PYTORCH_ENABLE_MPS_FALLBACK=1` is enabled (and `float64`
   cannot execute on Metal regardless). Aurora HIP exposes
   `torch_aurora.strict_mode(True)` and `torch.aurora.cpu_fallback_count()` so
   training scripts can hard-fail on any unexpected CPU fallback; every M5 Max
   benchmark in [`docs/training-stack.md`](training-stack.md) runs with
   `cpu_fallback_count() == 0`.
4. **QLoRA / `bitsandbytes` fragmentation:**
   Historically, `bitsandbytes` 4-bit/8-bit quantization was CUDA-only
   ([Harshit Kumar Gupta, HF Blog, Sep 2026](https://huggingface.co/blog/harshitkgupta/fine-tuning-coding-agents-on-mac-pytorch-mps-mlx)),
   prompting community forks like `mps-bitsandbytes` while upstream
   [`bitsandbytes-foundation/bitsandbytes`](https://github.com/bitsandbytes-foundation/bitsandbytes/releases)
   added multi-backend Metal kernels targeting newer PyTorch releases. Aurora
   HIP ships native NF4/INT4 dequantize-and-GEMM kernels (`aurora_qlora`,
   **51.95 / 54.57 TFLOP/s** Fwd/Bwd at 70B scale on M5 Max) and blockwise
   `torch_aurora.AdamW8bit` (**526.63 GB/s**, 3.94× state compression).

---

## 5. Capability & Ecosystem Matrix

| Capability | Aurora HIP (`torch_aurora` on Linux / Borealis) | macOS PyTorch MPS (`torch.backends.mps`) | macOS Apple MLX (`mlx` / `mlx-lm`) |
| --- | --- | --- | --- |
| **Target OS & Hardware** | Linux (Apple Silicon via Mesa Borealis; AMD/NVIDIA/Vulkan 1.1+ GPUs) | macOS on Apple Silicon | macOS on Apple Silicon (Metal; Linux/CUDA backend also exists) |
| **Unmodified PyTorch / HF `transformers` / `peft` / `trl` / `diffusers`** | **Yes** — native C++ `PrivateUse1` (`device="aurora"`) + `torch.autoload` + 1-line `torch_aurora.patch_hf(model)` | **Yes** — built-in `device="mps"` in upstream PyTorch | **No** — separate NumPy-like array API (`mlx.core` / `mlx-lm`); requires model port or wrapper |
| **Single allocations > 4 GiB / 64-bit indexing** | **Yes** — 64-bit BDA (`PhysicalStorageBuffer64`) throughout | **Partial** — ongoing fixes for 4 GiB / `INT_MAX` limits ([`#149325`](https://github.com/pytorch/pytorch/issues/149325)) | **Yes** — unified-memory Metal buffers |
| **$O(N)$ FlashAttention-2 Fwd + Bwd** | **Yes** — fused BF16/FP16 causal + GQA + packed `varlen` (`cu_seqlens`), $\le 31\text{ KiB}$ SRAM | **No dedicated Bwd** — falls back to $O(N^2)$ composite math SDPA for Fwd+Bwd ([`#179294`](https://github.com/pytorch/pytorch/issues/179294)) | **Fwd fused** (`mx.fast.scaled_dot_product_attention` for head dims 64–256 on NAX); Bwd via MLX Metal/VJP kernels |
| **QLoRA 4-bit NF4 / Quantized Training** | **Yes** — native `aurora_qlora` NF4/INT4 Fwd+Bwd (**51.95 / 54.57 TF/s** on M5 Max) | **Ecosystem-dependent** — via upstream multi-backend `bitsandbytes` (newer PyTorch) or `mps-bitsandbytes` | **Yes** — built-in 4-bit/8-bit affine QLoRA in `mlx_lm.lora` |
| **Fused MoE Training Primitives** | **Yes** — `aurora_moe` (128-expert router, permute, grouped GEMM Fwd+Bwd) | **Partial** — grouped matmul added in newer PyTorch; no native MoE training stack | **Yes** — `gather_mm` / `quantized_matmul` MoE support in MLX |
| **8-bit Quantized Optimizer (`AdamW8bit`)** | **Yes** — `torch_aurora.AdamW8bit` (**526.63 GB/s**, 3.94× smaller state) | Via `bitsandbytes` (not built into PyTorch core) | Standard `mlx.optimizers` (FP32/BF16 states by default) |
| **Strict Zero-CPU-Fallback Verification** | **Yes** — `strict_mode(True)` + `cpu_fallback_count()` | **No** — `PYTORCH_ENABLE_MPS_FALLBACK=1` silently routes unsupported ops to CPU | **N/A** — native Metal execution graph (CPU stream explicit) |
| **M5 Neural Accelerators (NAX) Support** | **Yes** — via Mesa Borealis `VK_NV_cooperative_matrix2` (~59 TF/s BF16 wall on M5 Max) | Partial / evolving via MPSGraph / Metal updates | **Yes** — native Metal 4 TensorOps/MPP (`is_nax_available()`, ~30.7 TF/s on M5 Pro) |
| **IEEE FP32 GEMM Default** | **Yes** — true IEEE FP32 (14.31 TF/s on M5 Max) | Yes (MPSGraph FP32) | **TF32 by default** (`MLX_ENABLE_TF32=1`, `~8e-4` rel err; set `=0` for IEEE FP32) |
| **HIP / CUDA C++ Portability (`llama.cpp`, HPC)** | **Yes** — `hipcc`, `hiprtc`, `aurora_hip{blas,fft,rand,sparse,solver}`, `rocprim`, `miopen` | **No** — Python/libtorch only | **No** — MLX C++/Swift API only (not HIP/CUDA) |
| **Packaging & Ecosystem Maturity** | **Early / Rapidly Maturing** — Arch/Omarchy `PKGBUILD` + `torch_aurora` wheel (`packaging/`); requires Aurora Linux on Apple Silicon | **Mature** — bundled in stock `pip install torch` on macOS | **Mature** — stock `pip install mlx-lm` on macOS + large `mlx-community` HF Hub |

---

## 6. Honest Trade-Offs & Next Verification Steps

Where **macOS MLX** and **PyTorch MPS** currently hold practical advantages:
- **Zero-OS-change onboarding on macOS:** Users staying on stock macOS get
  `pip install mlx-lm` or `pip install torch` with Apple-maintained Metal 4
  drivers and an established `mlx-community` pre-quantized checkpoint hub.
- **Consumer-app integration:** MLX Swift and macOS Core ML / Metal tooling
  integrate directly into macOS apps.

Where **Aurora HIP on Apple Silicon Linux** stands apart today:
- **Full PyTorch + Hugging Face fidelity without MPS's training cliffs:**
  Unmodified `transformers`, `peft`, and `trl` (SFT & GRPO) code trains at
  **41–46.5% MFU** on 128 GB M5 Max (**853 tok/s** real HF `Qwen3-7B` LoRA,
  **164 tok/s** `32B-LoRA` in 60.7 GiB, **0 CPU fallbacks**), with $O(N)$
  FlashAttention-2 backward, 64-bit BDA addressing (>4 GiB allocations),
  native NF4 QLoRA, and `AdamW8bit`.
- **Single stack across HIP/CUDA C++ and PyTorch:** The same installed
  `aurora-hip` SDK drives both C++/HIP scientific/inference code (`hipcc`,
  `aurora_hipblas`, `aurora_hipfft`, `aurora_hipsolver`, `aurora_miopen`) and
  Python PyTorch training (`torch_aurora`) across Apple Silicon Borealis and
  standard Linux Vulkan GPUs.

**Open benchmark gap:** Because no controlled public macOS `mlx_lm.lora` BF16
`B=2, S=2048` 7B/32B LoRA benchmark on a 40-core 128 GB Apple M5 Max has been
published yet, a direct same-hardware macOS-vs-Linux throughput ratio awaits a
controlled dual-boot M5 Max A/B run matching exact model weights, sequence
length, rank, optimizer, and thermal fan settings.
