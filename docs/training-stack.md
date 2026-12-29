# Aurora PyTorch Training Stack (`device="aurora"`)

Aurora HIP provides a native C++ `PrivateUse1` PyTorch backend (`torch_aurora`)
so unmodified PyTorch models train and fine-tune directly on Apple Silicon
Linux (Borealis / Vulkan on M5 Max 128 GB and M5 Ultra 512 GB) as well as
standard Vulkan 1.1+ GPUs (e.g. RADV on Linux x86_64) using standard
`device="aurora"` tensors — with zero custom tensor wrappers.

For the earlier Python `torch.compile` / `AuroraDeviceTensor` bridge, see
[docs/torch.md](torch.md).

## Architecture

```
+-----------------------------------------------------------------------------+
|  Unmodified PyTorch User Code  (examples/train_llm_aurora.py)               |
|  nn.Module · F.scaled_dot_product_attention · F.rms_norm · F.cross_entropy  |
|  torch.amp.autocast("aurora", dtype=torch.bfloat16) · torch.optim.AdamW     |
|  torch.utils.checkpoint.checkpoint(..., use_reentrant=False)                |
+--------------------------------------+--------------------------------------+
                                       |  ATen Dispatcher (PrivateUse1)
                                       v
+-----------------------------------------------------------------------------+
|  torch_aurora  (C++ PrivateUse1 Backend Extension)                          |
|  - DeviceGuard & Stream / Event integration  (torch.aurora.synchronize())   |
|  - AuroraCachingAllocator  (pool reuse, zero steady-state hipMalloc)        |
|  - AutocastPrivateUse1     (BF16 / FP16 mixed-precision op casting)         |
|  - Strict zero-fallback mode (strict_mode(True), cpu_fallback_count())      |
+-------------------+---------------------------+-----------------------------+
                    |                           |
       +------------+------------+              +------------------+
       v                         v                                 v
+---------------------+  +-----------------------+  +-------------------------+
|  aurora_hipblas     |  |  aurora_miopen        |  |  aurora_train           |
|  NV_coopmat2 &      |  |  FlashAttention-2     |  |  Fused BDA Training Ops |
|  KHR_coopmat GEMM   |  |  Fwd & Bwd (GQA,      |  |  RMSNorm, RoPE, SwiGLU, |
|  FP16/BF16/FP32     |  |  causal, head_dim     |  |  CrossEntropy, AdamW,   |
|  all transposes &   |  |  64 / 128)            |  |  elementwise/reductions |
|  strided batches    |  |                       |  |                         |
+----------+----------+  +-----------+-----------+  +------------+------------+
           |                         |                           |
           +-------------------------+---------------------------+
                                     v
+-----------------------------------------------------------------------------+
|  aurora_hip Runtime                                                         |
|  - VK_KHR_buffer_device_address (PhysicalStorageBuffer64)                   |
|  - Batched Vulkan command recording & compiled VkCommandBuffer graphs       |
|  - Clang SPIR-V / HIPRTC lowering with BDA vector loads & shared spill      |
+--------------------------------------+--------------------------------------+
                                       |  Vulkan 1.1+ Compute Queue
                                       v
+-----------------------------------------------------------------------------+
|  Mesa Borealis (Apple Silicon M5 Max / M5 Ultra)  or  RADV / Vulkan Driver  |
+-----------------------------------------------------------------------------+
```

### Key design properties

- **Zero custom wrappers:** Models use plain `torch.nn.Module`, `nn.Linear`,
  `nn.Embedding`, `F.scaled_dot_product_attention`, `torch.optim.AdamW`, and
  `torch.amp.autocast("aurora", ...)`.
- **Caching GPU allocator:** `torch_aurora` pools device allocations across
  training iterations so steady-state steps incur **zero** `hipMalloc` /
  `vkAllocateMemory` calls once warmup completes.
- **Strict zero-fallback verification:** Calling `torch_aurora.strict_mode(True)`
  aborts immediately if any ATen op attempts to fall back to CPU, guaranteeing
  that every forward, backward, gradient-clipping, and AdamW op stays resident
  on the GPU (`cpu_fallback_count() == 0`).
- **Unified memory advantage on Apple Silicon:** On a 128 GB M5 Max (~103 GiB
  usable GPU memory) or 512 GB M5 Ultra, frozen BF16 7B base weights (~14 GiB)
  fit comfortably alongside LoRA adapters, FP32 AdamW states, and long-context
  activations without CPU offloading or multi-GPU sharding.

---

## Build & Install

### Prerequisites

- Linux (x86_64 or ARM64 Apple Silicon)
- CMake 3.20+, C++17 compiler for `aurora-hip` and C++20 compiler (`g++` or `clang++`) for `torch_aurora`
- `glslc` (shaderc) and Vulkan 1.1+ headers & loader (`libvulkan`)
- Python 3.10+ with PyTorch (2.5+ recommended for native `enable_gqa` and `F.rms_norm`)

### 1. Build and install Aurora HIP shared libraries

From the `aurora-hip` repository root:

```sh
cmake -S . -B build-shared \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-shared \
  --target aurora_hip aurora_hipblas aurora_miopen aurora_train \
  --parallel "$(nproc)"

cmake --install build-shared --prefix "$PWD/build-shared/prefix"
```

On ARM64 Apple Silicon (Aurora Linux / Omarchy with Mesa Borealis), the exact
same CMake command builds native `aarch64` shared libraries and picks up the
system Borealis Vulkan ICD automatically.

### 2. Build `torch_aurora` (C++20 `PrivateUse1` extension)

Configure `torch_aurora/` against the installed Aurora HIP prefix and your
Python environment's PyTorch CMake package:

```sh
TORCH_CMAKE_PREFIX="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"

cmake -S torch_aurora -B build-torch-aurora \
  -DCMAKE_BUILD_TYPE=Release \
  -DAURORA_HIP_PREFIX="$PWD/build-shared/prefix" \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
  -DPython3_EXECUTABLE="$(which python3)"

cmake --build build-torch-aurora --parallel "$(nproc)"

export PYTHONPATH="$PWD/build-torch-aurora:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PWD/build-shared/prefix/lib:${LD_LIBRARY_PATH:-}"
```

Verify the backend loads and exposes `device="aurora"`:

```sh
python3 -c '
import torch, torch_aurora
x = torch.randn(64, 64, device="aurora")
y = x @ x.T
torch.aurora.synchronize()
print("OK:", y.device, y.shape, "fallbacks:", torch_aurora.cpu_fallback_count())
'
```

---

## Flagship Benchmark & Parity Suite (`examples/train_llm_aurora.py`)

`examples/train_llm_aurora.py` implements a modern Llama-3 / Qwen-3 decoder-only
Transformer (`RMSNorm`, precomputed real-valued `RoPE`, Grouped-Query Attention
via `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`,
`SwiGLU` MLP, and `AdamW`) with four presets:

| Preset | Layers | `d_model` | Heads / KV | `d_ff` | Vocab | Seq Len | Total Params | Default Mode / Dtype | Target Use Case |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | --- |
| `tiny` | 2 | 256 | 4 / 2 | 768 | 2,048 | 128 | 2.10 M | `pretrain` / `fp32` | Fast exact CPU-vs-Aurora parity & CI |
| `125m` | 12 | 768 | 12 / 4 | 2,048 | 32,000 | 1,024 | 124.67 M | `pretrain` / `bf16` | Standard pretraining throughput benchmark |
| `1b` | 22 | 2,048 | 16 / 4 | 5,632 | 32,000 | 2,048 | 1.06 B | `pretrain` / `bf16` | Full 1B pretraining on M5 Max / Ultra |
| `7b-lora` | 32 | 4,096 | 32 / 8 | 11,264 | 151,936 | 2,048 | 7.05 B (37.22 M LoRA) | `lora` / `bf16` | 7B Qwen/Llama-scale LoRA on unified memory |

### Common commands

#### 1. Numerical parity oracle (CPU twin vs Aurora, strict zero-fallback)

Runs identical seeded models on CPU and `device="aurora"` for `--steps`
iterations and compares scalar loss, every trainable parameter's gradient, and
every updated parameter weight after `AdamW.step()`:

```sh
# Exact FP32 pretraining parity + zero CPU fallbacks
python3 examples/train_llm_aurora.py \
  --device aurora --preset tiny --mode pretrain --dtype fp32 \
  --steps 5 --check-parity --strict

# BF16 mixed-precision pretraining parity
python3 examples/train_llm_aurora.py \
  --device aurora --preset tiny --mode pretrain --dtype bf16 \
  --steps 5 --check-parity --strict

# LoRA BF16 fine-tuning parity
python3 examples/train_llm_aurora.py \
  --device aurora --preset tiny --mode lora --dtype bf16 \
  --steps 5 --check-parity --strict
```

You can also run the oracle self-check purely on CPU (no GPU required):

```sh
python3 examples/train_llm_aurora.py \
  --device cpu --preset tiny --mode pretrain --dtype fp32 --steps 3 --check-parity
```

#### 2. Pretraining with BF16 autocast (125M and 1B)

```sh
# 125M pretraining benchmark on M5 Max (reporting MFU against 60 TFLOP/s FP16/BF16 peak)
python3 examples/train_llm_aurora.py \
  --device aurora --preset 125m --mode pretrain --dtype bf16 \
  --batch-size 4 --seq-len 1024 --warmup 3 --steps 10 \
  --peak-tflops 60.0 --strict

# 1B pretraining with activation checkpointing and gradient accumulation
python3 examples/train_llm_aurora.py \
  --device aurora --preset 1b --mode pretrain --dtype bf16 \
  --batch-size 1 --grad-accum 4 --seq-len 2048 \
  --grad-checkpoint --warmup 2 --steps 5 \
  --peak-tflops 60.0 --strict
```

#### 3. 7B LoRA fine-tuning on M5 Max (128 GB unified memory)

Freezes the 7.02 B base weights directly in BF16 (~14 GiB) and injects rank-16
FP32 master LoRA adapters (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
`up_proj`, `down_proj` across all 32 layers — 37.22 M trainable parameters,
0.53% of the 7.05 B total):

```sh
python3 examples/train_llm_aurora.py \
  --device aurora --preset 7b-lora --mode lora --dtype bf16 \
  --lora-rank 16 --lora-alpha 32 \
  --batch-size 1 --grad-accum 2 --seq-len 2048 \
  --grad-checkpoint --warmup 2 --steps 5 \
  --peak-tflops 60.0 --strict
```

#### 4. Compatibility flags

- `--repeat-kv`: expands GQA KV heads with explicit `repeat_kv` instead of
  `F.scaled_dot_product_attention(..., enable_gqa=True)` (also selected
  automatically on PyTorch builds lacking `enable_gqa`).
- `--json results.json` (or `--json -`): writes machine-readable telemetry
  (step latency, tokens/s, achieved TFLOP/s, MFU %, peak memory, fallback and
  `hipMalloc` counts) for automated benchmark sweeps.

---

## Telemetry & Performance Methodology

### FLOP and MFU accounting

Let $T = B \cdot G \cdot S$ be the tokens processed per optimizer step
(`batch_size * grad_accum * seq_len`), $L$ be the layer count, $H$ the query
head count, $D$ the head dimension, and $N_{\text{active}}$ the non-embedding
linear parameter count ($L \cdot N_{\text{layer}} + d \cdot V$).

- **Pretraining** uses the standard PaLM / Megatron-LM model FLOP formula:
  $$\text{FLOPs}_{\text{pretrain}} = 6 \cdot N_{\text{active}} \cdot T + 12 \cdot L \cdot B \cdot G \cdot H \cdot S^2 \cdot D$$
- **LoRA fine-tuning** accounts for frozen base weights (forward + activation
  gradient $dx$ only, skipping base $dW$ and layer-0 $q/k/v$ input gradients
  into frozen embeddings) plus full forward/backward FLOPs on the LoRA adapter
  matrices $A$ and $B$:
  $$\text{FLOPs}_{\text{lora}} = \bigl(2 N_{\text{active}} + 2 N_{\text{base,bwd}} + 6 N_{\text{lora}} - 2 N_{\text{layer0,qkv,A}}\bigr) \cdot T + 12 \cdot L \cdot B \cdot G \cdot H \cdot S^2 \cdot D$$
- **MFU %** (Model FLOPs Utilization) is `100 * achieved_tflops / --peak-tflops`.
  Activation recomputation under `--grad-checkpoint` is intentionally excluded
  from Model FLOPs so MFU remains comparable across checkpointing settings.

### Hardware reference ceilings

Standalone cooperative-matrix microbenchmarks in [docs/ultra-hip.md](ultra-hip.md)
establish the underlying GEMM and memory ceilings on Apple Silicon under Aurora
HIP + Mesa Borealis:

- **Apple M5 Max (40-core G17C, 128 GB, 614 GB/s):** ~58.6 TFLOP/s wall /
  62.8 TFLOP/s GPU on 4096³ FP16 GEMM (`--peak-tflops 60.0` is a practical
  reference ceiling), ~533 GB/s sustained triad bandwidth.
- **Apple M5 Ultra (80-core, 512 GB):** ~1,027 GB/s sustained triad bandwidth
  and >86 TFLOP/s cooperative-matrix FP16 GEMM in standalone screening.

When benchmarking sustained training on a laptop-chassis Mac (such as the 16"
M5 Max), lock fans to maximum speed during the timed run to avoid thermal
throttling (~101–108 °C under automatic fan curves), synchronize before and
after the timed loop, and verify both `cpu_fallback_count == 0` and
`steady_hip_mallocs == 0`.
