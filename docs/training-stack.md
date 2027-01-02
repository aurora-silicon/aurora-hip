# Aurora PyTorch Training Stack (`device="aurora"`)

Aurora HIP provides a native C++ `PrivateUse1` PyTorch backend (`torch_aurora`)
so unmodified PyTorch models train and fine-tune directly on Apple Silicon
Linux (Borealis / Vulkan on Apple Silicon such as M5 Max 128 GB) as well as
standard Vulkan 1.1+ GPUs (e.g. RADV on Linux x86_64) using standard
`device="aurora"` tensors — with zero custom tensor wrappers.

For the earlier Python `torch.compile` / `AuroraDeviceTensor` bridge, see
[docs/torch.md](torch.md).

## Architecture

The HIP SDK builds without PyTorch or Transformers. The native `torch-aurora` wheel
uses the SDK and owns the PyTorch device, allocator, operator bindings, compiler
backend and profiler. The optional [Aurora Training](../training/README.md)
wheel uses those operators to optimize models and optimizers. Only the backend
registers a PyTorch device. It discovers training policies through the
`torch_aurora.extensions.v1` entry point group. Raw tensor operations,
autograd and graph capture work with the backend alone.

Use the [compatibility matrix](compatibility-matrix.md) to check standalone
and paired wheels across PyTorch and Transformers versions.

```
+-----------------------------------------------------------------------------+
|  Unmodified PyTorch & HF Code (train_llm_aurora.py, train_hf_peft_aurora.py)|
|  transformers (Qwen3/Llama) · peft (LoraConfig/get_peft_model) · nn.Module  |
|  F.scaled_dot_product_attention · F.rms_norm · F.cross_entropy · Graph      |
|  torch.amp.autocast("aurora", dtype=torch.bfloat16) · torch.optim.AdamW     |
|  torch.utils.checkpoint.checkpoint(..., use_reentrant=False)                |
+--------------------------------------+--------------------------------------+
                                       |  Optional model and optimizer policies
                                       v
+-----------------------------------------------------------------------------+
|  aurora_training (Python)                                                   |
|  Automatic selection, Hugging Face integration, QLoRA, 8-bit AdamW          |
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

### Package boundaries and graph ownership

An optional extension that fails during discovery or import emits a warning.
Inspect `torch_aurora.extension_load_errors()` and
`torch_aurora.loaded_extensions()` for details. The backend rolls back its
compatibility aliases and compiler callback on failure. It cannot undo
arbitrary Python side effects inside another package. Installing both wheels
still enables automatic model transfer and optimizer policies. Set
`TORCH_AURORA_AUTO_TRAINING=0` before starting Python to disable those policies.
The training package observes ModernBERT's initial attention choice so an
explicit request for SDPA survives the transfer.

The compiler uses the `torch.ops.aurora` operator catalog for fake kernels,
first-order autograd, capture eligibility and legacy operator redirects.
The PyTorch backend owns the Dynamo adapter. The optional training package
loads its Transformers tracing rules when the compiler requests them.
The native fused AdamW implementation updates PyTorch version counters so
backward detects an optimizer step that changed a saved tensor. This also
covers explicit `fused=True` with the backend installed alone.

The Aurora compiler recognizes the split-half rotary
expression used by Llama and Qwen3 for 64-wide BF16 heads with shared, non-trainable
sine and cosine tables of shape `[1, 1, sequence, 64]` after broadcasting
axes are inserted. It rounds both products before adding them and supports
first-order gradients for the input. Dynamic compilation supports changing
batch and sequence lengths. HIP graph replay can reuse both directions
for matching layouts while reading the current table values. Trainable
tables, other head widths and graphs that reuse
intermediate products keep their original operations.

Aurora streams share a bounded pool of 32 HIP streams per priority,
created on demand. Priority is a hint on the single Vulkan queue.
The default stream has a separate identity. Two logical streams can share a
pool slot after wraparound. Use events for ordering. Use `torch.aurora.Graph`
for capture so the pool can exclude participating streams.

With `torch.compile(backend="aurora", options={"cudagraphs": True})`, the
backend warms up twice. A graph can read stable, read-only inputs directly
while their original storage, address and layout still match. An in-place
weight update is visible at that address. Replacing a weight moves the slot
to a private staging buffer on recapture. Changing inputs use private copies,
and graph-owned results are cloned so a later replay cannot overwrite a live
result. Compare `graph_input_copies`, `graph_input_copies_skipped` and
`graph_recaptures` in `torch_aurora.compile_stats()` before and after a step.
These counters describe compiler-managed graphs. The manual training example
below manages its own buffers.

For full-sequence transformer training, the compiler recognizes the dense
causal mask generated from sequential positions by Transformers 5.27.1,
including a single sequence without a batch expansion.
Eligible FP16 and BF16 attention uses the same fused causal operator as an
explicit causal call. This can change floating-point rounding. The compiler
checks how the mask was built without reading its values. Supplied positions,
padding, sliding windows, changed masks and unfamiliar constructions keep
their regular masked attention path.

With the training package installed, ordinary compilation recognizes an
unmodified range of sequential positions and returns the same unpacked
result as the eager Transformers packing check. Transformers still decides
whether windows, chunks and overlays need an explicit mask. Caller-provided
positions and ranges with other consumers keep the runtime check when
graph breaks are allowed. Fullgraph compilation preserves the traced mask
and requires the independent causal check before fusion.

The Aurora compiler also recognizes the BF16 RMSNorm expression used by
Qwen3. For a static contiguous FP32 conversion followed by an unshared
last-axis mean of squares, constant epsilon and reciprocal square root,
it uses the native unweighted RMSNorm forward and backward. The reduction
order can change. The result still rounds to BF16 before multiplication
by the original weight, including when that weight is FP32. Other
reduction axes and shared intermediate results keep the original operations.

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
  usable GPU memory), frozen BF16 7B base weights (~14 GiB) or 32B weights (~60 GiB)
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
  --target aurora_hip aurora_hipblas aurora_hipfft aurora_hiprand aurora_hipsparse \
           aurora_rocprim aurora_miopen aurora_hipsolver aurora_train \
  --parallel "$(nproc)"

cmake --install build-shared --prefix "$PWD/build-shared/prefix"
```

On ARM64 Apple Silicon (Aurora Linux / Omarchy with Mesa Borealis), the exact
same CMake command builds native `aarch64` shared libraries and picks up the
system Borealis Vulkan ICD automatically.

### 2. Build the PyTorch backend and Aurora Training

The default build produces a native backend and a pure Python training wheel.
Run the builder with the interpreter that has PyTorch installed. Use a fresh
output directory so the globs select one version of each wheel.

```sh
packaging/build-torch-aurora-wheel.sh --python "$(command -v python3)" \
  --prefix "$PWD/build-shared/prefix" --bundle-libs
python3 -m pip install --no-index --find-links dist \
  dist/torch_aurora-*.whl dist/aurora_training-*.whl
```

Using `--no-index --find-links dist` without `--no-deps` or `--force-reinstall`
enforces `torch>=2.5` and the compatible `aurora-training` / `torch-aurora`
pairing while preserving the installed `torch` wheel. To reinstall locally
rebuilt wheels with the same version, run
`python3 -m pip uninstall -y torch-aurora aurora-training` first. Existing
`torch-aurora[hf]` environments upgrading from the original combined `0.1.0`
wheel can run
`python3 -m pip install --no-index --find-links dist --upgrade "torch-aurora[hf]"`
(or drop `--no-index` and pass `--upgrade-strategy only-if-needed` to fetch
missing Hugging Face extras without replacing `torch`), because
`torch-aurora[hf]` opts into the compatible `aurora-training[hf]` distribution.

Use `--backend-only` to build only the native wheel and install it with
`python3 -m pip install --no-index dist/torch_aurora-*.whl` for a clean
native-only environment without `aurora-training` or Hugging Face dependencies.
Installing the native wheel alone does not remove an existing training
installation; uninstall `aurora-training` and restart Python to use only the
device backend. Install both wheels (or upgrade `torch-aurora[hf]`) when
upgrading from the original combined wheel.

For development, use the CMake tree directly. It includes both packages by
default. Set `-DAURORA_BUILD_TRAINING_PACKAGE=OFF` for the backend alone.
This controls the Python package independently of the SDK's native training
kernels. Without installed entry points, import `torch_aurora` explicitly.

```sh
cmake -S torch_aurora -B build-torch-aurora \
  -DCMAKE_BUILD_TYPE=Release \
  -DAURORA_HIP_PREFIX="$PWD/build-shared/prefix" \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build-torch-aurora --parallel "$(nproc)"
export PYTHONPATH="$PWD/build-torch-aurora:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PWD/build-shared/prefix/lib:${LD_LIBRARY_PATH:-}"
```

### 3. PyTorch `torch.autoload` & Device Ecosystem APIs

`torch_aurora/pyproject.toml` registers the `[project.entry-points."torch.backends"]`
entry point `aurora = "torch_aurora:_autoload"`. Once installed into a Python
environment, PyTorch automatically loads the backend on `import torch` so
`device="aurora"` works without an explicit `import torch_aurora` (disable with
`TORCH_DEVICE_BACKEND_AUTOLOAD=0`; explicit `import torch_aurora` remains
idempotent):

```sh
python3 -c '
import torch  # torch_aurora autoloads via torch.backends entry point
x = torch.randn(64, 64, device="aurora")
y = x @ x.T
torch.aurora.synchronize()
free, total = torch.aurora.mem_get_info()
props = torch.aurora.get_device_properties()
print("OK:", y.device, props.name, f"free={free/1e9:.1f}/{total/1e9:.1f} GB",
      "bf16:", torch.aurora.is_bf16_supported(),
      "fallbacks:", torch.aurora.cpu_fallback_count())
'
```

`torch.aurora` exposes standard accelerator queries expected by `transformers`,
`accelerate`, `peft`, and `trl`:

- `mem_get_info(device=None) -> (free_bytes, total_bytes)`
- `get_device_properties(device=None) -> DeviceProperties` (`.name`, `.total_memory`,
  `.multi_processor_count`, `.major`, `.minor`, `.warp_size`, `.gcnArchName`)
- `get_device_name(device=None)` and `get_device_capability(device=None)`
- `is_bf16_supported()`
- `torch.aurora.amp.autocast(...)` and `torch.aurora.amp.GradScaler(...)`

With `aurora-training` installed, use `aurora_training.patch_hf`,
`aurora_training.unpatch_hf` and `aurora_training.AdamW8bit`. Their original
`torch_aurora` names remain available for compatibility.

---

## Automatic eager training

With both wheels and native training kernels available, Aurora Training
installs automatic selection at import. Move the model before creating the optimizer.
For example, given a model with FP32 parameters and a batch of token IDs:

```python
import torch

model = model.train().to("aurora")
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
ids = ids.to("aurora")
optimizer.zero_grad(set_to_none=True)
with torch.autocast("aurora", dtype=torch.bfloat16):
    loss = model(input_ids=ids, labels=ids).loss
loss.backward()
optimizer.step()
```

The decisions are independent of the model name.

- Aurora Training wraps `nn.Module.to` and `nn.Module.aurora` to discover
  compatible modules on transfer. It compares Python forward implementations
  with a few exact patterns compiled by the running interpreter. A different
  implementation, including an equivalent one, can miss the optimization.
  Simply constructing tensors on the device does not run this discovery.
  For a pretrained Transformers model with default Hub kernels enabled
  on CPU, the backend resets them before transfer. This lets the model
  switch between training and evaluation on Aurora. Custom kernel maps
  are left alone.
- For the HF normalization pattern, the backend runs unweighted RMSNorm
  in FP32 and casts before the learned scale. A parallel reduction can change
  the last digits. For eligible dense SiLU-gated MLPs, the down projection
  fuses its input gradient with both gate derivatives. The GPU must support
  the cooperative matrix layout and the shape must fit its tiles. BF16
  rounding between the original operations is preserved. Hooks, adapters
  and replaced child forwards prevent bypassing those children.
- Aurora Training wraps PyTorch's functional Adam dispatch where PyTorch
  supplies the decoupled weight decay flag. It selects fused updates for
  compatible dense FP32 or BF16 Aurora groups after PyTorch initializes
  their state. Scalar steps stay on CPU, moment precision is unchanged
  and the checkpoint retains the original optimizer options. FP32 updates
  can differ by floating-point roundoff. Explicit `foreach` or `fused`
  choices, AMSGrad, tensor learning rates and shared storage keep PyTorch's
  selection.

Set `TORCH_AURORA_AUTO_TRAINING=0` **before importing torch** to suppress
these wrappers for debugging or a control run. Backend selection leaves
logits, attention masks, parameter layout and training-loop control with
the caller. The example's graph replay, packed QKV and master weights
are separate choices described below.

Dense tensor kernels also run independently of these wrappers. For example,
summing the leading dimensions of a contiguous BF16 activation to compute
a normalization weight gradient can use a two-pass reduction. It accumulates
both passes in FP32 and rounds once if the requested result is BF16. The
different addition order can change the last bits. This applies to at least
1,024 rows with 32 to 4,096 columns in multiples of 32. It leaves parameter
and optimizer precision under the caller's control.

## ModernBERT sliding-window training

Moving a stock Hugging Face ModernBERT model to Aurora with `.to("aurora")`
or `.aurora()` selects fused sliding-window attention automatically when the
model uses the default attention implementation and 64-wide heads. Load
normally and use BF16 autocast for training.

```python
import torch
from transformers import AutoModelForMaskedLM

model = AutoModelForMaskedLM.from_pretrained(
    "answerdotai/ModernBERT-base", dtype=torch.float32,
).to("aurora").train()
model.tie_weights()
# input_ids and labels are unpadded [batch, sequence] Aurora tensors.
# Set labels to -100 outside the masked language modeling targets.
with torch.autocast("aurora", dtype=torch.bfloat16):
    loss = model(input_ids=input_ids, labels=labels).loss
loss.backward()
```

The backend passes the inclusive radius from the mask builder directly to
`au.flash_attn_window(q, k, v, radius, causal=False, scale=0.125)`. For
ModernBERT-base this includes the token itself and up to 64 tokens on each
side. The operator uses FP16 or BF16 tensors shaped `[B, H, S, 64]`. It
saves FP32 log-sum-exp values and recomputes probabilities in the query and
key/value gradient passes. No full score or mask matrix is needed.

An omitted mask and a two-dimensional mask of all ones both qualify.
Global attention stays on SDPA. Padding, custom masks, active attention
dropout and unsupported input types keep SDPA and can require much more
memory at long sequence lengths. The backend never infers a window from
an arbitrary mask tensor.

Transformers resolves its default to `sdpa` at construction. Aurora observes
the standard ModernBERT module import to remember whether the choice was
explicit, then uses the Transformers attention and mask registries on
transfer. An explicit `attn_implementation="sdpa"`, `"eager"` or another
backend takes precedence. Set `TORCH_AURORA_AUTO_TRAINING=0` before
importing PyTorch to disable automatic selection. The explicit
`attn_implementation=aurora_training.modernbert_attention()` option remains
available for setups without transfer-time discovery. Tested with
Transformers 5.27.1.

## Flagship Benchmark & Parity Suite (`examples/train_llm_aurora.py`)

`examples/train_llm_aurora.py` implements a modern Llama-3 / Qwen-3 decoder-only
Transformer (`RMSNorm`, precomputed real-valued `RoPE`, Grouped-Query Attention
via `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`,
`SwiGLU` MLP, and `AdamW`) with five presets:

| Preset | Layers | `d_model` | Heads / KV | `d_ff` | Vocab | Seq Len | Total Params | Default Mode / Dtype | Target Use Case |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | --- |
| `tiny` | 2 | 256 | 4 / 2 | 768 | 2,048 | 128 | 2.10 M | `pretrain` / `fp32` | Fast exact CPU-vs-Aurora parity & CI |
| `125m` | 12 | 768 | 12 / 4 | 2,048 | 32,000 | 1,024 | 124.67 M | `pretrain` / `bf16` | Standard pretraining throughput benchmark |
| `1b` | 22 | 2,048 | 16 / 4 | 5,632 | 32,000 | 2,048 | 1.06 B | `pretrain` / `bf16` | Full 1B pretraining on M5 Max / Ultra |
| `7b-lora` | 32 | 4,096 | 32 / 8 | 11,264 | 151,936 | 2,048 | 7.05 B (37.22 M LoRA) | `lora` / `bf16` | 7B Qwen/Llama-scale LoRA on unified memory |
| `32b-lora` | 64 | 5,120 | 40 / 8 | 25,600 | 151,936 | 2,048 | 30.88 B (127.93 M LoRA) | `lora` / `bf16` | 32B-class LoRA (128 GB M5 Max w/ `--grad-checkpoint --chunked-ce`) |

On M5, dense causal BF16 grouped-query self-attention can split the key and
value gradients into 32-column slices. Each workgroup still owns a complete
tile, so backward needs no atomics or device workspace. This path covers
64- and 128-wide heads with sequence lengths divisible by 32. The different
FP32 reduction order can change BF16 rounding. To compare against the
previous 32-row tile on large grids, set `AURORA_HIP_FA2_BWD_OPT=32`.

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

#### 3. 7B and 32B LoRA fine-tuning on M5 Max (128 GB)

Freezes the base weights directly in BF16 (~14 GiB for 7B, ~61.5 GiB for 32B)
and injects rank-16 FP32 master LoRA adapters (`q_proj`, `k_proj`, `v_proj`,
`o_proj`, `gate_proj`, `up_proj`, `down_proj` across all layers):

```sh
# 7B LoRA fine-tuning on M5 Max (fits comfortably without activation checkpointing)
python3 examples/train_llm_aurora.py \
  --device aurora --preset 7b-lora --mode lora --dtype bf16 \
  --lora-rank 16 --lora-alpha 32 \
  --batch-size 2 --seq-len 2048 --chunked-ce \
  --warmup 2 --steps 5 --peak-tflops 60.0 --strict

# 32B-class LoRA on 128 GB M5 Max (activation checkpointing + chunked CE)
python3 examples/train_llm_aurora.py \
  --device aurora --preset 32b-lora --mode lora --dtype bf16 \
  --lora-rank 16 --lora-alpha 32 \
  --batch-size 1 --seq-len 2048 --grad-checkpoint --chunked-ce \
  --warmup 2 --steps 5 --peak-tflops 60.0 --strict

# 32B-class LoRA on high-RAM unified-memory machines (without activation checkpointing)
python3 examples/train_llm_aurora.py \
  --device aurora --preset 32b-lora --mode lora --dtype bf16 \
  --batch-size 2 --seq-len 2048 --chunked-ce \
  --warmup 2 --steps 5 --peak-tflops 120.0 --strict
```

#### 4. Performance, memory, and graph options

- `--grad-checkpoint` recomputes every decoder layer during backward.
  Use `--checkpoint-every N` with a positive integer to checkpoint layers
  0, N, 2N and so on. For example, `--checkpoint-every 2` recomputes the
  even layers and saves the odd layers' activations. It works with both
  standard and fused residual paths. Omit both flags to save all layers'
  activations. The benchmark reports the interval as `checkpoint_every`
  in JSON, with `null` when disabled. Compare peak memory for your batch
  and sequence length before choosing an interval. Optimizer state can
  dominate peak memory even when fewer activations are saved.

  For example, on both M5 Max and M5 Ultra the synthetic BF16
  `7b-lora` preset peaked at 14.36 GiB with all layers checkpointed,
  15.97 GiB with alternate layers and 17.81 GiB with none. Checkpointing
  alternate layers raised throughput about 16% over checkpointing every
  layer. Saving all activations was fastest. These runs used batch 1,
  sequence length 1024, `--fused-ops --chunked-ce --strict` and
  `AURORA_HIP_TRAIN_CE_PRECOMPUTE=1`. We measured six steps after three
  warmups per process in both orders, using `626911a` for full
  checkpointing and `916be00` for the other two settings.

- `--chunked-ce` (and `--ce-chunk-size`, default `1024`): computes cross-entropy
  over token chunks via `torch_aurora.chunked_cross_entropy(hidden, lm_head.weight, targets)`
  when present, or a checkpointed Python fallback when absent. By default it avoids the
  full `[B * S, vocab_size]` logits buffer (2.5–5 GiB on 7B/32B LoRA with
  151,936 vocab). The standard non-chunked path also passes BF16/FP16 logits
  directly into `F.cross_entropy` without an intermediate `logits.float()` cast
  while preserving FP32 loss under autocast.
- `--fused-ops`: dispatches `torch_aurora.fused_rope` and
  `torch_aurora.fused_swiglu` when exposed by `torch_aurora`, gracefully falling
  back to standard PyTorch ops when absent or on CPU/CUDA.
- `--graph`: captures the steady-state forward + backward pass into a
  `torch.aurora.Graph` (`CompiledGraph` with wavefront barrier elision) using
  static input, target, and gradient buffers, verifies exact loss & gradient
  match against eager execution, and replays the compiled graph every step.
- `--repeat-kv`: expands GQA KV heads with explicit `repeat_kv` instead of
  `F.scaled_dot_product_attention(..., enable_gqa=True)` (also selected
  automatically on PyTorch builds lacking `enable_gqa`).
- `--json results.json` (or `--json -`): writes machine-readable telemetry
  (step latency, tokens/s, achieved TFLOP/s, MFU %, peak memory, fallback and
  `hipMalloc` counts) for automated benchmark sweeps.

---

## Real HuggingFace `transformers` + `peft` Fine-Tuning (`examples/train_hf_peft_aurora.py`)

`examples/train_hf_peft_aurora.py` trains and LoRA-fine-tunes **unmodified
upstream HuggingFace `transformers` and `peft` models** directly on
`device="aurora"` — zero custom model definitions, zero tensor wrappers:

- **Architectures:** `--arch qwen3` (`Qwen3ForCausalLM` with QK-norm + GQA +
  RoPE + SwiGLU) and `--arch llama` (`LlamaForCausalLM`), constructed from
  `--size tiny|125m|1b|7b` presets, or any real checkpoint via
  `--model <hf-repo-or-local-dir>` (`AutoModelForCausalLM.from_pretrained`).
- **PEFT LoRA:** `--mode lora` wraps the model with real `peft.LoraConfig`
  (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`,
  `task_type="CAUSAL_LM"`) and `peft.get_peft_model(...)`, paired with fused
  `torch.optim.AdamW(..., fused=(device == "aurora"))`.
- **Attention & checkpointing:** `--attn-impl sdpa|eager` (default `sdpa`),
  `--grad-checkpoint` (`model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`),
  `--check-parity` (seeded CPU twin vs Aurora across loss, grads, and updated
  weights), `--strict`, and `--json`.

### Automatic Qwen3 pretraining

The example selects the fast path when training a dense Qwen3 model on Aurora
with BF16, full causal SDPA, 64- or 128-wide heads, one microbatch per update,
at least two warmups and no gradient checkpointing. It checks the loaded model,
including attention type, dropout, bias and trainable parameters, and probes
the native BF16 kernel before enabling graph replay. This applies to both
presets and supported pretrained checkpoints. The choice is local to the
example. LoRA, parity checks, unsupported devices and other architectures
retain their existing defaults.

When selected, the example patches HF, packs QKV, uses the fused SwiGLU
backward where eligible and captures clipping and FP32 master AdamW. Model
parameters and gradients are BF16. This changes rounding relative to FP32
parameters with autocast. The example also enables the 64-wide head reduction
for that head size and requests a bounded saved-logits cache if there is
memory headroom. Explicit environment settings take precedence. The JSON
field `auto_fast_path` records the decision.

Use `--no-auto-fast-path` to skip the example's graph recipe. Backend
selection still applies unless disabled before importing PyTorch. Explicit
`--master-adamw`, `--dense-causal` or `--graph` selects manual configuration.
To compare against eager training with the same optimizer precision use
`--no-auto-fast-path --master-adamw --dense-causal --patch-hf`.
On other paths, `--patch-hf` still applies the Aurora kernels after PEFT
injection. With `--check-parity` the CPU twin stays unpatched.

### Continue pretraining from real data

For example, use an unquantized Qwen3 checkpoint, its tokenizer and separate
training and validation splits. Each file is a two-dimensional integer NumPy
array with one unpadded sequence per row. Use the same sequence length in both.
Each sequence is independent and contributes all next-token labels. For
masked prompts use the SFT example.

```sh
python examples/train_hf_peft_aurora.py --mode pretrain --model ./model \
  --train-tokens train.npy --validation-tokens validation.npy --validate-every 512 \
  --batch-size 1 --seq-len 1024 --lr 3e-6 --warmup 4 --steps 6000 \
  --seconds 900 --strict --json result.json
```

Rows are loaded onto the target before timing. Supply at least
`(warmup + steps) * batch_size * grad_accum` training rows, even with a
time limit. The example consumes consecutive training rows once. Warmups update the
weights. The first completed step that reaches either limit ends timing.
Validation uses a fixed set of rows before warmup, after each requested
interval of timed steps and at the end. The reported update number includes
warmups. Training seconds exclude validation, startup and warmup. The
allocation counters include intervening validation. The example reports
loss and throughput and leaves the source checkpoint unchanged. It does
not save the trained weights. Omit the token files for synthetic input.

### Manual training options

The benchmark queues gradient clipping and the optimizer step before reading
losses back to the host. It keeps one detached loss scalar per microbatch
until then. The timed step includes those reads and reports the same
per-microbatch average. The CPU parity loop still reads each loss after backward.

For BF16 pretraining on Aurora, `--master-adamw` keeps FP32
weights and moments alongside BF16 model parameters. The model computes
gradients in BF16, including accumulation into tied weights. The benchmark
computes the global gradient norm in FP32, reads one scalar for clipping,
then applies the scale in FP32 inside AdamW as it refreshes the BF16 copy.
Use one microbatch per update. Expect numerical differences from the
eager FP32 model with autocast. This experimental path requires a matching
torch_aurora extension with libaurora_train.

Use `--fresh-batches` for a distinct seeded batch per update, allocated
before timing. On dense Qwen3 with Transformers 5.27.1 and SDPA,
`--dense-causal` passes a full-attention mask mapping for unpacked sequences
and skips automatic segment detection. Causal masking remains active inside
SDPA. Use this option only for full attention without bias or dropout.

For the BF16 Qwen3 benchmark, combine `--graph` with
`--master-adamw --dense-causal --patch-hf`, at least two warmup steps
and no checkpointing. After one eager update the example captures the
forward and backward passes. Each replay copies the current input into a
fixed buffer, including when using `--fresh-batches`. In manual mode clipping and
AdamW run eagerly unless you pass `--graph-step`. The timer includes the input copy and optimizer update.

These graph options can also be enabled individually in manual mode.

- `--graph-step` captures clipping and AdamW too. A device counter increments
  once per replay before any parameter updates. The gradient scale stays
  on device and can differ slightly from host arithmetic. The FP32 counter
  limits the total number of updates to 2²⁴. Rebuild the training library
  and extension together before using this option.
- `--fused-swiglu-down` computes the down projection input gradient and
  both SwiGLU gradients in one kernel on eligible BF16 tiles. It rounds
  the FP32 product to BF16 before applying the derivative. The forward
  projection and down weight gradient use the regular matrix multiply.
  Unaligned views, incomplete tiles, small grids eligible for split-K and
  devices without the required cooperative matrix features use separate
  kernels. Rebuild hipBLAS and the PyTorch extension together. This option
  supports first-order gradients only.
- `--packed-qkv` combines the initial query, key and value weights into one
  trainable matrix per layer before AdamW starts. This uses a different
  parameter layout inside the benchmark. It requires full causal attention
  with no dropout, bias or KV cache. The input gradient now rounds once
  after a single matrix product, so expect differences in BF16 gradients.

For a larger-batch throughput run on M5 Max with Transformers 5.27.1, try

```sh
AURORA_HIP_TRAIN_CE_LOGITS=1 AURORA_HIP_TRAIN_CE_WIDE=1 \
python examples/train_hf_peft_aurora.py --mode pretrain --arch qwen3 \
  --size 1b --dtype bf16 --batch-size 8 --seq-len 1024 --warmup 5 --steps 14 \
  --strict --patch-hf --fresh-batches --master-adamw --dense-causal \
  --graph --graph-step --packed-qkv --fused-swiglu-down
```

Keep batch size fixed to measure the effect of the options. Increasing the
batch spreads the optimizer cost over more tokens and changes how often
weights are updated. Compare convergence separately.

On long BF16 RMSNorm inputs with 64 features and at least 4096 rows,
`AURORA_HIP_HEAD_WIDE=1` assigns a full workgroup to each weight gradient
on the existing column reduction path. It changes the FP32 accumulation
order. Set the variable to `0` for the original reduction.

For reproducibility checks, compare two runs of the same model on fixed
tokens before comparing training paths. A one-bit difference in the FP32
clipping scale can change later BF16 updates. Aurora limits each FP32
gradient of up to 262,144 elements to two partial sums in the batched L2
norm used by `clip_grad_norm_`. This keeps the per-tensor result stable
for the rank-16 adapters in the 1B and 7B examples. Larger gradients and
other reductions can still vary with execution order.

### Common commands

```sh
# Install upstream HuggingFace stack alongside PyTorch
uv pip install transformers peft accelerate

# CPU-vs-Aurora numerical parity on Qwen3 + PEFT LoRA (BF16)
python3 examples/train_hf_peft_aurora.py \
  --device aurora --arch qwen3 --size tiny --mode lora --dtype bf16 \
  --attn-impl sdpa --steps 5 --check-parity --strict

# CPU-vs-Aurora numerical parity on Llama-3 + PEFT LoRA (BF16)
python3 examples/train_hf_peft_aurora.py \
  --device aurora --arch llama --size tiny --mode lora --dtype bf16 \
  --attn-impl sdpa --steps 5 --check-parity --strict

# Fine-tune a real local or HuggingFace Hub checkpoint with PEFT LoRA
python3 examples/train_hf_peft_aurora.py \
  --device aurora --model /path/to/Qwen3-8B --mode lora --dtype bf16 \
  --lora-rank 16 --lora-alpha 32 --batch-size 1 --seq-len 2048 \
  --grad-checkpoint --warmup 2 --steps 10 --peak-tflops 60.0 --strict
```

---

## 1-Line HuggingFace Acceleration (`patch_hf`), `AdamW8bit`, and SFT / GRPO Post-Training

### Liger-Style `aurora_training.patch_hf(model)`

Unmodified HuggingFace `transformers` models upcast every `RMSNorm` activation
to FP32 in Python, apply unfused `rotate_half`/`cat` RoPE, compute unfused
`silu(gate) * up`, and materialize the full `[B * S, vocab_size]` FP32 logits
tensor inside `ForCausalLMLoss`. One call to `aurora_training.patch_hf(model)`
replaces all four hot paths in-place for `Qwen3ForCausalLM`, `Qwen2ForCausalLM`,
`LlamaForCausalLM`, and `MistralForCausalLM` (both raw and wrapped in
`peft.PeftModel`, whether called before or after `get_peft_model`):

```python
import torch, aurora_training
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM"))
summary = aurora_training.patch_hf(model, ce_chunk_size=1024)
# {'rms_norm': 129, 'swiglu': 32, 'rope': True, 'chunked_ce': True}
model = model.to("aurora")
```

What `patch_hf(model, rms_norm=True, rope=True, swiglu=True, chunked_ce=True, ce_chunk_size=1024)` accelerates:

1. **RMSNorm (`Qwen3`/`Qwen2`/`Llama`/`Mistral`):** calls `F.rms_norm` directly
   in BF16/FP16/FP32, dispatching Aurora's fused BDA `auroraRmsNormForward` /
   `Backward` without Python FP32 activation upcasts.
2. **SwiGLU MLP:** calls `torch_aurora.fused_swiglu(gate, up)` when `act_fn` is
   SiLU on `device="aurora"`.
3. **RoPE (`apply_rotary_pos_emb`):** dispatches `torch_aurora.fused_rope` for
   standard `[1, S, D]` / broadcast `[B, S, D]` tables (`unsqueeze_dim` 1 or 2),
   falling back cleanly without D2H syncs when per-batch `position_ids` differ.
4. **Chunked LM Head + Cross-Entropy:** when `labels is not None` and `lm_head`
   is an unbiased `nn.Linear`, shifts hidden states and labels and calls
   `torch_aurora.chunked_cross_entropy(..., chunk_size=ce_chunk_size)` directly,
   returning `CausalLMOutputWithPast(loss=loss, logits=None)`. By default
   only one chunk of logits is allocated. When `labels is None` (e.g.,
   generation or RL logprob scoring), full logits are returned normally.
   With 2-D CPU int64 labels, the patch skips the common ignored prompt
   prefix, keeping the last prompt state and allowing up to 63 extra rows
   for full projection tiles. Device labels stay on the device. For a
   frozen head with int64 device labels, sequence length at least 256
   and both sequence length and width divisible by 64, the patch keeps
   the last hidden row of each sequence with an ignored target. This
   preserves full projection tiles without counting a cross-sequence
   prediction. Trainable heads use the same padding at widths of at
   least 256. They zero the discarded rows in a private copy first so
   nonfinite values there cannot enter the weight gradient. Changing
   chunk boundaries can affect the last bits of the gradient.
   Explicit `shift_labels` bypasses both adjustments.
5. **PEFT LoRA.** Call `patch_hf` after `get_peft_model` to route eligible
   stock linear layers through `torch.ops.aurora.lora_linear`. The
   `peft_lora` count reports installed wrappers. Each call rechecks the
   active adapter, precision, hooks, dropout and merge state. Multiple
   active adapters, DoRA and per-example adapter selection use PEFT.
   Use `peft_lora=False` for higher-order gradients or stock rounding.
   The native operator scales the low-rank intermediate and adds bias
   after the update. Low-precision results can differ from PEFT.

When training with activation checkpointing, the original Transformers
decoder forward controls replay. This skips the decoder-level residual
fusion while preserving the accelerated projections and normalization
inside the layer. Check that backward revisits a projection before
comparing memory with a non-checkpointed run.

Call `aurora_training.unpatch_hf(model)` to restore every patched method and
modeling-module function cleanly. On `ewb-pc` (RX 7900 XTX, RADV), an
interleaved A/B on real HuggingFace `Qwen3-1B` + `peft` LoRA (`B=4, S=1024`,
BF16, `V=32,000`) measured **1.24× speedup** (`1,665 -> 2,061 tok/s`) and
**-25.0% peak VRAM** (`12.33 -> 9.25 GiB`, **3.08 GiB saved**) with **0 CPU
fallbacks** and **0 steady-state `hipMalloc` calls** (larger vocabularies such
as 151,936 on Qwen3-7B save even more VRAM and bandwidth).

### Training kernel choices

For 128-element BF16 heads with an affine weight, RMSNorm processes
each aligned row with 32 lanes in forward and 16 lanes in backward when
the weight is frozen. This covers Qwen3 query and key normalization.
The input gradient uses explicit FP32 fused multiply-adds before rounding
to BF16. The last bits can differ from the generic kernel on devices
that contract a different set of operations.

On Apple GPUs with 32-lane shuffles, standalone RMSNorm reduces
trainable weight gradients by column for FP32 and BF16 inputs with
at least 256 rows and a width of at least 256 divisible by eight.
This changes the FP32 summation order. Aligned BF16 attention heads
of width 64 or 128 with a trainable affine weight also use column
reduction at 256 rows or more. They compute the input gradient with
eight or 16 lanes per row using the explicit fused multiply-adds above.
On GPUs reporting eight or fewer compute units, only these narrow heads
use the column reduction. Wider standalone and fused residual layers
retain the single-pass weight accumulation. LayerNorm is unchanged.

For fused residual RMSNorm with an FP32 residual and BF16 output gradient,
Apple GPUs with 32-lane shuffles and more than eight compute units
reduce trainable weight gradients by column before computing the input
gradients. This replaces a zero fill
and contended atomic updates, and preserves the original gradient when
the addend gradient reuses its storage. The weight gradient uses a
different FP32 summation order. The input gradients use the same
arithmetic as the original trainable kernel.
This path requires at least 256 rows, a width of at least 256 divisible
by eight, and a BF16 addend gradient if requested. Frozen weights skip
the column reduction.

Chunked cross-entropy with a frozen head computes the input gradient
while each chunk of logits is live. Backward applies the upstream scale
and the valid-token count. This saves one vocabulary projection per
chunk and changes the order of rounding. FP16 stores the unscaled input
gradient in FP32. Set `AURORA_HIP_DISABLE_CE_PRECOMPUTE=1` to recompute.

For compact BF16 projections, hipBLAS can store the result directly
from a cooperative matrix. Products still accumulate in FP32. Converting
the final fragment to BF16 before the store avoids an 8 KiB workgroup
buffer and its subgroup barriers. This requires both the FP32 and BF16
result shapes for 16×16×16 BF16 inputs, 32-lane subgroups and cooperative
matrix tensor addressing. The path applies to aligned 64×64 output tiles
with unit product scale, zero output scale and all dimensions at most
2,048. The reduction length must be a multiple of 16 and at least 128.
Small-rank and split-K dispatch still take priority.

For large BF16 linear projections on M5, hipBLAS visits output features
in order and skips register prefetch. This applies to aligned full tiles
of `X @ W.T` with at least 1,024 rows in X, both weight dimensions at
least 8,192, and at least 384 MiB of BF16 weights. It preserves the
accumulation order and needs no additional workspace. Set
`AURORA_HIP_GEMM_TN_OPT=0` to compare against the swizzled tile. This
switch also disables the small-rank TN optimizations. For 70B QLoRA the
wide workspace option below lets the full MLP weights reach this path.

On Apple GPUs with 32–40 reported compute units, aligned BF16 projections
below that 384 MiB threshold with all dimensions at least 8,192 group
32 token tiles per weight tile instead of eight.
This keeps register prefetch and the same FP32 accumulation order.
Both paths require 32-lane CoopMat2, 64×64 output tiles and a reduction
length divisible by 16. The same
`AURORA_HIP_GEMM_TN_OPT=0` switch restores the eight-tile traversal.

Run `python tools/bench_bf16.py 4096 8192` with torch_aurora installed
to time synchronized square BF16 `X @ W.T` products with output allocation.
It checks sampled results against FP64 and rejects CPU fallback. For an
exact full-output check with a partial final strip on a large GPU, run
`AURORA_HIP_TEST_LARGE_GEMM=1 ./build/test_gemm_ex`.

The library leaves these options off by default. The automatic Qwen3
pretraining example can set the two saved-logits options for its run.
Compare using the same inputs and check memory and training parity.

| Option | Effect |
|---|---|
| `AURORA_HIP_TRAIN_CE_PRECOMPUTE=1` | Also retain the weight gradient for a trainable BF16 head if its width fits within one chunk of token rows. Uses up to one extra chunk of logits worth of storage. |
| `AURORA_HIP_TRAIN_CE_LOGITS=1` | Retain the BF16 logits for backward when hidden states and head weights both need gradients and the full projection fits in 128 MiB. Larger projections recompute. Eligible gradient precomputation takes priority if both options are enabled. |
| `AURORA_HIP_TRAIN_CE_WIDE=1` | Raise the saved BF16 logits limit from 128 to 512 MiB per live projection when logits reuse is enabled. At 8,192 positions and vocabulary size 32,000 this retains 500 MiB. |
| `AURORA_HIP_LORA_FUSED=1` | Fuse rank-16 BF16 updates into eligible 64×64 cooperative-matrix GEMMs in forward and input backward. Unsupported shapes keep the separate GEMMs. |
| `AURORA_HIP_DECODE4=1` | Opt in to a four-row BF16 projection on 32-lane CoopMat2 devices. Requires contiguous, pair-aligned reduction axes, 512–8192 input channels and at least 256 outputs. The subgroup sum changes FP32 reduction order. Leave unset for the original reduction. |
| `AURORA_HIP_QLORA_WIDE=1` | Allow a dequantized BF16 workspace for projections over 32 MiB through 512 MiB with at least 256 tokens. Long down projections can use smaller forward strips. Input gradients retain the full workspace. Also accumulate eligible adapter projections into the fresh output. This can change rounding and increase peak memory. |

The logits option saves a vocabulary projection during backward without
changing when gradients are scaled. Each backward reads the saved logits
and writes a separate chunk of gradients, so a retained graph can use
different upstream scales. The limit is per live projection. For example,
2,048 positions and 32,000 vocabulary entries cost 125 MiB per projection.

In wide mode, forward uses at most 2,048 weight rows per strip for
inputs with 24,576–32,768 features, 3,072–8,192 outputs, and at least
2,048 tokens. Input width and token count must be multiples of 64, and
output width a multiple of 1,024. This bounds the forward workspace
at 128 MiB. Other layers and backward can still set the training peak.

### Compiling training operations

Place the SDK's `bin` directory on `PATH` so HIPRTC can find `hiprtc-compile`
and its Python helpers for runtime pointwise fusion. Bundling shared libraries
in the wheel does not include the compiler tools.

With the corresponding native libraries installed, `torch.ops.aurora.fused_swiglu`,
`torch.ops.aurora.fused_rope` and `torch.ops.aurora.flash_attn_window` support
FakeTensor shape inference and compiled forward and first-order backward passes.
The Aurora compiler redirects existing `torch_aurora` calls to these operations
while tracing. Eager callers keep the original C++ autograd path.

```python
def activation(gate, up, residual):
    return torch.ops.aurora.fused_swiglu(gate, up) + residual

compiled = torch.compile(activation, backend="aurora", fullgraph=True)
```

For ordinary PyTorch expressions, `options={"native_swiglu": True}` recognizes
`F.silu(gate) * up` inside larger training graphs, including an MLP with a
residual. It requires contiguous, equally shaped static FP32 inputs and a
single use of the activation. Lower precision retains the original rounding
between SiLU and multiplication. Static graphs can use `"cudagraphs": True`
for HIP graph replay.

`"native_lora": True` recognizes an isolated static bias-free linear plus a
low-rank update (FP32 or BF16) outside capture.

The Aurora backend also traces ordinary PyTorch training calls. With the
training and attention libraries installed, a decoder block can use
`fullgraph=True` across all of the following operations.

- `F.rms_norm` over the last dimension with an optional frozen or trainable weight.
- Four-dimensional `F.scaled_dot_product_attention` without dropout. Unmasked
  FP16 and BF16 inputs with head sizes 64, 128 or 256 and a positive scale
  use FlashAttention, including causal and grouped-query attention. The math
  path handles explicit masks, including fully masked rows.
- `F.cross_entropy` with nonempty 2D logits, one int64 class index per row
  and no class weights. Ignore indices, label smoothing and all three
  reductions are supported.

Compile the forward through the loss and call backward on the returned loss.
AOTAutograd compiles first-order gradients separately. Keep the optimizer
outside this region. Leave `fullgraph=False` for explicit native LoRA,
chunked or class-weighted cross-entropy, multi-axis RMSNorm and attention
with dropout so these calls can run eagerly.

### Blockwise 8-Bit Optimizer (`aurora_training.AdamW8bit`)

`aurora_training.AdamW8bit` implements blockwise 8-bit quantized AdamW
(`block_size=256` default), storing centered `uint8` first moments and
`sqrt(v)`-domain `uint8` second moments with one FP32 scale per block:

- **~4× optimizer state reduction:** `2.03 bytes/param` vs `8 bytes/param` for
  FP32 `AdamW` (**3.94× measured compression** on `device="aurora"`).
- **Zero CPU fallbacks:** dispatches to native `torch_aurora.adamw_8bit_step`
  (`auroraAdamW8bitStep`) when compiled into `_C`, and otherwise runs a
  zero-fallback GPU PyTorch kernel entirely on `device="aurora"`.

```python
import aurora_training

optimizer = aurora_training.AdamW8bit(
    [p for p in model.parameters() if p.requires_grad],
    lr=2e-4, betas=(0.9, 0.95), weight_decay=0.01,
)
```

### SFT & GRPO (RLVR) Post-Training Showcase (`examples/train_trl_sft_grpo_aurora.py`)

`examples/train_trl_sft_grpo_aurora.py` demonstrates both supervised and
reinforcement post-training on `device="aurora"` with `patch_hf` enabled by
default (`--no-patch-hf` or `--ab-patch-hf` for A/B comparison):

- **`--task sft`:** Real HF `Qwen3ForCausalLM` / `LlamaForCausalLM` + `peft`
  LoRA on a chat-formatted dataset with user prompt tokens masked to `-100` in
  `labels` (loss computed solely on assistant response tokens), plus automatic
  `safetensors` LoRA adapter save/reload bit-equality verification.
- **`--task grpo`:** Full Group Relative Policy Optimization (DeepSeek-R1 /
  `trl.GRPOTrainer` RLVR loop):
  - Generates `G` completions per prompt on GPU via Gumbel-Max temperature
    sampling (mathematically identical to categorical sampling, zero CPU
    fallbacks). A single autocast scope lets PyTorch reuse converted
    weights until the rollout ends, before scoring or updating the policy.
  - When the model exposes `logits_to_keep`, projects just the final position
    during sampling. Scoring keeps the completion and one preceding position
    so the last prompt token predicts the first completion token.
  - With `--rollout-cache`, encodes each prompt once and repeats its
    key/value cache across the group when the model supports
    `batch_repeat_interleave`. Older caches without that operation require
    a second prompt pass on the expanded batch. Each completion gets its
    own draws from the first token onward. Subsequent steps process one
    token per completion. Use this with dropout disabled and a model that
    returns a KV cache. With gradient checkpointing enabled, cached sampling
    temporarily uses evaluation mode so older Transformers versions keep
    their KV cache. Training mode is restored before scoring and backward.
    Each rollout starts with a fresh cache. By default policy and
    reference scoring still use the full input. With dropout off, the
    first training pass also supplies the old policy's log-probabilities.
    These are detached before the first update and held fixed for all
    inner epochs of that rollout, saving one forward pass. Without
    `--rollout-cache`, the old policy is scored separately. Different
    matrix sizes can change BF16 rounding and the sampled completions.
  - Add `--share-prompt-scores` to `--rollout-cache` to score each prompt
    once per group in the reference pass and again in each policy epoch.
    The policy builds a fresh differentiable KV cache so every completion
    contributes to the prompt gradient. The last prompt logit predicts
    the first token. Each branch processes its own completion and drops
    the unused last prediction. For four 16-token completions of a 256-token
    prompt this sends 320 positions through the MLPs instead of 1,088.
    Aurora pads suffix queries on the left to keep causal FlashAttention
    and its reduction order. This repeats some attention work. Short prompts
    may not offset the extra call. Use full-attention Llama or Qwen3 with
    fixed position scaling, SDPA, head dimension 64, 128 or 256 on Aurora,
    at least two completions, a cache supporting batch repetition, and
    gradient checkpointing off. This option implies `--fp32-logps`.
  - For the 1B Qwen3 benchmark on M5 Max, set `AURORA_HIP_GRPO_PACKED=1`
    and `AURORA_HIP_GEMM_SPLITK=0` together with `--share-prompt-scores`.
    The packed path processes the prompt and all completions in one
    forward pass. Each branch restarts its positions after the prompt.
    Only SDPA expands the branches, with an independent causal triangle
    per completion. It requires Transformers to pass a rank-four mask to
    SDPA unchanged. Disabling split-K keeps the reduction order stable
    when the packed batch changes projection shapes. Use that setting
    for the unshared FP32 scoring reference as well. The two-pass cache
    path failed the 1B second-update gradient check on this device.
  - Use `--fp32-logps` alone for a full-sequence scoring control. Both
    options convert completion logits to FP32 before cross-entropy. Near
    a log-probability of −10, BF16 rounds in increments of 0.0625. This
    can move a ratio across the 1.2 clipping threshold, changing which
    tokens contribute policy gradients. FP32 scores cost extra workspace
    proportional to completion length and vocabulary size. Differences
    in BF16 model arithmetic can still change later rollouts.
  - Scores completions with a deterministic verifiable reward function and
    computes group-normalized advantages $A_i = (r_i - \mu_r) / (\sigma_r + 10^{-4})$.
  - Evaluates per-token policy and frozen reference log-probabilities via fused
    unreduced cross-entropy (`-F.cross_entropy(..., reduction="none")`), reusing
    the frozen base weights via `model.disable_adapter()` in LoRA mode (zero
    extra reference-model VRAM). Full-parameter GRPO creates a separate
    frozen copy before applying the Hugging Face patches to each model.
  - Minimizes the clipped PPO/GRPO surrogate loss plus unbiased Schulman KL
    penalty across `--grpo-epochs` inner updates, with `--check-parity`
    comparing CPU and Aurora loss, KL, and gradients within dtype tolerances.

```sh
# SFT numerical parity (Qwen3 + PEFT LoRA + patch_hf + safetensors roundtrip)
python3 examples/train_trl_sft_grpo_aurora.py \
  --task sft --arch qwen3 --size tiny --mode lora --dtype bf16 \
  --patch-hf --device aurora --strict --check-parity --steps 3

# Interleaved A/B benchmark: unpatched HF vs patch_hf on Qwen3-1B + PEFT LoRA
python3 examples/train_trl_sft_grpo_aurora.py \
  --task sft --arch qwen3 --size 1b --mode lora --dtype bf16 \
  --batch-size 4 --seq-len 1024 --warmup 2 --steps 5 \
  --ab-patch-hf --device aurora --strict --peak-tflops 60.0

# SFT with 8-bit quantized optimizer state (AdamW8bit)
python3 examples/train_trl_sft_grpo_aurora.py \
  --task sft --arch qwen3 --size 1b --mode lora --dtype bf16 \
  --optimizer adamw8bit --patch-hf --device aurora --strict

# GRPO (RLVR) CPU-vs-Aurora parity + live rollout training
python3 examples/train_trl_sft_grpo_aurora.py \
  --task grpo --arch qwen3 --size tiny --mode lora --dtype bf16 \
  --patch-hf --device aurora --strict --check-parity --steps 2 --group-size 4

python3 examples/train_trl_sft_grpo_aurora.py \
  --task grpo --arch qwen3 --size tiny --mode lora --dtype bf16 \
  --patch-hf --device aurora --strict --steps 5 --group-size 4 \
  --prompt-len 32 --completion-len 16

# Share the prompt across four completions on a dropout-free policy.
python3 examples/train_trl_sft_grpo_aurora.py \
  --task grpo --arch qwen3 --size 1b --mode lora --dtype bf16 \
  --batch-size 1 --group-size 4 --prompt-len 256 --completion-len 16 \
  --grpo-epochs 2 --steps 5 --rollout-cache --strict
```

### Advanced Training Stack Features (QLoRA, MoE, Varlen FlashAttention-2)

In `examples/train_70b_qlora_aurora.py`, use `--grad-checkpoint` to
recompute all decoder layers during backward. With Transformers that
support `every_n_layers`, `--checkpoint-every 2` recomputes layers
0, 2, 4 and so on. This trades more memory for less recomputation.
Omit both flags to save every layer's activations.

For example, on M5 Ultra at `53a85a3`, switching from
`--checkpoint-every 1` to `--checkpoint-every 2` raised synthetic Llama
70B NF4 throughput from 208 to 248 tokens/s. Peak allocated memory grew
from 44.55 to 65.23 GiB, with 66.58 GiB reserved at the end of the
second configuration. Allow room for that increase before reducing
checkpoint coverage. This comparison used BF16, batch 1, sequence length
2048 and `AURORA_HIP_QLORA_WIDE=1`, with two warmup and three timed
steps per process in 1/2/2/1 order.

Keep the default two warmup steps when comparing steady-state allocator
counts. The first step creates optimizer state. The second step exercises
the allocator with that state resident. With a single warmup step,
the reported `hipMalloc` count includes any pool growth on step two.
The count tracks new device allocations, so it can be zero even when
PyTorch requests temporary tensors from its cache.

Beyond standard dense pretraining, LoRA SFT, and GRPO, the Aurora HIP training
stack is structured around three additional large-model post-training primitives:

- **QLoRA (4-bit / 8-bit base weights + FP32/BF16 LoRA adapters):** Frozen base
  linear weights can be stored in quantized NF4/INT4 or INT8 blocks and
  dequantized on-the-fly for GEMMs while LoRA adapters train in higher
  precision alongside `AdamW8bit` optimizer states, allowing 32B–70B+ fine-tuning
  within single-node unified memory budgets.
- **Mixture-of-Experts (MoE):** Sparse top-$k$ router dispatch, token
  permutation/unpermutation, and grouped expert MLP projections pair with
  `fused_swiglu` and `patch_hf` to train Qwen3-MoE and Mixtral-family models
  without dense-compute waste.
- **Variable-length FlashAttention-2 (`cu_seqlens`):** Packed multi-sample
  sequences (common in SFT and GRPO datasets with variable prompt/response
  lengths) use cumulative sequence length offsets in `aurora_miopen`
  FlashAttention-2 forward/backward to eliminate padding FLOPs and preserve
  sample-isolated causal attention masks.

---

## Measured Apple M5 Max Results (`ewb-m5`, Borealis)

All measurements below were captured on an Apple M5 Max (40-core G17C, 128 GB
unified memory, Aurora Linux / Mesa Borealis, maxed fans, `strict_mode(True)`
with **zero CPU fallbacks**, **zero steady-state `hipMalloc` calls**, and
**zero GPU faults**):

| Workload | Precision / Config | Throughput | Achieved TFLOP/s | MFU / Utilization | Peak Memory / Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `4096³` GEMM (`aurora_hipblas`) | BF16 → BF16 (`NN`/`NT`/`TN`/`TT`) | — | **58.4 / 56.6 / 50.5 / 59.2** | **84–99%** (of 60 TF) | Barrier-free `bfb_coop_dir` |
| `4096²` FP32 → BF16 cast (`torch_aurora`) | 8 rotating buffers | **490.1 GB/s** | — | **92%** (of 533 GB/s) | 128-bit vectorized `aten_kernels.cu` |
| FA2 Fwd + $O(N)$ Bwd (`aurora_miopen`) | BF16 causal, `1×32/8×1024×128` | **3.00 ms / layer** | **8.60 causal-TF/s** | 95.9 ms / 32 layers | $\le 30,976\text{ B}$ SRAM, zero scratch |
| `125M` pretrain (`--fused-ops --chunked-ce`) | BF16, `B=8, S=1024` | **21,987 tok/s** | **15.69 TFLOP/s** | **26.15%** | 4.65 GiB peak (up from 12,512 tok/s) |
| `1B` pretrain (`--fused-ops --chunked-ce`) | BF16, `B=8, S=1024` | **4,049 tok/s** | **27.93 TFLOP/s** | **46.55%** | 28.45 GiB peak (up from 2,753 tok/s) |
| `7B-LoRA` (151,936 vocab, no ckpt) | BF16, `B=2, S=2048` | **949.5 tok/s** | **27.51 TFLOP/s** | **45.84%** | 29.72 GiB peak (down from 42.93 GiB) |
| `7B-LoRA` (151,936 vocab, no ckpt) | BF16, `B=4, S=2048` (8,192 tok/step) | **962.1 tok/s** | **27.87 TFLOP/s** | **46.45%** | 45.58 GiB peak (down from 72.27 GiB) |
| `32B-LoRA` (30.88B, 151,936 vocab) | BF16, `B=1, S=2048`, `--grad-checkpoint` | **164.2 tok/s** | **21.12 TFLOP/s** | **35.20% MFU** (~53% HFU) | **60.72 GiB peak** on 128 GB M5 Max |
| `32B-QLoRA` NF4 (`QloraLinear`, 30.75B) | BF16 + NF4 (`bs=64`), `B=1, S=2048`, `AdamW8bit`, ckpt | **160.8 tok/s** | **20.70 TFLOP/s** | **34.50% MFU** (~52% HFU) | **20.82 GiB peak** (**2.92×** less VRAM than BF16 LoRA!), 0 fallbacks |
| **`70B-QLoRA` NF4 (`Llama-3-70B`, 70.55B)** | BF16 + NF4 (`bs=64`), `B=1, S=1024`, `AdamW8bit`, ckpt | **78.9 tok/s** | **22.66 TFLOP/s** | **37.77% MFU** (~57% HFU) | **42.58 GiB peak** (35.86 GiB NF4 vs 127.5 GiB BF16 = 3.56×; 7.8s streaming init), 1,120-tensor `safetensors` PASS |
| Real HF `Qwen3-1B` + `peft` LoRA (unpatched → `patch_hf`) | `transformers 5.27.1`, `peft 0.22.0`, `B=4, S=1024` | **1,914 → 3,349 tok/s** (**1.75×**) | **9.28 → 16.24 TFLOP/s** | **15.5% → 27.06%** | `12.33 → 9.25 GiB` (**-25%**), **0 CPU fallbacks** |
| Real HF `Qwen3-7B` + `peft` LoRA (`patch_hf`) | `transformers 5.27.1`, `peft 0.22.0`, `B=2, S=2048`, 151,936 vocab | **853.0 tok/s** | **24.71 TFLOP/s** | **41.18%** | **34.03 GiB peak**, **0 CPU fallbacks**, 448-tensor `safetensors` PASS |
| Unmodified `trl` + `diffusers` + 2-rank Gloo `DDP` | `trl 1.20` (`SFTTrainer`/`GRPOTrainer`), `diffusers 0.44` (UNet/DiT), `DDP` | **5 / 5 PASS** | — | **0 CPU fallbacks** | `DDP` ref err `0.0` across 2 ranks; `48/49` `torch_aurora` tests (incl. >4 GiB tensor) PASS |
| **`torch.compile(backend="aurora")`** (FX fusion + HIP graphs + disk cache) | Custom GatedResidual, DeltaGate, 4M Pseudo-Huber; full HF `Qwen3`; `reduce-overhead` | **2.84–3.33×** custom · **1.20×** `Qwen3` · **2.91×** HIP-Graph replay | — | **0 CPU fallbacks** | Persistent SPIR-V disk cache: `533.7 → 0.112 ms` (**4,774×** warm restart); `0` steady `hipMalloc`s |
| **Streaming sharded QLoRA + PEFT export** | `from_pretrained_qlora` (4-shard `.safetensors`) + stock `PeftModel` | **4 / 4 PASS** (Llama + Qwen3) | — | **0 CPU fallbacks** | Zero `meta` leftovers, `0` steady `hipMalloc`s, `PeftModel` logit `cos = 0.99996–0.99998` |
| **Real HF `Qwen3Moe` (128 experts) + `FSDP2`** | `patch_hf(model, moe=True)` BF16; 2-rank `fully_shard` / `DTensor` | **3,936 → 9,767 tok/s** (**2.48×**) | — | **0 CPU fallbacks** | `FSDP2` bit-identical across ranks, 50% per-rank parameter sharding |
| **Vulkan GPU-Timestamp Perfetto Profiler** | `torch_aurora.profiler` on `Qwen3-125m` LoRA (`B=2, S=512`, BF16) | **97.3% GPU util** (`124.7 / 128.2 ms`) | — | **0 mid-step syncs** | `2,129` GPU timestamps (Fwd/Bwd/Opt), CPU→GPU flow arrows, live VRAM curve, `0` fallbacks |
| **Native `VK_EXT_shader_float8` CoopMat + `FP8Linear` training** | 108 `SPV_EXT_float8` shaders (`10.08M` checks); `4096³` `E5M2×E4M3`; `1B` pretrain & `7B-FP8-LoRA` | `4096³`: **45.76 TF/s** CoopMat · `1B` FP8: **2,391 tok/s** (96.6% BF16) · `7B-FP8-LoRA`: **615.8 tok/s** (`9.79 GiB`) | **54.1–55.1 TF/s** tiled FP8 linear | **-48.44%** weight VRAM, **0 fallbacks** | Borealis `agx_nir_lower_cmat.c` currently widens FP8→FP16 before MMA; `AURORA_HIP_FP8_COOPMAT_LINEAR=1` ready for direct G17C FP8 NAX lowering |
| **VLM / Video DiT ops (`torch_aurora`)** | `Conv3d` + bwd, `upsample_bicubic2d`/`nearest3d`/`trilinear3d` + bwd | **55 / 56 pytest + 65 subtests PASS** | — | **0 CPU fallbacks** | Includes >4 GiB single tensor on M5 Max, 31 BDA kernels / 0 spills |
| 70B-scale QLoRA NF4 (`aurora_qlora`) | BF16, `28672×8192`, `T=2048`, `bs=64` | **18.5 / 17.6 ms** (Fwd / Bwd) | **51.95 / 54.57 TFLOP/s** | **86–223%** of dense GEMM | 126 MiB packed+scales vs 448 MiB dense ($\le 32\text{ MiB}$ slab) |
| `AdamW8bit` (`aurora_moe`) | FP32, `16.8M` params, `bs=256` | **526.63 GB/s** (`0.512 ms`) | — | **98.8%** (of 533 GB/s) | 2.03 B/param state (**3.94×** smaller than FP32) |
| `Qwen3-30B-A3B` GPU-Driven Grouped MoE (`aurora_moe`) | FP16 / BF16, `T=2048`, `E=128`, `topK=8`, `d=2048`, `ff=768` | **16.40 / 20.25 ms** (total) | **28.28 / 22.91 TFLOP/s** | **4.18× FP16 / 3.27× BF16** | Single-dispatch GPU grouped CoopMat GEMM (vs 68.6 / 66.2 ms legacy), $\le 8.7\text{ KiB}$ SRAM |
| Direct-Load Long-Context FA2 (`aurora_miopen`) | BF16 causal, `H=32/8, D=128`, `S=1024..8192` | `S=4096`: **5.79 / 22.50 ms**; `S=8192`: **21.48 / 86.92 ms** | — | **1.14–1.26× faster** | Direct-load Fwd (`3,392 B` SRAM, 0 WG barriers) + subgroup-reduced Bwd |
| Packed `varlen` FA2 (`cu_seqlens`) | BF16 causal, `[64, 128, 256, 1024]` vs `4×1024`, `H=32/8`, `D=128` | **3.21 vs 8.87 ms** | — | **2.76× faster** | Zero padding FLOPs, GPU-resident `cuSeqlens` |
| `CompiledGraph` wavefront barrier elision | 232-node DAG (`VkCommandBuffer`) | — | — | **-68.8% barriers** | **-23.8%** wall time on M5 Max (**-38.9%** on RX 7900 XTX) |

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
- **Apple M5 Ultra (80-core):** ~1,027 GB/s sustained triad bandwidth
  and >86 TFLOP/s cooperative-matrix FP16 GEMM in standalone screening.

When benchmarking sustained training on a laptop-chassis Mac (such as the 16"
M5 Max), lock fans to maximum speed during the timed run to avoid thermal
throttling (~101–108 °C under automatic fan curves), synchronize before and
after the timed loop, and verify both `cpu_fallback_count == 0` and
`steady_hip_mallocs == 0`.
