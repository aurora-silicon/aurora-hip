# Aurora HIP

HIP runtime, ROCm-free Clang-to-SPIR-V compiler, GPU math/AI libraries, and
native C++ PyTorch `PrivateUse1` training stack (`device="aurora"`) running on
Vulkan — built for Apple Silicon Linux with **Mesa Borealis**, and tested
cross-platform on AMD RADV.

Aurora HIP compiles HIP/CUDA C++ source kernels directly to Vulkan 1.2 /
SPIR-V 1.5 with `VK_KHR_buffer_device_address` (`PhysicalStorageBuffer64`),
giving kernels true 64-bit GPU pointers, >4 GiB single allocations on unified
memory, pointers-in-structs, compiled `VkCommandBuffer` HIP graphs, and
hardware matrix acceleration (`VK_KHR_cooperative_matrix` and `NV_coopmat2`).

> **How this relates to ROCm wheels:** Stock ROCm PyTorch wheels ship
> precompiled x86_64 AMD ISA machine code (`.hip_fatbin` / HSACO) and link
> against binary AMD libraries, so they cannot execute directly on Apple
> Silicon. Instead, Aurora HIP provides:
> 1. **Native PyTorch (`torch_aurora`)** — a C++ `PrivateUse1` plugin for the
>    standard upstream `aarch64`/`x86_64` PyTorch wheel (`torch.autoload`,
>    zero PyTorch fork required) supporting unmodified HuggingFace
>    `transformers`, `peft`, SFT, and GRPO with **zero CPU fallbacks**.
> 2. **Source-built HIP/CUDA C++ projects (`hipcc`)** — unmodified projects
>    such as `llama.cpp -DGGML_HIP=ON` compile natively on ARM64 Linux with
>    zero `/opt/rocm` dependency.

---

## Measured Highlights on Apple M5 Max (128 GB, Mesa Borealis)

All measurements below were collected on Apple M5 Max (40-core G17C, 60 TFLOP/s
BF16/FP16 matrix peak, 533 GB/s triad bandwidth, maxed fans, 0 GPU faults,
0 CPU fallbacks). See [docs/training-stack.md](docs/training-stack.md) for
exact commands and full methodology.

| Workload | Precision / Config | Measured Result | Peak / Utilization |
|---|---|---|---|
| `hipBLAS` 4096³ GEMM | BF16 (`H_COOP_DIR`) | **59.76 TFLOP/s** | **99.6%** of 60 TF/s |
| `1B` LLM pretraining | BF16, `B=8, S=1024` | **4,049 tok/s** (`27.93 TF/s`) | **46.55% MFU** |
| `7B` LoRA fine-tuning | BF16, `B=4, S=2048`, `151,936` vocab | **962.1 tok/s** (`27.87 TF/s`) | **46.45% MFU** (`45.58 GiB`) |
| `32B` LoRA fine-tuning | BF16, `30.88B`, `B=1, S=2048`, ckpt | **164.2 tok/s** (`21.12 TF/s`) | **35.20% MFU / ~53% HFU** (`60.72 GiB`) |
| `32B` QLoRA NF4 fine-tuning | BF16 + NF4 (`bs=64`), `B=1, S=2048`, `AdamW8bit` | **160.8 tok/s** (`20.70 TF/s`) | **34.50% MFU** (**20.82 GiB**, **2.92×** less VRAM!) |
| **`70B` QLoRA NF4 (`Llama-3-70B`)** | BF16 + NF4 (`bs=64`), `70.55B`, `B=1, S=1024`, `AdamW8bit` | **78.9 tok/s** (`22.66 TF/s`) | **37.77% MFU / ~57% HFU** (**42.58 GiB** peak!) |
| Real HF `Qwen3-7B` + `peft` LoRA | BF16, `patch_hf(model)`, `B=2, S=2048` | **853.0 tok/s** (`24.71 TF/s`) | **41.18% MFU** (`34.03 GiB`) |
| Real HF `Qwen3-1B` + `peft` LoRA | 1-line `patch_hf(model)` speedup | **1,913 → 3,349 tok/s** (**1.75×**) | VRAM `12.33 → 9.25 GiB` (**-25%**) |
| Unmodified `trl` + `diffusers` + `DDP` / `FSDP2` | `trl 1.20` (`SFT`/`GRPO`), `diffusers 0.44` (UNet/DiT), 2-rank `DDP` & `FSDP2` | **6 / 6 PASS** (`50%` FSDP2 shard) | **0 CPU fallbacks** |
| **`torch.compile(backend="aurora")`** | Custom blocks · full HF `Qwen3` · `reduce-overhead` HIP graphs · disk cache | **2.84–3.33×** custom · **1.20×** `Qwen3` · **2.91×** graph replay | `533.7 → 0.112 ms` warm disk cache (**4,774×**) |
| **Real HF `Qwen3Moe` (128 experts, BF16)** | 1-line `patch_hf(model, moe=True)` (`torch_aurora.moe_swiglu`) | **3,936 → 9,767 tok/s** (**2.48×**) | **0 CPU fallbacks** |
| **Native FP8 CoopMat + `FP8Linear` training** | 108 `SPV_EXT_float8` shaders · `1B` pretrain · `7B-FP8-LoRA` | **45.8 TF/s** `4096³` CoopMat · **2,391 tok/s** `1B` · **615.8 tok/s** `7B` (`9.79 GiB`) | **-48.4%** weight RAM (**54–55 TF/s** tiled FP8 linear) |
| **Vulkan GPU-Timestamp Perfetto Profiler** | `torch_aurora.profiler` on `Qwen3-125m` LoRA (`B=2, S=512`) | **97.3% GPU util**, `2,129` GPU timestamps | **0 mid-step syncs**, Chrome/Perfetto JSON |
| 70B-scale QLoRA NF4 (`28672×8192`) | BF16, `T=2048`, `126 MiB` vs `448 MiB` | **50.6–55.2 TFLOP/s** | Up to **222.7%** of dense down-proj |
| `AdamW8bit` (`libaurora_moe`) | FP32, `16.8M` params, `bs=256` | **526.63 GB/s** (`0.512 ms`) | **98.8%** of triad (**3.94×** smaller state) |
| `Qwen3-30B-A3B` GPU-Driven Grouped MoE | FP16 / BF16, `T=2048, E=128, topK=8` | **16.40 / 20.25 ms** (`28.28 / 22.91 TF/s`) | **4.18× FP16 / 3.27× BF16** vs host loop |
| Long-Context & Packed `varlen` FA2 | BF16 causal, `D=128`, `S=1024..8192` | **1.14–1.26×** dense (`3,392 B` Fwd SRAM); **2.76×** packed `varlen` | `≤31 KiB` SRAM, zero scratch |

See [docs/apple-silicon-comparison.md](docs/apple-silicon-comparison.md) for a
strictly cited comparison against publicly published macOS MLX and PyTorch MPS
benchmarks and architectural tracking issues.

---

## Quick Start

### Prerequisites

- Linux (`aarch64` Apple Silicon or `x86_64`)
- CMake 3.20+, C++17 compiler (C++20 for `torch_aurora`), Python 3.10+
- `glslc` (shaderc) and Vulkan 1.2+ headers/loader (`libvulkan`) with
  `VK_KHR_buffer_device_address`
- For `hipcc --clang-spv` / HIPRTC: system `clang++` (with AMDGPU target),
  `opt`, `llvm-dis`, `libLLVM`, `libclang`, and `spirv-val` — **no `/opt/rocm`
  required**

### 1. Build Aurora HIP & Run Tests

```sh
cmake -S . -B build-shared \
  -DBUILD_SHARED_LIBS=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-shared --parallel "$(nproc)"
ctest --test-dir build-shared --output-on-failure
cmake --install build-shared --prefix "$PWD/build-shared/prefix"
```

### 2. Native PyTorch Training (`device="aurora"`)

The default build produces two wheels. **torch-aurora** registers the native
PyTorch device and provides tensor operations. **[Aurora Training](training/README.md)**
adds automatic training optimizations and Hugging Face integrations. Both use
the same HIP SDK. The [Arch package](packaging/arch/PKGBUILD) installs the SDK
and libraries separately.

Build both wheels with the Python environment that will run them. Start
with PyTorch and the model dependencies installed and an empty `dist/`.

```sh
packaging/build-torch-aurora-wheel.sh \
  --prefix "$PWD/build-shared/prefix" --bundle-libs
python -m pip install --no-index dist/torch_aurora-*.whl dist/aurora_training-*.whl
```

Upgrading from the combined 0.1.0 wheel? Install both wheels to keep automatic
training and legacy imports. The `torch-aurora[hf]` extra also selects the
compatible training package. For just the device, build with `--backend-only`
and install the native wheel. See the [installation guide](docs/training-stack.md#build--install)
for dependency resolution and upgrades.

Run unmodified PyTorch, HuggingFace `transformers` + `peft`, `trl`, `diffusers`,
or multi-process `torch.distributed` (`gloo` DDP) directly:

```python
import torch  # torch_aurora autoloads via torch.backends entry point
import aurora_training
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
aurora_training.patch_hf(model, qlora=True)  # 1-line 4-bit NF4 QLoRA + fused RMSNorm/RoPE/SwiGLU/chunked-CE
optimizer = aurora_training.AdamW8bit(model.parameters(), lr=1e-4)
```

For ordinary training, moving a model to `"aurora"` enables
[automatic eager training](docs/training-stack.md#automatic-eager-training)
for supported RMSNorm and SwiGLU patterns. Default PyTorch AdamW also
selects fused updates for compatible FP32 and BF16 parameters.

Flagship training & developer examples:
- [examples/train_70b_qlora_aurora.py](examples/train_70b_qlora_aurora.py) — End-to-end 4-bit NF4 QLoRA fine-tuning (`tiny-qlora`, `7b-qlora`, `32b-qlora`, **`70b-qlora`** `Llama-3-70B` in `42.58 GiB`), streaming sharded `.safetensors` checkpoint loader (`from_pretrained_qlora`), and standard HuggingFace `peft` adapter export (`export_peft_adapter`).
- [examples/train_fp8_aurora.py](examples/train_fp8_aurora.py) — End-to-end OCP E4M3FN FP8 pretraining & LoRA (`tiny`, `125m`, `1b`, `7b-fp8-lora`, `32b-fp8-lora`, `70b-fp8-lora`) with `--compare-bf16` and `patch_hf(..., fp8=True)`.
- [examples/bench_torch_compile_aurora.py](examples/bench_torch_compile_aurora.py) — `torch.compile(model, backend="aurora")` `aot_autograd` FX fusion, full HuggingFace `Qwen3`, `mode="reduce-overhead"` HIP-Graph replay, and persistent disk-cache benchmark.
- [examples/train_moe_fsdp2_aurora.py](examples/train_moe_fsdp2_aurora.py) — Real HuggingFace `Qwen3MoeForCausalLM` (`patch_hf(..., moe=True)`) and 2-rank PyTorch `FSDP2` (`fully_shard` / `DTensor`).
- [examples/profile_train_aurora.py](examples/profile_train_aurora.py) — Vulkan hardware-timestamp GPU profiler exporting Chrome / Perfetto JSON traces with CPU→GPU flow arrows and live VRAM timelines.
- [examples/train_ecosystem_trl_diffusers.py](examples/train_ecosystem_trl_diffusers.py) — Unmodified upstream `trl` (`SFTTrainer`, `GRPOTrainer`), `diffusers` (UNet & DiT LoRA), and 2-rank Gloo `DDP` (`--strict`, 0 fallbacks).
- [examples/train_llm_aurora.py](examples/train_llm_aurora.py) — Pretraining & LoRA (`tiny`, `125m`, `1b`, `7b-lora`, `32b-lora`) with `--fused-ops`, `--chunked-ce`, `--graph`, `--strict`, and `--check-parity`.
- [examples/train_hf_peft_aurora.py](examples/train_hf_peft_aurora.py) — Unmodified HuggingFace `transformers` (`Qwen3`/`Llama`) + `peft` LoRA with CPU parity and `safetensors` checkpoint round-trip.
- [examples/train_trl_sft_grpo_aurora.py](examples/train_trl_sft_grpo_aurora.py) — Packed SFT and GRPO (RLVR) with `patch_hf` and `AdamW8bit`.

Full build, API, and benchmark references:
[docs/training-stack.md](docs/training-stack.md) ·
[docs/apple-silicon-comparison.md](docs/apple-silicon-comparison.md) ·
[packaging/arch/PKGBUILD](packaging/arch/PKGBUILD).

### 3. Build Third-Party HIP C++ Projects (`hipcc` & `llama.cpp`)

Compile standalone `.hip` / `.cu` programs with the ROCm-free Clang SPIR-V
toolchain:

```sh
export ROCM_PATH=/nonexistent
export AURORA_HIP_CLANG_SPV=1
"$PWD/build-shared/prefix/bin/hipcc" -O3 examples/vector_add.hip -o build-shared/add
./build-shared/add
```

Unmodified upstream `llama.cpp` builds natively on Apple Silicon or x86_64
Linux with `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON` using
`-DAURORA_HIP_INSTALL_COMPAT_PACKAGES=ON`; see
[docs/clang-spv.md](docs/clang-spv.md) for the exact CMake invocation.

---

## Architecture & Libraries

- **Runtime & Driver** ([docs/runtime.md](docs/runtime.md), [docs/driver.md](docs/driver.md)):
  HIP runtime & driver APIs, `VK_KHR_buffer_device_address` 64-bit pointers
  (>4 GiB single allocations), compiled `VkCommandBuffer` HIP graphs with
  Kahn wavefront barrier elision, streams/events, stream-ordered pools, VMM,
  textures/surfaces, and HIPRTC.
- **Compilers** ([docs/clang-spv.md](docs/clang-spv.md), [docs/frontend.md](docs/frontend.md)):
  ROCm-free Clang LLVM-IR → SPIR-V 1.5 BDA compiler (`--clang-spv`) with
  vectorized 64/128-bit memory ops, transparent >32 KiB shared-memory spill,
  gfx1100 WMMA → `VK_KHR_cooperative_matrix`, and fast-path `hipvk` frontend.
- **PyTorch `PrivateUse1` Stack** ([docs/training-stack.md](docs/training-stack.md)):
  `torch_aurora/` C++20 backend, caching GPU allocator (0 steady-state
  `hipMalloc`s), BF16/FP16 autocast & `GradScaler`, `torch.autoload`,
  `qlora_linear`, `flash_attn_varlen`,
  `Conv1d`/`Conv2d`, `GroupNorm`, and strict zero-fallback mode.
- **[Aurora Training](training/README.md)** provides automatic selection,
  `patch_hf(model)`, QLoRA and `AdamW8bit`.
- **Training Kernel Libraries**:
  - `libaurora_train` ([include/aurora/train.h](include/aurora/train.h)): 29 fused BDA entry points (chunked CrossEntropy up to 256K vocab, RMSNorm/LayerNorm, SwiGLU/SiLU/GELU, RoPE, Embedding, fused AdamW, grad norm & clip).
  - `libaurora_qlora` ([include/aurora/qlora.h](include/aurora/qlora.h)): exact `bitsandbytes` NF4 & symmetric INT4 blockwise quant/dequant and tiled dequant + CoopMat QLoRA Linear Fwd/Bwd (`≤32 MiB` slab).
  - `libaurora_moe` ([include/aurora/moe.h](include/aurora/moe.h)): fused Top-K softmax router, deterministic token permute/unpermute, single-dispatch GPU-driven grouped CoopMat GEMM (`FWD`/`BWD_X`/`BWD_W`), and blockwise 8-bit AdamW.
  - `libaurora_fp8` ([include/aurora/fp8.h](include/aurora/fp8.h)): runtime `VK_EXT_shader_float8` enablement + 108 validated `SPV_EXT_float8` `VK_KHR_cooperative_matrix` GEMM shaders (`E4M3`/`E5M2`, `NT`/`NN`/`TN`), OCP E4M3FN/E5M2 quantization, and tiled CoopMat FP8 Linear Fwd/Bwd (`FP8Linear`, `patch_hf(..., fp8=True)`).
  - **FlashAttention-2** ([include/aurora/flash_attn.h](include/aurora/flash_attn.h)): FP16/BF16 dense and packed `varlen` (`cu_seqlens`) + sliding-window Fwd (FP32 LSE) & atomics-free $O(N)$ Bwd (`D=64/128/256`, GQA, `≤32 KiB` SRAM, zero scratch).
- **HIP / ROCm Math Libraries**:
  - [hipBLAS / rocBLAS](docs/blas.md) (`VK_KHR_cooperative_matrix` & `NV_coopmat2` GEMM, Split-K LoRA tiles, FP16/BF16/FP32/complex)
  - [MIOpen](docs/miopen.md) · [hipSOLVER / rocSOLVER](docs/solver.md) · [hipFFT / rocFFT](docs/fft.md) · [hipSPARSE / rocSPARSE](docs/sparse.md) · [rocPRIM](docs/scan.md) · [hipCUB](docs/hipcub.md) · [hipRAND / rocRAND](docs/rand.md)
- **Additional Bridges & Validation**:
  [Mapped NumPy & DLPack](docs/array.md) · [Legacy `torch.compile` bridge](docs/torch.md) · [Triton prototype](docs/triton.md) · [ROCm `hip-tests` conformance](docs/hip-tests.md) · [Validation record](docs/validation.md)

---

## Scope & Limitations

- **Multi-process distributed training:** Single-device Vulkan compute per process; multi-process / multi-Mac `torch.distributed` DDP works over Gloo TCP/Thunderbolt via `torch_aurora.register_distributed_backend()`. Native RCCL GPU-direct collectives are not yet implemented.
- **Source-level / PrivateUse1 compatibility:** Aurora HIP compiles HIP/CUDA source code to SPIR-V and integrates into PyTorch via `PrivateUse1`; it does not execute precompiled AMD HSACO / `.hip_fatbin` binaries or stock ROCm PyTorch wheels.
- **Security model:** Device buffers and shaders are trusted inputs; keep accesses in bounds and verify new workloads against an independent reference.
