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
| Real HF `Qwen3-7B` + `peft` LoRA | BF16, `patch_hf(model)`, `B=2, S=2048` | **853.0 tok/s** (`24.71 TF/s`) | **41.18% MFU** (`34.03 GiB`) |
| Real HF `Qwen3-1B` + `peft` LoRA | 1-line `patch_hf(model)` speedup | **1,913 → 3,349 tok/s** (**1.75×**) | VRAM `12.33 → 9.25 GiB` (**-25%**) |
| 70B-scale QLoRA NF4 (`28672×8192`) | BF16, `T=2048`, `126 MiB` vs `448 MiB` | **50.6–55.2 TFLOP/s** | Up to **222.7%** of dense down-proj |
| `AdamW8bit` (`libaurora_moe`) | FP32, `16.8M` params, `bs=256` | **526.63 GB/s** (`0.512 ms`) | **98.8%** of triad (**3.94×** smaller state) |
| Packed `varlen` FlashAttention-2 | BF16, `[64,128,256,1024]` vs `4×1024` | **3.21 ms** vs `8.87 ms` | **2.76× faster**, `≤32 KiB` SRAM |
| `Qwen3-30B-A3B` Fused MoE | BF16, `T=2048, E=128, topK=8` | **66.61 ms** (Fwd + Bwd) | Deterministic grouped GEMM |
| Real GRPO (RLVR) | `Qwen3` + `peft` + `patch_hf`, BF16 | **CPU parity PASS** (`cos 0.9934`) | **0 CPU fallbacks** |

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

Build and install the C++20 `PrivateUse1` backend against any standard PyTorch
installation (2.5+ recommended):

```sh
TORCH_CMAKE_PREFIX="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"

cmake -S torch_aurora -B build-torch-aurora \
  -DCMAKE_BUILD_TYPE=Release \
  -DAURORA_HIP_PREFIX="$PWD/build-shared/prefix" \
  -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PREFIX" \
  -DPython3_EXECUTABLE="$(which python3)"

cmake --build build-torch-aurora --parallel "$(nproc)"

# Install with torch.autoload support (automatically registers device="aurora" on `import torch`)
cp build-torch-aurora/torch_aurora/_C*.so torch_aurora/torch_aurora/
pip install --no-build-isolation --no-deps ./torch_aurora
export LD_LIBRARY_PATH="$PWD/build-shared/prefix/lib:${LD_LIBRARY_PATH:-}"
```

Run unmodified PyTorch or HuggingFace `transformers` + `peft` models directly:

```python
import torch
import torch_aurora  # optional once installed via torch.autoload
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16).to("aurora")
torch_aurora.patch_hf(model)  # 1-line fused RMSNorm, RoPE, SwiGLU & chunked CrossEntropy

optimizer = torch_aurora.AdamW8bit(model.parameters(), lr=1e-4)
```

Flagship training examples:
- [examples/train_llm_aurora.py](examples/train_llm_aurora.py) — Pretraining & LoRA (`tiny`, `125m`, `1b`, `7b-lora`, `32b-lora`) with `--fused-ops`, `--chunked-ce`, `--graph`, `--strict`, and `--check-parity`.
- [examples/train_hf_peft_aurora.py](examples/train_hf_peft_aurora.py) — Unmodified HuggingFace `transformers` (`Qwen3`/`Llama`) + `peft` LoRA with CPU parity and `safetensors` checkpoint round-trip.
- [examples/train_trl_sft_grpo_aurora.py](examples/train_trl_sft_grpo_aurora.py) — Packed SFT and GRPO (RLVR) with `patch_hf` and `AdamW8bit`.

Full build, API, and benchmark reference: [docs/training-stack.md](docs/training-stack.md).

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
  `patch_hf(model)`, `AdamW8bit`, `qlora_linear`, `flash_attn_varlen`,
  `Conv1d`/`Conv2d`, `GroupNorm`, and strict zero-fallback mode.
- **Training Kernel Libraries**:
  - `libaurora_train` ([include/aurora/train.h](include/aurora/train.h)): 29 fused BDA entry points (chunked CrossEntropy up to 256K vocab, RMSNorm/LayerNorm, SwiGLU/SiLU/GELU, RoPE, Embedding, fused AdamW, grad norm & clip).
  - `libaurora_qlora` ([include/aurora/qlora.h](include/aurora/qlora.h)): exact `bitsandbytes` NF4 & symmetric INT4 blockwise quant/dequant and tiled dequant + CoopMat QLoRA Linear Fwd/Bwd (`≤32 MiB` slab).
  - `libaurora_moe` ([include/aurora/moe.h](include/aurora/moe.h)): fused Top-K softmax router, deterministic token permute/unpermute, grouped expert GEMM (`FWD`/`BWD_X`/`BWD_W`), and blockwise 8-bit AdamW.
  - **FlashAttention-2** ([include/aurora/flash_attn.h](include/aurora/flash_attn.h)): FP16/BF16 dense and packed `varlen` (`cu_seqlens`) + sliding-window Fwd (FP32 LSE) & atomics-free $O(N)$ Bwd (`D=64/128/256`, GQA, `≤32 KiB` SRAM, zero scratch).
- **HIP / ROCm Math Libraries**:
  - [hipBLAS / rocBLAS](docs/blas.md) (`VK_KHR_cooperative_matrix` & `NV_coopmat2` GEMM, Split-K LoRA tiles, FP16/BF16/FP32/complex)
  - [MIOpen](docs/miopen.md) · [hipSOLVER / rocSOLVER](docs/solver.md) · [hipFFT / rocFFT](docs/fft.md) · [hipSPARSE / rocSPARSE](docs/sparse.md) · [rocPRIM](docs/scan.md) · [hipCUB](docs/hipcub.md) · [hipRAND / rocRAND](docs/rand.md)
- **Additional Bridges & Validation**:
  [Mapped NumPy & DLPack](docs/array.md) · [Legacy `torch.compile` bridge](docs/torch.md) · [Triton prototype](docs/triton.md) · [ROCm `hip-tests` conformance](docs/hip-tests.md) · [Validation record](docs/validation.md)

---

## Scope & Limitations

- **Single-device Vulkan compute:** Multi-GPU / RCCL collectives are not yet implemented.
- **Source-level / PrivateUse1 compatibility:** Aurora HIP compiles HIP/CUDA source code to SPIR-V and integrates into PyTorch via `PrivateUse1`; it does not execute precompiled AMD HSACO / `.hip_fatbin` binaries or stock ROCm PyTorch wheels.
- **Security model:** Device buffers and shaders are trusted inputs; keep accesses in bounds and verify new workloads against an independent reference.
