# Apple Neural Engine (ANE), Quantized NAX, and Gated DeltaNet Subsystems

Aurora HIP integrates Aurora Lily's pure-Rust H16/H17 HWX compiler (`liblily_ane`),
zero-copy Vulkan DMA-BUF + `SYNC_FILE` interop, live two-point GPU+ANE contention
splitting, quantized cooperative-matrix GEMMs (including NVFP4 block-16 with
256-point Walsh-Hadamard hardening), and Gated DeltaNet (GDN) kernels as modular
CMake libraries with optional PyTorch bindings.

## Layered Architecture

```mermaid
flowchart TD
    Py["torch_aurora Python API (ane.py, gdn.py, hf_patch.py)"]
    Ext["torch_aurora._C (ane_ops.cpp, gdn_ops.cpp)"]
    subgraph AneMod["libaurora_ane (src/ane/)"]
        Engine["engine.cpp (public C API, lifecycle, LoRA)"]
        Weights["weights.cpp (host packing, FP16/INT8/INT4)"]
        RuntimeProg["runtime_program.cpp (HWX load, shared surfaces, ring sync)"]
        Split["split_dispatch.cpp (concurrent GPU+ANE dispatch, live auto-calib)"]
        Calib["calibration.cpp (2-point contention solver)"]
        InteropK["interop_kernels.cpp (surface pack/unpack, fused activations)"]
        Backend["backend_lily.cpp (liblily_ane wrapper)"]
    end
    Quant["libaurora_quant (quant_nax.cpp, nvfp4.cpp, moe_sorted.cpp)"]
    Gdn["libaurora_gdn (gdn.cpp: conv/norm/recurrence, state codec, LoRA add)"]
    Runtime["libaurora_hip (DMA-BUF, SYNC_FILE, host-mem import, fault/serials)"]
    Lily["liblily_ane (lily-ane-ffi C ABI, pure-Rust H16/H17 HWX compiler)"]
    Kernel["Linux accel/ane ABI v3 & Vulkan 1.2+ Driver (Borealis / RADV)"]

    Py --> Ext
    Ext --> Engine
    Ext --> Quant
    Ext --> Gdn
    Ext --> Runtime
    Engine --> Weights
    Engine --> RuntimeProg
    Engine --> Split
    Split --> Calib
    Split --> RuntimeProg
    RuntimeProg --> InteropK
    RuntimeProg --> Backend
    InteropK --> Runtime
    Backend --> Lily
    Quant --> Runtime
    Gdn --> Runtime
    Lily --> Kernel
    Runtime --> Kernel
```

- **`liblily_ane` (`lily-ane-ffi` C ABI v1):** Pure-Rust H16 (M4) / H17 (M5) HWX
  compiler and Linux `accel/ane` ABI v3 runtime (`lily_ane.h`). Compiles static
  FP16/INT8/INT4 linear layers, multi-output FP16 projections, and L2-chained
  SwiGLU/GeGLU/GELU-ERF MLP subgraphs without requiring ANE hardware at compile
  time.
- **`libaurora_hip` (`include/aurora/interop.h`):** Zero-copy external memory
  (`auroraImportDmaBuf`, `auroraExportDmaBuf`, `auroraImportHostMemory`),
  binary `SYNC_FILE` semaphores (`auroraExternalSemaphore*`), foreign
  queue-family ownership transfers (`auroraStreamReleaseExternalBuffer` /
  `auroraStreamAcquireExternalBuffer`), runtime fault status, and
  accepted/completed queue serials.
- **`libaurora_ane` (`include/aurora/ane.h`, `src/ane/`):** Modular runtime
  split into:
  - `weights.cpp` — host weight conversion and per-channel quantization preparation
  - `runtime_program.cpp` — HWX loading, shared external surfaces, and DMA-BUF / `SYNC_FILE` ring transport (with mmap fallback)
  - `split_dispatch.cpp` — concurrent GPU+ANE token-split execution and live two-point GPU-timestamp auto-calibration cache
  - `calibration.cpp` — analytical GPU+ANE memory-contention split model
  - `interop_kernels.cpp` — Borealis <-> ANE `[1, C, 1, chunkM]` FP16 surface pack/unpack and fused activation shaders (`tools/ane_shaders.py`)
  - `backend_lily.cpp` — `liblily_ane` C FFI adapter
  - `engine.cpp` — public C API entry points, fused MLP subgraphs, multi-output linear projections, and frozen-base LoRA forward/`dX` helpers
- **`libaurora_quant` (`include/aurora/quant_nax.h`, `include/aurora/nvfp4.h`):**
  Unsigned affine Q4/Q8 quantization/dequantization and `skinny_cmat` linear
  forward, symmetric INT8 activation cooperative-matrix GEMM, two-bucket indirect
  sorted / affine grouped MoE GEMMs (`tools/quant_nax_shaders.py`), and NVFP4
  block-16 quantization/linear GEMM with 256-point orthonormal Walsh-Hadamard
  hardening (`tools/nvfp4_shaders.py`).
- **`libaurora_gdn` (`include/aurora/gdn.h`):** Causal depthwise 1D conv with
  rolling state, gated RMSNorm, single-step and prefill GDN recurrence, INT8
  block-32 recurrent state codec (BF16 scales), and fused position-invariant
  LoRA side-branch accumulation.
- **`torch_aurora` (`ane.py`, `gdn.py`, `hf_patch.py`):** Exposes `interop_caps`,
  `ane_available`, `AneLinear`, `AneMultiLinear`, `AneSwiGLU`, `AneGeGLU`,
  `AneGeluMLP`, `AneFrozenLoraLinear`, GDN/quant wrappers, and
  `patch_model_ane(model, ..., shared_surfaces=True)`.

## Key Runtime Features

### Shared External ANE Surfaces

Reusable external surfaces let multiple compiled programs (for example, all
32–48 transformer layers sharing a single input/output surface pair) avoid
allocating duplicate resident DMA-BUF and ANE surface memory:

- C API: `auroraAneSharedSurfaceCreate`, `auroraAneSharedSurfaceDestroy`,
  `auroraAneSharedSurfaceSizeBytes`, and `auroraAneLinearCreateShared`.
- Python API: `patch_model_ane(..., shared_surfaces=True)`.
- Callers must keep a shared surface alive until every program bound to it is
  destroyed, and must not execute two programs sharing the same surface
  concurrently.

### Multi-Output FP16 Projections

`auroraAneMultiLinear*` (Python: `AneMultiLinear`) compiles up to 15 outputs
sharing a single input surface and a single ANE execution kick — ideal for fused
Q/K/V or Gate+Up projections. Optional caller-owned `sharedInput` and per-output
`sharedOutputs` can be bound at creation time.

### Live 2-Point GPU-Timestamp Auto-Calibration

Under `AURORA_ANE_SPLIT_AUTO`, `auroraAneLinearForward` measures a live
two-point GPU-timestamp calibration across ANE and GPU shares and caches the
resulting `AuroraAneSplitDecision` (`aneShare`, `contentionFactor`,
`predictedGain`, `useAne`) per `(program, m, dtype)`:

- Disable live probing with `AURORA_ANE_AUTOCALIB=0` to fall back to static
  chip heuristics (`auroraAneDefaultTokenShare` / `auroraAneDefaultChannelShare`).
- Inspect cached decisions with `auroraAneGetCachedSplitDecision` and reset
  entries with `auroraAneClearCalibrationCache`.

### NVFP4 Block-16 & 256-Point Walsh-Hadamard Transform

`include/aurora/nvfp4.h` (compiled into `libaurora_quant` from `src/nvfp4.cpp`
and `tools/nvfp4_shaders.py`) adds:

- `auroraNvfp4Quantize` / `auroraNvfp4Dequantize`: 16-element blocks of 8
  LSB-first E2M1 codes per `uint32_t` with unsigned E4M3FN scale bytes (`0x7F`
  sentinel on non-finite blocks).
- `auroraLinearNvfp4Forward`: `Y[M, N] = X[M, K] @ dequant_nvfp4(W[N, K])^T`
  (+ optional bias) using cooperative matrices when available and a portable
  Vulkan 1.1 fallback otherwise.
- `auroraNvfp4WhtQuantize` / `auroraNvfp4WhtDequantize`: applies an orthonormal
  256-point self-inverse Walsh-Hadamard transform (scale `1/16`) per 256-element
  segment (`cols % 256 == 0`) to spread channel outliers across 16-element
  blocks before quantization.

## Building

`cmake/AuroraSubsystems.cmake` exposes the following options:

| Option | Default | Description |
| --- | --- | --- |
| `AURORA_HIP_ENABLE_ANE` | `AUTO` | `AUTO`, `ON` (fatal if missing), or `OFF`. |
| `AURORA_HIP_BUNDLE_LILY_ANE` | `AUTO` | Bundle `liblily_ane` into `CMAKE_INSTALL_PREFIX/lib`. `AUTO` disables bundling when `liblily_ane` lives under `/usr/lib`, `/usr/lib64`, `/lib`, or `/lib64` and enables it otherwise; explicit `ON`/`OFF` overrides auto-detection. |
| `AURORA_HIP_LILY_ANE_PREFIX` | `""` | Prefix containing `lily_ane.h` and `liblily_ane.{so,a}` (also checks `$ENV{AURORA_HIP_LILY_ANE_PREFIX}` and sibling `../aurora-lily`). |
| `AURORA_HIP_LILY_ANE_INCLUDE_DIR` | `""` | Explicit directory containing `lily_ane.h`. |
| `AURORA_HIP_LILY_ANE_LIB` | `""` | Explicit path to `liblily_ane.so` or `liblily_ane.a`. |

Example configure command:

```bash
cmake -B build \
  -DAURORA_HIP_ENABLE_ANE=ON \
  -DAURORA_HIP_LILY_ANE_PREFIX=/path/to/lily-ane-prefix \
  -DBUILD_TESTING=ON
```

When `liblily_ane` is static (`*.a`), `aurora_ane` links `dl`, `pthread`, and
`m` automatically. When `AURORA_HIP_ENABLE_ANE=AUTO` and `liblily_ane` is not
found, `aurora_ane` still builds without `AURORA_HAS_LILY_ANE`: HWX compile/load
returns `hipErrorNotSupported`, while Vulkan surface interop shaders and the
analytical calibration solver remain fully functional.

In `torch_aurora/CMakeLists.txt`, `AURORA_HAS_ANE`, `AURORA_HAS_QUANT`, and
`AURORA_HAS_GDN` default to `ON` and activate whenever the installed
`AuroraHIP` CMake package exports `AuroraHIP::ane`, `AuroraHIP::quant`, and
`AuroraHIP::gdn`. When packaging with `packaging/build-torch-aurora-wheel.sh
--bundle-libs`, any `liblily_ane.so*` present in `${AURORA_HIP_PREFIX}/lib` is
bundled automatically alongside `libaurora_*.so*`.

### Arch Packaging

Two PKGBUILDs live under `packaging/arch/`:

- `packaging/arch/PKGBUILD` (`aurora-hip-git`): builds and installs
  `aurora_quant`, `aurora_gdn`, and `aurora_ane` alongside the core runtime and
  math libraries. It passes `-DAURORA_HIP_ENABLE_ANE=OFF` and
  `-DAURORA_HIP_BUNDLE_LILY_ANE=OFF` so the default package has clean
  `DT_NEEDED` matching `depends` while declaring `lily-ane-ffi` in `optdepends`
  (to enable ANE, add `lily-ane-ffi` to `depends` and pass
  `-DAURORA_HIP_ENABLE_ANE=ON`), and installs `docs/ane.md` under
  `/usr/share/doc/aurora-hip-git/ane.md`.
- `packaging/arch/PKGBUILD.lily-ane-ffi` (`lily-ane-ffi-git`): standalone
  package that runs `cargo build --release --locked -p lily-ane-ffi` and
  installs `/usr/lib/liblily_ane.so`, `/usr/lib/liblily_ane.a`, and
  `/usr/include/lily_ane.h`.

### Tests & Benchmarks

With `-DBUILD_TESTING=ON`, `cmake/AuroraSubsystems.cmake` registers:

- `test_interop` (`interop`) — external interop caps, DMA-BUF, host-mem import, and `SYNC_FILE` semaphores
- `test_ane` (`ane`) — calibration solver, surface pack/unpack & activations, and (when linked) `liblily_ane` compile/runtime checks
- `test_quant_nax` (`quant_nax`) — affine Q4/Q8, INT8-activation CoopMat, and sorted/affine grouped MoE GEMMs
- `test_nvfp4` (`nvfp4`) — NVFP4 block-16 quant/dequant/linear and 256-point WHT
- `test_gdn` (`gdn`) — causal conv1d, gated RMSNorm, GDN step/prefill, state codec, and `lora_add`

The optional `bench_ane_kernels` target (`EXCLUDE_FROM_ALL`, not registered with
CTest) benchmarks ANE vs GPU linear auto-calibration, fused `AneMultiLinear` QKV
vs 3x separate kicks (including shared-surface resident bytes),
`AneFrozenLoraLinear` forward/backward-`dX`, `libaurora_quant` (Q4/Q8, INT8-act,
NVFP4, sorted MoE), and small-M BF16/FP16 `hipblasGemmEx`:

```bash
cmake --build build --target bench_ane_kernels
./build/bench_ane_kernels --iters 20 --warmup 5
./build/bench_ane_kernels --quick
```

## Hardware Tiers: M4 (H16) vs M5 (H17)

`auroraAneGetDeviceInfo()` reports `chipFamily` (`16` = H16 / M4, `17` = H17 / M5),
`tileCount`, and three kernel ABI v3 flags from `lily_ane_device_info_t`:

- `supportsDmaBufSync`: enables zero-copy `DRM_IOCTL_ANE_H16_EXEC_SYNC` with
  `SYNC_FILE` input/output fences between Borealis and ANE.
- `supportsExternalSurfaces`: allows binding GPU-exported DMA-BUFs directly as
  ANE I/O surfaces instead of copying through mmap'd staging surfaces.
- `dropsReplaySnapshot`: accounts for reduced kernel resident memory when
  the driver skips retaining a replay snapshot.

H16 (M4) kernels advertise `h16_max_surfaces=4, h16_max_outputs=1`, while H17
(M5) kernels advertise `h16_max_surfaces=16, h16_max_outputs=15`. Calling
`auroraAneMultiLinearCreate` with `numOutputs > 1` on H16 cleanly returns
`hipErrorNotSupported` so higher layers (`torch_aurora.AneMultiLinear`) fall
back to GPU or separate `AneLinear` handles.

Use `auroraAneDefaultChannelShare(chipFamily, hasGpuMatrixUnits)` /
`auroraAneDefaultTokenShare(...)` for starting points and
`auroraAneSolveTwoPointSplit(...)` to pick the optimal concurrent GPU+ANE share
under shared-memory bandwidth contention.

### Measured Reference Numbers (Borealis + ABI v3 ANE)

Measured with `./build/bench_ane_kernels` on Apple M5 Max (G17C B1 + H17 ANE,
`--iters 20 --warmup 5`, maxed fans) and Apple M4 (G16G B1 + H16 ANE,
`--iters 15 --warmup 5`):

| Workload | Apple M5 Max (G17C + H17) | Apple M4 (G16G + H16) |
|---|---|---|
| Fused `AneMultiLinear` QKV (`chunkM=64, K=1024, outs=[1024,256,256]`) vs 3x separate | **2.82x wall** (`0.393 ms` vs `1.108 ms`), **45.1% less resident memory** (`5.67 MB` vs `10.32 MB`) | H16 `max_outputs=1` (`hipErrorNotSupported`); 3x separate `1.010 ms`, shared input saves `256 KiB` |
| Shared external input surface (`3x_separate` QKV) | `10.32 MB -> 10.06 MB` (`256 KiB` saved) | `10.32 MB -> 10.06 MB` (`256 KiB` saved) |
| Live 2-point auto-calib (`256x2048x2048 int8`) | Keeps GPU-only (`use_ane=0`, `0.058 ms` GPU) when NAX dominates; with `NO_COOPMAT`, picks `share=0.345` (**1.15x wall / 1.24x GPU**) | Picks `share=0.692` (`u=0.615`, `use_ane=1`): **1.27x wall / 1.18x GPU** (`0.930 ms` vs `1.184 ms`) |
| `AneFrozenLoraLinear` backward-`dX` (`512x2048x2048 fp16`) | `0.086 ms` GPU (NAX); `1.14x` wall split speedup with `NO_COOPMAT` | **1.18x wall** (`1.635 ms` vs `1.924 ms` GPU-only) |
| `nvfp4_b16` (`K=2048, N=2048`, `M=1 / 8 / 16 / 64`) | `0.42 / 2.23 / 2.72 / 4.70 TFLOPS` (portable `M<=16`, NAX `M>16`) | `0.08 / 0.43 / 0.48 / 0.87 TFLOPS` (`1.48x–1.63x` vs `affine_q4_g64`) |
| `affine_q4_g64` (`K=2048, N=2048`, `M=16 / 64`) | `2.53 / 3.80 TFLOPS` | `0.61 / 0.59 TFLOPS` |
| `moe_sorted_e32` (`E=32, K=1024, N=1024, T=732`) | `3.95 TFLOPS` (`0.389 ms`) | `0.60 TFLOPS` (`2.542 ms`) |

## Precision Caveats for Frozen-Base LoRA

- ANE executions store activations on `[1, C, 1, chunkM]` **FP16** surfaces,
  and frozen weights are compiled as FP16, per-channel INT8, or per-channel INT4.
- Forward outputs and backward input gradients (`dX = dY @ W`) through
  `AneFrozenLoraLinear` inherit FP16/INT8/INT4 rounding error from the frozen
  base projection.
- Trainable LoRA adapters (`lora_A`, `lora_B`) and optimizer states always
  remain on the GPU in full adapter dtype (FP32/BF16/FP16).
- For small token batches (`tokens < min_tokens`), non-Aurora tensors, or when
  ANE compilation/execution is unavailable, `AneLinear` and `AneFrozenLoraLinear`
  fall back transparently to GPU `hipBLAS` / `F.linear`.

## Non-NAX GPU & Non-Apple Fallbacks

All three libraries degrade gracefully outside Apple M5 (H17) NAX hardware:

- **Non-NAX GPUs (M1–M4, AMD RADV):** `aurora_quant` and `aurora_gdn` detect
  hardware cooperative-matrix capabilities via `AuroraExternalInteropCaps`
  (`hasCoopMatBf16_8x8x8`, `hasCoopMatFp16_8x8x8`, `hasCoopMatInt8_16x16x16`,
  `hasCoopMat16x16x16`), falling back to `8x8x8` cooperative-matrix or portable
  subgroup/tiled Vulkan kernels (and row-own sliding-window attention paths).
- **No ANE / no `liblily_ane`:** `ane_available()` returns `False`,
  `AneLinear` / `AneMultiLinear` / `AneFrozenLoraLinear` / `AneSwiGLU` /
  `AneGeGLU` / `AneGeluMLP` execute via GPU `F.linear`, and
  `patch_model_ane(model, ...)` remains safe to invoke with automatic fallback.
