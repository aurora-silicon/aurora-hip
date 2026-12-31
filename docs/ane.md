# Apple Neural Engine (ANE), Quantized NAX, and Gated DeltaNet Subsystems

Aurora HIP integrates Aurora Lily's pure-Rust H16/H17 HWX compiler (`liblily_ane`),
zero-copy Vulkan DMA-BUF + `SYNC_FILE` interop, analytical GPU+ANE contention
splitting, quantized cooperative-matrix GEMMs, and Gated DeltaNet (GDN) kernels
as modular CMake libraries with optional PyTorch bindings.

## Layered Architecture

```mermaid
flowchart TD
    Py["torch_aurora Python API (ane.py, gdn.py, hf_patch.py)"]
    Ext["torch_aurora._C (ane_ops.cpp, gdn_ops.cpp)"]
    Ane["libaurora_ane (HWX engine, calibration, surface shaders)"]
    Quant["libaurora_quant (affine Q4/Q8, INT8 CoopMat, sorted MoE)"]
    Gdn["libaurora_gdn (GDN conv/norm/recurrence, state codec, LoRA add)"]
    Runtime["libaurora_hip (DMA-BUF, SYNC_FILE, host-mem import, fault/serials)"]
    Lily["liblily_ane (lily-ane-ffi C ABI, pure-Rust H16/H17 HWX compiler)"]
    Kernel["Linux accel/ane ABI v3 & Vulkan 1.2+ Driver (Borealis / RADV)"]

    Py --> Ext
    Ext --> Ane
    Ext --> Quant
    Ext --> Gdn
    Ext --> Runtime
    Ane --> Runtime
    Ane --> Lily
    Quant --> Runtime
    Gdn --> Runtime
    Lily --> Kernel
    Runtime --> Kernel
```

- **`liblily_ane` (`lily-ane-ffi` C ABI v1):** Pure-Rust H16 (M4) / H17 (M5) HWX
  compiler and Linux `accel/ane` ABI v3 runtime (`lily_ane.h`). Compiles static
  FP16/INT8/INT4 linear layers and L2-chained SwiGLU/GeGLU/GELU-ERF MLP
  subgraphs without requiring ANE hardware at compile time.
- **`libaurora_hip` (`include/aurora/interop.h`):** Zero-copy external memory
  (`auroraImportDmaBuf`, `auroraExportDmaBuf`, `auroraImportHostMemory`),
  binary `SYNC_FILE` semaphores (`auroraExternalSemaphore*`), foreign
  queue-family ownership transfers (`auroraStreamReleaseExternalBuffer` /
  `auroraStreamAcquireExternalBuffer`), runtime fault status, and
  accepted/completed queue serials.
- **`libaurora_ane` (`include/aurora/ane.h`):** Wraps `liblily_ane` with
  Borealis <-> ANE `[1, C, 1, chunkM]` FP16 surface pack/unpack and fused
  activation shaders (`ane_shaders.py`), two-point memory-contention splitting,
  async `Kick`/`Finish` execution, and frozen-base LoRA forward/`dX` helpers.
- **`libaurora_quant` (`include/aurora/quant_nax.h`):** Unsigned affine Q4/Q8
  quantization/dequantization and `skinny_cmat` linear forward, symmetric INT8
  activation cooperative-matrix GEMM, and two-bucket indirect sorted / affine
  grouped MoE GEMMs.
- **`libaurora_gdn` (`include/aurora/gdn.h`):** Causal depthwise 1D conv with
  rolling state, gated RMSNorm, single-step and prefill GDN recurrence, INT8
  block-32 recurrent state codec (BF16 scales), and fused position-invariant
  LoRA side-branch accumulation.
- **`torch_aurora` (`ane.py`, `gdn.py`, `hf_patch.py`):** Exposes `interop_caps`,
  `ane_available`, `AneLinear`, `AneSwiGLU`, `AneGeGLU`, `AneGeluMLP`,
  `AneFrozenLoraLinear`, GDN/quant wrappers, and `patch_hf(model, ane=True, ...)`.

## Building

`cmake/AuroraSubsystems.cmake` exposes the following options:

| Option | Default | Description |
| --- | --- | --- |
| `AURORA_HIP_ENABLE_ANE` | `AUTO` | `AUTO`, `ON` (fatal if missing), or `OFF`. |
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

### Tests

With `-DBUILD_TESTING=ON`, `cmake/AuroraSubsystems.cmake` registers:

- `test_interop` (`interop`) — external interop caps, DMA-BUF, host-mem import, and `SYNC_FILE` semaphores
- `test_ane` (`ane`) — calibration solver, surface pack/unpack & activations, and (when linked) `liblily_ane` compile/runtime checks
- `test_quant_nax` (`quant_nax`) — affine Q4/Q8, INT8-activation CoopMat, and sorted/affine grouped MoE GEMMs
- `test_gdn` (`gdn`) — causal conv1d, gated RMSNorm, GDN step/prefill, state codec, and `lora_add`

## Hardware Tiers: M4 (H16) vs M5 (H17)

`auroraAneGetDeviceInfo()` reports `chipFamily` (`16` = H16 / M4, `17` = H17 / M5),
`tileCount`, and three kernel ABI v3 flags from `lily_ane_device_info_t`:

- `supportsDmaBufSync`: enables zero-copy `DRM_IOCTL_ANE_H16_EXEC_SYNC` with
  `SYNC_FILE` input/output fences between Borealis and ANE.
- `supportsExternalSurfaces`: allows binding GPU-exported DMA-BUFs directly as
  ANE I/O surfaces instead of copying through mmap'd staging surfaces.
- `dropsReplaySnapshot`: accounts for reduced kernel resident memory when
  the driver skips retaining a replay snapshot.

Use `auroraAneDefaultChannelShare(chipFamily, hasGpuMatrixUnits)` /
`auroraAneDefaultTokenShare(...)` for starting points and
`auroraAneSolveTwoPointSplit(...)` to pick the optimal concurrent GPU+ANE share
under shared-memory bandwidth contention.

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
  `AneLinear` / `AneFrozenLoraLinear` / `AneSwiGLU` / `AneGeGLU` / `AneGeluMLP`
  execute via GPU `F.linear`, and `patch_hf(model, ane=True)` remains safe to
  invoke with automatic fallback.
