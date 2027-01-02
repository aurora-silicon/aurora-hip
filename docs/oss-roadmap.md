# Open-source paths for Aurora HIP

Start with inference kernels and device-resident tensors. These can reuse the
existing Vulkan allocator, pipeline cache and stream ordering independently of
wider HIP language support.

## 1. Cover GEMM tails and fuse epilogues

[fastGemm](../src/blas_gemm.cpp) already dispatches fixed-shape
`VK_KHR_cooperative_matrix` shaders from [the generator](../tools/gemm_shaders.py).
Keep the aligned direct path as the control. The opportunity is matrices that
currently miss it, plus a bias or activation that costs another dispatch.

[Borealis on M5](https://github.com/aurora-silicon/mesa/blob/01a1ac92547aa2c189dca74cc0730e0fcc40c164/src/aurora/vulkan/hk_physical_device.c)
advertises [VK_NV_cooperative_matrix2](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html)
when M5 matrix support is enabled. Its flexible dimension limit is 256 to
avoid spilling large accumulator tiles. This is driver source evidence.
Check the installed driver at runtime.

- Extend [device discovery](../src/vk_device.cpp) with the NV feature and property
  chains. Enumerate flexible dimension tuples by scope, types, M/N/K granularity
  and invocation count. Gate tensor addressing, per-element operations,
  conversions and reductions independently. Keep KHR and portable fallbacks.
- Model a generator variant on llama.cpp's MIT
  [matrix shader](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp).
  Pass logical M/N alongside K, offsets, strides and pitches. Use tensor views
  for transpose, zero-fill out-of-range loads and discard out-of-range stores.
  Round the dispatch up to legal tiles. This targets arbitrary logical shapes
  with zero extra padding or cleanup dispatches. Measure the addressing cost.
- Apply αAB + βC in registers, skipping C loads for β = 0. Expose bias and
  activation through a separate fused operation. Test all transposes, padded
  subviews, batches, odd 513 × 769 × 127 shapes and aligned 1024³. Count
  dispatches and check untouched guard regions as well as FP64 error.

## 2. Reuse packed weights and attention tiles

[Decode](../src/decode.hip) already has signed Q4 and cached single-token
attention. Add explicit GGML format descriptors so existing Q4 callers keep
their layout. Start with Q4_0 and Q8_0, then Q4_K with its superblock scales
and minima. Compare byte fixtures against [GGML's CPU dequantizers](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c).
Decode blocks into registers at the matrix load, avoiding a full FP16 weight
copy. Tune single-row projection separately from batched prefill.

Use [the tiled HIP example](../examples/flash_attn2.hip) as the FP32 control
for a [ggml-vulkan attention](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp)
variant. Keep QK, row reductions and PV on chip with FP32 running sums.
Test both masks at 137 tokens and GQA at 512–2048. Route inference first.
[Backward](mapped_attention.md) still consumes the saved probabilities.

## 3. Keep PyTorch intermediates on the GPU

The [Python bridge](torch.md) crosses the CPU boundary per operation.
Implement a C++ [PrivateUse1 backend](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)
with a HIP-backed allocator, stream and device guards, event-aware buffer
reuse, and ATen registrations for empty, strided views, explicit copies,
mm, bmm and attention. Honor storage offsets and zero strides. Reject
unsupported operations during validation so CPU fallback cannot hide a copy.
Trace a projection → attention → projection chain between explicit upload
and readback. Require zero host transfers, CPU packing or intermediate waits.
Check views and asynchronous lifetimes before enabling autograd.

## 4. Extend hipFFT beyond powers of two

[hipFFT](fft.md) already supports 1D–3D power-of-two transforms. Give
`AuroraFftPlan` an optional [VkFFT](https://github.com/DTolm/VkFFT) (MIT)
backend for mixed radices and primes via Rader or Bluestein. Map the
contiguous axis first and cache plans by device, dimensions, batch, type,
placement and strides. Record `VkFFTAppend` into the runtime's active Vulkan
command buffer with the original buffer offsets. Retain scratch and plan
resources until the submission retires. Preserve unnormalized inverse scaling,
real packing, stream order and graph replay. Test 1000, 1009, 63 × 80 and
7 × 9 × 11 against a CPU DFT, including in-place and batched cases.

## 5. Grow the C++ frontend incrementally

[hipvk](frontend.md) validates HIP syntax optionally and translates a source
subset. Use Clang's HIP device compilation for template instantiation and
record layout, then lower LLVM IR to Vulkan compute SPIR-V. Study
[clspv](https://github.com/google/clspv) (Apache-2.0) for address spaces,
structured control flow and descriptor lowering, and
[chipStar](https://github.com/CHIP-SPV/chipStar) (MIT) for HIP device builtins.
Neither provides a complete HIP-to-Vulkan ABI. Preserve Aurora's set-zero
buffers, push constants, shared memory and launch metadata. Validate with
`spirv-val` for the negotiated target and run identical sources under ROCm.
Prioritize loops, barriers and shuffles using both new workloads as tests.

For later library work, mine [rocBLAS](https://github.com/ROCm/rocBLAS),
[MIOpen](https://github.com/ROCm/MIOpen) and [rocPRIM](https://github.com/ROCm/rocPRIM)
for shape selection, convolution tiling and block reductions. Port one
measured bottleneck at a time. Isolate architecture-specific intrinsics.

## Attribution and measurement

Pin each imported revision and record source paths, changes, license text
and copyright notices with the imported files. Check individual files for
BSD or other third-party terms, including [rocBLAS notices](https://github.com/ROCm/rocBLAS/blob/develop/LICENSE.md).
Keep Apache-2.0 components under their own license and preserve applicable
NOTICE material. No upstream kernel source is bundled by these examples.

[The bandwidth example](../examples/babelstream.hip) is an independent
variant of the five [BabelStream operations](https://github.com/UoB-HPC/BabelStream/blob/main/LICENSE).
Label its numbers as variant results. Both examples report medians of seven
synchronized samples after warmup. Bandwidth counts logical array bytes.
Prefill counts four FLOPs per head dimension per visible query-key pair.

With `aurora_hip` built in `build/`, run both examples from the repository
root. The HIP driver supplies the example header search path. With standalone
`tools/hipvk.py`, pass `-Iexamples -Iinclude` when compiling the generated C++.

```sh
for name in babelstream flash_attn2; do
    AURORA_HIP_VALIDATE_CLANG=1 tools/hipcc -O3 "examples/$name.hip" -o "build/$name"
    "build/$name"
done
```
