// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <hip/hip_runtime.h>
#include <hip/library_types.h>
extern "C" {
#else
typedef int hipError_t;
typedef int hipDataType;
typedef struct ihipStream_t* hipStream_t;
enum { HIP_R_32F = 0, HIP_R_16F = 2, HIP_R_16BF = 14 };
#endif

// NVFP4 block-16 (E2M1 codes + E4M3FN unsigned scale bytes) quantization,
// dequantization, linear GEMM, and 256-point orthonormal Walsh-Hadamard
// hardened NVFP4 transforms ported from Aurora Lily (`nvfp4_common.glsl` and
// `kv_nvfp4h_common.glsl`).
//
// Format specification (16 consecutive elements per block; `cols % 16 == 0`):
//   - `packedWords`: `uint32_t[rows, cols / 8]`, 8 E2M1 codes packed LSB-first
//     per uint32 (element `2j` in low nibble, `2j+1` in high nibble).
//     E2M1 magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign
//     (canonical +0 for code 0).
//   - `scales`: `uint8_t[rows, cols / 16]`, unsigned E4M3FN byte representing
//     `clamp(amax / 6.0, 2^-9, 448.0)` rounded to nearest-even, or `0x7F`
//     (quiet NaN sentinel) when any input in the block is non-finite.
//     `scales` / `wScales` must be 4-byte aligned device pointers (matching
//     `aurora-hip`'s 4-byte-aligned allocation and 32-bit SSBO descriptor
//     binding granularity).
//
// Walsh-Hadamard hardened NVFP4 (`cols % 256 == 0`):
//   Applies an orthonormal 256-point Walsh-Hadamard transform (scale 1/16,
//   self-inverse) to each 256-element segment prior to NVFP4 block-16
//   quantization (and applies the inverse WHT after dequantization) to spread
//   channel outliers cleanly across 16-element quantization blocks.

hipError_t auroraNvfp4Quantize(const void* src, uint32_t* packedWords, uint8_t* scales,
                               hipDataType srcDtype, int64_t rows, int64_t cols,
                               hipStream_t stream);

hipError_t auroraNvfp4Dequantize(const uint32_t* packedWords, const uint8_t* scales, void* dst,
                                 hipDataType dstDtype, int64_t rows, int64_t cols,
                                 hipStream_t stream);

// Y[M, N] = X[M, K] @ dequant_nvfp4(W[N, K])^T (+ optional outBias[N]).
// `k` must be a multiple of 16. Uses NAX cooperative matrices when available
// and a portable Vulkan 1.1 fallback otherwise.
hipError_t auroraLinearNvfp4Forward(const void* x, const uint32_t* wPacked, const uint8_t* wScales,
                                    const void* outBias, void* y, hipDataType dtype, int64_t m,
                                    int64_t n, int64_t k, hipStream_t stream);

// Hardened 256-point orthonormal Walsh-Hadamard + NVFP4 block-16 quantize and
// dequantize (`cols % 256 == 0`).
hipError_t auroraNvfp4WhtQuantize(const void* src, uint32_t* packedWords, uint8_t* scales,
                                  hipDataType srcDtype, int64_t rows, int64_t cols,
                                  hipStream_t stream);

hipError_t auroraNvfp4WhtDequantize(const uint32_t* packedWords, const uint8_t* scales, void* dst,
                                    hipDataType dstDtype, int64_t rows, int64_t cols,
                                    hipStream_t stream);

#ifdef __cplusplus
}
#endif
