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

// Quantized NAX small-M (`skinny_cmat`), INT8-activation cooperative-matrix
// GEMM (`iGeMM16x16x16`), and two-bucket sorted / quantized grouped MoE kernels
// ported from Aurora Lily, with portable Vulkan fallbacks on non-NAX hardware.
//
// Unsigned affine quantization layout (compatible with MLX / Aurora Lily):
//   w[row, col] ~= uint_code(row, col) * scale[row, col / groupSize] + bias[row, col / groupSize]
//   - bits = 4: 8 codes packed LSB-first per uint32 word (`cols / 8` words/row).
//   - bits = 8: 4 codes packed LSB-first per uint32 word (`cols / 4` words/row).
//   - groupSize is 32 or 64; `cols % groupSize == 0`.
//   - scales and biases are contiguous FP32 arrays of shape `[rows, cols / groupSize]`.

hipError_t auroraAffineQuantize(const void* src, uint32_t* packedWords, float* scales,
                                float* biases, hipDataType srcDtype, int64_t rows, int64_t cols,
                                int bits, int groupSize, hipStream_t stream);

hipError_t auroraAffineDequantize(const uint32_t* packedWords, const float* scales,
                                  const float* biases, void* dst, hipDataType dstDtype,
                                  int64_t rows, int64_t cols, int bits, int groupSize,
                                  hipStream_t stream);

// Y[M, N] = X[M, K] @ dequant(W[N, K])^T (+ optional outBias[N]).
// On NAX GPUs, uses direct zero-scratch cooperative-matrix `skinny_cmat` for
// M = 1..16 (and tiled NAX / portable kernels for larger M or non-NAX GPUs).
hipError_t auroraLinearAffineForward(const void* x, const uint32_t* wPacked, const float* wScales,
                                     const float* wBiases, const void* outBias, void* y,
                                     hipDataType dtype, int64_t m, int64_t n, int64_t k, int bits,
                                     int groupSize, hipStream_t stream);

// Dynamic per-group-32 signed INT8 activation quantization + INT8 x INT8 -> INT32
// GEMM: Y[M, N] = X[M, K] @ (W_i8[N, K] * wScales[N, K/groupSize])^T (+ bias).
// Uses subgroup 16x16x16 SINT8xSINT8->SINT32 cooperative matrices on NAX GPUs
// and a portable subgroup/tiled fallback elsewhere.
hipError_t auroraQuantizeInt8Symmetric(const void* src, int8_t* dstI8, float* scales,
                                       hipDataType srcDtype, int64_t rows, int64_t cols,
                                       int groupSize, hipStream_t stream);

hipError_t auroraLinearInt8ActForward(const void* x, const int8_t* wI8, const float* wScales,
                                      const void* outBias, void* y, hipDataType dtype, int64_t m,
                                      int64_t n, int64_t k, int groupSize, hipStream_t stream);

// Two-bucket indirect sorted grouped MoE forward GEMM (`moe_sorted_nax` design):
// splits experts into small-M (<= smallThreshold rows) and wide-M (> smallThreshold)
// buckets on GPU with zero host sync, dispatching skinny tiles for small buckets
// and cooperative-matrix tiles for wide buckets.
// A: sorted activations [totalTokens, K] in `dtype` (FP16/BF16/FP32)
// B: expert weights [numExperts, N, K] in `dtype`
// C: sorted output [totalTokens, N] in `dtype`
// expertOffsets: device int32[numExperts + 1] nondecreasing prefix sums.
hipError_t auroraMoeSortedGroupedGemm(const void* A, const void* B, void* C,
                                      const int32_t* expertOffsets, hipDataType dtype,
                                      int numExperts, int K, int N, float alpha, float beta,
                                      int smallThreshold, hipStream_t stream);

// Quantized affine Q4/Q8 grouped MoE forward GEMM:
// A: sorted activations [totalTokens, K] in `dtype`
// wPacked: [numExperts, N, K / (32 / bits)] uint32
// wScales, wBiases: [numExperts, N, K / groupSize] float32
// C: sorted output [totalTokens, N] in `dtype`.
hipError_t auroraMoeAffineGroupedGemm(const void* A, const uint32_t* wPacked, const float* wScales,
                                      const float* wBiases, void* C, const int32_t* expertOffsets,
                                      hipDataType dtype, int numExperts, int K, int N, int bits,
                                      int groupSize, hipStream_t stream);

#ifdef __cplusplus
}
#endif
