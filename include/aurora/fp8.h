// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <hip/hip_runtime.h>
#include <hip/library_types.h>
#include <hipblas/hipblas.h>
extern "C" {
#else
typedef int hipError_t;
typedef int hipDataType;
typedef struct ihipStream_t* hipStream_t;
typedef void* hipblasHandle_t;
enum { HIP_R_32F = 0, HIP_R_16F = 2, HIP_R_16BF = 14 };
#endif

// Advertised Vulkan support on the current HIP device, independent of whether
// the runtime enables an extension. Count each shape with an FP8 operand once.
typedef struct AuroraFp8Caps {
    int hasExtShaderFloat8;
    int hasCoopMatFp8E4M3;
    int hasCoopMatFp8E5M2;
    int coopMatFp8Count;
} AuroraFp8Caps;
hipError_t auroraFp8QueryCaps(AuroraFp8Caps* out);

// Row-major device tensors, asynchronous on stream. Dense tensors use
// HIP_R_32F, HIP_R_16F or HIP_R_16BF. FP8 is OCP E4M3FN, one byte per
// element. For blockSize 128, scales has shape [rows, ceil(cols/128)] with
// an independent final partial group. For blockSize 0, one scale per row.
// Scale = finite absmax / 448, clamped to the least positive FP32 value.
// Use one when the group contains no nonzero finite value.
// Round to nearest even, saturate infinities, preserve NaN and zero signs.
// Reconstruction multiplies the decoded value by the FP32 scale.
hipError_t auroraFp8QuantizeE4M3(const void* src, uint8_t* dstFp8, float* scales, hipDataType dtype,
                                 int64_t rows, int64_t cols, int blockSize, hipStream_t stream);
hipError_t auroraFp8DequantizeE4M3(const uint8_t* srcFp8, const float* scales, void* dst,
                                   hipDataType dtype, int64_t rows, int64_t cols, int blockSize,
                                   hipStream_t stream);

// Y[T,O] = X[T,I] @ W[O,I]^T + optional bias[O]. dX[T,I] = dY[T,O] @ W[O,I].
// Both paths use the same quantized weights. Up to eight tokens need no
// scratch. On wave32 FP8 hardware, aligned batches (multiples of 16,
// blockSize 128) dynamically quantize activations to E4M3. Backward also
// requantizes weight columns along the reduction axis. This adds FP8 rounding.
// Set AURORA_HIP_DISABLE_FP8_COOPMAT=1 for the original dense-activation path.
// Other large batches dequantize strips into dtype and use hipBLAS with
// FP32 compute (dX rounds to dtype after each strip). Caller-provided scratch
// must hold at least one dense weight row and remain live through replay.
// Passing NULL uses cached storage. Bind blas to stream before graph capture.
hipError_t auroraFp8LinearForward(hipblasHandle_t blas, const void* x, const uint8_t* wFp8,
                                  const float* wScales, const void* bias, void* y,
                                  hipDataType dtype, int64_t tokens, int64_t outFeatures,
                                  int64_t inFeatures, int blockSize, void* scratch,
                                  size_t scratchBytes, hipStream_t stream);
hipError_t auroraFp8LinearBackwardInput(hipblasHandle_t blas, const void* dy, const uint8_t* wFp8,
                                        const float* wScales, void* dx, hipDataType dtype,
                                        int64_t tokens, int64_t outFeatures, int64_t inFeatures,
                                        int blockSize, void* scratch, size_t scratchBytes,
                                        hipStream_t stream);

// At most 32 MiB. Returns zero for empty or unsupported shapes.
size_t auroraFp8RecommendedScratchBytes(int64_t outFeatures, int64_t inFeatures, hipDataType dtype);

enum AuroraFp8Format { AURORA_FP8_E4M3 = 0, AURORA_FP8_E5M2 = 1 };

// Same scales and rounding as E4M3FN, with finite maximum 57344.
// E5M2 preserves infinities and maps NaNs to a quiet NaN.
hipError_t auroraFp8QuantizeE5M2(const void* src, uint8_t* dstFp8, float* scales, hipDataType dtype,
                                 int64_t rows, int64_t cols, int blockSize, hipStream_t stream);
hipError_t auroraFp8DequantizeE5M2(const uint8_t* srcFp8, const float* scales, void* dst,
                                   hipDataType dtype, int64_t rows, int64_t cols, int blockSize,
                                   hipStream_t stream);

// Contiguous row-major op(A)[m,k] @ op(B)[k,n]. Flags are 0 (N) or 1 (T).
// Native only: NN, NT and TN, positive multiples of 16, 16-byte aligned.
// Fold any tensor-wide scales into alpha. Returns hipErrorNotSupported
// when the requested hardware mode or layout is unavailable.
hipError_t auroraFp8GemmNative(const void* aFp8, const void* bFp8, void* c, int aFmt, int bFmt,
                               hipDataType cDtype, int transA, int transB, int64_t m, int64_t n,
                               int64_t k, float alpha, float beta, hipStream_t stream);

// The scales always run along logical K, independent of physical transposes.
// For blockSize 128 use [m,ceil(k/128)] and [n,ceil(k/128)]. For 0 use
// [m] and [n], for -1 one scalar per tensor. Optional bias[n] has cDtype.
// Accumulates in FP32 with a tiled fallback for irregular or unsupported modes.
hipError_t auroraFp8BlockGemm(const void* aFp8, const float* aScales, const void* bFp8,
                              const float* bScales, const void* bias, void* c, int aFmt, int bFmt,
                              hipDataType cDtype, int transA, int transB, int64_t m, int64_t n,
                              int64_t k, int blockSize, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#ifdef AURORA_FP8_INTERNAL
namespace aurora::fp8 {
constexpr unsigned kBlock = 256;
enum Kernel {
    Quantize,
    Dequantize,
    AddBias,
    GemvForward,
    GemvBackward,
    Quantize5,
    Dequantize5,
    BlockGemm,
    Reblock
};
const void* kernel(Kernel k, int dtype);
// Counts accepted native dispatches on this thread, including capture.
uint64_t nativeSubmissions();
hipError_t queryCaps(AuroraFp8Caps* out, bool printModes);
} // namespace aurora::fp8
#endif
