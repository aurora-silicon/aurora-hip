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

// 4-bit blockwise weight quantization formats for QLoRA.
// AURORA_QLORA_NF4 uses the exact 16-entry NormalFloat4 quantile table
// (Dettmers et al. / bitsandbytes). AURORA_QLORA_INT4 uses symmetric signed
// 4-bit integers [-7..+7] stored biased by +8 in nibbles 1..15 (dequantized
// as (nibble - 8) / 7.0f * scale).
enum auroraQloraFormat_t {
    AURORA_QLORA_NF4 = 0,
    AURORA_QLORA_INT4 = 1
};

// All functions are asynchronous on `stream`, accept HIP_R_32F / HIP_R_16F /
// HIP_R_16BF tensors on device, and use 64-bit addressing (>4 GiB safe).
//
// Packed storage layout for row-major weight W[rows, cols]:
//   - blockSize is 64 or 128; (rows * cols) % blockSize == 0 and cols % 2 == 0.
//   - packed: uint8_t[(rows * cols) / 2], low nibble = even index 2k,
//     high nibble = odd index 2k + 1.
//   - scales: float[(rows * cols) / blockSize], per-block FP32 absmax scale.

hipError_t auroraQloraQuantize(const void* src, uint8_t* packed, float* scales, hipDataType dtype,
                               int64_t rows, int64_t cols, int blockSize, int format,
                               hipStream_t stream);

hipError_t auroraQloraDequantize(const uint8_t* packed, const float* scales, void* dst,
                                 hipDataType dtype, int64_t rows, int64_t cols, int blockSize,
                                 int format, hipStream_t stream);

// Computes Y[tokens, outFeatures] = X[tokens, inFeatures] @ dequant(W)^T (+ bias),
// where W is quantized row-major [outFeatures, inFeatures] and optional bias has
// shape [outFeatures] in `dtype`.
// For tokens <= 8, runs a direct fused dequant-in-registers GEMV (zero scratch).
// For tokens > 8, tiles row strips of W into `scratch` (or an internal cached
// per-device 32 MiB buffer when scratch == nullptr) and invokes hipblasGemmEx.
// For HIP graph capture with cached scratch, ensure `blas` is already bound to
// `stream` (or pass an explicit `scratch` buffer).
hipError_t auroraQloraLinearForward(hipblasHandle_t blas, const void* x, const uint8_t* wPacked,
                                    const float* wScales, const void* bias, void* y,
                                    hipDataType dtype, int64_t tokens, int64_t outFeatures,
                                    int64_t inFeatures, int blockSize, int format, void* scratch,
                                    size_t scratchBytes, hipStream_t stream);

// Computes dX[tokens, inFeatures] = dY[tokens, outFeatures] @ dequant(W),
// where W is quantized row-major [outFeatures, inFeatures].
// For tokens <= 8, runs a direct fused dequant-in-registers backward kernel
// (zero scratch). For tokens > 8, tiles K-strips across outFeatures into
// `scratch` (or the cached 32 MiB buffer) and accumulates via hipblasGemmEx.
hipError_t auroraQloraLinearBackwardInput(hipblasHandle_t blas, const void* dy,
                                          const uint8_t* wPacked, const float* wScales, void* dx,
                                          hipDataType dtype, int64_t tokens, int64_t outFeatures,
                                          int64_t inFeatures, int blockSize, int format,
                                          void* scratch, size_t scratchBytes, hipStream_t stream);

// Releases all internal per-device scratch buffers allocated by QLoRA linear ops.
hipError_t auroraQloraFreeCache(void);

#ifdef __cplusplus
}
#endif

#ifdef AURORA_QLORA_INTERNAL
namespace aurora::qlora {
constexpr unsigned kBlock = 256;
enum Kernel {
    Quantize,
    DequantizeStrip,
    AddBias,
    GemvForward,
    GemvBackward,
};
const void* kernel(Kernel k, int dtype);
} // namespace aurora::qlora
#endif
