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

// Gated DeltaNet (GDN) recurrent linear-attention primitives, INT8 block-32
// recurrent state codec, and fused position-invariant LoRA side-branch kernels
// ported from Aurora Lily (`gdn.comp`, `state_codec.comp`, `lora.comp`).
//
// All kernels operate on contiguous row-major device tensors using 64-bit
// addressing and support FP32, FP16, and BF16 activations (FP32 internal state).

// Causal depthwise 1D convolution with optional SiLU activation and rolling
// state update.
//   x:       [seqLen, channels] in `dtype`
//   weight:  [channels, kernelSize] in FP32 (tap 0 = oldest, kernelSize-1 = newest)
//   bias:    optional [channels] in FP32 (or NULL)
//   stateIn: [kernelSize - 1, channels] in FP32 (or NULL -> zeros)
//   stateOut:[kernelSize - 1, channels] in FP32 (may alias stateIn when seqLen >= 1; or NULL)
//   out:     [seqLen, channels] in `dtype`
hipError_t auroraGdnCausalConv1d(const void* x, const float* weight, const float* bias,
                                 const float* stateIn, float* stateOut, void* out,
                                 hipDataType dtype, int64_t seqLen, int64_t channels,
                                 int kernelSize, int applySilu, hipStream_t stream);

// Gated RMSNorm: y[r, c] = RMSNorm(x[r, :], weight[:], eps)[c] * SiLU(z[r, c]).
// Operates per head (`rows = seqLen * numHeads`, `dim = headDim`) or full row.
hipError_t auroraGdnGatedRmsNorm(const void* x, const void* z, const float* weight, void* out,
                                 hipDataType dtype, int64_t rows, int64_t dim, float eps,
                                 hipStream_t stream);

// Single-step Gated DeltaNet recurrence (decode, seqLen == 1) and multi-step
// recurrence (prefill, seqLen >= 1) with L2-normalized Q/K option:
//   For each step t in 0..seqLen, head h in 0..numHeads:
//     S_h <- decay[t, h] * S_h
//     kv_pred[dv] = sum_{dk} S_h[dk, dv] * k[t, h_k, dk]
//     delta[dv]   = beta[t, h] * (v[t, h, dv] - kv_pred[dv])
//     S_h[dk, dv] += k[t, h_k, dk] * delta[dv]
//     out[t, h, dv] = sum_{dk} S_h[dk, dv] * (scale * q[t, h_k, dk])
// Shapes:
//   q, k:  [seqLen, numKHeads, dk] in `dtype` (GQA broadcast: h_k = h / (numHeads / numKHeads))
//   v, out:[seqLen, numHeads, dv] in `dtype`
//   decay: [seqLen, numHeads] in FP32 (exp(g), i.e., per-step retention factor)
//   beta:  [seqLen, numHeads] in FP32 (sigmoid(b), i.e., update gate)
//   state: [numHeads, dk, dv] in FP32 (updated in-place)
//   scale: if <= 0, defaults to 1 / sqrt(dk).
hipError_t auroraGdnStep(const void* q, const void* k, const void* v, const float* decay,
                         const float* beta, float* state, void* out, hipDataType dtype,
                         int numKHeads, int numHeads, int dk, int dv, float scale,
                         int l2NormQk, hipStream_t stream);

hipError_t auroraGdnPrefill(const void* q, const void* k, const void* v, const float* decay,
                            const float* beta, float* state, void* out, hipDataType dtype,
                            int64_t seqLen, int numKHeads, int numHeads, int dk, int dv,
                            float scale, int l2NormQk, hipStream_t stream);

// INT8 block-32 recurrent state codec (matches Aurora Lily `state_codec.comp`):
//   src/dst: [rows, cols] FP32 (cols % 32 == 0)
//   codes:   [rows, cols] int8_t in [-127, 127]
//   scales:  [rows, cols / 32] uint16_t (BF16 scale bits: amax / 127.0, 0x7FC0 on non-finite)
hipError_t auroraStateCodecEncode(const float* src, int8_t* codes, uint16_t* scalesBf16,
                                  int64_t rows, int64_t cols, hipStream_t stream);
hipError_t auroraStateCodecDecode(const int8_t* codes, const uint16_t* scalesBf16, float* dst,
                                  int64_t rows, int64_t cols, hipStream_t stream);

// Fused position-invariant 2-step LoRA side-branch:
//   Y[m, yColOffset + n] += scale * sum_{r=0..rank-1} (sum_{k=0..inDim-1} X[m, k] * A[r, k]) * B[n, r]
//   X: [m, inDim], A: [rank, inDim], B: [outDim, rank], Y: [m, yStride] (yStride >= yColOffset + outDim)
//   scratch: optional FP32[m * rank] buffer (or NULL to use an internal cached buffer).
hipError_t auroraLoraAdd(const void* x, const void* loraA, const void* loraB, void* y,
                         hipDataType dtype, int64_t m, int64_t inDim, int64_t outDim, int64_t rank,
                         int64_t yStride, int64_t yColOffset, float scale, float* scratch,
                         hipStream_t stream);

#ifdef __cplusplus
}
#endif
