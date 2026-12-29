// SPDX-License-Identifier: MIT
#pragma once
#include <aurora/train.h>

#ifdef __cplusplus
extern "C" {
#endif

// Contiguous row-major device tensors. dtype is FP32, FP16 or BF16.
// Use 2..256 experts and 1..min(numExperts,16) routes per token.
// For finite logits [tokens,experts], returns [tokens,topK] in descending
// score order (lower expert ID first on ties). renorm=1 normalizes only
// the selected logits. Backward differentiates with the selection fixed.
hipError_t auroraMoeTopkSoftmaxForward(const void* logits, int32_t* topkIds, float* topkWeights,
                                       hipDataType dtype, int64_t numTokens, int numExperts,
                                       int topK, int renorm, hipStream_t stream);
hipError_t auroraMoeTopkSoftmaxBackward(const float* dWeights, const void* logits,
                                        const int32_t* topkIds, const float* topkWeights,
                                        void* dLogits, hipDataType dtype, int64_t numTokens,
                                        int numExperts, int topK, int renorm, hipStream_t stream);

// Valid IDs in [0,numExperts). Stable within each expert. Offsets include
// the final slot count (tokens*topK, which must fit in int32_t).
// permuteMap[sorted] is the original slot, invPermuteMap[slot] its inverse.
hipError_t auroraMoeCountAndSort(const int32_t* topkIds, int32_t* expertCounts,
                                 int32_t* expertOffsets, int32_t* permuteMap,
                                 int32_t* invPermuteMap, int64_t numTokens, int topK,
                                 int numExperts, hipStream_t stream);
hipError_t auroraMoePermute(const void* hidden, const int32_t* permuteMap, void* permuted,
                            hipDataType dtype, int64_t numTokens, int topK, int64_t hiddenDim,
                            hipStream_t stream);
// Combining with all-one weights also computes the adjoint of Permute.
hipError_t auroraMoeUnpermuteWeighted(const void* permutedOut, const int32_t* invPermuteMap,
                                      const float* topkWeights, void* out, hipDataType dtype,
                                      int64_t numTokens, int topK, int64_t hiddenDim,
                                      hipStream_t stream);
hipError_t auroraMoeUnpermuteBackward(const void* dOut, const void* permutedOut,
                                      const int32_t* invPermuteMap, const float* topkWeights,
                                      void* dPermutedOut, float* dTopkWeights, hipDataType dtype,
                                      int64_t numTokens, int topK, int64_t hiddenDim,
                                      hipStream_t stream);

enum auroraMoeMode { AURORA_MOE_FWD, AURORA_MOE_BWD_X, AURORA_MOE_BWD_W };
// Per expert C = alpha * product + beta * C. X and Y are sorted rows,
// W is [experts,N,K]. Pass (A,B,C) as (X,W,Y), (dY,W,dX) or (dY,X,dW).
// Supply a nondecreasing prefix sum starting at zero, sized experts+1.
// Device offsets are read by one grouped dispatch, including on graph
// replay. Their contents must describe valid rows in all three tensors.
// Host offsets use per-expert hipBLAS. AURORA_MOE_GROUPED_COOP=0 also
// forces that path for device offsets (synchronizes, cannot be captured).
hipError_t auroraMoeGroupedGemm(const void* A, const void* B, void* C, const int32_t* expertOffsets,
                                hipDataType dtype, int numExperts, int K, int N, int mode,
                                float alpha, float beta, hipStream_t stream);

// Zero both byte arrays and both scale arrays initially. One scale pair per
// 256 parameters (including a short final block). m = mQuant*mScale,
// v = (vQuant*vScale)^2. Optional masterParam is the authoritative FP32
// parameter. Corrections are 1-beta^step and gradScale multiplies grad.
hipError_t auroraAdamW8bitStep(void* param, const void* grad, int8_t* mQuant, float* mScales,
                               uint8_t* vQuant, float* vScales, float* masterParam,
                               hipDataType paramDtype, hipDataType gradDtype, int64_t n,
                               int blockSize, float lr, float beta1, float beta2, float eps,
                               float weightDecay, float biasCorrection1, float biasCorrection2,
                               float gradScale, hipStream_t stream);
#ifdef __cplusplus
}
#endif

#ifdef AURORA_MOE_INTERNAL
namespace aurora::moe {
constexpr int block = 256;
enum Kernel { Router, RouterGrad, Count, Sort, Gather, Combine, CombineGrad, Adam, WideGemm };
const void* kernel(Kernel op, hipDataType dtype);
} // namespace aurora::moe
#endif
