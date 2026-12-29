#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/library_types.h>

// Enqueue contiguous FP16 prefill on stream. Q and out are [B, H, S, D],
// K and V are [B, KV, S, D]. Each group of H/KV queries shares a KV head.
// D is 64 or 128. A nonpositive scale selects 1/sqrt(D). Causal masking
// (causal = 1) includes the diagonal. Output must not overlap any input.
extern "C" hipError_t auroraFlashAttentionFP16(
    const __half* q, const __half* k, const __half* v, __half* out,
    int batch, int heads, int kvHeads, int seqLen, int headDim,
    float scale, int causal, hipStream_t stream);

// Contiguous training tensors use HIP_R_16F or HIP_R_16BF. Q and out have
// shape [batch, heads, seqLenQ, headDim], K and V [batch, kvHeads, seqLenKV,
// headDim]. headDim is 64, 128 or 256. Consecutive groups of heads/kvHeads
// query heads share a KV head. Causal masking is upper left (key <= query).
// A nonpositive scale selects 1/sqrt(headDim). Optional FP32 lse receives
// the natural log of the softmax denominator, shape [batch, heads, seqLenQ].
// All writes must be disjoint from each other and from the inputs.
extern "C" hipError_t auroraFlashAttentionForward(
    const void* q, const void* k, const void* v, void* out, float* lse,
    hipDataType dtype, int batch, int heads, int kvHeads, int seqLenQ, int seqLenKV,
    int headDim, float scale, int causal, hipStream_t stream);

// Use out and lse from the matching forward call. Gradients have the same
// shape and dtype as their primals. Both calls support graph capture and
// require no device workspace. The same disjoint-write rules apply.
extern "C" hipError_t auroraFlashAttentionBackward(
    const void* q, const void* k, const void* v, const void* out, const void* dOut,
    const float* lse, void* dQ, void* dK, void* dV, hipDataType dtype,
    int batch, int heads, int kvHeads, int seqLenQ, int seqLenKV, int headDim,
    float scale, int causal, hipStream_t stream);
