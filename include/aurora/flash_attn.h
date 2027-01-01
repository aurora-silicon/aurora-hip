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

// Dense self-attention with headDim=64 and equal Q/KV sequence lengths.
// Radius is nonnegative and inclusive on both sides (left only if causal).
// Same layouts, LSE, grouping and disjoint-write rules as dense training.
extern "C" hipError_t auroraFlashAttentionWindowForward(
    const void* q, const void* k, const void* v, void* out, float* lse,
    hipDataType dtype, int batch, int heads, int kvHeads, int seqLenQ, int seqLenKV,
    int headDim, float scale, int causal, int radius, hipStream_t stream);

extern "C" hipError_t auroraFlashAttentionWindowBackward(
    const void* q, const void* k, const void* v, const void* out, const void* dOut,
    const float* lse, void* dQ, void* dK, void* dV, hipDataType dtype,
    int batch, int heads, int kvHeads, int seqLenQ, int seqLenKV, int headDim,
    float scale, int causal, int radius, hipStream_t stream);

// Packed FP16/BF16 training tensors use [totalQ, heads, headDim] for Q and
// out, [totalKV, kvHeads, headDim] for K and V, and [totalQ, heads] for
// optional FP32 lse. Device int32[batch+1] offsets start at zero, never
// decrease and end at the corresponding total. The caller must provide
// storage for those totals and bound each length by its maxSeqLen argument.
// Offsets are read on the GPU, including on every graph replay. A zero
// maximum permits null tensor pointers for that side (offsets still required).
//
// Positions are local to each sequence, aligned at the upper left. A
// negative windowLeft disables windowing. Otherwise query i sees keys
// [i-windowLeft, i] if causal or [i-windowLeft, i+windowLeft] otherwise.
// Empty rows have zero output, lse and gradients. The dense training API's
// head dimensions, grouping, scale and disjoint-write rules apply.
extern "C" hipError_t auroraFlashAttentionVarlenForward(
    const void* q, const void* k, const void* v, void* out, float* lse,
    const int32_t* cuSeqlensQ, const int32_t* cuSeqlensKV,
    hipDataType dtype, int batch, int heads, int kvHeads,
    int maxSeqLenQ, int maxSeqLenKV, int headDim,
    float scale, int causal, int windowLeft, hipStream_t stream);

// Use out and lse from the matching packed forward. Each gradient uses
// its primal's layout. Neither pass requires device workspace.
extern "C" hipError_t auroraFlashAttentionVarlenBackward(
    const void* q, const void* k, const void* v, const void* out, const void* dOut,
    const float* lse, const int32_t* cuSeqlensQ, const int32_t* cuSeqlensKV,
    void* dQ, void* dK, void* dV, hipDataType dtype,
    int batch, int heads, int kvHeads, int maxSeqLenQ, int maxSeqLenKV,
    int headDim, float scale, int causal, int windowLeft, hipStream_t stream);
