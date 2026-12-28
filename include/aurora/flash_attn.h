#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Enqueue contiguous FP16 prefill on stream. Q and out are [B, H, S, D],
// K and V are [B, KV, S, D]. Each group of H/KV queries shares a KV head.
// D is 64 or 128. A nonpositive scale selects 1/sqrt(D). Causal masking
// (causal = 1) includes the diagonal. Output must not overlap any input.
extern "C" hipError_t auroraFlashAttentionFP16(
    const __half* q, const __half* k, const __half* v, __half* out,
    int batch, int heads, int kvHeads, int seqLen, int headDim,
    float scale, int causal, hipStream_t stream);
