#pragma once
#include <hip/hip_runtime.h>

// Single-token grouped-query attention. Each device position counts prior
// tokens. Negative positions pause a lane. Cache layout is [B, KV, T, D].
extern "C" hipError_t auroraDecode(const float* q, const float* k, const float* v,
    float* keys, float* values, int* positions, const float* frequencies, float* out,
    int batch, int heads, int kvHeads, int capacity, int width, int pairs,
    float scale, hipStream_t stream);

// Read post-decode cursors and write the winning token and next input row.
extern "C" hipError_t auroraGreedy(const float* logits, const float* embeddings,
    const int* positions, int* history, float* next, int batch, int vocab,
    int width, int steps, hipStream_t stream);

// Row-major FP32 [rows, inner] times packed signed INT4 [inner, cols].
// Each word stores eight successive input channels, least significant first.
// One FP32 scale per 32 input channels and output column.
extern "C" hipError_t auroraLinearQ4(const float* x, const unsigned* packed,
    const float* scales, float* out, int rows, int inner, int cols,
    float beta, hipStream_t stream);
