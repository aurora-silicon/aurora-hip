// SPDX-License-Identifier: MIT
// Native HIP BDA kernels for 4-bit NF4 / symmetric INT4 QLoRA quantization,
// vectorized strip dequantization, and fused low-batch linear forward/backward.
// Every offset calculation is 64-bit, zero FP64 instructions are emitted, and
// peak workgroup SRAM is 1088 bytes (<= 8 KiB).
#define AURORA_QLORA_INTERNAL
#include <aurora/qlora.h>
#include <cmath>
#include <hip/hip_bfloat16.h>

namespace aurora::qlora {
using I = int64_t;
using BF = hip_bfloat16;
using F16 = _Float16;
using F4 = float __attribute__((vector_size(16), aligned(16), may_alias));
using U4 = uint32_t __attribute__((vector_size(16), aligned(16), may_alias));
using U2 = uint32_t __attribute__((vector_size(8), aligned(8), may_alias));
using H8 = F16 __attribute__((vector_size(16), aligned(16), may_alias));
using H4 = F16 __attribute__((vector_size(8), aligned(8), may_alias));

__device__ inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
__device__ inline bool aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}
__device__ inline bool aligned4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}
__device__ inline bool aligned2(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 1u) == 0u;
}

__device__ inline float unpackLoBF(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float unpackHiBF(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ inline uint32_t pack2BF(float a, float b) {
    return uint32_t(BF(a).data) | (uint32_t(BF(b).data) << 16);
}

// Exact Dettmers et al. / bitsandbytes NF4 quantile table (single-precision).
constexpr float kNf4_0 = -1.0f;
constexpr float kNf4_1 = -0.6961928009986877f;
constexpr float kNf4_2 = -0.5250730514526367f;
constexpr float kNf4_3 = -0.39491748809814453f;
constexpr float kNf4_4 = -0.28444138169288635f;
constexpr float kNf4_5 = -0.18477343022823334f;
constexpr float kNf4_6 = -0.09105003625154495f;
constexpr float kNf4_7 = 0.0f;
constexpr float kNf4_8 = 0.07958029955625534f;
constexpr float kNf4_9 = 0.16093020141124725f;
constexpr float kNf4_10 = 0.24611230194568634f;
constexpr float kNf4_11 = 0.33791524171829224f;
constexpr float kNf4_12 = 0.44070982933044434f;
constexpr float kNf4_13 = 0.5626170039176941f;
constexpr float kNf4_14 = 0.7229568362236023f;
constexpr float kNf4_15 = 1.0f;

constexpr float kNf4Mid0 = 0.5f * (kNf4_0 + kNf4_1);
constexpr float kNf4Mid1 = 0.5f * (kNf4_1 + kNf4_2);
constexpr float kNf4Mid2 = 0.5f * (kNf4_2 + kNf4_3);
constexpr float kNf4Mid3 = 0.5f * (kNf4_3 + kNf4_4);
constexpr float kNf4Mid4 = 0.5f * (kNf4_4 + kNf4_5);
constexpr float kNf4Mid5 = 0.5f * (kNf4_5 + kNf4_6);
constexpr float kNf4Mid6 = 0.5f * (kNf4_6 + kNf4_7);
constexpr float kNf4Mid7 = 0.5f * (kNf4_7 + kNf4_8);
constexpr float kNf4Mid8 = 0.5f * (kNf4_8 + kNf4_9);
constexpr float kNf4Mid9 = 0.5f * (kNf4_9 + kNf4_10);
constexpr float kNf4Mid10 = 0.5f * (kNf4_10 + kNf4_11);
constexpr float kNf4Mid11 = 0.5f * (kNf4_11 + kNf4_12);
constexpr float kNf4Mid12 = 0.5f * (kNf4_12 + kNf4_13);
constexpr float kNf4Mid13 = 0.5f * (kNf4_13 + kNf4_14);
constexpr float kNf4Mid14 = 0.5f * (kNf4_14 + kNf4_15);

__device__ inline float lutEntry(int format, unsigned idx) {
    if (format == AURORA_QLORA_INT4)
        return float(int(idx) - 8) / 7.0f;
    switch (idx) {
    case 0:  return kNf4_0;
    case 1:  return kNf4_1;
    case 2:  return kNf4_2;
    case 3:  return kNf4_3;
    case 4:  return kNf4_4;
    case 5:  return kNf4_5;
    case 6:  return kNf4_6;
    case 7:  return kNf4_7;
    case 8:  return kNf4_8;
    case 9:  return kNf4_9;
    case 10: return kNf4_10;
    case 11: return kNf4_11;
    case 12: return kNf4_12;
    case 13: return kNf4_13;
    case 14: return kNf4_14;
    default: return kNf4_15;
    }
}

__device__ inline uint32_t quantizeNF4(float x) {
    if (x > kNf4Mid7) {
        if (x > kNf4Mid11) {
            if (x > kNf4Mid13)
                return x > kNf4Mid14 ? 15u : 14u;
            return x > kNf4Mid12 ? 13u : 12u;
        }
        if (x > kNf4Mid9)
            return x > kNf4Mid10 ? 11u : 10u;
        return x > kNf4Mid8 ? 9u : 8u;
    }
    if (x > kNf4Mid3) {
        if (x > kNf4Mid5)
            return x > kNf4Mid6 ? 7u : 6u;
        return x > kNf4Mid4 ? 5u : 4u;
    }
    if (x > kNf4Mid1)
        return x > kNf4Mid2 ? 3u : 2u;
    return x > kNf4Mid0 ? 1u : 0u;
}

__device__ inline uint32_t quantizeINT4(float x) {
    float clamped = fminf(fmaxf(x, -1.0f), 1.0f);
    int q = int(rintf(clamped * 7.0f));
    if (q < -7) q = -7;
    if (q > 7) q = 7;
    return uint32_t(q + 8);
}

__device__ inline uint32_t quantizeCode(float x, int format) {
    return format == AURORA_QLORA_INT4 ? quantizeINT4(x) : quantizeNF4(x);
}

// 4-element vector helpers (128-bit for FP32, 64-bit for FP16/BF16).
template <class T> struct Vec4;

template <> struct Vec4<float> {
    __device__ static inline bool aligned(const void* p) { return aligned16(p); }
    __device__ static inline void load(const float* p, float& a, float& b, float& c, float& d) {
        F4 q = *reinterpret_cast<const F4*>(p);
        a = q[0]; b = q[1]; c = q[2]; d = q[3];
    }
    __device__ static inline void store(float* p, float a, float b, float c, float d) {
        *reinterpret_cast<F4*>(p) = F4{a, b, c, d};
    }
};

template <> struct Vec4<F16> {
    __device__ static inline bool aligned(const void* p) { return aligned8(p); }
    __device__ static inline void load(const F16* p, float& a, float& b, float& c, float& d) {
        H4 q = *reinterpret_cast<const H4*>(p);
        a = float(q[0]); b = float(q[1]); c = float(q[2]); d = float(q[3]);
    }
    __device__ static inline void store(F16* p, float a, float b, float c, float d) {
        *reinterpret_cast<H4*>(p) = H4{F16(a), F16(b), F16(c), F16(d)};
    }
};

template <> struct Vec4<BF> {
    __device__ static inline bool aligned(const void* p) { return aligned8(p); }
    __device__ static inline void load(const BF* p, float& a, float& b, float& c, float& d) {
        U2 q = *reinterpret_cast<const U2*>(p);
        a = unpackLoBF(q[0]); b = unpackHiBF(q[0]);
        c = unpackLoBF(q[1]); d = unpackHiBF(q[1]);
    }
    __device__ static inline void store(BF* p, float a, float b, float c, float d) {
        *reinterpret_cast<U2*>(p) = U2{pack2BF(a, b), pack2BF(c, d)};
    }
};

// 8-element vector helpers: 128-bit store/load for FP16/BF16, two 128-bit for FP32.
template <class T> struct Vec8;

template <> struct Vec8<float> {
    __device__ static inline void load(const float* p, float (&v)[8]) {
        F4 q0 = *reinterpret_cast<const F4*>(p);
        F4 q1 = *reinterpret_cast<const F4*>(p + 4);
        v[0] = q0[0]; v[1] = q0[1]; v[2] = q0[2]; v[3] = q0[3];
        v[4] = q1[0]; v[5] = q1[1]; v[6] = q1[2]; v[7] = q1[3];
    }
    __device__ static inline void store(float* p, const float (&v)[8]) {
        *reinterpret_cast<F4*>(p) = F4{v[0], v[1], v[2], v[3]};
        *reinterpret_cast<F4*>(p + 4) = F4{v[4], v[5], v[6], v[7]};
    }
};

template <> struct Vec8<F16> {
    __device__ static inline void load(const F16* p, float (&v)[8]) {
        H8 q = *reinterpret_cast<const H8*>(p);
        v[0] = float(q[0]); v[1] = float(q[1]); v[2] = float(q[2]); v[3] = float(q[3]);
        v[4] = float(q[4]); v[5] = float(q[5]); v[6] = float(q[6]); v[7] = float(q[7]);
    }
    __device__ static inline void store(F16* p, const float (&v)[8]) {
        *reinterpret_cast<H8*>(p) = H8{F16(v[0]), F16(v[1]), F16(v[2]), F16(v[3]),
                                       F16(v[4]), F16(v[5]), F16(v[6]), F16(v[7])};
    }
};

template <> struct Vec8<BF> {
    __device__ static inline void load(const BF* p, float (&v)[8]) {
        U4 q = *reinterpret_cast<const U4*>(p);
        v[0] = unpackLoBF(q[0]); v[1] = unpackHiBF(q[0]);
        v[2] = unpackLoBF(q[1]); v[3] = unpackHiBF(q[1]);
        v[4] = unpackLoBF(q[2]); v[5] = unpackHiBF(q[2]);
        v[6] = unpackLoBF(q[3]); v[7] = unpackHiBF(q[3]);
    }
    __device__ static inline void store(BF* p, const float (&v)[8]) {
        *reinterpret_cast<U4*>(p) = U4{pack2BF(v[0], v[1]), pack2BF(v[2], v[3]),
                                       pack2BF(v[4], v[5]), pack2BF(v[6], v[7])};
    }
};

// Blockwise 4-bit quantization (zero shared memory).
// blockSize == 64: 16 threads per block (4 elems/thread), 16 blocks/workgroup.
// blockSize == 128: 32 threads per block (4 elems/thread), 8 blocks/workgroup.
template <class T>
__global__ void quantizeKernel(const T* src, uint8_t* packed, float* scales, I totalBlocks,
                               int blockSize, int format) {
    const unsigned tid = threadIdx.x;
    const bool is128 = (blockSize == 128);
    const unsigned groupShift = is128 ? 5u : 4u;
    const unsigned laneMask = is128 ? 31u : 15u;
    const unsigned subLane = tid & laneMask;
    const unsigned localBlock = tid >> groupShift;
    const I blocksPerWG = I(kBlock >> groupShift);
    const I stepBlocks = I(gridDim.x) * blocksPerWG;
    const I blockElems = I(blockSize);
    const I blockBytes = blockElems >> 1;
    const bool srcVec = Vec4<T>::aligned(src);
    const bool dstAligned2 = aligned2(packed);

    for (I wgBase = I(blockIdx.x) * blocksPerWG; wgBase < totalBlocks; wgBase += stepBlocks) {
        const I b = wgBase + I(localBlock);
        const bool active = b < totalBlocks;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active) {
            const T* p = src + b * blockElems + I(subLane) * 4;
            if (srcVec) {
                Vec4<T>::load(p, v0, v1, v2, v3);
            } else {
                v0 = float(p[0]);
                v1 = float(p[1]);
                v2 = float(p[2]);
                v3 = float(p[3]);
            }
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        // All lanes execute shuffles uniformly (half-warp masks 8,4,2,1 stay within 16-lane halves).
        if (is128)
            amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

        if (active) {
            if (subLane == 0u)
                scales[b] = amax;
            float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
            if (amax > 0.0f) {
                float inv = 1.0f / amax;
                if (isfinite(inv)) {
                    n0 = v0 * inv;
                    n1 = v1 * inv;
                    n2 = v2 * inv;
                    n3 = v3 * inv;
                } else {
                    n0 = v0 / amax;
                    n1 = v1 / amax;
                    n2 = v2 / amax;
                    n3 = v3 / amax;
                }
            }
            uint32_t q0 = quantizeCode(n0, format);
            uint32_t q1 = quantizeCode(n1, format);
            uint32_t q2 = quantizeCode(n2, format);
            uint32_t q3 = quantizeCode(n3, format);
            uint32_t byte0 = q0 | (q1 << 4);
            uint32_t byte1 = q2 | (q3 << 4);
            uint8_t* out = packed + b * blockBytes + I(subLane) * 2;
            if (dstAligned2) {
                *reinterpret_cast<uint16_t*>(out) = uint16_t(byte0 | (byte1 << 8));
            } else {
                out[0] = uint8_t(byte0);
                out[1] = uint8_t(byte1);
            }
        }
    }
}

// Vectorized 4-bit strip dequantization.
// Dequantizes `count` elements starting at global element `elemStart` (both even)
// into contiguous `dst[0 .. count-1]`. Peak SRAM = 64 bytes (`sLut[16]`).
template <class T>
__global__ void dequantizeStripKernel(const uint8_t* packed, const float* scales, T* dst,
                                      I elemStart, I count, int blockSize, int format) {
    __shared__ float sLut[16];
    if (threadIdx.x < 16u)
        sLut[threadIdx.x] = lutEntry(format, threadIdx.x);
    __syncthreads();

    const int shift = (blockSize == 128) ? 7 : 6;
    const I gid = I(blockIdx.x) * kBlock + threadIdx.x;
    const I stride = I(gridDim.x) * kBlock;
    const uint8_t* packedBase = packed + (elemStart >> 1);

    // Fast path 1: 16 elements/thread via 64-bit uint2 load + two 128-bit stores.
    // Since blockSize is 64 or 128 and elemStart is 16-aligned, all 16 elements
    // share one scale.
    if (((elemStart & 15) == 0) && ((count & 15) == 0) && aligned8(packedBase) && aligned16(dst)) {
        const I vecCount = count >> 4;
        const U2* pkPtr = reinterpret_cast<const U2*>(packedBase);
        for (I vi = gid; vi < vecCount; vi += stride) {
            const I g = elemStart + (vi << 4);
            const float s = scales[g >> shift];
            const U2 pk = pkPtr[vi];
            float out0[8];
            uint32_t w0 = pk[0];
            out0[0] = sLut[(w0 >>  0) & 0xFu] * s;
            out0[1] = sLut[(w0 >>  4) & 0xFu] * s;
            out0[2] = sLut[(w0 >>  8) & 0xFu] * s;
            out0[3] = sLut[(w0 >> 12) & 0xFu] * s;
            out0[4] = sLut[(w0 >> 16) & 0xFu] * s;
            out0[5] = sLut[(w0 >> 20) & 0xFu] * s;
            out0[6] = sLut[(w0 >> 24) & 0xFu] * s;
            out0[7] = sLut[(w0 >> 28) & 0xFu] * s;
            Vec8<T>::store(dst + (vi << 4), out0);

            float out1[8];
            uint32_t w1 = pk[1];
            out1[0] = sLut[(w1 >>  0) & 0xFu] * s;
            out1[1] = sLut[(w1 >>  4) & 0xFu] * s;
            out1[2] = sLut[(w1 >>  8) & 0xFu] * s;
            out1[3] = sLut[(w1 >> 12) & 0xFu] * s;
            out1[4] = sLut[(w1 >> 16) & 0xFu] * s;
            out1[5] = sLut[(w1 >> 20) & 0xFu] * s;
            out1[6] = sLut[(w1 >> 24) & 0xFu] * s;
            out1[7] = sLut[(w1 >> 28) & 0xFu] * s;
            Vec8<T>::store(dst + (vi << 4) + 8, out1);
        }
        return;
    }

    // Fast path 2: 8 elements/thread via 32-bit uint load + 128-bit store.
    if (((elemStart & 7) == 0) && ((count & 7) == 0) && aligned4(packedBase) && aligned16(dst)) {
        const I vecCount = count >> 3;
        const uint32_t* pkPtr = reinterpret_cast<const uint32_t*>(packedBase);
        for (I vi = gid; vi < vecCount; vi += stride) {
            const I g = elemStart + (vi << 3);
            const float s = scales[g >> shift];
            const uint32_t w = pkPtr[vi];
            float out[8];
            out[0] = sLut[(w >>  0) & 0xFu] * s;
            out[1] = sLut[(w >>  4) & 0xFu] * s;
            out[2] = sLut[(w >>  8) & 0xFu] * s;
            out[3] = sLut[(w >> 12) & 0xFu] * s;
            out[4] = sLut[(w >> 16) & 0xFu] * s;
            out[5] = sLut[(w >> 20) & 0xFu] * s;
            out[6] = sLut[(w >> 24) & 0xFu] * s;
            out[7] = sLut[(w >> 28) & 0xFu] * s;
            Vec8<T>::store(dst + (vi << 3), out);
        }
        return;
    }

    // General path: 2 elements/thread (byte-granular). Since elemStart is even
    // and blockSize is even, (g, g+1) always share scales[g >> shift].
    const I pairCount = count >> 1;
    for (I pi = gid; pi < pairCount; pi += stride) {
        const I g = elemStart + (pi << 1);
        const float s = scales[g >> shift];
        const uint8_t b = packedBase[pi];
        dst[pi << 1] = T(sLut[b & 0xFu] * s);
        dst[(pi << 1) + 1] = T(sLut[b >> 4] * s);
    }
}

// Row-wise bias addition: Y[t, o] += bias[o] for t in [0, tokens), o in [0, outFeatures).
// Zero shared memory.
template <class T>
__global__ void addBiasKernel(T* y, const T* bias, I tokens, I outFeatures) {
    const bool biasAligned = aligned16(bias);
    for (I t = I(blockIdx.x); t < tokens; t += I(gridDim.x)) {
        T* row = y + t * outFeatures;
        I nVec = (biasAligned && aligned16(row)) ? (outFeatures & ~I(7)) : 0;
        I vecCount = nVec >> 3;
        for (I vj = threadIdx.x; vj < vecCount; vj += kBlock) {
            I off = vj << 3;
            float yv[8], bv[8];
            Vec8<T>::load(row + off, yv);
            Vec8<T>::load(bias + off, bv);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                yv[k] += bv[k];
            Vec8<T>::store(row + off, yv);
        }
        for (I j = nVec + threadIdx.x; j < outFeatures; j += kBlock)
            row[j] = T(float(row[j]) + float(bias[j]));
    }
}

// Direct fused 4-bit dequant-in-registers GEMV for tokens in [1..8].
// Y[t, o] = sum_k X[t, k] * dequant(W[o, k]) (+ bias[o]).
// 1 warp (32 lanes) per output row `o`, 8 warps per 256-thread workgroup.
// Peak SRAM = 64 bytes (`sLut[16]`).
template <class T>
__global__ void gemvForwardKernel(const T* x, const uint8_t* wPacked, const float* wScales,
                                  const T* bias, T* y, I tokens, I outFeatures, I inFeatures,
                                  int blockSize, int format) {
    __shared__ float sLut[16];
    if (threadIdx.x < 16u)
        sLut[threadIdx.x] = lutEntry(format, threadIdx.x);
    __syncthreads();

    constexpr I kWarps = kBlock / 32;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warpId = threadIdx.x >> 5;
    const int shift = (blockSize == 128) ? 7 : 6;
    const I stepRows = I(gridDim.x) * kWarps;
    const bool vecX = aligned16(x);
    const bool fastCols = ((inFeatures & 7) == 0);

    for (I wgRow = I(blockIdx.x) * kWarps; wgRow < outFeatures; wgRow += stepRows) {
        const I o = wgRow + I(warpId);
        const bool active = o < outFeatures;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        if (active) {
            const I rowBase = o * inFeatures;
            const bool fast8 =
                fastCols && ((rowBase & 7) == 0) && aligned4(wPacked + (rowBase >> 1));
            if (fast8) {
                const I numChunks = inFeatures >> 3;
                const uint32_t* pkRow = reinterpret_cast<const uint32_t*>(wPacked + (rowBase >> 1));
                for (I ci = lane; ci < numChunks; ci += 32) {
                    const I k = ci << 3;
                    const float s = wScales[(rowBase + k) >> shift];
                    const uint32_t w = pkRow[ci];
                    float wf[8];
                    wf[0] = sLut[(w >>  0) & 0xFu] * s;
                    wf[1] = sLut[(w >>  4) & 0xFu] * s;
                    wf[2] = sLut[(w >>  8) & 0xFu] * s;
                    wf[3] = sLut[(w >> 12) & 0xFu] * s;
                    wf[4] = sLut[(w >> 16) & 0xFu] * s;
                    wf[5] = sLut[(w >> 20) & 0xFu] * s;
                    wf[6] = sLut[(w >> 24) & 0xFu] * s;
                    wf[7] = sLut[(w >> 28) & 0xFu] * s;

                    if (tokens == 1) {
                        float xv[8];
                        const T* xp = x + k;
                        if (vecX) {
                            Vec8<T>::load(xp, xv);
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                xv[j] = float(xp[j]);
                        }
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            dot = fmaf(xv[j], wf[j], dot);
                        acc[0] += dot;
                    } else {
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < tokens) {
                                float xv[8];
                                const T* xp = x + I(t) * inFeatures + k;
                                if (vecX) {
                                    Vec8<T>::load(xp, xv);
                                } else {
#pragma unroll
                                    for (int j = 0; j < 8; ++j)
                                        xv[j] = float(xp[j]);
                                }
                                float dot = 0.0f;
#pragma unroll
                                for (int j = 0; j < 8; ++j)
                                    dot = fmaf(xv[j], wf[j], dot);
                                acc[t] += dot;
                            }
                        }
                    }
                }
            } else {
                const I numPairs = inFeatures >> 1;
                const uint8_t* pkRow = wPacked + (rowBase >> 1);
                for (I pi = lane; pi < numPairs; pi += 32) {
                    const I k = pi << 1;
                    const float s = wScales[(rowBase + k) >> shift];
                    const uint8_t b = pkRow[pi];
                    const float w0 = sLut[b & 0xFu] * s;
                    const float w1 = sLut[b >> 4] * s;
                    if (tokens == 1) {
                        acc[0] = fmaf(float(x[k]), w0, acc[0]);
                        acc[0] = fmaf(float(x[k + 1]), w1, acc[0]);
                    } else {
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            if (t < tokens) {
                                const T* xp = x + I(t) * inFeatures + k;
                                acc[t] = fmaf(float(xp[0]), w0, acc[t]);
                                acc[t] = fmaf(float(xp[1]), w1, acc[t]);
                            }
                        }
                    }
                }
            }
        }

        // Convergent warp-level sum reduction across all 32 lanes.
        if (tokens == 1) {
            float sum = acc[0];
            for (unsigned off = 16u; off; off >>= 1)
                sum += __shfl_xor(sum, off, 32);
            if (active && lane == 0u) {
                if (bias)
                    sum += float(bias[o]);
                y[o] = T(sum);
            }
        } else {
            const float bVal = (active && lane == 0u && bias) ? float(bias[o]) : 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float sum = acc[t];
                for (unsigned off = 16u; off; off >>= 1)
                    sum += __shfl_xor(sum, off, 32);
                if (active && lane == 0u && t < tokens)
                    y[I(t) * outFeatures + o] = T(sum + bVal);
            }
        }
    }
}

// Direct fused 4-bit dequant-in-registers backward input kernel for tokens in [1..8].
// dX[t, j] = sum_o dY[t, o] * dequant(W[o, j]).
// Each thread owns 2 contiguous input columns (1 coalesced packed byte per row `o`).
// Peak SRAM = 64 + 1024 = 1088 bytes (`sLut[16]` + `sDy[32][8]`).
template <class T>
__global__ void gemvBackwardKernel(const T* dy, const uint8_t* wPacked, const float* wScales,
                                   T* dx, I tokens, I outFeatures, I inFeatures, int blockSize,
                                   int format) {
    __shared__ float sLut[16];
    __shared__ float sDy[32][8];
    if (threadIdx.x < 16u)
        sLut[threadIdx.x] = lutEntry(format, threadIdx.x);
    __syncthreads();

    const int shift = (blockSize == 128) ? 7 : 6;
    const I numPairs = inFeatures >> 1;
    const I stepPairs = I(gridDim.x) * kBlock;
    const int olSelf = int(threadIdx.x >> 3);
    const int tlSelf = int(threadIdx.x & 7u);

    for (I wgPair = I(blockIdx.x) * kBlock; wgPair < numPairs; wgPair += stepPairs) {
        const I pair = wgPair + I(threadIdx.x);
        const I col = pair << 1;
        const bool active = pair < numPairs;

        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (I o0 = 0; o0 < outFeatures; o0 += 32) {
            const int oCount = int(outFeatures - o0 < 32 ? outFeatures - o0 : 32);
            sDy[olSelf][tlSelf] =
                (olSelf < oCount && tlSelf < tokens)
                    ? float(dy[I(tlSelf) * outFeatures + (o0 + I(olSelf))])
                    : 0.0f;
            __syncthreads();

            if (active) {
                for (int ol = 0; ol < oCount; ++ol) {
                    const I g = (o0 + I(ol)) * inFeatures + col;
                    const float s = wScales[g >> shift];
                    const uint8_t b = wPacked[g >> 1];
                    const float w0 = sLut[b & 0xFu] * s;
                    const float w1 = sLut[b >> 4] * s;
                    if (tokens == 1) {
                        const float d = sDy[ol][0];
                        acc0[0] = fmaf(d, w0, acc0[0]);
                        acc1[0] = fmaf(d, w1, acc1[0]);
                    } else {
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const float d = sDy[ol][t];
                            acc0[t] = fmaf(d, w0, acc0[t]);
                            acc1[t] = fmaf(d, w1, acc1[t]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active) {
            if (tokens == 1) {
                dx[col] = T(acc0[0]);
                dx[col + 1] = T(acc1[0]);
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < tokens) {
                        dx[I(t) * inFeatures + col] = T(acc0[t]);
                        dx[I(t) * inFeatures + col + 1] = T(acc1[t]);
                    }
                }
            }
        }
    }
}

template <class T> static const void* typedKernel(Kernel k) {
    switch (k) {
    case Quantize:
        return (const void*)quantizeKernel<T>;
    case DequantizeStrip:
        return (const void*)dequantizeStripKernel<T>;
    case AddBias:
        return (const void*)addBiasKernel<T>;
    case GemvForward:
        return (const void*)gemvForwardKernel<T>;
    case GemvBackward:
        return (const void*)gemvBackwardKernel<T>;
    default:
        return nullptr;
    }
}

const void* kernel(Kernel k, int d) {
    if (d == HIP_R_32F)
        return typedKernel<float>(k);
    if (d == HIP_R_16F)
        return typedKernel<F16>(k);
    return typedKernel<BF>(k);
}
} // namespace aurora::qlora
