// SPDX-License-Identifier: MIT
// Native HIP bundles. Every address calculation, including the grid stride,
// is wide. No device allocation or host readback is needed in any operation.
#define AURORA_TRAIN_INTERNAL
#include <aurora/train.h>
#include <cmath>
#include <hip/hip_bfloat16.h>

namespace aurora::train {
using I = int64_t;
using BF = hip_bfloat16;
using F16 = _Float16;
using F4 = float __attribute__((vector_size(16), aligned(16), may_alias));
using U4 = uint32_t __attribute__((vector_size(16), aligned(16), may_alias));
using U2 = uint32_t __attribute__((vector_size(8), aligned(8), may_alias));
using H8 = F16 __attribute__((vector_size(16), aligned(16), may_alias));
using H4 = F16 __attribute__((vector_size(8), aligned(8), may_alias));

__device__ inline I first() { return I(blockIdx.x) * block + threadIdx.x; }
__device__ inline I step() { return I(gridDim.x) * block; }
__device__ inline bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}
__device__ inline bool aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0;
}

__device__ inline float unpackLoBF(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float unpackHiBF(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
__device__ inline uint32_t pack2BF(float a, float b) {
    return uint32_t(BF(a).data) | (uint32_t(BF(b).data) << 16);
}
__device__ inline float readFloat(const void* p, int type, I i) {
    if (type == HIP_R_32F)
        return static_cast<const float*>(p)[i];
    if (type == HIP_R_16F)
        return float(static_cast<const F16*>(p)[i]);
    return float(static_cast<const BF*>(p)[i]);
}
__device__ inline float roundToType(float v, int type) {
    if (type == HIP_R_16F)
        return float(F16(v));
    if (type == HIP_R_16BF)
        return float(BF(v));
    return v;
}
__device__ inline void writeFloat(void* p, int type, I i, float v) {
    if (type == HIP_R_32F)
        static_cast<float*>(p)[i] = v;
    else if (type == HIP_R_16F)
        static_cast<F16*>(p)[i] = F16(v);
    else
        static_cast<BF*>(p)[i] = BF(v);
}

// 128-bit vector loads/stores: 4xFP32 (F4), 8xFP16 (H8), 8xBF16 (U4).
template <class T> struct Vec128;

template <> struct Vec128<float> {
    static constexpr I kWidth = 4;
    __device__ static inline void load(const float* p, float (&v)[4]) {
        F4 q = *reinterpret_cast<const F4*>(p);
        v[0] = q[0];
        v[1] = q[1];
        v[2] = q[2];
        v[3] = q[3];
    }
    __device__ static inline void store(float* p, const float (&v)[4]) {
        *reinterpret_cast<F4*>(p) = F4{v[0], v[1], v[2], v[3]};
    }
    __device__ static inline void storeZero(float* p) {
        *reinterpret_cast<F4*>(p) = F4{0.f, 0.f, 0.f, 0.f};
    }
};

template <> struct Vec128<F16> {
    static constexpr I kWidth = 8;
    __device__ static inline void load(const F16* p, float (&v)[8]) {
        H8 q = *reinterpret_cast<const H8*>(p);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            v[k] = float(q[k]);
    }
    __device__ static inline void store(F16* p, const float (&v)[8]) {
        H8 q{F16(v[0]), F16(v[1]), F16(v[2]), F16(v[3]),
             F16(v[4]), F16(v[5]), F16(v[6]), F16(v[7])};
        *reinterpret_cast<H8*>(p) = q;
    }
    __device__ static inline void storeZero(F16* p) {
        *reinterpret_cast<U4*>(p) = U4{0u, 0u, 0u, 0u};
    }
};

template <> struct Vec128<BF> {
    static constexpr I kWidth = 8;
    __device__ static inline void load(const BF* p, float (&v)[8]) {
        U4 q = *reinterpret_cast<const U4*>(p);
        v[0] = unpackLoBF(q[0]);
        v[1] = unpackHiBF(q[0]);
        v[2] = unpackLoBF(q[1]);
        v[3] = unpackHiBF(q[1]);
        v[4] = unpackLoBF(q[2]);
        v[5] = unpackHiBF(q[2]);
        v[6] = unpackLoBF(q[3]);
        v[7] = unpackHiBF(q[3]);
    }
    __device__ static inline void store(BF* p, const float (&v)[8]) {
        U4 q{pack2BF(v[0], v[1]), pack2BF(v[2], v[3]), pack2BF(v[4], v[5]), pack2BF(v[6], v[7])};
        *reinterpret_cast<U4*>(p) = q;
    }
    __device__ static inline void storeZero(BF* p) {
        *reinterpret_cast<U4*>(p) = U4{0u, 0u, 0u, 0u};
    }
};

// 4-element vector loads/stores: F4 (128-bit) for FP32, H4/U2 (64-bit) for FP16/BF16.
template <class T> struct Vec4;

template <> struct Vec4<float> {
    static constexpr I kWidth = 4;
    __device__ static inline bool aligned(const void* p) { return aligned16(p); }
    __device__ static inline void load(const float* p, float (&v)[4]) { Vec128<float>::load(p, v); }
    __device__ static inline void store(float* p, const float (&v)[4]) {
        Vec128<float>::store(p, v);
    }
};

template <> struct Vec4<F16> {
    static constexpr I kWidth = 4;
    __device__ static inline bool aligned(const void* p) { return aligned8(p); }
    __device__ static inline void load(const F16* p, float (&v)[4]) {
        H4 q = *reinterpret_cast<const H4*>(p);
        v[0] = float(q[0]);
        v[1] = float(q[1]);
        v[2] = float(q[2]);
        v[3] = float(q[3]);
    }
    __device__ static inline void store(F16* p, const float (&v)[4]) {
        *reinterpret_cast<H4*>(p) = H4{F16(v[0]), F16(v[1]), F16(v[2]), F16(v[3])};
    }
};

template <> struct Vec4<BF> {
    static constexpr I kWidth = 4;
    __device__ static inline bool aligned(const void* p) { return aligned8(p); }
    __device__ static inline void load(const BF* p, float (&v)[4]) {
        U2 q = *reinterpret_cast<const U2*>(p);
        v[0] = unpackLoBF(q[0]);
        v[1] = unpackHiBF(q[0]);
        v[2] = unpackLoBF(q[1]);
        v[3] = unpackHiBF(q[1]);
    }
    __device__ static inline void store(BF* p, const float (&v)[4]) {
        *reinterpret_cast<U2*>(p) = U2{pack2BF(v[0], v[1]), pack2BF(v[2], v[3])};
    }
};

// Use 32-lane partitions on both wave32 and wave64. Each partition
// reduces the same eight partials so no second shared broadcast is needed.
template <bool Max = false> __device__ inline float fold(float v, float* scratch) {
    unsigned t = threadIdx.x;
    for (unsigned i = 16; i; i >>= 1) {
        float u = __shfl_xor(v, i, 32);
        v = Max ? fmaxf(v, u) : v + u;
    }
    if ((t & 31) == 0)
        scratch[t >> 5] = v;
    __syncthreads();
    v = scratch[t & 7];
    for (unsigned i = 4; i; i >>= 1) {
        float u = __shfl_xor(v, i, 32);
        v = Max ? fmaxf(v, u) : v + u;
    }
    __syncthreads(); // Prevent reuse before other partitions have read.
    return v;
}

// Each lane streams one stripe, rescaling its mass only on a new maximum.
// Combining the stripes needs one exp per lane, independent of vocabulary.
template <class T>
__device__ inline void online(const T* x, I base, I n, I stride, float* scratch, float& peak,
                              float& mass, float& meanGap, bool smooth) {
    // Use a common origin for the smoothing term. Summing raw logits
    // would lose the entire loss when a row has a large constant bias.
    float origin = (smooth && n) ? float(x[base]) : 0.f;
    if (!isfinite(origin))
        origin = 0.f;
    float m = -__builtin_inff(), s = 0, a = 0;
    constexpr I W = Vec128<T>::kWidth;
    const T* xr = x + base;
    I nVec = (stride == 1 && aligned16(xr)) ? (n / W) * W : 0;
    I vecCount = nVec / W;
    for (I vj = threadIdx.x; vj < vecCount; vj += block) {
        float xv[W];
        Vec128<T>::load(xr + vj * W, xv);
        float localMax = xv[0];
#pragma unroll
        for (int k = 1; k < W; ++k)
            localMax = fmaxf(localMax, xv[k]);
        if (smooth) {
#pragma unroll
            for (int k = 0; k < W; ++k)
                a += xv[k] - origin;
        }
        if (localMax > m) {
            s *= expf(m - localMax);
            m = localMax;
        }
        if (m != -__builtin_inff()) {
#pragma unroll
            for (int k = 0; k < W; ++k)
                s += expf(xv[k] - m);
        } else {
#pragma unroll
            for (int k = 0; k < W; ++k)
                if (xv[k] != -__builtin_inff())
                    s += expf(xv[k] - m);
        }
    }
    for (I j = nVec + threadIdx.x; j < n; j += block) {
        float z = float(x[base + j * stride]);
        if (smooth)
            a += z - origin;
        if (z > m) {
            s = s * expf(m - z) + 1;
            m = z;
        } else if (z != -__builtin_inff())
            s += expf(z - m);
    }
    peak = fold<true>(m, scratch);
    mass = fold(s * expf(m - peak), scratch);
    meanGap = smooth ? (peak - origin) - fold(a, scratch) / float(n) : 0.f;
}

template <class T>
__global__ void crossEntropy(const T* x, const I* target, float* loss, T* dx, I rows, I n, I ignore,
                             float smooth, float scale, const float* scaleDev) {
    __shared__ float scratch[8];
    constexpr I W = Vec128<T>::kWidth;
    float effScale = (dx && scaleDev) ? (scale * (*scaleDev)) : scale;
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I y = target[r], base = r * n;
        const T* xr = x + base;
        T* dxr = dx ? dx + base : nullptr;
        if (y == ignore || y < 0 || y >= n) {
            if (!threadIdx.x)
                loss[r] = y == ignore ? 0.f : __builtin_nanf("");
            if (dxr) {
                I nVec = aligned16(dxr) ? (n / W) * W : 0;
                I vecCount = nVec / W;
                for (I vj = threadIdx.x; vj < vecCount; vj += block)
                    Vec128<T>::storeZero(dxr + vj * W);
                for (I j = nVec + threadIdx.x; j < n; j += block)
                    dxr[j] = T(0.f);
            }
            continue;
        }
        // Read targetLogit before online() (which synchronizes the workgroup
        // inside fold()) so in-place aliasing (dx == x) is always sound.
        float targetLogit = !threadIdx.x ? float(xr[y]) : 0.f;
        float m, s, meanGap;
        online(x, base, n, 1, scratch, m, s, meanGap, smooth != 0);
        if (!threadIdx.x) {
            float gap = m - targetLogit;
            loss[r] = logf(s) + (smooth == 0 ? gap : (1.f - smooth) * gap + smooth * meanGap);
        }
        if (dxr) {
            float inv = 1.f / s, uniform = smooth / float(n);
            I nVec = (aligned16(xr) && aligned16(dxr)) ? (n / W) * W : 0;
            I vecCount = nVec / W;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float xv[W], ov[W];
                Vec128<T>::load(xr + off, xv);
                I diff = y - off;
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float p = expf(xv[k] - m) * inv;
                    ov[k] = effScale * (p - uniform - (diff == k ? 1.f - smooth : 0.f));
                }
                Vec128<T>::store(dxr + off, ov);
            }
            for (I j = nVec + threadIdx.x; j < n; j += block) {
                float p = expf(float(xr[j]) - m) * inv;
                dxr[j] = T(effScale * (p - uniform - (j == y ? 1.f - smooth : 0.f)));
            }
        }
    }
}

// Qwen3 normalizes each query and key head independently. Keep the generic
// kernel's four-element forward and 16-byte backward accumulation
// order, but give each row just the lanes with data. All XOR partners stay
// inside the row, including the last partial workgroup.
template <int Lanes>
__global__ void rmsHead(const BF* x, const BF* w, BF* y, float* rstd, I rows, float eps) {
    // Preserve the generic kernel's intermediate FP32 rounding before
    // multiplying by the weight, even when the compiler hoists that load.
#pragma clang fp contract(off) reassociate(off)
    I col = (threadIdx.x % Lanes) * 4;
    float weight[4];
    Vec4<BF>::load(w + col, weight);
    for (I row = first() / Lanes; row < rows; row += step() / Lanes) {
        I off = row * (Lanes * 4) + col;
        float v[4], ss = 0;
        Vec4<BF>::load(x + off, v);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            ss += v[k] * v[k];
#pragma unroll
        for (int i = Lanes / 2; i; i >>= 1)
            ss += __shfl_xor(ss, i, Lanes);
        float inv = rsqrtf(ss / float(Lanes * 4) + eps);
        if (col == 0)
            rstd[row] = inv;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            v[k] = (v[k] * inv) * weight[k] + 0.f;
        Vec4<BF>::store(y + off, v);
    }
}

template <int Lanes, class T = BF>
__global__ void rmsHeadDx(const T* dy, const T* x, const T* w, const float* rstd, T* dx,
                          I rows) {
#pragma clang fp contract(off) reassociate(off)
    // The unweighted FP32 path leaves the affine multiply to PyTorch so
    // autocast can round the normalized input before promoting the result.
    constexpr int W = Vec128<T>::kWidth;
    constexpr int width = Lanes * W;
    I col = (threadIdx.x % Lanes) * W;
    float weight[W];
    if constexpr (W == 8)
        Vec128<T>::load(w + col, weight);
    for (I row = first() / Lanes; row < rows; row += step() / Lanes) {
        I off = row * width + col;
        float v[W], g[W], dot = 0, inv = rstd[row];
        Vec128<T>::load(x + off, v);
        Vec128<T>::load(dy + off, g);
#pragma unroll
        for (int k = 0; k < W; ++k) {
            float z = v[k] * inv;
            if constexpr (W == 8) {
                v[k] = z;
                g[k] *= weight[k];
            }
            dot = fmaf(g[k], z, dot);
        }
#pragma unroll
        for (int i = Lanes / 2; i; i >>= 1)
            dot += __shfl_xor(dot, i, Lanes);
        float a = dot / float(width);
        // Match the generic FP32 kernel's row-wise product. Rounding x*inv
        // here instead can flip BF16 values when the gradient is cast back.
        if constexpr (W == 4)
            a *= inv;
#pragma unroll
        for (int k = 0; k < W; ++k)
            g[k] = fmaf(-v[k], a, g[k]) * inv;
        Vec128<T>::store(dx + off, g);
    }
}

template <class T>
__global__ void norm(const T* x, const T* w, const T* b, T* out, float* mean, float* rstd, I rows,
                     I n, float eps) {
    __shared__ float scratch[8];
    constexpr I W = 4;
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        const T* xr = x + base;
        T* outr = out + base;
        bool vecX = Vec4<T>::aligned(xr);
        I nVecX = vecX ? (n & ~I(3)) : 0;
        I vecCountX = nVecX >> 2;

        float mu = 0;
        if (mean) {
            float origin = n ? float(xr[0]) : 0.f, s = 0;
            for (I vj = threadIdx.x; vj < vecCountX; vj += block) {
                float xv[W];
                Vec4<T>::load(xr + (vj << 2), xv);
#pragma unroll
                for (int k = 0; k < W; ++k)
                    s += xv[k] - origin;
            }
            for (I j = nVecX + threadIdx.x; j < n; j += block)
                s += float(xr[j]) - origin;
            mu = origin + fold(s, scratch) / float(n);
        }
        float ss = 0;
        for (I vj = threadIdx.x; vj < vecCountX; vj += block) {
            float xv[W];
            Vec4<T>::load(xr + (vj << 2), xv);
#pragma unroll
            for (int k = 0; k < W; ++k) {
                float z = xv[k] - mu;
                ss += z * z;
            }
        }
        for (I j = nVecX + threadIdx.x; j < n; j += block) {
            float z = float(xr[j]) - mu;
            ss += z * z;
        }
        float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
        if (!threadIdx.x) {
            rstd[r] = inv;
            if (mean)
                mean[r] = mu;
        }
        bool vecOut = vecX && Vec4<T>::aligned(outr) && (!w || Vec4<T>::aligned(w)) &&
                      (!b || Vec4<T>::aligned(b));
        I nVecOut = vecOut ? (n & ~I(3)) : 0;
        I vecCountOut = nVecOut >> 2;
        for (I vj = threadIdx.x; vj < vecCountOut; vj += block) {
            I off = vj << 2;
            float xv[W], wv[W], bv[W];
            Vec4<T>::load(xr + off, xv);
            if (w)
                Vec4<T>::load(w + off, wv);
            if (b)
                Vec4<T>::load(b + off, bv);
#pragma unroll
            for (int k = 0; k < W; ++k) {
                float z = (xv[k] - mu) * inv;
                xv[k] = z * (w ? wv[k] : 1.f) + (b ? bv[k] : 0.f);
            }
            Vec4<T>::store(outr + off, xv);
        }
        for (I j = nVecOut + threadIdx.x; j < n; j += block) {
            float z = (float(xr[j]) - mu) * inv;
            outr[j] = T(z * (w ? float(w[j]) : 1.f) + (b ? float(b[j]) : 0.f));
        }
    }
}

template <class T, bool HasBias>
__device__ inline void normGradImpl(const T* dy, const T* x, const T* w, const float* mean,
                                    const float* rstd, T* dx, float* dw, float* db, I rows, I n,
                                    int splitWeight = 0) {
    __shared__ float scratch[8];
    constexpr I W = Vec128<T>::kWidth;
    constexpr int kMaxAcc = 16; // Covers cols <= 4096 with 16 floats/thread (64 B).
    constexpr int kMaxVecIters = kMaxAcc / W;
    bool allAligned = aligned16(x) && aligned16(dy) && aligned16(dx) && (!w || aligned16(w)) &&
                      (n % W == 0);
    bool accumParams = splitWeight || dw != nullptr || (HasBias && db != nullptr);

    if (accumParams && n <= kMaxAcc * I(block)) {
        float dwAcc[kMaxAcc] = {};
        float dbAcc[HasBias ? kMaxAcc : 1] = {};
        if (allAligned) {
            I vecCount = n / W;
            for (I r = blockIdx.x; r < rows; r += gridDim.x) {
                I base = r * n;
                const T* xr = x + base;
                const T* dyr = dy + base;
                T* dxr = dx + base;
                float mu = mean ? mean[r] : 0.f, inv = rstd[r], dot = 0, sum = 0;
#pragma unroll
                for (int iter = 0; iter < kMaxVecIters; ++iter) {
                    I vj = I(iter) * block + threadIdx.x;
                    if (vj < vecCount) {
                        I off = vj * W;
                        float xv[W], gv[W], wv[W];
                        Vec128<T>::load(xr + off, xv);
                        Vec128<T>::load(dyr + off, gv);
                        if (w)
                            Vec128<T>::load(w + off, wv);
#pragma unroll
                        for (int k = 0; k < W; ++k) {
                            float z = (xv[k] - mu) * inv, g = gv[k];
                            float v = g * (w ? wv[k] : 1.f);
                            dot += v * z;
                            sum += v;
                            if (dw)
                                dwAcc[iter * W + k] += g * z;
                            if constexpr (HasBias)
                                if (db)
                                    dbAcc[iter * W + k] += g;
                        }
                    }
                }
                float a = fold(dot, scratch) / float(n);
                float b = mean ? fold(sum, scratch) / float(n) : 0.f;
#pragma unroll
                for (int iter = 0; iter < kMaxVecIters; ++iter) {
                    I vj = I(iter) * block + threadIdx.x;
                    if (vj < vecCount) {
                        I off = vj * W;
                        float xv[W], gv[W], wv[W];
                        Vec128<T>::load(xr + off, xv);
                        Vec128<T>::load(dyr + off, gv);
                        if (w)
                            Vec128<T>::load(w + off, wv);
#pragma unroll
                        for (int k = 0; k < W; ++k) {
                            float z = (xv[k] - mu) * inv;
                            float v = gv[k] * (w ? wv[k] : 1.f);
                            gv[k] = (v - b - z * a) * inv;
                        }
                        Vec128<T>::store(dxr + off, gv);
                    }
                }
            }
#pragma unroll
            for (int iter = 0; iter < kMaxVecIters; ++iter) {
                I vj = I(iter) * block + threadIdx.x;
                if (vj < vecCount) {
                    I off = vj * W;
#pragma unroll
                    for (int k = 0; k < W; ++k) {
                        if (dw)
                            atomicAdd(dw + off + k, dwAcc[iter * W + k]);
                        if constexpr (HasBias)
                            if (db)
                                atomicAdd(db + off + k, dbAcc[iter * W + k]);
                    }
                }
            }
            return;
        }
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            float mu = mean ? mean[r] : 0.f, inv = rstd[r], dot = 0, sum = 0;
#pragma unroll
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = (float(x[base + j]) - mu) * inv, g = float(dy[base + j]);
                    float v = g * (w ? float(w[j]) : 1.f);
                    dot += v * z;
                    sum += v;
                    if (dw)
                        dwAcc[iter] += g * z;
                    if constexpr (HasBias)
                        if (db)
                            dbAcc[iter] += g;
                }
            }
            float a = fold(dot, scratch) / float(n);
            float b = mean ? fold(sum, scratch) / float(n) : 0.f;
#pragma unroll
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = (float(x[base + j]) - mu) * inv;
                    float v = float(dy[base + j]) * (w ? float(w[j]) : 1.f);
                    dx[base + j] = T((v - b - z * a) * inv);
                }
            }
        }
#pragma unroll
        for (int iter = 0; iter < kMaxAcc; ++iter) {
            I j = I(iter) * block + threadIdx.x;
            if (j < n) {
                if (dw)
                    atomicAdd(dw + j, dwAcc[iter]);
                if constexpr (HasBias)
                    if (db)
                        atomicAdd(db + j, dbAcc[iter]);
            }
        }
        return;
    }

    if (allAligned) {
        I vecCount = n / W;
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const T* xr = x + base;
            const T* dyr = dy + base;
            T* dxr = dx + base;
            float mu = mean ? mean[r] : 0.f, inv = rstd[r], dot = 0, sum = 0;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float xv[W], gv[W], wv[W];
                Vec128<T>::load(xr + off, xv);
                Vec128<T>::load(dyr + off, gv);
                if (w)
                    Vec128<T>::load(w + off, wv);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float z = (xv[k] - mu) * inv, g = gv[k];
                    float v = g * (w ? wv[k] : 1.f);
                    dot += v * z;
                    sum += v;
                    if (dw)
                        atomicAdd(dw + off + k, g * z);
                    if constexpr (HasBias)
                        if (db)
                            atomicAdd(db + off + k, g);
                }
            }
            float a = fold(dot, scratch) / float(n);
            float b = mean ? fold(sum, scratch) / float(n) : 0.f;
            // Match rmsHeadDx for FP32 heads even when the driver chooses
            // a different reassociation for (x * inv) * a. A frozen unit
            // weight must preserve the gradient before casting to BF16.
            const bool head = W == 4 && !mean && (n == 64 || n == 128);
            const float rowScale = head ? a * inv : a;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float xv[W], gv[W], wv[W], dxv[W];
                Vec128<T>::load(xr + off, xv);
                Vec128<T>::load(dyr + off, gv);
                if (w)
                    Vec128<T>::load(w + off, wv);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float z = (xv[k] - mu) * inv;
                    float v = gv[k] * (w ? wv[k] : 1.f);
                    dxv[k] = head ? fmaf(-xv[k], rowScale, v) * inv
                                   : (v - b - z * a) * inv;
                }
                Vec128<T>::store(dxr + off, dxv);
            }
        }
        return;
    }

    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        float mu = mean ? mean[r] : 0.f, inv = rstd[r], dot = 0, sum = 0;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = (float(x[base + j]) - mu) * inv, g = float(dy[base + j]);
            float v = g * (w ? float(w[j]) : 1.f);
            dot += v * z;
            sum += v;
            if (dw)
                atomicAdd(dw + j, g * z);
            if constexpr (HasBias)
                if (db)
                    atomicAdd(db + j, g);
        }
        float a = fold(dot, scratch) / float(n);
        float b = mean ? fold(sum, scratch) / float(n) : 0.f;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = (float(x[base + j]) - mu) * inv;
            float v = float(dy[base + j]) * (w ? float(w[j]) : 1.f);
            dx[base + j] = T((v - b - z * a) * inv);
        }
    }
}

template <class T>
__global__ void normGrad(const T* dy, const T* x, const T* w, const float* mean, const float* rstd,
                         T* dx, float* dw, float* db, I rows, I n, int splitWeight) {
    normGradImpl<T, false>(dy, x, w, mean, rstd, dx, dw, db, rows, n, splitWeight);
}

template <class T>
__global__ void normGradBias(const T* dy, const T* x, const T* w, const float* mean,
                             const float* rstd, T* dx, float* dw, float* db, I rows, I n) {
    normGradImpl<T, true>(dy, x, w, mean, rstd, dx, dw, db, rows, n);
}

// Fused residual add + RMSNorm forward: computes sumOut = T(residual + addend) and
// normOut = T(float(sumOut) * rstd * weight) in a single pass. Keeps rounded sum values
// in registers for hidden dims up to 6144 (covering 125M/1B/7B/32B) to eliminate the
// second DRAM read of sumOut while matching unfused `sum = r + a; rms_norm(sum)` bit-for-bit.
template <class T>
__global__ void residualRmsNormFwd(const T* residual, const T* addend, const T* w, T* sumOut,
                                   T* normOut, float* rstd, I rows, I n, float eps) {
    __shared__ float scratch[8];
    constexpr I W = Vec128<T>::kWidth;
    constexpr int kMaxReg = 24; // 24 floats/thread covers cols <= 6144 (96 B registers).
    constexpr int kMaxVecIters = kMaxReg / W;
    bool allAligned = aligned16(residual) && aligned16(addend) && aligned16(sumOut) &&
                      aligned16(normOut) && (!w || aligned16(w)) && (n % W == 0);

    if (allAligned && n <= kMaxReg * I(block)) {
        I vecCount = n / W;
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const T* resr = residual + base;
            const T* addr = addend + base;
            T* sumr = sumOut + base;
            T* normr = normOut + base;
            float sReg[kMaxReg];
            float ss = 0.f;
#pragma unroll
            for (int iter = 0; iter < kMaxVecIters; ++iter) {
                I vj = I(iter) * block + threadIdx.x;
                if (vj < vecCount) {
                    I off = vj * W;
                    float rv[W], av[W], sv[W];
                    Vec128<T>::load(resr + off, rv);
                    Vec128<T>::load(addr + off, av);
#pragma unroll
                    for (int k = 0; k < W; ++k) {
                        float s = float(T(rv[k] + av[k]));
                        sv[k] = s;
                        sReg[iter * W + k] = s;
                        ss += s * s;
                    }
                    Vec128<T>::store(sumr + off, sv);
                }
            }
            float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
            if (!threadIdx.x)
                rstd[r] = inv;
#pragma unroll
            for (int iter = 0; iter < kMaxVecIters; ++iter) {
                I vj = I(iter) * block + threadIdx.x;
                if (vj < vecCount) {
                    I off = vj * W;
                    float wv[W], ov[W];
                    if (w)
                        Vec128<T>::load(w + off, wv);
#pragma unroll
                    for (int k = 0; k < W; ++k)
                        ov[k] = sReg[iter * W + k] * inv * (w ? wv[k] : 1.f);
                    Vec128<T>::store(normr + off, ov);
                }
            }
        }
        return;
    }

    if (allAligned) {
        I vecCount = n / W;
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const T* resr = residual + base;
            const T* addr = addend + base;
            T* sumr = sumOut + base;
            T* normr = normOut + base;
            float ss = 0.f;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float rv[W], av[W], sv[W];
                Vec128<T>::load(resr + off, rv);
                Vec128<T>::load(addr + off, av);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float s = float(T(rv[k] + av[k]));
                    sv[k] = s;
                    ss += s * s;
                }
                Vec128<T>::store(sumr + off, sv);
            }
            float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
            if (!threadIdx.x)
                rstd[r] = inv;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float sv[W], wv[W];
                Vec128<T>::load(sumr + off, sv);
                if (w)
                    Vec128<T>::load(w + off, wv);
#pragma unroll
                for (int k = 0; k < W; ++k)
                    sv[k] = sv[k] * inv * (w ? wv[k] : 1.f);
                Vec128<T>::store(normr + off, sv);
            }
        }
        return;
    }

    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        const T* resr = residual + base;
        const T* addr = addend + base;
        T* sumr = sumOut + base;
        T* normr = normOut + base;
        float ss = 0.f;
        for (I j = threadIdx.x; j < n; j += block) {
            T st = T(float(resr[j]) + float(addr[j]));
            sumr[j] = st;
            float s = float(st);
            ss += s * s;
        }
        float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
        if (!threadIdx.x)
            rstd[r] = inv;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = float(sumr[j]) * inv;
            normr[j] = T(z * (w ? float(w[j]) : 1.f));
        }
    }
}

// Fused residual add + RMSNorm backward:
//   dsumOut = (dsumNext ? dsumNext : 0) + d_rms_norm_dx(dnorm, sumIn, w, rstd)
//   dw[j]  += sum_r (dnorm[r, j] * sumIn[r, j] * rstd[r])
template <class T>
__global__ void residualRmsNormBwd(const T* dnorm, const T* dsumNext, const T* sumIn, const T* w,
                                   const float* rstd, T* dsumOut, float* dw, I rows, I n) {
    __shared__ float scratch[8];
    constexpr I W = Vec128<T>::kWidth;
    constexpr int kMaxAcc = 24; // Covers cols <= 6144 with 24 floats/thread (96 B).
    constexpr int kMaxVecIters = kMaxAcc / W;
    bool allAligned = aligned16(sumIn) && aligned16(dnorm) && aligned16(dsumOut) &&
                      (!dsumNext || aligned16(dsumNext)) && (!w || aligned16(w)) && (n % W == 0);

    if (dw && n <= kMaxAcc * I(block)) {
        float dwAcc[kMaxAcc] = {};
        if (allAligned) {
            I vecCount = n / W;
            for (I r = blockIdx.x; r < rows; r += gridDim.x) {
                I base = r * n;
                const T* xr = sumIn + base;
                const T* dyr = dnorm + base;
                const T* dnr = dsumNext ? dsumNext + base : nullptr;
                T* dxr = dsumOut + base;
                float inv = rstd[r], dot = 0.f;
#pragma unroll
                for (int iter = 0; iter < kMaxVecIters; ++iter) {
                    I vj = I(iter) * block + threadIdx.x;
                    if (vj < vecCount) {
                        I off = vj * W;
                        float xv[W], gv[W], wv[W];
                        Vec128<T>::load(xr + off, xv);
                        Vec128<T>::load(dyr + off, gv);
                        if (w)
                            Vec128<T>::load(w + off, wv);
#pragma unroll
                        for (int k = 0; k < W; ++k) {
                            float z = xv[k] * inv, g = gv[k];
                            float v = g * (w ? wv[k] : 1.f);
                            dot += v * z;
                            dwAcc[iter * W + k] += g * z;
                        }
                    }
                }
                float a = fold(dot, scratch) / float(n);
#pragma unroll
                for (int iter = 0; iter < kMaxVecIters; ++iter) {
                    I vj = I(iter) * block + threadIdx.x;
                    if (vj < vecCount) {
                        I off = vj * W;
                        float xv[W], gv[W], wv[W], nv[W];
                        Vec128<T>::load(xr + off, xv);
                        Vec128<T>::load(dyr + off, gv);
                        if (w)
                            Vec128<T>::load(w + off, wv);
                        if (dnr)
                            Vec128<T>::load(dnr + off, nv);
#pragma unroll
                        for (int k = 0; k < W; ++k) {
                            float z = xv[k] * inv;
                            float v = gv[k] * (w ? wv[k] : 1.f);
                            float dx = (v - z * a) * inv;
                            gv[k] = dnr ? (nv[k] + dx) : dx;
                        }
                        Vec128<T>::store(dxr + off, gv);
                    }
                }
            }
#pragma unroll
            for (int iter = 0; iter < kMaxVecIters; ++iter) {
                I vj = I(iter) * block + threadIdx.x;
                if (vj < vecCount) {
                    I off = vj * W;
#pragma unroll
                    for (int k = 0; k < W; ++k)
                        atomicAdd(dw + off + k, dwAcc[iter * W + k]);
                }
            }
            return;
        }
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const T* dnr = dsumNext ? dsumNext + base : nullptr;
            float inv = rstd[r], dot = 0.f;
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = float(sumIn[base + j]) * inv, g = float(dnorm[base + j]);
                    float v = g * (w ? float(w[j]) : 1.f);
                    dot += v * z;
                    dwAcc[iter] += g * z;
                }
            }
            float a = fold(dot, scratch) / float(n);
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = float(sumIn[base + j]) * inv;
                    float v = float(dnorm[base + j]) * (w ? float(w[j]) : 1.f);
                    float dx = (v - z * a) * inv;
                    dsumOut[base + j] = T(dnr ? (float(dnr[j]) + dx) : dx);
                }
            }
        }
        for (int iter = 0; iter < kMaxAcc; ++iter) {
            I j = I(iter) * block + threadIdx.x;
            if (j < n)
                atomicAdd(dw + j, dwAcc[iter]);
        }
        return;
    }

    if (allAligned) {
        I vecCount = n / W;
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const T* xr = sumIn + base;
            const T* dyr = dnorm + base;
            const T* dnr = dsumNext ? dsumNext + base : nullptr;
            T* dxr = dsumOut + base;
            float inv = rstd[r], dot = 0.f;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float xv[W], gv[W], wv[W];
                Vec128<T>::load(xr + off, xv);
                Vec128<T>::load(dyr + off, gv);
                if (w)
                    Vec128<T>::load(w + off, wv);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float z = xv[k] * inv, g = gv[k];
                    float v = g * (w ? wv[k] : 1.f);
                    dot += v * z;
                    if (dw)
                        atomicAdd(dw + off + k, g * z);
                }
            }
            float a = fold(dot, scratch) / float(n);
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float xv[W], gv[W], wv[W], nv[W], dxv[W];
                Vec128<T>::load(xr + off, xv);
                Vec128<T>::load(dyr + off, gv);
                if (w)
                    Vec128<T>::load(w + off, wv);
                if (dnr)
                    Vec128<T>::load(dnr + off, nv);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float z = xv[k] * inv;
                    float v = gv[k] * (w ? wv[k] : 1.f);
                    float dx = (v - z * a) * inv;
                    dxv[k] = dnr ? (nv[k] + dx) : dx;
                }
                Vec128<T>::store(dxr + off, dxv);
            }
        }
        return;
    }

    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        const T* dnr = dsumNext ? dsumNext + base : nullptr;
        float inv = rstd[r], dot = 0.f;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = float(sumIn[base + j]) * inv, g = float(dnorm[base + j]);
            float v = g * (w ? float(w[j]) : 1.f);
            dot += v * z;
            if (dw)
                atomicAdd(dw + j, g * z);
        }
        float a = fold(dot, scratch) / float(n);
        for (I j = threadIdx.x; j < n; j += block) {
            float z = float(sumIn[base + j]) * inv;
            float v = float(dnorm[base + j]) * (w ? float(w[j]) : 1.f);
            float dx = (v - z * a) * inv;
            dsumOut[base + j] = T(dnr ? (float(dnr[j]) + dx) : dx);
        }
    }
}

__device__ inline void loadF32x8(const float* p, float (&v)[8]) {
    F4 q0 = *reinterpret_cast<const F4*>(p);
    F4 q1 = *reinterpret_cast<const F4*>(p + 4);
    v[0] = q0[0];
    v[1] = q0[1];
    v[2] = q0[2];
    v[3] = q0[3];
    v[4] = q1[0];
    v[5] = q1[1];
    v[6] = q1[2];
    v[7] = q1[3];
}
__device__ inline void storeF32x8(float* p, const float (&v)[8]) {
    *reinterpret_cast<F4*>(p) = F4{v[0], v[1], v[2], v[3]};
    *reinterpret_cast<F4*>(p + 4) = F4{v[4], v[5], v[6], v[7]};
}
__device__ inline void loadAny8(const void* p, int type, I off, float (&v)[8]) {
    if (type == HIP_R_32F)
        loadF32x8(static_cast<const float*>(p) + off, v);
    else if (type == HIP_R_16F)
        Vec128<F16>::load(static_cast<const F16*>(p) + off, v);
    else
        Vec128<BF>::load(static_cast<const BF*>(p) + off, v);
}

// Autocast pretrain specialization: FP32 residual/sumOut + LowT (BF16/FP16) addend/normOut.
// Uses W=8 = 2x Float4 (FP32) + 1x Uint4/Half8 (BF16/FP16) for full 128-bit coalesced I/O.
template <class LowT>
__global__ void residualRmsNormFwdF32Low(const float* residual, const LowT* addend, const void* w,
                                         float* sumOut, LowT* normOut, float* rstd, int wType,
                                         I rows, I n, float eps) {
    __shared__ float scratch[8];
    constexpr I W = 8;
    constexpr int kMaxReg = 24; // 24 floats/thread covers cols <= 6144 (96 B registers).
    constexpr int kMaxVecIters = kMaxReg / W;
    bool allAligned = aligned16(residual) && aligned16(addend) && aligned16(sumOut) &&
                      aligned16(normOut) && (!w || aligned16(w)) && (n % W == 0);

    if (allAligned && n <= kMaxReg * I(block)) {
        I vecCount = n / W;
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const float* resr = residual + base;
            const LowT* addr = addend + base;
            float* sumr = sumOut + base;
            LowT* normr = normOut + base;
            float sReg[kMaxReg];
            float ss = 0.f;
#pragma unroll
            for (int iter = 0; iter < kMaxVecIters; ++iter) {
                I vj = I(iter) * block + threadIdx.x;
                if (vj < vecCount) {
                    I off = vj * W;
                    float rv[W], av[W], sv[W];
                    loadF32x8(resr + off, rv);
                    Vec128<LowT>::load(addr + off, av);
#pragma unroll
                    for (int k = 0; k < W; ++k) {
                        float s = rv[k] + av[k];
                        sv[k] = s;
                        sReg[iter * W + k] = s;
                        ss += s * s;
                    }
                    storeF32x8(sumr + off, sv);
                }
            }
            float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
            if (!threadIdx.x)
                rstd[r] = inv;
#pragma unroll
            for (int iter = 0; iter < kMaxVecIters; ++iter) {
                I vj = I(iter) * block + threadIdx.x;
                if (vj < vecCount) {
                    I off = vj * W;
                    float wv[W], ov[W];
                    if (w)
                        loadAny8(w, wType, off, wv);
#pragma unroll
                    for (int k = 0; k < W; ++k)
                        ov[k] = sReg[iter * W + k] * inv * (w ? wv[k] : 1.f);
                    Vec128<LowT>::store(normr + off, ov);
                }
            }
        }
        return;
    }

    if (allAligned) {
        I vecCount = n / W;
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const float* resr = residual + base;
            const LowT* addr = addend + base;
            float* sumr = sumOut + base;
            LowT* normr = normOut + base;
            float ss = 0.f;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float rv[W], av[W], sv[W];
                loadF32x8(resr + off, rv);
                Vec128<LowT>::load(addr + off, av);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float s = rv[k] + av[k];
                    sv[k] = s;
                    ss += s * s;
                }
                storeF32x8(sumr + off, sv);
            }
            float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
            if (!threadIdx.x)
                rstd[r] = inv;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float sv[W], wv[W];
                loadF32x8(sumr + off, sv);
                if (w)
                    loadAny8(w, wType, off, wv);
#pragma unroll
                for (int k = 0; k < W; ++k)
                    sv[k] = sv[k] * inv * (w ? wv[k] : 1.f);
                Vec128<LowT>::store(normr + off, sv);
            }
        }
        return;
    }

    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        const float* resr = residual + base;
        const LowT* addr = addend + base;
        float* sumr = sumOut + base;
        LowT* normr = normOut + base;
        float ss = 0.f;
        for (I j = threadIdx.x; j < n; j += block) {
            float s = resr[j] + float(addr[j]);
            sumr[j] = s;
            ss += s * s;
        }
        float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
        if (!threadIdx.x)
            rstd[r] = inv;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = sumr[j] * inv;
            normr[j] = LowT(z * (w ? readFloat(w, wType, j) : 1.f));
        }
    }
}

template <class LowT>
__global__ void residualRmsNormBwdF32Low(const LowT* dnorm, const float* dsumNext,
                                         const float* sumIn, const void* w, const float* rstd,
                                         float* dsumOut, LowT* daddendOut, float* dw, int wType,
                                         I rows, I n, int splitWeight) {
    __shared__ float scratch[8];
    constexpr I W = 8;
    constexpr int kMaxAcc = 24; // Covers cols <= 6144 with 24 floats/thread (96 B).
    constexpr int kMaxVecIters = kMaxAcc / W;
    bool allAligned = aligned16(sumIn) && aligned16(dnorm) && aligned16(dsumOut) &&
                      (!dsumNext || aligned16(dsumNext)) &&
                      (!daddendOut || aligned16(daddendOut)) && (!w || aligned16(w)) &&
                      (n % W == 0);

    // Keep the original trainable row arithmetic when dWeight is split.
    // Using the frozen path can change dX rounding before the BF16 store.
    if ((dw || splitWeight) && n <= kMaxAcc * I(block)) {
        float dwAcc[kMaxAcc] = {};
        if (allAligned) {
            I vecCount = n / W;
            for (I r = blockIdx.x; r < rows; r += gridDim.x) {
                I base = r * n;
                const float* xr = sumIn + base;
                const LowT* dyr = dnorm + base;
                const float* dnr = dsumNext ? dsumNext + base : nullptr;
                float* dxr = dsumOut + base;
                LowT* dar = daddendOut ? daddendOut + base : nullptr;
                float inv = rstd[r], dot = 0.f;
#pragma unroll
                for (int iter = 0; iter < kMaxVecIters; ++iter) {
                    I vj = I(iter) * block + threadIdx.x;
                    if (vj < vecCount) {
                        I off = vj * W;
                        float xv[W], gv[W], wv[W];
                        loadF32x8(xr + off, xv);
                        Vec128<LowT>::load(dyr + off, gv);
                        if (w)
                            loadAny8(w, wType, off, wv);
#pragma unroll
                        for (int k = 0; k < W; ++k) {
                            float z = xv[k] * inv, g = gv[k];
                            float v = g * (w ? wv[k] : 1.f);
                            dot += v * z;
                            dwAcc[iter * W + k] += g * z;
                        }
                    }
                }
                float a = fold(dot, scratch) / float(n);
#pragma unroll
                for (int iter = 0; iter < kMaxVecIters; ++iter) {
                    I vj = I(iter) * block + threadIdx.x;
                    if (vj < vecCount) {
                        I off = vj * W;
                        float xv[W], gv[W], wv[W], nv[W];
                        loadF32x8(xr + off, xv);
                        Vec128<LowT>::load(dyr + off, gv);
                        if (w)
                            loadAny8(w, wType, off, wv);
                        if (dnr)
                            loadF32x8(dnr + off, nv);
#pragma unroll
                        for (int k = 0; k < W; ++k) {
                            float z = xv[k] * inv;
                            float v = gv[k] * (w ? wv[k] : 1.f);
                            float dx = (v - z * a) * inv;
                            gv[k] = dnr ? (nv[k] + dx) : dx;
                        }
                        storeF32x8(dxr + off, gv);
                        if (dar)
                            Vec128<LowT>::store(dar + off, gv);
                    }
                }
            }
            if (!dw)
                return;
#pragma unroll
            for (int iter = 0; iter < kMaxVecIters; ++iter) {
                I vj = I(iter) * block + threadIdx.x;
                if (vj < vecCount) {
                    I off = vj * W;
#pragma unroll
                    for (int k = 0; k < W; ++k)
                        atomicAdd(dw + off + k, dwAcc[iter * W + k]);
                }
            }
            return;
        }
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const float* dnr = dsumNext ? dsumNext + base : nullptr;
            LowT* dar = daddendOut ? daddendOut + base : nullptr;
            float inv = rstd[r], dot = 0.f;
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = sumIn[base + j] * inv, g = float(dnorm[base + j]);
                    float v = g * (w ? readFloat(w, wType, j) : 1.f);
                    dot += v * z;
                    dwAcc[iter] += g * z;
                }
            }
            float a = fold(dot, scratch) / float(n);
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = sumIn[base + j] * inv;
                    float v = float(dnorm[base + j]) * (w ? readFloat(w, wType, j) : 1.f);
                    float dx = (v - z * a) * inv;
                    float out = dnr ? (dnr[j] + dx) : dx;
                    dsumOut[base + j] = out;
                    if (dar)
                        dar[j] = LowT(out);
                }
            }
        }
        if (!dw)
            return;
        for (int iter = 0; iter < kMaxAcc; ++iter) {
            I j = I(iter) * block + threadIdx.x;
            if (j < n)
                atomicAdd(dw + j, dwAcc[iter]);
        }
        return;
    }

    if (allAligned) {
        I vecCount = n / W;
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            const float* xr = sumIn + base;
            const LowT* dyr = dnorm + base;
            const float* dnr = dsumNext ? dsumNext + base : nullptr;
            float* dxr = dsumOut + base;
            LowT* dar = daddendOut ? daddendOut + base : nullptr;
            float inv = rstd[r], dot = 0.f;
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float xv[W], gv[W], wv[W];
                loadF32x8(xr + off, xv);
                Vec128<LowT>::load(dyr + off, gv);
                if (w)
                    loadAny8(w, wType, off, wv);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float z = xv[k] * inv, g = gv[k];
                    float v = g * (w ? wv[k] : 1.f);
                    dot += v * z;
                    if (dw)
                        atomicAdd(dw + off + k, g * z);
                }
            }
            float a = fold(dot, scratch) / float(n);
            for (I vj = threadIdx.x; vj < vecCount; vj += block) {
                I off = vj * W;
                float xv[W], gv[W], wv[W], nv[W], dxv[W];
                loadF32x8(xr + off, xv);
                Vec128<LowT>::load(dyr + off, gv);
                if (w)
                    loadAny8(w, wType, off, wv);
                if (dnr)
                    loadF32x8(dnr + off, nv);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float z = xv[k] * inv;
                    float v = gv[k] * (w ? wv[k] : 1.f);
                    float dx = (v - z * a) * inv;
                    dxv[k] = dnr ? (nv[k] + dx) : dx;
                }
                storeF32x8(dxr + off, dxv);
                if (dar)
                    Vec128<LowT>::store(dar + off, dxv);
            }
        }
        return;
    }

    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        const float* dnr = dsumNext ? dsumNext + base : nullptr;
        LowT* dar = daddendOut ? daddendOut + base : nullptr;
        float inv = rstd[r], dot = 0.f;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = sumIn[base + j] * inv, g = float(dnorm[base + j]);
            float v = g * (w ? readFloat(w, wType, j) : 1.f);
            dot += v * z;
            if (dw)
                atomicAdd(dw + j, g * z);
        }
        float a = fold(dot, scratch) / float(n);
        for (I j = threadIdx.x; j < n; j += block) {
            float z = sumIn[base + j] * inv;
            float v = float(dnorm[base + j]) * (w ? readFloat(w, wType, j) : 1.f);
            float dx = (v - z * a) * inv;
            float out = dnr ? (dnr[j] + dx) : dx;
            dsumOut[base + j] = out;
            if (dar)
                dar[j] = LowT(out);
        }
    }
}

// At 64 features the ordinary column reduction launches only eight
// blocks. Give each feature a full block for long Qwen3 head matrices.
__global__ void rmsWeight64(const BF* dy, const BF* x, const float* rstd,
                            float* dw, I rows, I cols) {
    __shared__ float partial[8];
    I col = blockIdx.x;
    float acc = 0.f;
    for (I r = threadIdx.x; r < rows; r += block) {
        I i = r * cols + col;
        acc += float(dy[i]) * (float(x[i]) * rstd[r]);
    }
    float total = fold(acc, partial);
    if (!threadIdx.x)
        dw[col] = total;
}

// Reduce eight adjacent feature columns per workgroup. The ordinary
// backward kernel accumulates dWeight with one global atomic per block
// per column. For many token rows the blocks contend on the same small
// vector. Here each column has one writer and needs no initial fill.
template <class G, class X>
__global__ void rmsWeight(const G* dy, const X* x, const float* rstd,
                          float* dw, I rows, I cols) {
    __shared__ float partial[block];
    unsigned t = threadIdx.x;
    for (I base = I(blockIdx.x) * 8; base < cols; base += I(gridDim.x) * 8) {
        I j = base + (t & 7);
        float acc = 0.f;
        for (I r = t / 8; r < rows; r += block / 8) {
            I i = r * cols + j;
            acc += float(dy[i]) * (float(x[i]) * rstd[r]);
        }
        partial[t] = acc;
        __syncthreads();
        if (t < 32) {
            float sum = partial[t];
#pragma unroll
            for (unsigned i = 32; i < block; i += 32)
                sum += partial[t + i];
            sum += __shfl_xor(sum, 16, 32);
            sum += __shfl_xor(sum, 8, 32);
            if (t < 8)
                dw[j] = sum;
        }
        __syncthreads();
    }
}

// Generic mixed-dtype fused residual add + RMSNorm covering every combination of
// {FP32, FP16, BF16} for (residualDtype, addendDtype, weightDtype, normOutDtype).
__global__ void residualRmsNormFwdMixedGeneric(const void* residual, const void* addend,
                                               const void* w, void* sumOut, void* normOut,
                                               float* rstd, int resType, int addType, int wType,
                                               int outType, I rows, I n, float eps) {
    __shared__ float scratch[8];
    constexpr int kMaxReg = 24;
    if (n <= kMaxReg * I(block)) {
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            float sReg[kMaxReg];
            float ss = 0.f;
            for (int iter = 0; iter < kMaxReg; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float s = roundToType(readFloat(residual, resType, base + j) +
                                              readFloat(addend, addType, base + j),
                                          resType);
                    writeFloat(sumOut, resType, base + j, s);
                    sReg[iter] = s;
                    ss += s * s;
                }
            }
            float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
            if (!threadIdx.x)
                rstd[r] = inv;
            for (int iter = 0; iter < kMaxReg; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = sReg[iter] * inv;
                    writeFloat(normOut, outType, base + j, z * (w ? readFloat(w, wType, j) : 1.f));
                }
            }
        }
        return;
    }

    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        float ss = 0.f;
        for (I j = threadIdx.x; j < n; j += block) {
            float s = roundToType(
                readFloat(residual, resType, base + j) + readFloat(addend, addType, base + j),
                resType);
            writeFloat(sumOut, resType, base + j, s);
            ss += s * s;
        }
        float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
        if (!threadIdx.x)
            rstd[r] = inv;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = readFloat(sumOut, resType, base + j) * inv;
            writeFloat(normOut, outType, base + j, z * (w ? readFloat(w, wType, j) : 1.f));
        }
    }
}

__global__ void residualRmsNormBwdMixedGeneric(const void* dnorm, const void* dsumNext,
                                               const void* sumIn, const void* w, const float* rstd,
                                               void* dsumOut, void* daddendOut, float* dw,
                                               int resType, int addType, int wType, int dnormType,
                                               I rows, I n) {
    __shared__ float scratch[8];
    constexpr int kMaxAcc = 24;
    if (dw && n <= kMaxAcc * I(block)) {
        float dwAcc[kMaxAcc] = {};
        for (I r = blockIdx.x; r < rows; r += gridDim.x) {
            I base = r * n;
            float inv = rstd[r], dot = 0.f;
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = readFloat(sumIn, resType, base + j) * inv;
                    float g = readFloat(dnorm, dnormType, base + j);
                    float v = g * (w ? readFloat(w, wType, j) : 1.f);
                    dot += v * z;
                    dwAcc[iter] += g * z;
                }
            }
            float a = fold(dot, scratch) / float(n);
            for (int iter = 0; iter < kMaxAcc; ++iter) {
                I j = I(iter) * block + threadIdx.x;
                if (j < n) {
                    float z = readFloat(sumIn, resType, base + j) * inv;
                    float v = readFloat(dnorm, dnormType, base + j) *
                              (w ? readFloat(w, wType, j) : 1.f);
                    float dx = (v - z * a) * inv;
                    float out = dsumNext ? (readFloat(dsumNext, resType, base + j) + dx) : dx;
                    writeFloat(dsumOut, resType, base + j, out);
                    if (daddendOut)
                        writeFloat(daddendOut, addType, base + j, out);
                }
            }
        }
        for (int iter = 0; iter < kMaxAcc; ++iter) {
            I j = I(iter) * block + threadIdx.x;
            if (j < n)
                atomicAdd(dw + j, dwAcc[iter]);
        }
        return;
    }

    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        float inv = rstd[r], dot = 0.f;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = readFloat(sumIn, resType, base + j) * inv;
            float g = readFloat(dnorm, dnormType, base + j);
            float v = g * (w ? readFloat(w, wType, j) : 1.f);
            dot += v * z;
            if (dw)
                atomicAdd(dw + j, g * z);
        }
        float a = fold(dot, scratch) / float(n);
        for (I j = threadIdx.x; j < n; j += block) {
            float z = readFloat(sumIn, resType, base + j) * inv;
            float v = readFloat(dnorm, dnormType, base + j) * (w ? readFloat(w, wType, j) : 1.f);
            float dx = (v - z * a) * inv;
            float out = dsumNext ? (readFloat(dsumNext, resType, base + j) + dx) : dx;
            writeFloat(dsumOut, resType, base + j, out);
            if (daddendOut)
                writeFloat(daddendOut, addType, base + j, out);
        }
    }
}

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ inline float actFwdScalar(float z, int kind) {
    if (kind == ReLU)
        return z <= 0 ? 0.f : z;
    if (kind == Gelu)
        return z * (.5f * erfcf(-z * .7071067811865475f));
    if (kind == GeluTanh) {
        float t = tanhf(.7978845608028654f * z * (1.f + .044715f * z * z));
        return .5f * z * (1.f + t);
    }
    return z * sigmoid(z);
}

__device__ inline void actBwdScalar(float z, int kind, float& y, float& d) {
    if (kind == ReLU) {
        y = z <= 0 ? 0.f : z;
        d = z <= 0 ? 0.f : 1.f;
    } else if (kind == Gelu) {
        float cdf = .5f * erfcf(-z * .7071067811865475f);
        y = z * cdf;
        d = cdf + z * .3989422804014327f * expf(-.5f * z * z);
    } else if (kind == GeluTanh) {
        float t = tanhf(.7978845608028654f * z * (1.f + .044715f * z * z));
        y = .5f * z * (1.f + t);
        d = .5f * (1.f + t) + .3989422804014327f * z * (1.f - t * t) * (1.f + .134145f * z * z);
    } else {
        float s = sigmoid(z);
        y = z * s;
        d = s + y * (1.f - s);
    }
}

template <class T, int Kind>
__device__ inline void activationKind(const T* x, const T* up, const T* dy, T* out, T* dup, I n) {
    constexpr I W = 4;
    bool vec = Vec4<T>::aligned(x) && Vec4<T>::aligned(out) && (!up || Vec4<T>::aligned(up)) &&
               (!dy || Vec4<T>::aligned(dy)) && (!dup || Vec4<T>::aligned(dup));
    I nVec = vec ? (n & ~I(3)) : 0;
    I vecCount = nVec >> 2;
    if (!dy) {
        for (I vi = first(); vi < vecCount; vi += step()) {
            I off = vi << 2;
            float xv[W], uv[W];
            Vec4<T>::load(x + off, xv);
            if (up)
                Vec4<T>::load(up + off, uv);
#pragma unroll
            for (int k = 0; k < W; ++k)
                xv[k] = actFwdScalar(xv[k], Kind) * (up ? uv[k] : 1.f);
            Vec4<T>::store(out + off, xv);
        }
        for (I i = nVec + first(); i < n; i += step()) {
            float y = actFwdScalar(float(x[i]), Kind);
            out[i] = T(up ? float(up[i]) * y : y);
        }
        return;
    }
    for (I vi = first(); vi < vecCount; vi += step()) {
        I off = vi << 2;
        float xv[W], gv[W], uv[W];
        Vec4<T>::load(x + off, xv);
        Vec4<T>::load(dy + off, gv);
        if (up)
            Vec4<T>::load(up + off, uv);
        float yv[W];
#pragma unroll
        for (int k = 0; k < W; ++k) {
            float y, d;
            actBwdScalar(xv[k], Kind, y, d);
            yv[k] = gv[k] * y;
            xv[k] = (up ? uv[k] : 1.f) * gv[k] * d;
        }
        if (dup)
            Vec4<T>::store(dup + off, yv);
        Vec4<T>::store(out + off, xv);
    }
    for (I i = nVec + first(); i < n; i += step()) {
        float y, d;
        actBwdScalar(float(x[i]), Kind, y, d);
        float g = float(dy[i]);
        if (dup)
            dup[i] = T(g * y);
        out[i] = T((up ? float(up[i]) : 1.f) * g * d);
    }
}

template <class T>
__global__ void activation(const T* x, const T* up, const T* dy, T* out, T* dup, I n, int kind) {
    if (kind == ReLU)
        activationKind<T, ReLU>(x, up, dy, out, dup, n);
    else if (kind == Gelu)
        activationKind<T, Gelu>(x, up, dy, out, dup, n);
    else if (kind == GeluTanh)
        activationKind<T, GeluTanh>(x, up, dy, out, dup, n);
    else
        activationKind<T, SiLU>(x, up, dy, out, dup, n);
}

template <class Vec, bool MaskedSeq = false, class T>
__device__ inline void ropeVec(const T* x, const T* cs, const T* sn, T* y, I n, I heads, I seq,
                               I dim, I pairs, int interleaved, int bshd, float sign) {
    constexpr I W = Vec::kWidth;
    I spanW = (dim - pairs) / W;
    I pairsW = pairs / W;
    I nW = n / W;
    for (I vi = first(); vi < nW; vi += step()) {
        I row = vi / spanW, jw = vi % spanW, base = row * dim;
        if (jw >= pairsW) {
            I off = base + pairs + jw * W;
            float xv[W];
            Vec::load(x + off, xv);
            Vec::store(y + off, xv);
        } else {
            I pos = MaskedSeq ? row & (seq - 1) : (bshd ? row / heads : row) % seq;
            I tabOff = pos * pairs + jw * W;
            float c[W], s[W];
            Vec::load(cs + tabOff, c);
            Vec::load(sn + tabOff, s);
            if (!interleaved) {
                I a = base + jw * W, b = a + pairs;
                float u[W], v[W];
                Vec::load(x + a, u);
                Vec::load(x + b, v);
#pragma unroll
                for (int k = 0; k < W; ++k) {
                    float uk = u[k], vk = v[k], ck = c[k], sk = sign * s[k];
                    u[k] = uk * ck - vk * sk;
                    v[k] = vk * ck + uk * sk;
                }
                Vec::store(y + a, u);
                Vec::store(y + b, v);
            } else {
                I a0 = base + jw * (2 * W), a1 = a0 + W;
                float p0[W], p1[W];
                Vec::load(x + a0, p0);
                Vec::load(x + a1, p1);
#pragma unroll
                for (int k = 0; k < W / 2; ++k) {
                    float uk = p0[2 * k], vk = p0[2 * k + 1];
                    float ck = c[k], sk = sign * s[k];
                    p0[2 * k] = uk * ck - vk * sk;
                    p0[2 * k + 1] = vk * ck + uk * sk;
                }
#pragma unroll
                for (int k = 0; k < W / 2; ++k) {
                    float uk = p1[2 * k], vk = p1[2 * k + 1];
                    float ck = c[W / 2 + k], sk = sign * s[W / 2 + k];
                    p1[2 * k] = uk * ck - vk * sk;
                    p1[2 * k + 1] = vk * ck + uk * sk;
                }
                Vec::store(y + a0, p0);
                Vec::store(y + a1, p1);
            }
        }
    }
}

// Contiguous BHSD with full split-half rotation. Specializing the head
// width lets the compiler remove the partial and interleaved paths.
template <int Dim>
__global__ void ropeFull(const BF* x, const BF* cs, const BF* sn, BF* y, I n, I seq, float sign) {
    ropeVec<Vec128<BF>, true>(x, cs, sn, y, n, 1, seq, Dim, Dim / 2, 0, 0, sign);
}

template <class T>
__global__ void rope(const T* x, const T* cs, const T* sn, T* y, I n, I heads, I seq, I dim,
                     I pairs, int interleaved, int bshd, float sign) {
    constexpr I W = Vec128<T>::kWidth;
    if ((pairs % W == 0) && (dim % W == 0) && aligned16(x) && aligned16(y) &&
        (!pairs || (aligned16(cs) && aligned16(sn)))) {
        ropeVec<Vec128<T>>(x, cs, sn, y, n, heads, seq, dim, pairs, interleaved, bshd, sign);
        return;
    }
    if constexpr (W > 4) {
        if ((pairs % 4 == 0) && (dim % 4 == 0) && Vec4<T>::aligned(x) && Vec4<T>::aligned(y) &&
            (!pairs || (Vec4<T>::aligned(cs) && Vec4<T>::aligned(sn)))) {
            ropeVec<Vec4<T>>(x, cs, sn, y, n, heads, seq, dim, pairs, interleaved, bshd, sign);
            return;
        }
    }
    // One thread owns both members of a pair. The remaining threads
    // copy the unrotated suffix, including odd head dimensions.
    for (I i = first(); i < n; i += step()) {
        I row = i / (dim - pairs), j = i % (dim - pairs), base = row * dim;
        if (j >= pairs) {
            y[base + pairs + j] = x[base + pairs + j];
        } else {
            I pos = (bshd ? row / heads : row) % seq;
            I a = base + (interleaved ? j * 2 : j), b = a + (interleaved ? 1 : pairs);
            float c = float(cs[pos * pairs + j]), s = sign * float(sn[pos * pairs + j]);
            float u = float(x[a]), v = float(x[b]);
            y[a] = T(u * c - v * s);
            y[b] = T(v * c + u * s);
        }
    }
}

template <class T>
__global__ void embed(const T* x, const I* ids, T* out, float* grad, I rows, I dim, I n,
                      I padding) {
    for (I i = first(); i < n; i += step()) {
        I id = ids[i / dim];
        bool valid = id >= 0 && id < rows;
        if (grad) {
            if (valid && id != padding)
                atomicAdd(grad + id * dim + i % dim, float(x[i]));
        } else
            out[i] = valid ? x[id * dim + i % dim] : T(0.f);
    }
}

__device__ inline bool alignedGrad4(const void* p, int type) {
    return type == HIP_R_32F ? aligned16(p) : aligned8(p);
}

__device__ inline void readFloat4(const void* p, int type, I off, float (&v)[4]) {
    if (type == HIP_R_32F)
        Vec4<float>::load(static_cast<const float*>(p) + off, v);
    else if (type == HIP_R_16F)
        Vec4<F16>::load(static_cast<const F16*>(p) + off, v);
    else
        Vec4<BF>::load(static_cast<const BF*>(p) + off, v);
}

template <class T>
__global__ void adam(T* p, const void* g, float* m, float* v, float* master, int gt, I n, float lr,
                     float b1, float b2, float eps, float wd, float bc1, float bc2, float scale) {
    float oneMinusB1 = 1.f - b1, oneMinusB2 = 1.f - b2;
    float decay = 1.f - lr * wd;
    float stepSize = lr / bc1, invBc2 = 1.f / bc2;
    bool vec = Vec4<T>::aligned(p) && alignedGrad4(g, gt) && aligned16(m) && aligned16(v) &&
               (!master || aligned16(master));
    I nVec = vec ? (n & ~I(3)) : 0;
    I vecCount = nVec >> 2;
    for (I vi = first(); vi < vecCount; vi += step()) {
        I off = vi << 2;
        float gv[4], mv[4], vv[4], wv[4];
        readFloat4(g, gt, off, gv);
        Vec4<float>::load(m + off, mv);
        Vec4<float>::load(v + off, vv);
        if (master)
            Vec4<float>::load(master + off, wv);
        else
            Vec4<T>::load(p + off, wv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float z = gv[k] * scale;
            float a = b1 * mv[k] + oneMinusB1 * z;
            float b = b2 * vv[k] + oneMinusB2 * z * z;
            float w = wv[k] * decay - stepSize * a / (sqrtf(b * invBc2) + eps);
            mv[k] = a;
            vv[k] = b;
            wv[k] = w;
        }
        Vec4<float>::store(m + off, mv);
        Vec4<float>::store(v + off, vv);
        if (master)
            Vec4<float>::store(master + off, wv);
        Vec4<T>::store(p + off, wv);
    }
    for (I i = nVec + first(); i < n; i += step()) {
        float z = readFloat(g, gt, i) * scale;
        float a = b1 * m[i] + oneMinusB1 * z;
        float b = b2 * v[i] + oneMinusB2 * z * z;
        float w = master ? master[i] : float(p[i]);
        w = w * decay - stepSize * a / (sqrtf(b * invBc2) + eps);
        m[i] = a;
        v[i] = b;
        if (master)
            master[i] = w;
        p[i] = T(w);
    }
}

template <class T>
__global__ void adamMulti(AdamWBatch batch, int gt, float lrHost, const float* lrDev, float b1,
                          float b2, float eps, float wd, float fallbackStep, float scale,
                          const float* scaleDevice) {
    if (scaleDevice)
        scale = *scaleDevice;
    I totalChunks = batch.count ? batch.chunkEnd[batch.count - 1] : 0;
    float lr = lrDev ? *lrDev : lrHost;
    float oneMinusB1 = 1.f - b1, oneMinusB2 = 1.f - b2;
    float decay = 1.f - lr * wd;
    int lastTi = -1;
    float stepSize = 0.f, invBc2 = 1.f;
    for (I c = blockIdx.x; c < totalChunks; c += gridDim.x) {
        int lo = 0, hi = batch.count - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (batch.chunkEnd[mid] <= c)
                lo = mid + 1;
            else
                hi = mid;
        }
        int ti = lo;
        const AuroraAdamWTensorDesc& d = batch.items[ti];
        if (ti != lastTi) {
            float st = d.step ? *d.step : fallbackStep;
            float bc1 = b1 > 0.f ? (st == 1.f ? oneMinusB1 : 1.f - powf(b1, st)) : 1.f;
            float bc2 = b2 > 0.f ? (st == 1.f ? oneMinusB2 : 1.f - powf(b2, st)) : 1.f;
            stepSize = lr / bc1;
            invBc2 = 1.f / bc2;
            lastTi = ti;
        }
        I localChunk = c - (ti ? batch.chunkEnd[ti - 1] : 0);
        I start = localChunk * batch.chunkElems;
        I end = start + batch.chunkElems;
        if (end > d.n)
            end = d.n;
        T* p = static_cast<T*>(d.param);
        const void* g = d.grad;
        float* m = d.expAvg;
        float* v = d.expAvgSq;
        float* master = d.masterParam;
        bool vec = Vec4<T>::aligned(p) && alignedGrad4(g, gt) && aligned16(m) && aligned16(v) &&
                   (!master || aligned16(master));
        I vecEnd = vec ? (end & ~I(3)) : start;
        I vStart = start >> 2;
        I vEnd = vecEnd >> 2;
        for (I vi = vStart + threadIdx.x; vi < vEnd; vi += block) {
            I off = vi << 2;
            float gv[4], mv[4], vv[4], wv[4];
            readFloat4(g, gt, off, gv);
            Vec4<float>::load(m + off, mv);
            Vec4<float>::load(v + off, vv);
            if (master)
                Vec4<float>::load(master + off, wv);
            else
                Vec4<T>::load(p + off, wv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float z = gv[k] * scale;
                float a = b1 * mv[k] + oneMinusB1 * z;
                float b = b2 * vv[k] + oneMinusB2 * z * z;
                float w = wv[k] * decay - stepSize * a / (sqrtf(b * invBc2) + eps);
                mv[k] = a;
                vv[k] = b;
                wv[k] = w;
            }
            Vec4<float>::store(m + off, mv);
            Vec4<float>::store(v + off, vv);
            if (master)
                Vec4<float>::store(master + off, wv);
            Vec4<T>::store(p + off, wv);
        }
        for (I i = vecEnd + threadIdx.x; i < end; i += block) {
            float z = readFloat(g, gt, i) * scale;
            float a = b1 * m[i] + oneMinusB1 * z;
            float b = b2 * v[i] + oneMinusB2 * z * z;
            float w = master ? master[i] : float(p[i]);
            w = w * decay - stepSize * a / (sqrtf(b * invBc2) + eps);
            m[i] = a;
            v[i] = b;
            if (master)
                master[i] = w;
            p[i] = T(w);
        }
    }
}

template <class T> __global__ void multiNormSq(MultiTensorBatch batch, float* outSquares) {
    __shared__ float scratch[8];
    constexpr I W = Vec128<T>::kWidth;
    I totalChunks = batch.count ? batch.chunkEnd[batch.count - 1] : 0;
    for (I c = blockIdx.x; c < totalChunks; c += gridDim.x) {
        int lo = 0, hi = batch.count - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (batch.chunkEnd[mid] <= c)
                lo = mid + 1;
            else
                hi = mid;
        }
        int ti = lo;
        const AuroraMultiTensorItem& d = batch.items[ti];
        I localChunk = c - (ti ? batch.chunkEnd[ti - 1] : 0);
        I start = localChunk * batch.chunkElems[ti];
        I end = start + batch.chunkElems[ti];
        if (end > d.n)
            end = d.n;
        const T* x = static_cast<const T*>(d.ptr);
        bool vec = aligned16(x);
        I vecEnd = vec ? (end / W) * W : start;
        I vStart = vec ? start / W : 0;
        I vEnd = vec ? vecEnd / W : 0;
        float ss = 0.f;
        for (I vi = vStart + threadIdx.x; vi < vEnd; vi += block) {
            float xv[W];
            Vec128<T>::load(x + vi * W, xv);
#pragma unroll
            for (int k = 0; k < W; ++k)
                ss += xv[k] * xv[k];
        }
        for (I i = vecEnd + threadIdx.x; i < end; i += block) {
            float v = float(x[i]);
            ss += v * v;
        }
        float part = fold(ss, scratch);
        if (!threadIdx.x)
            atomicAdd(outSquares + d.outIndex, part);
    }
}

template <class T>
__global__ void multiPointwise(MultiTensorBatch batch, int op, float hostScalar,
                               const void* devScalar, int scalarType) {
    float s = devScalar ? readFloat(devScalar, scalarType, 0) : hostScalar;
    if (op == AURORA_MT_MUL_SCALAR && s == 1.f)
        return;
    if (op == AURORA_MT_SUB_SCALAR) {
        op = AURORA_MT_ADD_SCALAR;
        s = -s;
    }
    constexpr I W = Vec128<T>::kWidth;
    I totalChunks = batch.count ? batch.chunkEnd[batch.count - 1] : 0;
    for (I c = blockIdx.x; c < totalChunks; c += gridDim.x) {
        int lo = 0, hi = batch.count - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (batch.chunkEnd[mid] <= c)
                lo = mid + 1;
            else
                hi = mid;
        }
        int ti = lo;
        const AuroraMultiTensorItem& d = batch.items[ti];
        I localChunk = c - (ti ? batch.chunkEnd[ti - 1] : 0);
        I start = localChunk * batch.chunkElems[ti];
        I end = start + batch.chunkElems[ti];
        if (end > d.n)
            end = d.n;
        T* x = static_cast<T*>(d.ptr);
        bool vec = aligned16(x);
        I vecEnd = vec ? (end / W) * W : start;
        I vStart = vec ? start / W : 0;
        I vEnd = vec ? vecEnd / W : 0;
        if (op == AURORA_MT_ZERO) {
            for (I vi = vStart + threadIdx.x; vi < vEnd; vi += block)
                Vec128<T>::storeZero(x + vi * W);
            for (I i = vecEnd + threadIdx.x; i < end; i += block)
                x[i] = T(0.f);
        } else if (op == AURORA_MT_ADD_SCALAR) {
            for (I vi = vStart + threadIdx.x; vi < vEnd; vi += block) {
                float xv[W];
                Vec128<T>::load(x + vi * W, xv);
#pragma unroll
                for (int k = 0; k < W; ++k)
                    xv[k] += s;
                Vec128<T>::store(x + vi * W, xv);
            }
            for (I i = vecEnd + threadIdx.x; i < end; i += block)
                x[i] = T(float(x[i]) + s);
        } else {
            for (I vi = vStart + threadIdx.x; vi < vEnd; vi += block) {
                float xv[W];
                Vec128<T>::load(x + vi * W, xv);
#pragma unroll
                for (int k = 0; k < W; ++k)
                    xv[k] *= s;
                Vec128<T>::store(x + vi * W, xv);
            }
            for (I i = vecEnd + threadIdx.x; i < end; i += block)
                x[i] = T(float(x[i]) * s);
        }
    }
}

template <class T> __global__ void normSq(const T* x, I n, float* total) {
    __shared__ float scratch[8];
    constexpr I W = Vec128<T>::kWidth;
    I nVec = aligned16(x) ? (n / W) * W : 0;
    I vecCount = nVec / W;
    float ss = 0;
    for (I vi = first(); vi < vecCount; vi += step()) {
        float xv[W];
        Vec128<T>::load(x + vi * W, xv);
#pragma unroll
        for (int k = 0; k < W; ++k)
            ss += xv[k] * xv[k];
    }
    for (I i = nVec + first(); i < n; i += step()) {
        float v = float(x[i]);
        ss += v * v;
    }
    float part = fold(ss, scratch);
    if (!threadIdx.x)
        atomicAdd(total, part);
}

template <class T> __global__ void scaleInplace(T* x, I n, const float* total, float limit) {
    float factor = limit / (sqrtf(*total) + 1.e-6f);
    if (factor >= 1.f)
        return;
    constexpr I W = Vec128<T>::kWidth;
    I nVec = aligned16(x) ? (n / W) * W : 0;
    I vecCount = nVec / W;
    for (I vi = first(); vi < vecCount; vi += step()) {
        I off = vi * W;
        float xv[W];
        Vec128<T>::load(x + off, xv);
#pragma unroll
        for (int k = 0; k < W; ++k)
            xv[k] *= factor;
        Vec128<T>::store(x + off, xv);
    }
    for (I i = nVec + first(); i < n; i += step())
        x[i] = T(float(x[i]) * factor);
}

// Integer-to-integer casts never pass through floating point. For raw
// moves dispatch by width to preserve NaN payloads and all 64 integer bits.
__global__ void convert(const void* src, void* dst, int from, int to, I n) {
    for (I i = first(); i < n; i += step()) {
        bool fp = from == HIP_R_32F || from == HIP_R_16F || from == HIP_R_16BF;
        I k = 0;
        float v = 0;
        if (fp)
            v = readFloat(src, from, i);
        else if (from == AURORA_R_64I)
            k = static_cast<const I*>(src)[i];
        else if (from == HIP_R_32I)
            k = static_cast<const int*>(src)[i];
        else
            k = static_cast<const uint8_t*>(src)[i];
        if (to == HIP_R_32F)
            static_cast<float*>(dst)[i] = fp ? v : float(k);
        else if (to == HIP_R_16F)
            static_cast<F16*>(dst)[i] = F16(fp ? v : float(k));
        else if (to == HIP_R_16BF)
            static_cast<BF*>(dst)[i] = BF(fp ? v : float(k));
        else if (to == AURORA_BOOL)
            static_cast<uint8_t*>(dst)[i] = fp ? v != 0 : k != 0;
        else {
            if (fp)
                k = I(v);
            if (to == AURORA_R_64I)
                static_cast<I*>(dst)[i] = k;
            else if (to == HIP_R_32I)
                static_cast<int*>(dst)[i] = int(k);
            else
                static_cast<uint8_t*>(dst)[i] = uint8_t(k);
        }
    }
}

__device__ inline void offsets(const Layout& layout, I i, I& a, I& b) {
    if (!layout.ndim) {
        a = b = i;
        return;
    }
    a = b = 0;
    for (int d = layout.ndim - 1; d >= 0; --d) {
        I j = i % layout.sizes[d];
        a += j * layout.a[d];
        b += j * layout.b[d];
        i /= layout.sizes[d];
    }
}

template <class T> __global__ void copy(const T* src, T* dst, Layout layout, I n) {
    for (I i = first(); i < n; i += step()) {
        I a, b;
        offsets(layout, i, a, b);
        dst[b] = src[a];
    }
}

template <class T> __global__ void fill(T* dst, I n, uint64_t bits) {
    for (I i = first(); i < n; i += step())
        dst[i] = T(bits);
}

template <class T> __global__ void where(const uint8_t* cond, const T* x, const T* y, T* out, I n) {
    for (I i = first(); i < n; i += step())
        out[i] = cond[i] ? x[i] : y[i];
}

template <class T>
__global__ void binary(const T* x, const T* y, void* out, int op, float alpha, float scalar,
                       Layout layout, I n) {
    for (I i = first(); i < n; i += step()) {
        I ia, ib;
        offsets(layout, i, ia, ib);
        float a = float(x[ia]), b = y ? float(y[ib]) : scalar;
        float v;
        switch (op) {
        case AURORA_ADD:
            v = a + alpha * b;
            break;
        case AURORA_SUB:
            v = a - alpha * b;
            break;
        case AURORA_MUL:
            v = a * b;
            break;
        case AURORA_DIV:
            v = a / b;
            break;
        case AURORA_POW:
            v = powf(a, b);
            break;
        case AURORA_MAX:
            v = isnan(a) ? a : (a > b ? a : b);
            break;
        case AURORA_MIN:
            v = isnan(a) ? a : (a < b ? a : b);
            break;
        default:
            static_cast<uint8_t*>(out)[i] = op == AURORA_EQ   ? a == b
                                            : op == AURORA_NE ? a != b
                                            : op == AURORA_LT ? a < b
                                            : op == AURORA_LE ? a <= b
                                            : op == AURORA_GT ? a > b
                                                              : a >= b;
            continue;
        }
        static_cast<T*>(out)[i] = T(v);
    }
}

template <class T> __global__ void unary(const T* x, void* out, int op, float lo, float hi, I n) {
    for (I i = first(); i < n; i += step()) {
        float a = float(x[i]), v;
        switch (op) {
        case AURORA_NEG:
            v = -a;
            break;
        case AURORA_ABS:
            v = fabsf(a);
            break;
        case AURORA_EXP:
            v = expf(a);
            break;
        case AURORA_LOG:
            v = logf(a);
            break;
        case AURORA_SQRT:
            v = sqrtf(a);
            break;
        case AURORA_RSQRT:
            v = rsqrtf(a);
            break;
        case AURORA_SIN:
            v = sinf(a);
            break;
        case AURORA_COS:
            v = cosf(a);
            break;
        case AURORA_TANH:
            v = tanhf(a);
            break;
        case AURORA_SIGMOID:
            v = sigmoid(a);
            break;
        case AURORA_RECIPROCAL:
            v = 1.f / a;
            break;
        case AURORA_CLAMP:
            v = a < lo ? lo : a;
            if (v > hi)
                v = hi;
            break;
        default:
            static_cast<uint8_t*>(out)[i] = op == AURORA_ISNAN ? !!isnan(a) : !!isinf(a);
            continue;
        }
        static_cast<T*>(out)[i] = T(v);
    }
}

__device__ inline bool better(float a, I i, float b, I j, bool minimum) {
    if (isnan(a))
        return !isnan(b) || i < j;
    return a == b ? i < j : (minimum ? a < b : a > b);
}

template <class T>
__global__ void reduce(const T* x, T* out, I* indices, int op, I rows, I n, I inner) {
    __shared__ float values[block];
    __shared__ I ids[block];
    unsigned t = threadIdx.x;
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r / inner * n * inner + r % inner;
        if (op == AURORA_SUM || op == AURORA_MEAN) {
            float a = 0;
            for (I j = t; j < n; j += block)
                a += float(x[base + j * inner]);
            float s = fold(a, values);
            if (!t)
                out[r] = T(op == AURORA_SUM ? s : s / float(n));
        } else {
            bool minimum = op == AURORA_REDUCE_MIN;
            I k = n;
            float v = minimum ? __builtin_inff() : -__builtin_inff();
            for (I j = t; j < n; j += block) {
                float a = float(x[base + j * inner]);
                if (better(a, j, v, k, minimum)) {
                    v = a;
                    k = j;
                }
            }
            values[t] = v;
            ids[t] = k;
            __syncthreads();
            for (unsigned skip = block / 2; skip; skip >>= 1) {
                if (t < skip) {
                    float a = values[t + skip];
                    I j = ids[t + skip];
                    if (better(a, j, v, k, minimum)) {
                        values[t] = v = a;
                        ids[t] = k = j;
                    }
                }
                __syncthreads();
            }
            if (!t) {
                if (out)
                    out[r] = T(v);
                if (indices)
                    indices[r] = k;
            }
        }
    }
}

template <class T>
__global__ void softmax(const T* x, const T* dy, T* out, I rows, I n, I inner, int logarithmic) {
    __shared__ float scratch[8];
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r / inner * n * inner + r % inner;
        if (dy) {
            float dot = 0;
            for (I j = threadIdx.x; j < n; j += block) {
                I i = base + j * inner;
                dot += float(dy[i]) * (logarithmic ? 1.f : float(x[i]));
            }
            float sum = fold(dot, scratch);
            for (I j = threadIdx.x; j < n; j += block) {
                I i = base + j * inner;
                float g = float(dy[i]), y = float(x[i]);
                out[i] = T(logarithmic ? g - expf(y) * sum : (g - sum) * y);
            }
        } else {
            float m, s, unused;
            online(x, base, n, inner, scratch, m, s, unused, false);
            float factor = logarithmic ? logf(s) : 1.f / s;
            for (I j = threadIdx.x; j < n; j += block) {
                I i = base + j * inner;
                float z = float(x[i]) - m;
                out[i] = T(logarithmic ? z - factor : expf(z) * factor);
            }
        }
    }
}

template <class T> static const void* rawKernel(Kernel k) {
    switch (k) {
    case Fill:
        return (const void*)fill<T>;
    case Copy:
        return (const void*)copy<T>;
    default:
        return (const void*)where<T>;
    }
}

template <class T> static const void* floatKernel(Kernel k) {
    switch (k) {
    case CE:
        return (const void*)crossEntropy<T>;
    case Norm:
        return (const void*)norm<T>;
    case NormGrad:
        return (const void*)normGrad<T>;
    case NormGradBias:
        return (const void*)normGradBias<T>;
    case ResidualRmsNorm:
        return (const void*)residualRmsNormFwd<T>;
    case ResidualRmsNormGrad:
        return (const void*)residualRmsNormBwd<T>;
    case Activation:
        return (const void*)activation<T>;
    case Rope:
        return (const void*)rope<T>;
    case Embed:
        return (const void*)embed<T>;
    case Adam:
        return (const void*)adam<T>;
    case AdamMulti:
        return (const void*)adamMulti<T>;
    case NormSq:
        return (const void*)normSq<T>;
    case MultiNormSq:
        return (const void*)multiNormSq<T>;
    case MultiPointwise:
        return (const void*)multiPointwise<T>;
    case Scale:
        return (const void*)scaleInplace<T>;
    case Binary:
        return (const void*)binary<T>;
    case Unary:
        return (const void*)unary<T>;
    case Reduce:
        return (const void*)reduce<T>;
    case Softmax:
        return (const void*)softmax<T>;
    default:
        return nullptr;
    }
}

const void* kernel(Kernel k, int d) {
    if (k == ResidualRmsWeight)
        return (const void*)rmsWeight<BF, float>;
    if (k == RopeFull64)
        return (const void*)ropeFull<64>;
    if (k == RopeFull128)
        return (const void*)ropeFull<128>;
    if (k == RmsWeight64)
        return (const void*)rmsWeight64;
    if (k == RmsWeight)
        return d == HIP_R_32F ? (const void*)rmsWeight<float, float>
                              : (const void*)rmsWeight<BF, BF>;
    if (k == RmsHead128)
        return (const void*)rmsHead<32>;
    if (k == RmsHead64)
        return (const void*)rmsHead<16>;
    if (k == RmsHead128Dx)
        return d == HIP_R_32F ? (const void*)rmsHeadDx<32, float>
                              : (const void*)rmsHeadDx<16>;
    if (k == RmsHead64Dx)
        return d == HIP_R_32F ? (const void*)rmsHeadDx<16, float>
                              : (const void*)rmsHeadDx<8>;
    if (k == Convert)
        return (const void*)convert;
    if (k == ResidualRmsNormMixed)
        return (const void*)residualRmsNormFwdMixedGeneric;
    if (k == ResidualRmsNormGradMixed)
        return (const void*)residualRmsNormBwdMixedGeneric;
    if (k == ResidualRmsNormF32Low)
        return d == HIP_R_16F ? (const void*)residualRmsNormFwdF32Low<F16>
                              : (const void*)residualRmsNormFwdF32Low<BF>;
    if (k == ResidualRmsNormGradF32Low)
        return d == HIP_R_16F ? (const void*)residualRmsNormBwdF32Low<F16>
                              : (const void*)residualRmsNormBwdF32Low<BF>;
    if (k == Fill || k == Copy || k == Where) {
        if (d == AURORA_R_64I)
            return rawKernel<uint64_t>(k);
        if (d == HIP_R_32I || d == HIP_R_32F)
            return rawKernel<uint32_t>(k);
        if (d == HIP_R_8U || d == AURORA_BOOL)
            return rawKernel<uint8_t>(k);
        return rawKernel<uint16_t>(k);
    }
    if (d == HIP_R_32F)
        return floatKernel<float>(k);
    if (d == HIP_R_16F)
        return floatKernel<F16>(k);
    return floatKernel<BF>(k);
}
} // namespace aurora::train
