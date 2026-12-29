// SPDX-License-Identifier: MIT
// One 256-lane group per row or optimizer block. All row addresses are wide.
#define AURORA_MOE_INTERNAL
#include <aurora/moe.h>
#include <cmath>
#include <hip/hip_bfloat16.h>

namespace aurora::moe {
using I = int64_t;
using BF = hip_bfloat16;
using U4 = uint32_t __attribute__((vector_size(16), aligned(16), may_alias));
using F4 = float __attribute__((vector_size(16), aligned(16), may_alias));
using H8 = _Float16 __attribute__((vector_size(16), aligned(16), may_alias));

// Each logical warp reduces the eight partials. Reduce both Adam maxima
// together so they share the same barriers.
template <bool Max, bool Pair = false> __device__ inline float fold(float a, float* tmp, float& b) {
    int t = threadIdx.x;
    for (int d = 16; d; d >>= 1) {
        float x = __shfl_xor(a, d, 32);
        a = Max ? fmaxf(a, x) : a + x;
        if (Pair)
            b = fmaxf(b, __shfl_xor(b, d, 32));
    }
    if (!(t & 31)) {
        tmp[t >> 5] = a;
        if (Pair)
            tmp[8 + (t >> 5)] = b;
    }
    __syncthreads();
    a = tmp[t & 7];
    if (Pair)
        b = tmp[8 + (t & 7)];
    for (int d = 4; d; d >>= 1) {
        float x = __shfl_xor(a, d, 32);
        a = Max ? fmaxf(a, x) : a + x;
        if (Pair)
            b = fmaxf(b, __shfl_xor(b, d, 32));
    }
    __syncthreads();
    return a;
}
template <bool Max = false> __device__ inline float reduce(float x, float* tmp) {
    float unused = 0;
    return fold<Max>(x, tmp, unused);
}

template <class T>
__global__ void route(const T* logits, int* ids, float* weights, I rows, int experts, int k,
                      int renorm) {
    __shared__ float score[block], tmp[8];
    int t = threadIdx.x;
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        float x = t < experts ? float(logits[r * experts + t]) : -__builtin_inff();
        score[t] = x;
        float peak = reduce<true>(x, tmp);
        // Compare logits before exponentiating so even underflowed tails
        // have a stable rank. Stop as soon as a lane cannot make the cut.
        int rank = 0;
        for (int i = 0; i < experts && rank < k; ++i) {
            float y = score[i];
            rank += y > x || (y == x && i < t);
        }
        float p = expf(x - peak);
        float mass = reduce(renorm && rank >= k ? 0.f : p, tmp);
        if (rank < k && t < experts) {
            ids[r * k + rank] = t;
            weights[r * k + rank] = p / mass;
        }
    }
}

template <class T>
__global__ void routeGrad(const float* dw, const T* logits, const int* ids, const float* weights,
                          T* dx, I rows, int experts, int k, int renorm) {
    __shared__ float tmp[8];
    int t = threadIdx.x;
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        float dot = 0, g = 0, p = 0;
        for (int j = 0; j < k; ++j) {
            I s = r * k + j;
            dot += dw[s] * weights[s];
            if (ids[s] == t) {
                g = dw[s];
                p = weights[s];
            }
        }
        // Without renormalization the denominator depends on *all* experts.
        if (!renorm) {
            float x = t < experts ? float(logits[r * experts + t]) : -__builtin_inff();
            float v = expf(x - reduce<true>(x, tmp));
            p = v / reduce(v, tmp);
        }
        if (t < experts)
            dx[r * experts + t] = T(p * (g - dot));
    }
}

__global__ void countSlots(const int* ids, int* counts, I slots) {
    __shared__ int sums[8];
    int e = blockIdx.x, t = threadIdx.x, n = 0;
    for (I s = t; s < slots; s += block)
        n += ids[s] == e;
    for (int d = 16; d; d >>= 1)
        n += __shfl_xor(n, d, 32);
    if (!(t & 31))
        sums[t >> 5] = n;
    __syncthreads();
    if (!t) {
        int total = 0;
        for (int i = 0; i < 8; ++i)
            total += sums[i];
        counts[e] = total;
    }
}

// Scan the matching slots in input order. No global atomics or temporary
// arrays, even when a single expert receives every token.
__global__ void sortSlots(const int* ids, const int* counts, int* offsets, int* map, int* inv,
                          I slots) {
    __shared__ int sums[8];
    int e = blockIdx.x, t = threadIdx.x, base = 0;
    for (int i = 0; i < e; ++i)
        base += counts[i];
    if (!t) {
        offsets[e] = base;
        if (e + 1 == gridDim.x)
            offsets[e + 1] = base + counts[e];
    }
    if (!counts[e])
        return;
    for (I start = 0; start < slots; start += block) {
        I s = start + t;
        bool match = s < slots && ids[s] == e;
        int rank = match;
        for (int d = 1; d < 32; d *= 2) {
            int prev = __shfl_up(rank, d, 32);
            if ((t & 31) >= d)
                rank += prev;
        }
        if ((t & 31) == 31)
            sums[t >> 5] = rank;
        __syncthreads();
        int pos = base + rank - 1;
        for (int i = 0; i < 8; ++i) {
            if (i < (t >> 5))
                pos += sums[i];
            base += sums[i];
        }
        __syncthreads();
        if (match) {
            map[pos] = int(s);
            inv[s] = pos;
        }
    }
}

template <class T>
__global__ void gather(const T* x, const int* map, T* y, I slots, int k, I dim, int vec) {
    constexpr int width = 16 / sizeof(T);
    for (I s = blockIdx.x; s < slots; s += gridDim.x) {
        const T* src = x + I(map[s] / k) * dim;
        T* dst = y + s * dim;
        if (vec) {
            for (I j = threadIdx.x; j < dim / width; j += block)
                reinterpret_cast<U4*>(dst)[j] = reinterpret_cast<const U4*>(src)[j];
        } else {
            for (I j = threadIdx.x; j < dim; j += block)
                dst[j] = src[j];
        }
    }
}

template <class T>
__global__ void combine(const T* x, const int* inv, const float* weights, T* y, I rows, int k,
                        I dim, int vec) {
    constexpr int width = 16 / sizeof(T);
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        if (!vec) {
            for (I j = threadIdx.x; j < dim; j += block) {
                float value = 0;
                for (int i = 0; i < k; ++i) {
                    I s = r * k + i;
                    value += weights[s] * float(x[I(inv[s]) * dim + j]);
                }
                y[r * dim + j] = T(value);
            }
            continue;
        }
        for (I j = I(threadIdx.x) * width; j < dim; j += block * width) {
            float acc[width] = {};
            for (int i = 0; i < k; ++i) {
                I s = r * k + i;
                const T* src = x + I(inv[s]) * dim + j;
                float w = weights[s];
                if constexpr (std::is_same_v<T, BF>) {
                    U4 v = *reinterpret_cast<const U4*>(src);
#pragma unroll
                    for (int a = 0; a < 4; ++a) {
                        acc[2 * a] += w * __builtin_bit_cast(float, v[a] << 16);
                        acc[2 * a + 1] += w * __builtin_bit_cast(float, v[a] & 0xffff0000u);
                    }
                } else {
                    using Vec = std::conditional_t<width == 4, F4, H8>;
                    Vec v = *reinterpret_cast<const Vec*>(src);
#pragma unroll
                    for (int a = 0; a < width; ++a)
                        acc[a] += w * float(v[a]);
                }
            }
            T* dst = y + r * dim + j;
            if constexpr (std::is_same_v<T, BF>) {
                U4 v;
#pragma unroll
                for (int a = 0; a < 4; ++a)
                    v[a] = BF(acc[2 * a]).data | (uint32_t(BF(acc[2 * a + 1]).data) << 16);
                *reinterpret_cast<U4*>(dst) = v;
            } else {
                using Vec = std::conditional_t<width == 4, F4, H8>;
                Vec v;
#pragma unroll
                for (int a = 0; a < width; ++a)
                    v[a] = T(acc[a]);
                *reinterpret_cast<Vec*>(dst) = v;
            }
        }
    }
}

template <class T>
__global__ void combineGrad(const T* dy, const T* x, const int* inv, const float* weights, T* dx,
                            float* dw, I slots, int k, I dim) {
    __shared__ float tmp[8];
    for (I s = blockIdx.x; s < slots; s += gridDim.x) {
        I base = I(inv[s]) * dim;
        float dot = 0;
        for (I j = threadIdx.x; j < dim; j += block) {
            float g = float(dy[(s / k) * dim + j]);
            dot += g * float(x[base + j]);
            dx[base + j] = T(weights[s] * g);
        }
        float sum = reduce(dot, tmp);
        if (!threadIdx.x)
            dw[s] = sum;
    }
}

template <class T>
__global__ void adam(T* p, const void* grad, int8_t* mq, float* ms, uint8_t* vq, float* vs,
                     float* master, int gt, I n, float lr, float b1, float b2, float eps,
                     float decay, float bc1, float bc2, float scale) {
    __shared__ float tmp[16];
    for (I b = blockIdx.x + I(blockIdx.y) * gridDim.x; b * block < n;
         b += I(gridDim.x) * gridDim.y) {
        I i = b * block + threadIdx.x;
        float m = 0, root = 0;
        if (i < n) {
            float g = gt == HIP_R_32F   ? static_cast<const float*>(grad)[i]
                      : gt == HIP_R_16F ? float(static_cast<const _Float16*>(grad)[i])
                                        : float(static_cast<const BF*>(grad)[i]);
            g *= scale;
            float prev = float(vq[i]) * vs[b];
            m = b1 * (float(mq[i]) * ms[b]) + (1.f - b1) * g;
            float v = b2 * (prev * prev) + (1.f - b2) * g * g;
            root = sqrtf(v);
            float w = master ? master[i] : float(p[i]);
            w = w * (1.f - lr * decay) - (lr / bc1) * m / (sqrtf(v / bc2) + eps);
            if (master)
                master[i] = w;
            p[i] = T(w);
        }
        float vmax = root;
        float mmax = fold<true, true>(fabsf(m), tmp, vmax);
        if (!threadIdx.x) {
            ms[b] = mmax / 127.f;
            vs[b] = vmax / 255.f;
        }
        if (i < n) {
            int q = mmax > 0 ? int(fabsf(m) / mmax * 127.f + .5f) : 0;
            mq[i] = int8_t(m < 0 ? -q : q);
            vq[i] = vmax > 0 ? uint8_t(root / vmax * 255.f + .5f) : 0;
        }
    }
}

// The descriptor path cannot address an entire tensor beyond the device's
// storage-buffer range. Keep those tensors and half-word subviews on the
// GPU using the HIP compiler's 64-bit buffer addresses.
template <class T>
__global__ void wideGemm(const T* a, const T* b, T* c, const int* offsets, I k, I n,
                         int mode, float alpha, float beta, int capacity) {
    __shared__ float x[16][16], y[16][16];
    int e = blockIdx.z, i = threadIdx.x / 16, j = threadIdx.x % 16;
    I begin = offsets[e], end = offsets[e + 1];
    if (offsets[0] || begin < 0 || end < begin || end > capacity)
        return;
    bool dw = mode == AURORA_MOE_BWD_W, fwd = mode == AURORA_MOE_FWD;
    I rows = dw ? n : end - begin, cols = fwd ? n : k;
    I depth = dw ? end - begin : fwd ? k : n;
    for (I row = I(blockIdx.y) * 16; row < rows; row += I(gridDim.y) * 16) {
        for (I col = I(blockIdx.x) * 16; col < cols; col += I(gridDim.x) * 16) {
            I r = row + i, s = col + j;
            float sum = 0;
            for (I p = 0; p < depth; p += 16) {
                I ai = dw ? (begin + p + j) * n + r : (begin + r) * depth + p + j;
                I bi = dw ? (begin + p + i) * k + s
                          : e * n * k + (fwd ? s * k + p + i : (p + i) * k + s);
                x[i][j] = r < rows && p + j < depth ? float(a[ai]) : 0.f;
                y[i][j] = s < cols && p + i < depth ? float(b[bi]) : 0.f;
                __syncthreads();
                for (int t = 0; t < 16; ++t)
                    sum += x[i][t] * y[t][j];
                __syncthreads();
            }
            if (r < rows && s < cols) {
                I out = ((dw ? e * n : begin) + r) * cols + s;
                float value = depth ? alpha * sum : 0.f;
                if (beta != 0.f)
                    value += beta * float(c[out]);
                c[out] = T(value);
            }
        }
    }
}

template <class T> static const void* typed(Kernel op) {
    switch (op) {
    case Router:
        return (const void*)route<T>;
    case RouterGrad:
        return (const void*)routeGrad<T>;
    case Gather:
        return (const void*)gather<T>;
    case Combine:
        return (const void*)combine<T>;
    case CombineGrad:
        return (const void*)combineGrad<T>;
    case WideGemm:
        return (const void*)wideGemm<T>;
    case Adam:
        return (const void*)adam<T>;
    default:
        return nullptr;
    }
}
const void* kernel(Kernel op, hipDataType dtype) {
    if (op == Count)
        return (const void*)countSlots;
    if (op == Sort)
        return (const void*)sortSlots;
    if (dtype == HIP_R_32F)
        return typed<float>(op);
    if (dtype == HIP_R_16F)
        return typed<_Float16>(op);
    return typed<BF>(op);
}
} // namespace aurora::moe
