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

__device__ inline I first() { return I(blockIdx.x) * block + threadIdx.x; }
__device__ inline I step() { return I(gridDim.x) * block; }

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
    float origin = smooth ? float(x[base]) : 0.f;
    if (!isfinite(origin))
        origin = 0.f;
    float m = -__builtin_inff(), s = 0, a = 0;
    for (I j = threadIdx.x; j < n; j += block) {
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
                             float smooth, float scale) {
    __shared__ float scratch[8];
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I y = target[r], base = r * n;
        if (y == ignore || y < 0 || y >= n) {
            if (!threadIdx.x)
                loss[r] = y == ignore ? 0.f : __builtin_nanf("");
            if (dx)
                for (I j = threadIdx.x; j < n; j += block)
                    dx[base + j] = T(0.f);
            continue;
        }
        float m, s, meanGap;
        online(x, base, n, 1, scratch, m, s, meanGap, smooth != 0);
        // The same lane owns the target logit in both passes, including
        // when the gradient replaces the input in place.
        if (threadIdx.x == (y % block)) {
            float gap = m - float(x[base + y]);
            loss[r] = logf(s) + (smooth == 0 ? gap : (1.f - smooth) * gap + smooth * meanGap);
        }
        if (dx) {
            float inv = 1.f / s, uniform = smooth / float(n);
            for (I j = threadIdx.x; j < n; j += block) {
                float p = expf(float(x[base + j]) - m) * inv;
                dx[base + j] = T(scale * (p - uniform - (j == y ? 1.f - smooth : 0.f)));
            }
        }
    }
}

template <class T>
__global__ void norm(const T* x, const T* w, const T* b, T* out, float* mean, float* rstd, I rows,
                     I n, float eps) {
    __shared__ float scratch[8];
    for (I r = blockIdx.x; r < rows; r += gridDim.x) {
        I base = r * n;
        float mu = 0;
        if (mean) {
            float origin = float(x[base]), s = 0;
            for (I j = threadIdx.x; j < n; j += block)
                s += float(x[base + j]) - origin;
            mu = origin + fold(s, scratch) / float(n);
        }
        float ss = 0;
        for (I j = threadIdx.x; j < n; j += block) {
            float z = float(x[base + j]) - mu;
            ss += z * z;
        }
        float inv = rsqrtf(fold(ss, scratch) / float(n) + eps);
        if (!threadIdx.x) {
            rstd[r] = inv;
            if (mean)
                mean[r] = mu;
        }
        for (I j = threadIdx.x; j < n; j += block) {
            float z = (float(x[base + j]) - mu) * inv;
            out[base + j] = T(z * (w ? float(w[j]) : 1.f) + (b ? float(b[j]) : 0.f));
        }
    }
}

template <class T>
__global__ void normGrad(const T* dy, const T* x, const T* w, const float* mean, const float* rstd,
                         T* dx, float* dw, float* db, I rows, I n) {
    __shared__ float scratch[8];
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

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

template <class T>
__global__ void activation(const T* x, const T* up, const T* dy, T* out, T* dup, I n, int kind) {
    for (I i = first(); i < n; i += step()) {
        float z = float(x[i]), g = dy ? float(dy[i]) : 1.f;
        float y, d;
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
        float u = up ? float(up[i]) : 1.f;
        if (dup)
            dup[i] = T(g * y);
        out[i] = T(u * (dy ? g * d : y));
    }
}

template <class T>
__global__ void rope(const T* x, const T* cs, const T* sn, T* y, I n, I heads, I seq, I dim,
                     I pairs, int interleaved, int bshd, float sign) {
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

__device__ inline float readFloat(const void* p, int type, I i) {
    if (type == HIP_R_32F)
        return static_cast<const float*>(p)[i];
    if (type == HIP_R_16F)
        return float(static_cast<const F16*>(p)[i]);
    return float(static_cast<const BF*>(p)[i]);
}

template <class T>
__global__ void adam(T* p, const void* g, float* m, float* v, float* master, int gt, I n, float lr,
                     float b1, float b2, float eps, float wd, float bc1, float bc2, float scale) {
    for (I i = first(); i < n; i += step()) {
        float z = readFloat(g, gt, i) * scale;
        float a = b1 * m[i] + (1.f - b1) * z;
        float b = b2 * v[i] + (1.f - b2) * z * z;
        float w = master ? master[i] : float(p[i]);
        w = w * (1.f - lr * wd) - lr * (a / bc1) / (sqrtf(b / bc2) + eps);
        m[i] = a;
        v[i] = b;
        if (master)
            master[i] = w;
        p[i] = T(w);
    }
}

template <class T> __global__ void normSq(const T* x, I n, float* total) {
    __shared__ float scratch[8];
    float ss = 0;
    for (I i = first(); i < n; i += step()) {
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
    for (I i = first(); i < n; i += step())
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
    case Activation:
        return (const void*)activation<T>;
    case Rope:
        return (const void*)rope<T>;
    case Embed:
        return (const void*)embed<T>;
    case Adam:
        return (const void*)adam<T>;
    case NormSq:
        return (const void*)normSq<T>;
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
    if (k == Convert)
        return (const void*)convert;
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
