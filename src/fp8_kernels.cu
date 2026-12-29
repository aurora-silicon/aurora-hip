// SPDX-License-Identifier: MIT
// OCP E4M3FN storage kernels. All tensor offsets, including grid strides,
// are 64-bit. Only the dense operands and the FP32 accumulator enter GEMM.
#define AURORA_FP8_INTERNAL
#include <aurora/fp8.h>
#include <cmath>
#include <hip/hip_bfloat16.h>

namespace aurora::fp8 {
using I = int64_t;
using BF = hip_bfloat16;
using F16 = _Float16;
using U4 = uint32_t __attribute__((vector_size(16), aligned(16), may_alias));
using F4 = float __attribute__((vector_size(16), aligned(16), may_alias));
using H8 = F16 __attribute__((vector_size(16), aligned(16), may_alias));

__device__ inline float decode(unsigned byte) {
    unsigned mag = byte & 127;
    // Exponent zero has a fixed quantum of 2^-9. Exponent 15 is normal
    // except for the last mantissa, which denotes a signed quiet NaN.
    unsigned bits = (mag + (120u << 3)) << 20;
    if (mag < 8)
        bits = __builtin_bit_cast(unsigned, float(mag) * 0x1p-9f);
    if (mag == 127)
        bits = 0x7fc00000u;
    return __builtin_bit_cast(float, bits | ((byte & 128u) << 24));
}

// Vulkan division can differ by a few ULPs. Even a one-bit error in
// amax/448 can move a scaled FP16 value across an E4M3 rounding boundary.
// Divide the FP32 significand by 7 and adjust the exponent for 448 = 7*64.
__device__ inline float scaleFor(unsigned amax) {
    if (!amax)
        return 1.0f;
    unsigned e = amax >> 23;
    unsigned m = (amax & 0x7fffffu) | (e ? 0x800000u : 0u);
    unsigned shift = m >= 0xe00000u ? 2u : 3u;
    unsigned bits;
    if (e > 6 + shift) {
        // The divisor is odd, so there are no exact halfway cases here.
        bits = ((e - 7 - shift) << 23) + ((m << shift) + 3) / 7;
    } else {
        // Round in units of the least FP32 subnormal, keeping a nonzero scale.
        unsigned n = m << (e ? e - 1 : 0);
        bits = (n + 223 + ((n / 448) & 1)) / 448;
        if (!bits)
            bits = 1;
    }
    return __builtin_bit_cast(float, bits);
}

// Express a nonzero magnitude as a normalized 24-bit significand and a
// biased exponent, including FP32 subnormals.
__device__ inline unsigned significand(unsigned bits, int& exp) {
    exp = int(bits >> 23);
    if (exp)
        return (bits & 0x7fffffu) | 0x800000u;
    int shift = __builtin_clz(bits) - 8;
    exp = 1 - shift;
    return bits << shift;
}

// An FP32 load followed by masking off its sign can turn into a shader
// FAbs and flush small operands to zero. Keep storage bits in integer form.
template <class T> __device__ inline unsigned inputBits(const T* p) {
    if constexpr (std::is_same_v<T, float>) {
        using Word = unsigned __attribute__((may_alias));
        return *reinterpret_cast<const Word*>(p);
    } else if constexpr (std::is_same_v<T, BF>) {
        return unsigned(p->data) << 16;
    } else {
        return __builtin_bit_cast(unsigned, float(*p));
    }
}

__device__ inline uint8_t encode(unsigned raw, float scale) {
    unsigned sign = (raw >> 24) & 128u;
    unsigned mag = raw & 0x7fffffffu;
    if (mag >= 0x7f800000u)
        return uint8_t(sign | (mag == 0x7f800000u ? 126u : 127u));
    if (!mag)
        return uint8_t(sign);

    // Round the exact quotient once. In the target binade it is at most
    // 16 quanta, so the numerator and doubled remainder both fit in 32 bits.
    int xExp, scaleExp;
    unsigned x = significand(mag, xExp);
    unsigned s = significand(__builtin_bit_cast(unsigned, scale), scaleExp);
    int diff = xExp - scaleExp;
    int exp = diff - int(x < s);
    if (exp < -10)
        return uint8_t(sign);
    if (exp > 8)
        return uint8_t(sign | 126u);
    if (exp < -6)
        exp = -6; // Subnormal quantum = 2^-9.
    int shift = diff - exp + 3;
    if (shift < 0)
        s <<= 1;
    else
        x <<= shift;
    unsigned q = x / s;
    unsigned twice = 2 * (x - q * s);
    q += twice > s || (twice == s && (q & 1));
    unsigned code = unsigned(exp + 6) * 8 + q;
    return uint8_t(sign | (code > 126 ? 126 : code));
}

// Each wave owns a scale, with no shared reduction or cross-row padding.
// A full 128-element group takes four coalesced reads per lane per pass.
template <class T>
__global__ void quantizeKernel(const T* src, uint8_t* dst, float* scales, I rows, I cols, I groups,
                               int blockSize) {
    constexpr I waves = kBlock / 32;
    const unsigned lane = threadIdx.x & 31;
    for (I first = I(blockIdx.x) * waves; first < rows * groups; first += I(gridDim.x) * waves) {
        I g = first + (threadIdx.x >> 5);
        I row = g / groups;
        I start = (g - row * groups) * blockSize;
        I length = blockSize && cols - start > 128 ? 128 : cols - start;
        I base = row * cols + start;
        unsigned amax = 0;
        if (row < rows) {
            for (I j = lane; j < length; j += 32) {
                unsigned v = inputBits(src + base + j) & 0x7fffffffu;
                if (v < 0x7f800000u && v > amax)
                    amax = v;
            }
        }
#pragma unroll
        for (int offset = 16; offset; offset >>= 1) {
            unsigned other = __shfl_xor(amax, offset, 32);
            amax = amax > other ? amax : other;
        }
        if (row < rows) {
            float scale = scaleFor(amax);
            if (!lane)
                scales[g] = scale;
            for (I j = lane; j < length; j += 32)
                dst[base + j] = encode(inputBits(src + base + j), scale);
        }
    }
}

template <class T> __device__ inline void store8(T* dst, const float (&v)[8]) {
    if constexpr (std::is_same_v<T, float>) {
        *reinterpret_cast<F4*>(dst) = F4{v[0], v[1], v[2], v[3]};
        *reinterpret_cast<F4*>(dst + 4) = F4{v[4], v[5], v[6], v[7]};
    } else if constexpr (std::is_same_v<T, F16>) {
        *reinterpret_cast<H8*>(dst) = H8{F16(v[0]), F16(v[1]), F16(v[2]), F16(v[3]),
                                         F16(v[4]), F16(v[5]), F16(v[6]), F16(v[7])};
    } else {
        U4 packed;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            packed[j] = unsigned(BF(v[2 * j]).data) | (unsigned(BF(v[2 * j + 1]).data) << 16);
        *reinterpret_cast<U4*>(dst) = packed;
    }
}

// A 16-byte load always stays inside a scale group when the row width
// is a multiple of 16. Irregular rows and unaligned views use scalar I/O.
template <class T>
__global__ void dequantizeKernel(const uint8_t* src, const float* scales, T* dst, I count, I cols,
                                 I groups, int blockSize, int vectorized) {
    __shared__ float lut[256];
    lut[threadIdx.x] = decode(threadIdx.x);
    __syncthreads();
    const I gid = I(blockIdx.x) * kBlock + threadIdx.x;
    const I stride = I(gridDim.x) * kBlock;
    if (vectorized) {
        for (I i = gid; i < (count >> 4); i += stride) {
            const I base = i << 4;
            // The common block-aligned case needs just a shift.
            I group = base >> 7;
            if (!blockSize || (cols & 127)) {
                I row = base / cols;
                group = row * groups + (blockSize ? ((base - row * cols) >> 7) : 0);
            }
            float scale = scales[group];
            U4 codes = reinterpret_cast<const U4*>(src)[i];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    v[j] = lut[(codes[half * 2 + j / 4] >> (8 * (j % 4))) & 255] * scale;
                store8(dst + base + half * 8, v);
            }
        }
    } else {
        for (I i = gid; i < count; i += stride) {
            I row = i / cols;
            I g = row * groups + (blockSize ? ((i - row * cols) >> 7) : 0);
            dst[i] = T(lut[src[i]] * scales[g]);
        }
    }
}

template <class T> __global__ void addBiasKernel(T* y, const T* bias, I tokens, I cols) {
    for (I t = blockIdx.x; t < tokens; t += gridDim.x)
        for (I j = threadIdx.x; j < cols; j += kBlock)
            y[t * cols + j] = T(float(y[t * cols + j]) + float(bias[j]));
}

// One wave per weight row. All tokens share the decoded weight in registers.
template <class T>
__global__ void gemvForwardKernel(const T* x, const uint8_t* w, const float* scales, const T* bias,
                                  T* y, I tokens, I rows, I cols, I groups) {
    constexpr I waves = kBlock / 32;
    const unsigned lane = threadIdx.x & 31;
    __shared__ float lut[256];
    lut[threadIdx.x] = decode(threadIdx.x);
    __syncthreads();
    for (I first = I(blockIdx.x) * waves; first < rows; first += I(gridDim.x) * waves) {
        I o = first + (threadIdx.x >> 5);
        float sum[8] = {};
        if (o < rows) {
            for (I k = lane; k < cols; k += 32) {
                float weight =
                    lut[w[o * cols + k]] * scales[o * groups + (groups == 1 ? 0 : k >> 7)];
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    if (t < tokens)
                        sum[t] = fmaf(weight, float(x[t * cols + k]), sum[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < tokens) {
#pragma unroll
                for (int offset = 16; offset; offset >>= 1)
                    sum[t] += __shfl_xor(sum[t], offset, 32);
                if (o < rows && !lane)
                    y[t * rows + o] = T(sum[t] + (bias ? float(bias[o]) : 0.0f));
            }
        }
    }
}

// Adjacent lanes consume adjacent columns. Broadcast each 32-row dY tile
// across the workgroup and accumulate all eight token sums in FP32.
template <class T>
__global__ void gemvBackwardKernel(const T* dy, const uint8_t* w, const float* scales, T* dx,
                                   I tokens, I rows, I cols, I groups) {
    __shared__ float lut[256];
    __shared__ float tile[8][32];
    lut[threadIdx.x] = decode(threadIdx.x);
    const unsigned token = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31;
    for (I first = I(blockIdx.x) * kBlock; first < cols; first += I(gridDim.x) * kBlock) {
        I k = first + threadIdx.x;
        float sum[8] = {};
        for (I base = 0; base < rows; base += 32) {
            if (token < tokens && base + lane < rows)
                tile[token][lane] = float(dy[token * rows + base + lane]);
            __syncthreads();
            if (k < cols) {
                for (int j = 0; j < 32 && base + j < rows; ++j) {
                    I o = base + j;
                    float weight =
                        lut[w[o * cols + k]] * scales[o * groups + (groups == 1 ? 0 : k >> 7)];
#pragma unroll
                    for (int t = 0; t < 8; ++t)
                        if (t < tokens)
                            sum[t] = fmaf(weight, tile[t][j], sum[t]);
                }
            }
            __syncthreads();
        }
        if (k < cols) {
#pragma unroll
            for (int t = 0; t < 8; ++t)
                if (t < tokens)
                    dx[t * cols + k] = T(sum[t]);
        }
    }
}

template <class T> static const void* typedKernel(Kernel k) {
    switch (k) {
    case Quantize:
        return (const void*)quantizeKernel<T>;
    case Dequantize:
        return (const void*)dequantizeKernel<T>;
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
} // namespace aurora::fp8
