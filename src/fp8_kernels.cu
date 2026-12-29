// SPDX-License-Identifier: MIT
// OCP E4M3FN and E5M2 storage, reblocking and tiled GEMM fallback.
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

template <bool E5 = false> __device__ inline float decode(unsigned byte) {
    unsigned mag = byte & 127;
    if constexpr (E5) {
        // Rebase directly to FP32 so FP16 denormal handling cannot flush
        // the three smallest E5M2 magnitudes in the portable path.
        unsigned bits = (mag + (112u << 2)) << 21;
        if (mag < 4)
            bits = __builtin_bit_cast(unsigned, float(mag) * 0x1p-16f);
        if (mag >= 124)
            bits = mag == 124 ? 0x7f800000u : 0x7fc00000u;
        return __builtin_bit_cast(float, bits | ((byte & 128u) << 24));
    }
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
template <bool E5 = false> __device__ inline float scaleFor(unsigned amax) {
    // 57344 = 448 * 128. Only the subnormal branch needs a wider numerator.
    constexpr unsigned power = E5 ? 13 : 6;
    if (!amax)
        return 1.0f;
    unsigned e = amax >> 23;
    unsigned m = (amax & 0x7fffffu) | (e ? 0x800000u : 0u);
    unsigned shift = m >= 0xe00000u ? 2u : 3u;
    unsigned bits;
    if (e > power + shift) {
        // The divisor is odd, so there are no exact halfway cases here.
        bits = ((e - power - 1 - shift) << 23) + ((m << shift) + 3) / 7;
    } else {
        // Round in units of the least FP32 subnormal, keeping a nonzero scale.
        using UInt = std::conditional_t<E5, uint64_t, unsigned>;
        UInt n = UInt(m) << (e ? e - 1 : 0);
        constexpr unsigned divisor = 7u << power;
        bits = (n + divisor / 2 - 1 + ((n / divisor) & 1)) / divisor;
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

template <bool E5 = false> __device__ inline uint8_t encode(unsigned raw, float scale) {
    constexpr int minExp = E5 ? -14 : -6, mant = E5 ? 2 : 3;
    constexpr unsigned maxCode = E5 ? 123 : 126;
    unsigned sign = (raw >> 24) & 128u;
    unsigned mag = raw & 0x7fffffffu;
    if (mag >= 0x7f800000u)
        return uint8_t(sign | (mag == 0x7f800000u ? (E5 ? 124u : 126u) : 127u));
    if (!mag)
        return uint8_t(sign);

    // Round the exact quotient once. In the target binade it is at most
    // 16 quanta, so the numerator and doubled remainder both fit in 32 bits.
    int xExp, scaleExp;
    unsigned x = significand(mag, xExp);
    unsigned s = significand(__builtin_bit_cast(unsigned, scale), scaleExp);
    int diff = xExp - scaleExp;
    int exp = diff - int(x < s);
    if (exp < minExp - mant - 1)
        return uint8_t(sign);
    if (exp > (E5 ? 15 : 8))
        return uint8_t(sign | maxCode);
    if (exp < minExp)
        exp = minExp;
    int shift = diff - exp + mant;
    if (shift < 0)
        s <<= 1;
    else
        x <<= shift;
    unsigned q = x / s;
    unsigned twice = 2 * (x - q * s);
    q += twice > s || (twice == s && (q & 1));
    unsigned code = (unsigned(exp - minExp) << mant) + q;
    return uint8_t(sign | (code > maxCode ? maxCode : code));
}

// Each wave owns a scale, with no shared reduction or cross-row padding.
// A full 128-element group takes four coalesced reads per lane per pass.
template <class T, bool E5 = false>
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
            float scale = scaleFor<E5>(amax);
            if (!lane)
                scales[g] = scale;
            for (I j = lane; j < length; j += 32)
                dst[base + j] = encode<E5>(inputBits(src + base + j), scale);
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
template <class T, bool E5 = false>
__global__ void dequantizeKernel(const uint8_t* src, const float* scales, T* dst, I count, I cols,
                                 I groups, int blockSize, int vectorized) {
    __shared__ float lut[256];
    lut[threadIdx.x] = decode<E5>(threadIdx.x);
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

// One workgroup dequantizes two 16x16 tiles at a time. Factor the scales
// out of each partial dot just as in the hardware path, including K tails.
template <class T>
__global__ void blockKernel(const uint8_t* a, const float* sa, const uint8_t* b, const float* sb,
                            const T* bias, T* c, int af, int bf, int ta, int tb, I m, I n, I k,
                            int bs) {
    __shared__ float x[16][16], y[16][16];
    const int r = threadIdx.x / 16, t = threadIdx.x % 16;
    const I tilesN = (n + 15) / 16;
    const I groups = bs == 128 ? (k + 127) / 128 : 1;
    for (I tile = blockIdx.x; tile < ((m + 15) / 16) * tilesN; tile += gridDim.x) {
        I row = tile / tilesN * 16 + r, col = tile % tilesN * 16 + t;
        float sum = 0;
        for (I g = 0; g < groups; ++g) {
            I end = bs == 128 && (g + 1) * 128 < k ? (g + 1) * 128 : k;
            float part = 0;
            for (I p = g * 128; p < end; p += 16) {
                float av = 0, bv = 0;
                if (row < m && p + t < end) {
                    unsigned u = a[ta ? (p + t) * m + row : row * k + p + t];
                    av = af ? decode<true>(u) : decode(u);
                }
                if (col < n && p + r < end) {
                    unsigned u = b[tb ? col * k + p + r : (p + r) * n + col];
                    bv = bf ? decode<true>(u) : decode(u);
                }
                x[r][t] = av;
                y[r][t] = bv;
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    part = fmaf(x[r][j], y[j][t], part);
                __syncthreads();
            }
            if (row < m && col < n)
                sum +=
                    part * (sa[bs < 0 ? 0 : row * groups + g] * sb[bs < 0 ? 0 : col * groups + g]);
        }
        if (row < m && col < n)
            c[row * n + col] = T(sum + (bias ? float(bias[col]) : 0.0f));
    }
}

// Backward uses W[K,N] without a transpose. Its existing scales are
// [K,N/128], so a column has 128 different factors inside one dot block.
// Requantize one column strip along K instead of applying a wrong scalar
// to the whole dot. Eight waves share the maximum for each of 32 columns.
__global__ void reblockKernel(const uint8_t* w, const float* scales, uint8_t* dst, float* out, I k,
                              I n, I width) {
    __shared__ unsigned maxima[8][32];
    unsigned lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    I groups = (k + 127) / 128;
    for (I tile = blockIdx.x; tile < groups * (width / 32); tile += gridDim.x) {
        I col = (tile % (width / 32)) * 32 + lane, g = tile / (width / 32);
        unsigned mag = 0;
        unsigned values[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            I row = g * 128 + i * 8 + wave;
            float v =
                row < k ? decode(w[row * n + col]) * scales[row * (n / 128) + col / 128] : 0.0f;
            values[i] = __builtin_bit_cast(unsigned, v);
            unsigned u = values[i] & 0x7fffffffu;
            if (u < 0x7f800000u && u > mag)
                mag = u;
        }
        maxima[wave][lane] = mag;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (maxima[j][lane] > mag)
                mag = maxima[j][lane];
        __syncthreads();
        float scale = scaleFor(mag);
        if (!wave)
            out[col * groups + g] = scale;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            I row = g * 128 + i * 8 + wave;
            if (row < k)
                dst[row * width + col] = encode(values[i], scale);
        }
    }
}

template <class T> static const void* typedKernel(Kernel k) {
    switch (k) {
    case Quantize:
        return (const void*)quantizeKernel<T>;
    case Dequantize:
        return (const void*)dequantizeKernel<T>;
    case Quantize5:
        return (const void*)quantizeKernel<T, true>;
    case Dequantize5:
        return (const void*)dequantizeKernel<T, true>;
    case BlockGemm:
        return (const void*)blockKernel<T>;
    case Reblock:
        return (const void*)reblockKernel;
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
