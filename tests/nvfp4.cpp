// SPDX-License-Identifier: MIT
// Bit-exact CPU reference parity tests for NVFP4 block-16 quantization,
// dequantization, 256-point orthonormal Walsh-Hadamard hardened NVFP4, and
// linear GEMM (`auroraNvfp4*`, `auroraLinearNvfp4Forward`).
#include <aurora/nvfp4.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

#define CHECK(call)                                                                                \
    do {                                                                                           \
        auto rc = (call);                                                                          \
        if (rc != hipSuccess) {                                                                    \
            std::fprintf(stderr, "%s failed (%d): %s\n", #call, int(rc), hipGetErrorString(rc));   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define EXPECT_ERR(call, expected)                                                                 \
    do {                                                                                           \
        auto rc = (call);                                                                          \
        if (rc != (expected)) {                                                                    \
            std::fprintf(stderr, "%s returned %d, expected %d\n", #call, int(rc), int(expected));  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

constexpr uint8_t kNvfp4NanScale = 0x7Fu;

uint32_t f32Bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float bitsToF32(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

uint16_t f32ToBf16(float x) {
    uint32_t u = f32Bits(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16u) | 0x0040u);
    u += 0x7fffu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

float bf16ToF32(uint16_t h) {
    return bitsToF32(uint32_t(h) << 16u);
}

std::vector<uint8_t> packDtype(const std::vector<float>& src, hipDataType dtype) {
    std::vector<uint8_t> out;
    if (dtype == HIP_R_32F) {
        out.resize(src.size() * 4u);
        std::memcpy(out.data(), src.data(), out.size());
    } else if (dtype == HIP_R_16F) {
        out.resize(src.size() * 2u);
        auto* dst = reinterpret_cast<__half*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2half_rn(src[i]);
    } else {
        out.resize(src.size() * 2u);
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) dst[i] = f32ToBf16(src[i]);
    }
    return out;
}

std::vector<float> unpackDtype(const std::vector<uint8_t>& raw, hipDataType dtype) {
    std::vector<float> out;
    if (dtype == HIP_R_32F) {
        out.resize(raw.size() / 4u);
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (dtype == HIP_R_16F) {
        out.resize(raw.size() / 2u);
        const auto* src = reinterpret_cast<const __half*>(raw.data());
        for (size_t i = 0; i < out.size(); ++i) out[i] = __half2float(src[i]);
    } else {
        out.resize(raw.size() / 2u);
        const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < out.size(); ++i) out[i] = bf16ToF32(src[i]);
    }
    return out;
}

std::vector<float> roundtripDtype(const std::vector<float>& src, hipDataType dtype) {
    return unpackDtype(packDtype(src, dtype), dtype);
}

const char* dtypeName(hipDataType dt) {
    return dt == HIP_R_32F ? "fp32" : dt == HIP_R_16F ? "fp16" : "bf16";
}

struct DevBuf {
    void* ptr{};
    size_t bytes{};
    explicit DevBuf(size_t b) : bytes(std::max<size_t>(b, 16u)) { CHECK(hipMalloc(&ptr, bytes)); }
    ~DevBuf() {
        if (ptr) CHECK(hipFree(ptr));
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const void* src, size_t n) {
        if (n) CHECK(hipMemcpy(ptr, src, n, hipMemcpyHostToDevice));
    }
    void download(void* dst, size_t n) const {
        if (n) CHECK(hipMemcpy(dst, ptr, n, hipMemcpyDeviceToHost));
    }
};

// Exact CPU reference matching aurora-lily's `nvfp4_common.glsl`.
float refNvfp4Scale(float amax) {
    float y = std::clamp(amax * (1.0f / 6.0f), 0.001953125f, 448.0f);
    uint32_t exponent = std::max(f32Bits(y) >> 23u, 121u) - 3u;
    float quantum = bitsToF32(exponent << 23u);
    float inverse = bitsToF32((254u - exponent) << 23u);
    return std::rint(y * inverse) * quantum;
}

uint8_t refNvfp4ScaleByte(float scale) {
    uint32_t u = f32Bits(scale);
    if (u < (121u << 23u)) {
        return uint8_t(std::rint(scale * 512.0f));
    }
    uint32_t e = (u >> 23u) - 120u;
    uint32_t m = (u >> 20u) & 7u;
    return uint8_t((e << 3u) | m);
}

uint32_t refNvfp4Code(float v, float scale) {
    uint32_t bits = f32Bits(v);
    float mag = std::fabs(v);
    uint32_t code = 0u;
    code += uint32_t(mag >  0.25f * scale);
    code += uint32_t(mag >= 0.75f * scale);
    code += uint32_t(mag >  1.25f * scale);
    code += uint32_t(mag >= 1.75f * scale);
    code += uint32_t(mag >  2.50f * scale);
    code += uint32_t(mag >= 3.50f * scale);
    code += uint32_t(mag >  5.00f * scale);
    return (code != 0u && (bits & 0x80000000u) != 0u) ? (code | 8u) : code;
}

float refE4m3ToF32(uint8_t byte) {
    uint32_t b = byte & 0x7Fu;
    if (b == kNvfp4NanScale) return bitsToF32(0x7FC00000u);
    uint32_t e = b >> 3u;
    uint32_t m = b & 7u;
    if (e == 0u) return float(m) * 0.001953125f;
    return bitsToF32(((e + 120u) << 23u) | (m << 20u));
}

float refDecodeCode(uint32_t c, float scale) {
    uint32_t m = c & 7u;
    uint32_t bits = (m == 0u) ? 0u
        : (m == 1u) ? 0x3F000000u
        : ((((m >> 1u) + 126u) << 23u) | ((m & 1u) << 22u));
    bits |= (c & 8u) << 28u;
    return bitsToF32(bits) * scale;
}

void refFwht256(float* x) {
    for (size_t step = 1; step < 256; step <<= 1) {
        for (size_t i = 0; i < 256; i += step << 1) {
            for (size_t j = 0; j < step; ++j) {
                float a = x[i + j];
                float b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    for (size_t i = 0; i < 256; ++i) x[i] *= 0.0625f;
}

void refQuantize(const std::vector<float>& src, int64_t rows, int64_t cols,
                 std::vector<uint32_t>& packed, std::vector<uint8_t>& scales) {
    const int64_t totalBlocks = rows * (cols / 16);
    const int64_t totalWords = rows * (cols / 8);
    packed.assign(size_t(totalWords), 0u);
    scales.assign(size_t(totalBlocks), 0u);
    for (int64_t b = 0; b < totalBlocks; ++b) {
        float amax = 0.0f;
        bool nf = false;
        for (int64_t i = 0; i < 16; ++i) {
            float v = src[size_t(b * 16 + i)];
            if (!std::isfinite(v)) {
                nf = true;
            } else {
                amax = std::max(amax, std::fabs(v));
            }
        }
        if (nf) {
            scales[size_t(b)] = kNvfp4NanScale;
            continue;
        }
        float sc = refNvfp4Scale(amax);
        scales[size_t(b)] = refNvfp4ScaleByte(sc);
        for (int64_t i = 0; i < 16; ++i) {
            uint32_t c = refNvfp4Code(src[size_t(b * 16 + i)], sc);
            packed[size_t(b * 2 + i / 8)] |= (c << uint32_t((i % 8) * 4));
        }
    }
}

std::vector<float> refDequantize(const std::vector<uint32_t>& packed,
                                 const std::vector<uint8_t>& scales,
                                 int64_t rows, int64_t cols) {
    const int64_t total = rows * cols;
    std::vector<float> out(size_t(total), 0.0f);
    for (int64_t i = 0; i < total; ++i) {
        uint8_t sb = scales[size_t(i / 16)];
        if ((sb & 0x7Fu) == kNvfp4NanScale) {
            out[size_t(i)] = std::numeric_limits<float>::quiet_NaN();
        } else {
            uint32_t word = packed[size_t(i / 8)];
            uint32_t code = (word >> uint32_t((i % 8) * 4)) & 0xFu;
            out[size_t(i)] = refDecodeCode(code, refE4m3ToF32(sb));
        }
    }
    return out;
}

void refWhtQuantize(const std::vector<float>& src, int64_t rows, int64_t cols,
                    std::vector<uint32_t>& packed, std::vector<uint8_t>& scales) {
    std::vector<float> tmp = src;
    const int64_t totalSegs = rows * (cols / 256);
    for (int64_t s = 0; s < totalSegs; ++s) {
        bool anyNf = false;
        for (int64_t i = 0; i < 256; ++i) {
            if (!std::isfinite(tmp[size_t(s * 256 + i)])) anyNf = true;
        }
        if (anyNf) {
            for (int64_t i = 0; i < 256; ++i) {
                tmp[size_t(s * 256 + i)] = std::numeric_limits<float>::quiet_NaN();
            }
        } else {
            refFwht256(tmp.data() + s * 256);
        }
    }
    refQuantize(tmp, rows, cols, packed, scales);
}

std::vector<float> refWhtDequantize(const std::vector<uint32_t>& packed,
                                    const std::vector<uint8_t>& scales,
                                    int64_t rows, int64_t cols) {
    std::vector<float> out = refDequantize(packed, scales, rows, cols);
    const int64_t totalSegs = rows * (cols / 256);
    for (int64_t s = 0; s < totalSegs; ++s) refFwht256(out.data() + s * 256);
    return out;
}

void testEdgeCases(hipDataType dtype) {
    // 10 blocks x 16 = 160 elements covering every edge case:
    //  0: all +0.0 and -0.0 (canonical +0, min subnormal scale 0x01)
    //  1: subnormal scale (< 2^-6)
    //  2: exact E2M1 positive midpoints at scale=1.0 (amax=6.0)
    //  3: exact E2M1 negative midpoints at scale=1.0 (amax=6.0)
    //  4: saturation (> 6 * 448)
    //  5: +Inf sentinel -> 0x7F and zero codes
    //  6: -Inf sentinel -> 0x7F and zero codes
    //  7: qNaN sentinel -> 0x7F and zero codes
    //  8: sNaN sentinel -> 0x7F and zero codes
    //  9: normal mixed values
    std::vector<float> src(160, 0.0f);
    // Block 0: +0 and -0
    for (int i = 0; i < 16; ++i) src[i] = (i & 1) ? -0.0f : 0.0f;
    // Block 1: subnormal E4M3 scale (amax = 6 * 3 * 2^-9 = 0.03515625)
    for (int i = 0; i < 16; ++i) src[16 + i] = float(i - 8) * (0.03515625f / 8.0f);
    // Block 2: positive exact midpoints at scale = 1.0 (amax = 6.0)
    const float posMid[16] = {
        0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f,
        2.0f, 2.50f, 3.0f, 3.50f, 4.0f, 5.00f, 6.0f, 0.25f
    };
    for (int i = 0; i < 16; ++i) src[32 + i] = posMid[i];
    // Block 3: negative exact midpoints at scale = 1.0 (amax = 6.0)
    for (int i = 0; i < 16; ++i) src[48 + i] = -posMid[i];
    // Block 4: saturation (> 6 * 448 = 2688)
    for (int i = 0; i < 16; ++i) src[64 + i] = (i & 1) ? -5000.0f : 5000.0f;
    // Blocks 5..8: non-finite sentinels
    src[80 + 3] = std::numeric_limits<float>::infinity();
    src[96 + 7] = -std::numeric_limits<float>::infinity();
    src[112 + 0] = std::numeric_limits<float>::quiet_NaN();
    src[128 + 15] = std::numeric_limits<float>::signaling_NaN();
    // Block 9: mixed
    for (int i = 0; i < 16; ++i) src[144 + i] = (float(i) - 7.5f) * 0.37f;

    const auto srcRt = roundtripDtype(src, dtype);
    const auto srcRaw = packDtype(src, dtype);

    std::vector<uint32_t> refP;
    std::vector<uint8_t> refS;
    refQuantize(srcRt, 1, 160, refP, refS);

    DevBuf dSrc(srcRaw.size()), dP(refP.size() * 4u), dS(refS.size()), dOut(srcRaw.size());
    std::vector<uint8_t> sentinel(dS.bytes, 0xA5u);
    dS.upload(sentinel.data(), sentinel.size());
    dSrc.upload(srcRaw.data(), srcRaw.size());

    CHECK(auroraNvfp4Quantize(dSrc.ptr, static_cast<uint32_t*>(dP.ptr),
                              static_cast<uint8_t*>(dS.ptr), dtype, 1, 160, nullptr));
    CHECK(auroraNvfp4Dequantize(static_cast<uint32_t*>(dP.ptr),
                                static_cast<uint8_t*>(dS.ptr), dOut.ptr, dtype, 1, 160, nullptr));
    CHECK(hipDeviceSynchronize());

    std::vector<uint32_t> gotP(refP.size());
    std::vector<uint8_t> gotS(refS.size());
    std::vector<uint8_t> gotOutRaw(srcRaw.size());
    dP.download(gotP.data(), gotP.size() * 4u);
    dS.download(gotS.data(), gotS.size());
    dOut.download(gotOutRaw.data(), gotOutRaw.size());

    if (gotS != refS) {
        for (size_t b = 0; b < refS.size(); ++b) {
            if (gotS[b] != refS[b]) {
                std::fprintf(stderr, "edge %s scale mismatch b=%zu got=0x%02x ref=0x%02x\n",
                             dtypeName(dtype), b, gotS[b], refS[b]);
            }
        }
        std::exit(1);
    }
    if (gotP != refP) {
        for (size_t w = 0; w < refP.size(); ++w) {
            if (gotP[w] != refP[w]) {
                std::fprintf(stderr, "edge %s packed mismatch w=%zu got=0x%08x ref=0x%08x\n",
                             dtypeName(dtype), w, gotP[w], refP[w]);
            }
        }
        std::exit(1);
    }
    // Check non-finite blocks decoded to NaN and finite blocks match bit-exactly (within dtype).
    const auto gotOut = unpackDtype(gotOutRaw, dtype);
    const auto refOut = roundtripDtype(refDequantize(refP, refS, 1, 160), dtype);
    for (size_t i = 0; i < 160; ++i) {
        if (std::isnan(refOut[i])) {
            if (!std::isnan(gotOut[i])) {
                std::fprintf(stderr, "edge %s expected NaN at i=%zu, got %g\n",
                             dtypeName(dtype), i, gotOut[i]);
                std::exit(1);
            }
        } else if (gotOut[i] != refOut[i]) {
            std::fprintf(stderr, "edge %s dequant mismatch i=%zu got=%g ref=%g\n",
                         dtypeName(dtype), i, gotOut[i], refOut[i]);
            std::exit(1);
        }
    }
    std::printf("PASS nvfp4 edge cases (%s)\n", dtypeName(dtype));
}

void testQuantDequantShapes(hipDataType dtype, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    const int64_t shapes[][2] = {
        {1, 16}, {3, 16}, {1, 48}, {2, 48}, {5, 64}, {4, 256}, {7, 512}
    };
    for (const auto& sh : shapes) {
        const int64_t rows = sh[0], cols = sh[1];
        std::vector<float> src(size_t(rows * cols));
        for (float& v : src) v = dist(rng);
        const auto srcRt = roundtripDtype(src, dtype);
        const auto srcRaw = packDtype(src, dtype);

        std::vector<uint32_t> refP;
        std::vector<uint8_t> refS;
        refQuantize(srcRt, rows, cols, refP, refS);

        // Allocate scales buffer with sentinel trailing bytes to verify partial word safety.
        const size_t scBytes = refS.size();
        DevBuf dSrc(srcRaw.size()), dP(refP.size() * 4u), dS(scBytes + 4u), dOut(srcRaw.size());
        std::vector<uint8_t> initS(dS.bytes, 0xCCu);
        dS.upload(initS.data(), initS.size());
        dSrc.upload(srcRaw.data(), srcRaw.size());

        CHECK(auroraNvfp4Quantize(dSrc.ptr, static_cast<uint32_t*>(dP.ptr),
                                  static_cast<uint8_t*>(dS.ptr), dtype, rows, cols, nullptr));
        CHECK(auroraNvfp4Dequantize(static_cast<uint32_t*>(dP.ptr),
                                    static_cast<uint8_t*>(dS.ptr), dOut.ptr, dtype, rows, cols,
                                    nullptr));
        CHECK(hipDeviceSynchronize());

        std::vector<uint32_t> gotP(refP.size());
        std::vector<uint8_t> gotS(scBytes + 4u);
        std::vector<uint8_t> gotOutRaw(srcRaw.size());
        dP.download(gotP.data(), gotP.size() * 4u);
        dS.download(gotS.data(), gotS.size());
        dOut.download(gotOutRaw.data(), gotOutRaw.size());

        for (size_t i = 0; i < scBytes; ++i) {
            if (gotS[i] != refS[i]) {
                std::fprintf(stderr, "quant %s [%lldx%lld] scale[%zu] got=0x%02x ref=0x%02x\n",
                             dtypeName(dtype), (long long)rows, (long long)cols, i,
                             gotS[i], refS[i]);
                std::exit(1);
            }
        }
        for (size_t i = scBytes; i < scBytes + 4u; ++i) {
            if (gotS[i] != 0xCCu) {
                std::fprintf(stderr, "quant %s [%lldx%lld] clobbered tail byte[%zu]=0x%02x\n",
                             dtypeName(dtype), (long long)rows, (long long)cols, i, gotS[i]);
                std::exit(1);
            }
        }
        if (gotP != refP) {
            std::fprintf(stderr, "quant %s [%lldx%lld] packed mismatch\n",
                         dtypeName(dtype), (long long)rows, (long long)cols);
            std::exit(1);
        }
        const auto gotOut = unpackDtype(gotOutRaw, dtype);
        const auto refOut = roundtripDtype(refDequantize(refP, refS, rows, cols), dtype);
        for (size_t i = 0; i < gotOut.size(); ++i) {
            if (gotOut[i] != refOut[i]) {
                std::fprintf(stderr, "dequant %s [%lldx%lld] i=%zu got=%g ref=%g\n",
                             dtypeName(dtype), (long long)rows, (long long)cols, i,
                             gotOut[i], refOut[i]);
                std::exit(1);
            }
        }
    }
    std::printf("PASS nvfp4 quant/dequant shapes (%s)\n", dtypeName(dtype));
}

void testWht(hipDataType dtype, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int64_t rows = 4, cols = 512;
    std::vector<float> src(size_t(rows * cols));
    for (float& v : src) v = dist(rng);
    // Inject a massive activation outlier above E4M3FN dynamic range (6 * 448 = 2688)
    // on segment 0: raw NVFP4 clips 4000 -> 2688 while 256-point orthonormal WHT
    // spreads the peak by 1/16 (~250) cleanly inside E4M3FN range.
    src[13] = 4000.0f;
    src[256 + 17] = -50.0f;
    src[2 * 256 + 200] = 50.0f;
    // Inject non-finite sentinel on segment (3, 1) to verify NaN propagation.
    src[3 * cols + 256 + 5] = std::numeric_limits<float>::infinity();

    const auto srcRt = roundtripDtype(src, dtype);
    const auto srcRaw = packDtype(src, dtype);

    std::vector<uint32_t> refP, rawP;
    std::vector<uint8_t> refS, rawS;
    refWhtQuantize(srcRt, rows, cols, refP, refS);
    refQuantize(srcRt, rows, cols, rawP, rawS);

    DevBuf dSrc(srcRaw.size()), dP(refP.size() * 4u), dS(refS.size()), dOut(srcRaw.size());
    dSrc.upload(srcRaw.data(), srcRaw.size());
    CHECK(auroraNvfp4WhtQuantize(dSrc.ptr, static_cast<uint32_t*>(dP.ptr),
                                 static_cast<uint8_t*>(dS.ptr), dtype, rows, cols, nullptr));
    CHECK(auroraNvfp4WhtDequantize(static_cast<uint32_t*>(dP.ptr),
                                   static_cast<uint8_t*>(dS.ptr), dOut.ptr, dtype, rows, cols,
                                   nullptr));
    CHECK(hipDeviceSynchronize());

    std::vector<uint32_t> gotP(refP.size());
    std::vector<uint8_t> gotS(refS.size());
    std::vector<uint8_t> gotOutRaw(srcRaw.size());
    dP.download(gotP.data(), gotP.size() * 4u);
    dS.download(gotS.data(), gotS.size());
    dOut.download(gotOutRaw.data(), gotOutRaw.size());

    const auto gotOut = unpackDtype(gotOutRaw, dtype);
    const auto refOut = roundtripDtype(refWhtDequantize(refP, refS, rows, cols), dtype);
    // Check NaN segment propagated everywhere in segment (3, 1).
    for (int64_t b = 0; b < 16; ++b) {
        if (gotS[size_t((3 * 2 + 1) * 16 + b)] != kNvfp4NanScale) {
            std::fprintf(stderr, "wht %s expected 0x7F in NaN segment block %lld\n",
                         dtypeName(dtype), (long long)b);
            std::exit(1);
        }
    }
    for (int64_t i = 0; i < 256; ++i) {
        if (!std::isnan(gotOut[size_t(3 * cols + 256 + i)])) {
            std::fprintf(stderr, "wht %s expected NaN output in NaN segment at %lld\n",
                         dtypeName(dtype), (long long)i);
            std::exit(1);
        }
    }

    // Check finite segments roundtrip closely (FWHT butterfly rounding order may differ slightly).
    const double absTol = dtype == HIP_R_32F ? 1e-3 : dtype == HIP_R_16F ? 2e-2 : 1e-1;
    const double relTol = dtype == HIP_R_32F ? 1e-5 : dtype == HIP_R_16F ? 2e-3 : 2e-2;
    size_t scaleDiffs = 0;
    for (size_t b = 0; b < size_t((3 * 2 + 1) * 16); ++b) {
        if (gotS[b] != refS[b]) ++scaleDiffs;
    }
    double maxNormErr = 0.0;
    for (int64_t i = 0; i < 3 * cols + 256; ++i) {
        const double diff = std::fabs(double(gotOut[size_t(i)]) - double(refOut[size_t(i)]));
        const double allow = absTol + relTol * std::fabs(double(refOut[size_t(i)]));
        if (scaleDiffs == 0 && diff > allow) {
            std::fprintf(stderr, "wht %s roundtrip mismatch i=%lld got=%g ref=%g diff=%g allow=%g\n",
                         dtypeName(dtype), (long long)i, gotOut[size_t(i)], refOut[size_t(i)],
                         diff, allow);
            std::exit(1);
        }
        maxNormErr = std::max(maxNormErr, diff / std::max(1.0, std::fabs(double(refOut[size_t(i)]))));
    }
    if (scaleDiffs > 0 && maxNormErr > 0.25) {
        std::fprintf(stderr, "wht %s roundtrip mismatch scaleDiffs=%zu maxNormErr=%g\n",
                     dtypeName(dtype), scaleDiffs, maxNormErr);
        std::exit(1);
    }

    // Verify WHT dramatically lowers quantization RMSE on the spiky vector (segment 0).
    const auto rawDeq = refDequantize(rawP, rawS, rows, cols);
    double sseRaw = 0.0, sseWht = 0.0;
    for (int i = 0; i < 256; ++i) {
        double dr = double(rawDeq[i]) - double(srcRt[i]);
        double dw = double(gotOut[i]) - double(srcRt[i]);
        sseRaw += dr * dr;
        sseWht += dw * dw;
    }
    const double rmseRaw = std::sqrt(sseRaw / 256.0);
    const double rmseWht = std::sqrt(sseWht / 256.0);
    if (!(rmseWht < rmseRaw * 0.5)) {
        std::fprintf(stderr, "wht %s failed outlier improvement: rmseWht=%g rmseRaw=%g\n",
                     dtypeName(dtype), rmseWht, rmseRaw);
        std::exit(1);
    }
    std::printf("PASS nvfp4 WHT (%s) rmseRaw=%.4f rmseWht=%.4f\n",
                dtypeName(dtype), rmseRaw, rmseWht);
}

void testLinear(hipDataType dtype, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t ms[] = {1, 2, 4, 8, 16, 37};
    const int64_t n = 49, k = 128;
    std::vector<float> wSrc(static_cast<size_t>(n * k));
    std::vector<float> biasSrc(static_cast<size_t>(n));
    for (float& v : wSrc) v = dist(rng);
    for (float& v : biasSrc) v = dist(rng) * 0.25f;

    std::vector<uint32_t> wP;
    std::vector<uint8_t> wS;
    refQuantize(wSrc, n, k, wP, wS);
    const auto wDeq = refDequantize(wP, wS, n, k);
    const auto biasRt = roundtripDtype(biasSrc, dtype);
    const auto biasRaw = packDtype(biasSrc, dtype);

    DevBuf dWp(wP.size() * 4u), dWs(wS.size()), dBias(biasRaw.size());
    dWp.upload(wP.data(), wP.size() * 4u);
    dWs.upload(wS.data(), wS.size());
    dBias.upload(biasRaw.data(), biasRaw.size());

    const double baseTol = dtype == HIP_R_32F ? 2e-4 : dtype == HIP_R_16F ? 3e-2 : 1.5e-1;

    for (int64_t m : ms) {
        std::vector<float> xSrc(size_t(m * k));
        for (float& v : xSrc) v = dist(rng);
        const auto xRt = roundtripDtype(xSrc, dtype);
        const auto xRaw = packDtype(xSrc, dtype);

        DevBuf dX(xRaw.size()), dY(size_t(m * n) * (dtype == HIP_R_32F ? 4u : 2u));
        dX.upload(xRaw.data(), xRaw.size());

        for (int withBias : {0, 1}) {
            CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                           static_cast<uint8_t*>(dWs.ptr),
                                           withBias ? dBias.ptr : nullptr,
                                           dY.ptr, dtype, m, n, k, nullptr));
            CHECK(hipDeviceSynchronize());
            std::vector<uint8_t> yRaw(size_t(m * n) * (dtype == HIP_R_32F ? 4u : 2u));
            dY.download(yRaw.data(), yRaw.size());
            const auto yGot = unpackDtype(yRaw, dtype);

            double maxErr = 0.0;
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t c = 0; c < n; ++c) {
                    double acc = withBias ? double(biasRt[size_t(c)]) : 0.0;
                    for (int64_t kk = 0; kk < k; ++kk) {
                        acc += double(xRt[size_t(r * k + kk)]) * double(wDeq[size_t(c * k + kk)]);
                    }
                    double err = std::fabs(double(yGot[size_t(r * n + c)]) - acc);
                    maxErr = std::max(maxErr, err);
                }
            }
            if (maxErr > baseTol) {
                std::fprintf(stderr, "linear %s M=%lld N=%lld K=%lld bias=%d maxErr=%g > tol=%g\n",
                             dtypeName(dtype), (long long)m, (long long)n, (long long)k,
                             withBias, maxErr, baseTol);
                std::exit(1);
            }
        }
    }

    // Inject a 0x7F quiet-NaN scale sentinel into one block of one weight row and verify
    // NaN propagates strictly to that output column while all other columns remain finite
    // and accurate across both NAX and portable code paths.
    const int64_t nanCol = 17;
    const int64_t nBlocks = k / 16;
    const int64_t nanBlk = 3;
    std::vector<uint8_t> wSNan = wS;
    wSNan[size_t(nanCol * nBlocks + nanBlk)] = kNvfp4NanScale;
    DevBuf dWsNan(wSNan.size());
    dWsNan.upload(wSNan.data(), wSNan.size());
    for (int64_t m : {int64_t(1), int64_t(17)}) {
        std::vector<float> xSrc(size_t(m * k));
        for (float& v : xSrc) v = dist(rng);
        const auto xRt = roundtripDtype(xSrc, dtype);
        const auto xRaw = packDtype(xSrc, dtype);

        DevBuf dX(xRaw.size()), dY(size_t(m * n) * (dtype == HIP_R_32F ? 4u : 2u));
        dX.upload(xRaw.data(), xRaw.size());

        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                       static_cast<uint8_t*>(dWsNan.ptr),
                                       dBias.ptr, dY.ptr, dtype, m, n, k, nullptr));
        CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> yRaw(size_t(m * n) * (dtype == HIP_R_32F ? 4u : 2u));
        dY.download(yRaw.data(), yRaw.size());
        const auto yGot = unpackDtype(yRaw, dtype);

        for (int64_t r = 0; r < m; ++r) {
            for (int64_t c = 0; c < n; ++c) {
                const float got = yGot[size_t(r * n + c)];
                if (c == nanCol) {
                    if (!std::isnan(got)) {
                        std::fprintf(stderr, "linear NaN %s M=%lld r=%lld c=%lld expected NaN got=%g\n",
                                     dtypeName(dtype), (long long)m, (long long)r, (long long)c, got);
                        std::exit(1);
                    }
                } else {
                    if (!std::isfinite(got)) {
                        std::fprintf(stderr, "linear NaN %s M=%lld r=%lld c=%lld unexpected non-finite %g\n",
                                     dtypeName(dtype), (long long)m, (long long)r, (long long)c, got);
                        std::exit(1);
                    }
                    double acc = double(biasRt[size_t(c)]);
                    for (int64_t kk = 0; kk < k; ++kk) {
                        acc += double(xRt[size_t(r * k + kk)]) * double(wDeq[size_t(c * k + kk)]);
                    }
                    double err = std::fabs(double(got) - acc);
                    if (err > baseTol) {
                        std::fprintf(stderr, "linear NaN %s M=%lld r=%lld c=%lld err=%g > tol=%g\n",
                                     dtypeName(dtype), (long long)m, (long long)r, (long long)c,
                                     err, baseTol);
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("PASS nvfp4 linear (%s)\n", dtypeName(dtype));
}

void testErrorValidation() {
    DevBuf buf(4096);
    EXPECT_ERR(auroraNvfp4Quantize(buf.ptr, static_cast<uint32_t*>(buf.ptr),
                                   static_cast<uint8_t*>(buf.ptr), HIP_R_32F, 1, 15, nullptr),
               hipErrorInvalidValue);
    EXPECT_ERR(auroraNvfp4Quantize(buf.ptr, static_cast<uint32_t*>(buf.ptr),
                                   static_cast<uint8_t*>(buf.ptr), HIP_R_32F, -1, 16, nullptr),
               hipErrorInvalidValue);
    EXPECT_ERR(auroraNvfp4WhtQuantize(buf.ptr, static_cast<uint32_t*>(buf.ptr),
                                      static_cast<uint8_t*>(buf.ptr), HIP_R_32F, 1, 128, nullptr),
               hipErrorInvalidValue);
    EXPECT_ERR(auroraNvfp4WhtDequantize(static_cast<uint32_t*>(buf.ptr),
                                        static_cast<uint8_t*>(buf.ptr), buf.ptr, HIP_R_32F, 1, 16,
                                        nullptr),
               hipErrorInvalidValue);
    EXPECT_ERR(auroraLinearNvfp4Forward(buf.ptr, static_cast<uint32_t*>(buf.ptr),
                                        static_cast<uint8_t*>(buf.ptr), nullptr, buf.ptr,
                                        HIP_R_32F, 4, 16, 24, nullptr),
               hipErrorInvalidValue);
    CHECK(auroraNvfp4Quantize(nullptr, nullptr, nullptr, HIP_R_32F, 0, 16, nullptr));
    CHECK(auroraNvfp4WhtQuantize(nullptr, nullptr, nullptr, HIP_R_32F, 0, 256, nullptr));
    CHECK(auroraLinearNvfp4Forward(nullptr, nullptr, nullptr, nullptr, nullptr,
                                   HIP_R_32F, 0, 16, 16, nullptr));
    std::printf("PASS nvfp4 error validation\n");
}

} // namespace

int main() {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    std::mt19937 rng(0x4E564650u);

    testErrorValidation();
    testEdgeCases(HIP_R_32F);
    testQuantDequantShapes(HIP_R_32F, rng);
    testWht(HIP_R_32F, rng);
    testLinear(HIP_R_32F, rng);

    if (props.hasHalf) {
        for (hipDataType dt : {HIP_R_16F, HIP_R_16BF}) {
            testEdgeCases(dt);
            testQuantDequantShapes(dt, rng);
            testWht(dt, rng);
            testLinear(dt, rng);
        }
    }
    return 0;
}
