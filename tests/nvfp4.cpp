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
#include <string>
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
        // Also verify unaligned-dst scalar fallback path when offset is not 16-byte aligned.
        const size_t eb = dtype == HIP_R_32F ? 4u : 2u;
        DevBuf dOutUnaligned(srcRaw.size() + 16u);
        void* dstUnaligned = static_cast<uint8_t*>(dOutUnaligned.ptr) + eb;
        CHECK(auroraNvfp4Dequantize(static_cast<uint32_t*>(dP.ptr),
                                    static_cast<uint8_t*>(dS.ptr), dstUnaligned, dtype, rows, cols,
                                    nullptr));
        CHECK(hipDeviceSynchronize());
        std::vector<uint8_t> gotUnalignedRaw(srcRaw.size());
        CHECK(hipMemcpy(gotUnalignedRaw.data(), dstUnaligned, srcRaw.size(), hipMemcpyDeviceToHost));
        const auto gotUnaligned = unpackDtype(gotUnalignedRaw, dtype);
        for (size_t i = 0; i < gotUnaligned.size(); ++i) {
            if (gotUnaligned[i] != refOut[i]) {
                std::fprintf(stderr, "dequant(unaligned) %s [%lldx%lld] i=%zu got=%g ref=%g\n",
                             dtypeName(dtype), (long long)rows, (long long)cols, i,
                             gotUnaligned[i], refOut[i]);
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
    const int64_t ms[] = {1, 2, 4, 8, 16, 32, 37, 64};
    const int64_t shapes[][2] = {{49, 128}, {128, 256}};
    const double baseTol = dtype == HIP_R_32F ? 3e-4 : dtype == HIP_R_16F ? 4e-2 : 2.0e-1;

    for (const auto& shape : shapes) {
        const int64_t n = shape[0], k = shape[1];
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

        // Verify AURORA_HIP_NVFP4_STRIP=0 override matches strip path at M=64.
        if (n == 128 && k == 256) {
            const int64_t m = 64;
            std::vector<float> xSrc(size_t(m * k));
            for (float& v : xSrc) v = dist(rng);
            const auto xRaw = packDtype(xSrc, dtype);
            const size_t yBytes = size_t(m * n) * (dtype == HIP_R_32F ? 4u : 2u);
            DevBuf dX(xRaw.size()), dYStrip(yBytes), dYInline(yBytes);
            dX.upload(xRaw.data(), xRaw.size());

            const char* prevEnv = std::getenv("AURORA_HIP_NVFP4_STRIP");
            std::string prevVal = prevEnv ? prevEnv : "";
            const bool hadPrev = (prevEnv != nullptr);

            setenv("AURORA_HIP_NVFP4_STRIP", "1", 1);
            CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                           static_cast<uint8_t*>(dWs.ptr), dBias.ptr,
                                           dYStrip.ptr, dtype, m, n, k, nullptr));
            setenv("AURORA_HIP_NVFP4_STRIP", "0", 1);
            CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                           static_cast<uint8_t*>(dWs.ptr), dBias.ptr,
                                           dYInline.ptr, dtype, m, n, k, nullptr));
            if (hadPrev) setenv("AURORA_HIP_NVFP4_STRIP", prevVal.c_str(), 1);
            else unsetenv("AURORA_HIP_NVFP4_STRIP");
            CHECK(hipDeviceSynchronize());

            std::vector<uint8_t> rawStrip(yBytes), rawInline(yBytes);
            dYStrip.download(rawStrip.data(), yBytes);
            dYInline.download(rawInline.data(), yBytes);
            const auto yStrip = unpackDtype(rawStrip, dtype);
            const auto yInline = unpackDtype(rawInline, dtype);
            double maxDiff = 0.0;
            for (size_t i = 0; i < yStrip.size(); ++i) {
                maxDiff = std::max(maxDiff, std::fabs(double(yStrip[i]) - double(yInline[i])));
            }
            if (maxDiff > baseTol) {
                std::fprintf(stderr, "linear strip vs inline %s maxDiff=%g > tol=%g\n",
                             dtypeName(dtype), maxDiff, baseTol);
                std::exit(1);
            }
        }
    }

    // Inject a 0x7F quiet-NaN scale sentinel into one block of one weight row and verify
    // NaN propagates strictly to that output column while all other columns remain finite
    // and accurate across portable decode, inline NAX, and strip-dequant + hipblasGemmEx paths.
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
    DevBuf dWp(wP.size() * 4u), dBias(biasRaw.size());
    dWp.upload(wP.data(), wP.size() * 4u);
    dBias.upload(biasRaw.data(), biasRaw.size());

    const int64_t nanCol = 17;
    const int64_t nBlocks = k / 16;
    const int64_t nanBlk = 3;
    std::vector<uint8_t> wSNan = wS;
    wSNan[size_t(nanCol * nBlocks + nanBlk)] = kNvfp4NanScale;
    DevBuf dWsNan(wSNan.size());
    dWsNan.upload(wSNan.data(), wSNan.size());
    for (int64_t m : {int64_t(1), int64_t(17), int64_t(37), int64_t(64)}) {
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

void testMultiStreamAndReset(hipDataType dtype, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t m = 64, n = 128, k = 128;
    const double tol = dtype == HIP_R_32F ? 3e-4 : 4e-2;

    std::vector<float> xSrc(size_t(m * k)), wSrc(size_t(n * k));
    for (float& v : xSrc) v = dist(rng);
    for (float& v : wSrc) v = dist(rng);
    std::vector<uint32_t> wP;
    std::vector<uint8_t> wS;
    refQuantize(wSrc, n, k, wP, wS);
    const auto wDeq = refDequantize(wP, wS, n, k);
    const auto xRt = roundtripDtype(xSrc, dtype);
    const auto xRaw = packDtype(xSrc, dtype);

    auto runOnce = [&](hipStream_t s1, hipStream_t s2) {
        const size_t yBytes = size_t(m * n) * (dtype == HIP_R_32F ? 4u : 2u);
        DevBuf dX(xRaw.size()), dWp(wP.size() * 4u), dWs(wS.size()), dY1(yBytes), dY2(yBytes);
        dX.upload(xRaw.data(), xRaw.size());
        dWp.upload(wP.data(), wP.size() * 4u);
        dWs.upload(wS.data(), wS.size());

        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                       static_cast<uint8_t*>(dWs.ptr), nullptr, dY1.ptr, dtype, m,
                                       n, k, s1));
        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                       static_cast<uint8_t*>(dWs.ptr), nullptr, dY2.ptr, dtype, m,
                                       n, k, s2));
        CHECK(hipStreamSynchronize(s1));
        CHECK(hipStreamSynchronize(s2));

        std::vector<uint8_t> r1(yBytes), r2(yBytes);
        dY1.download(r1.data(), yBytes);
        dY2.download(r2.data(), yBytes);
        const auto y1 = unpackDtype(r1, dtype);
        const auto y2 = unpackDtype(r2, dtype);
        double maxErr = 0.0;
        for (int64_t r = 0; r < m; ++r) {
            for (int64_t c = 0; c < n; ++c) {
                double acc = 0.0;
                for (int64_t kk = 0; kk < k; ++kk) {
                    acc += double(xRt[size_t(r * k + kk)]) * double(wDeq[size_t(c * k + kk)]);
                }
                maxErr = std::max(maxErr, std::fabs(double(y1[size_t(r * n + c)]) - acc));
                maxErr = std::max(maxErr, std::fabs(double(y2[size_t(r * n + c)]) - acc));
            }
        }
        if (maxErr > tol) {
            std::fprintf(stderr, "nvfp4 multi-stream/reset %s maxErr=%g > tol=%g\n",
                         dtypeName(dtype), maxErr, tol);
            std::exit(1);
        }
    };

    hipStream_t s1{}, s2{};
    CHECK(hipStreamCreate(&s1));
    CHECK(hipStreamCreate(&s2));
    runOnce(s1, s2);
    CHECK(hipStreamDestroy(s1));
    CHECK(hipStreamDestroy(s2));

    // Verify cached slab + hipBLAS handles recover cleanly across hipDeviceReset().
    CHECK(hipDeviceReset());
    CHECK(hipStreamCreate(&s1));
    CHECK(hipStreamCreate(&s2));
    runOnce(s1, s2);
    CHECK(hipStreamDestroy(s1));
    CHECK(hipStreamDestroy(s2));
    std::printf("PASS nvfp4 multi-stream and hipDeviceReset (%s)\n", dtypeName(dtype));
}

void testCaptureAndResetSafety(hipDataType dtype, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t m = 64, n = 128, k = 128;
    const size_t eb = dtype == HIP_R_32F ? 4u : 2u;
    const size_t yBytes = size_t(m * n) * eb;
    const double tol = dtype == HIP_R_32F ? 3e-4 : 4e-2;

    std::vector<float> xSrc(size_t(m * k)), w1Src(size_t(n * k)), w2Src(size_t(n * k));
    for (float& v : xSrc) v = dist(rng);
    for (float& v : w1Src) v = dist(rng);
    for (float& v : w2Src) v = dist(rng);
    std::vector<uint32_t> w1P, w2P;
    std::vector<uint8_t> w1S, w2S;
    refQuantize(w1Src, n, k, w1P, w1S);
    refQuantize(w2Src, n, k, w2P, w2S);
    const auto w1Deq = refDequantize(w1P, w1S, n, k);
    const auto w2Deq = refDequantize(w2P, w2S, n, k);
    const auto xRt = roundtripDtype(xSrc, dtype);
    const auto xRaw = packDtype(xSrc, dtype);

    auto verifyOutput = [&](const std::vector<float>& got, const std::vector<float>& wDeq,
                            const char* tag) {
        double maxErr = 0.0;
        for (int64_t r = 0; r < m; ++r) {
            for (int64_t c = 0; c < n; ++c) {
                double acc = 0.0;
                for (int64_t kk = 0; kk < k; ++kk)
                    acc += double(xRt[size_t(r * k + kk)]) * double(wDeq[size_t(c * k + kk)]);
                maxErr = std::max(maxErr, std::fabs(double(got[size_t(r * n + c)]) - acc));
            }
        }
        if (maxErr > tol) {
            std::fprintf(stderr, "nvfp4 %s %s maxErr=%g > tol=%g\n", tag, dtypeName(dtype), maxErr,
                         tol);
            std::exit(1);
        }
    };

    // 1. Stream-capture fallback with forked branches: must not alias the global scratch slab.
    {
        DevBuf dX(xRaw.size()), dW1p(w1P.size() * 4u), dW1s(w1S.size()), dW2p(w2P.size() * 4u),
            dW2s(w2S.size()), dY1(yBytes), dY2(yBytes);
        dX.upload(xRaw.data(), xRaw.size());
        dW1p.upload(w1P.data(), w1P.size() * 4u);
        dW1s.upload(w1S.data(), w1S.size());
        dW2p.upload(w2P.data(), w2P.size() * 4u);
        dW2s.upload(w2S.data(), w2S.size());

        hipStream_t s1{}, s2{};
        hipEvent_t forkEv{}, joinEv{};
        CHECK(hipStreamCreate(&s1));
        CHECK(hipStreamCreate(&s2));
        CHECK(hipEventCreate(&forkEv));
        CHECK(hipEventCreate(&joinEv));

        // Warm up the eager strip cache so state.slab is live before capture begins.
        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dW1p.ptr),
                                       static_cast<uint8_t*>(dW1s.ptr), nullptr, dY1.ptr, dtype, m,
                                       n, k, s1));
        CHECK(hipStreamSynchronize(s1));
        CHECK(hipMemset(dY1.ptr, 0, yBytes));
        CHECK(hipMemset(dY2.ptr, 0, yBytes));

        hipGraph_t graph{};
        CHECK(hipStreamBeginCapture(s1, hipStreamCaptureModeGlobal));
        CHECK(hipEventRecord(forkEv, s1));
        CHECK(hipStreamWaitEvent(s2, forkEv, 0));
        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dW1p.ptr),
                                       static_cast<uint8_t*>(dW1s.ptr), nullptr, dY1.ptr, dtype, m,
                                       n, k, s1));
        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dW2p.ptr),
                                       static_cast<uint8_t*>(dW2s.ptr), nullptr, dY2.ptr, dtype, m,
                                       n, k, s2));
        CHECK(hipEventRecord(joinEv, s2));
        CHECK(hipStreamWaitEvent(s1, joinEv, 0));
        CHECK(hipStreamEndCapture(s1, &graph));

        hipGraphExec_t exec{};
        CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int iter = 0; iter < 4; ++iter) CHECK(hipGraphLaunch(exec, s1));
        CHECK(hipStreamSynchronize(s1));

        std::vector<uint8_t> r1(yBytes), r2(yBytes);
        dY1.download(r1.data(), yBytes);
        dY2.download(r2.data(), yBytes);
        verifyOutput(unpackDtype(r1, dtype), w1Deq, "capture-branch1");
        verifyOutput(unpackDtype(r2, dtype), w2Deq, "capture-branch2");

        CHECK(hipGraphExecDestroy(exec));
        CHECK(hipGraphDestroy(graph));
        CHECK(hipEventDestroy(joinEv));
        CHECK(hipEventDestroy(forkEv));
        CHECK(hipStreamDestroy(s2));
        CHECK(hipStreamDestroy(s1));
    }

    // 2. Post-hipDeviceReset() sticky error hygiene & VA-reuse safety:
    //    Resetting must neither leak a sticky hipError from the stale slab probe nor
    //    call hipblasDestroy() on pre-reset handles (which could free reused post-reset VAs).
    {
        CHECK(hipDeviceReset());
        // Allocate fresh post-reset sentinel buffers before the first post-reset NVFP4 call.
        struct Sentinel {
            DevBuf buf;
            uint8_t pattern;
            Sentinel(size_t bytes, uint8_t pat) : buf(bytes), pattern(pat) {
                CHECK(hipMemset(buf.ptr, int(pat), bytes));
            }
        };
        Sentinel sA(size_t(4) << 20, 0x3Au);
        Sentinel sB(size_t(1) << 20, 0x5Cu);
        Sentinel sC(size_t(64) << 10, 0x7Eu);
        CHECK(hipDeviceSynchronize());

        DevBuf dX(xRaw.size()), dW1p(w1P.size() * 4u), dW1s(w1S.size()), dY1(yBytes);
        dX.upload(xRaw.data(), xRaw.size());
        dW1p.upload(w1P.data(), w1P.size() * 4u);
        dW1s.upload(w1S.data(), w1S.size());

        hipStream_t s{};
        CHECK(hipStreamCreate(&s));
        CHECK(hipGetLastError());

        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dW1p.ptr),
                                       static_cast<uint8_t*>(dW1s.ptr), nullptr, dY1.ptr, dtype, m,
                                       n, k, s));
        // Sticky error MUST remain hipSuccess right after stale-slab reset recovery.
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(s));

        std::vector<uint8_t> r1(yBytes);
        dY1.download(r1.data(), yBytes);
        verifyOutput(unpackDtype(r1, dtype), w1Deq, "post-reset");

        // Verify all post-reset sentinel buffers are still live and uncorrupted.
        for (const Sentinel* sp : {&sA, &sB, &sC}) {
            unsigned bufId = 0;
            CHECK(hipPointerGetAttribute(&bufId, HIP_POINTER_ATTRIBUTE_BUFFER_ID, sp->buf.ptr));
            std::vector<uint8_t> got(sp->buf.bytes);
            sp->buf.download(got.data(), got.size());
            for (size_t i = 0; i < got.size(); i += 4096u) {
                if (got[i] != sp->pattern) {
                    std::fprintf(stderr, "nvfp4 post-reset sentinel corrupted at %zu (0x%02x != 0x%02x)\n",
                                 i, got[i], sp->pattern);
                    std::exit(1);
                }
            }
        }
        CHECK(hipStreamDestroy(s));
    }

    // 3. overflowHandle recovery (with all 32 cached streams alive + Split-K k>=1024),
    //    plus verifying dead-stream pruning does NOT invalidate active relaxed captures.
    {
        // Reset first so all 32 slots in state.handles are owned by `cached`.
        CHECK(hipDeviceReset());
        const int64_t kSk = 1024;
        std::vector<float> xSk(size_t(m * kSk)), wSk(size_t(n * kSk));
        for (size_t i = 0; i < xSk.size(); ++i) xSk[i] = dist(rng);
        for (size_t i = 0; i < wSk.size(); ++i) wSk[i] = dist(rng);
        std::vector<uint32_t> wSkP;
        std::vector<uint8_t> wSkS;
        refQuantize(wSk, n, kSk, wSkP, wSkS);
        const auto wSkDeq = refDequantize(wSkP, wSkS, n, kSk);
        const std::vector<uint8_t> xSkRaw = packDtype(xSk, dtype);
        const std::vector<float> xSkQ = unpackDtype(xSkRaw, dtype);

        DevBuf dX(xSkRaw.size()), dWp(wSkP.size() * 4u), dWs(wSkS.size()), dY(yBytes);
        dX.upload(xSkRaw.data(), xSkRaw.size());
        dWp.upload(wSkP.data(), wSkP.size() * 4u);
        dWs.upload(wSkS.data(), wSkS.size());

        std::vector<hipStream_t> cached(32, nullptr);
        for (auto& st : cached) {
            CHECK(hipStreamCreate(&st));
            CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                           static_cast<uint8_t*>(dWs.ptr), nullptr, dY.ptr, dtype,
                                           m, n, kSk, st));
        }
        CHECK(hipDeviceSynchronize());

        // 3a. Keep all 32 cached streams alive, run s33 on overflowHandle with k=1024
        // (triggering Split-K scratch on overflowHandle), destroy ONLY s33, then run s34
        // while cached[0] is actively in a relaxed graph capture.
        hipStream_t s33{}, s34{};
        CHECK(hipStreamCreate(&s33));
        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                       static_cast<uint8_t*>(dWs.ptr), nullptr, dY.ptr, dtype, m,
                                       n, kSk, s33));
        CHECK(hipStreamSynchronize(s33));
        CHECK(hipStreamDestroy(s33));

        CHECK(hipStreamBeginCapture(cached[0], hipStreamCaptureModeRelaxed));
        CHECK(hipStreamCreate(&s34));
        CHECK(hipGetLastError());
        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                       static_cast<uint8_t*>(dWs.ptr), nullptr, dY.ptr, dtype, m,
                                       n, kSk, s34));
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(s34));

        // Verify cached[0]'s active capture was NOT poisoned by pruning probes!
        hipGraph_t capGraph{};
        CHECK(hipStreamEndCapture(cached[0], &capGraph));
        if (capGraph) CHECK(hipGraphDestroy(capGraph));

        // Verify numerical output from s34 (overflowHandle recovery).
        std::vector<uint8_t> r34(yBytes);
        dY.download(r34.data(), yBytes);
        const std::vector<float> got34 = unpackDtype(r34, dtype);
        const float tol = (dtype == HIP_R_32F) ? 1e-3f : (dtype == HIP_R_16F ? 5e-2f : 1.5e-1f);
        for (int64_t r = 0; r < m; ++r) {
            for (int64_t c = 0; c < n; ++c) {
                double acc = 0.0;
                for (int64_t j = 0; j < kSk; ++j)
                    acc += double(xSkQ[size_t(r * kSk + j)]) * double(wSkDeq[size_t(c * kSk + j)]);
                const float ref = float(acc);
                const float err = std::fabs(got34[size_t(r * n + c)] - ref);
                if (err > tol + 3e-2f * std::fabs(ref)) {
                    std::fprintf(stderr, "nvfp4 overflow-recover mismatch at (%lld,%lld): got=%g ref=%g\n",
                                 (long long)r, (long long)c, got34[size_t(r * n + c)], ref);
                    std::exit(1);
                }
            }
        }

        // 3b. Now destroy 4 cached streams and confirm pruning + fresh stream caching works.
        for (int i = 0; i < 4; ++i) {
            CHECK(hipStreamDestroy(cached.back()));
            cached.pop_back();
        }
        hipStream_t sPrune{};
        CHECK(hipStreamCreate(&sPrune));
        CHECK(auroraLinearNvfp4Forward(dX.ptr, static_cast<uint32_t*>(dWp.ptr),
                                       static_cast<uint8_t*>(dWs.ptr), nullptr, dY.ptr, dtype, m,
                                       n, kSk, sPrune));
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(sPrune));

        CHECK(hipStreamDestroy(sPrune));
        CHECK(hipStreamDestroy(s34));
        for (auto st : cached) CHECK(hipStreamDestroy(st));
    }

    std::printf("PASS nvfp4 capture fallback, reset safety & stream pruning (%s)\n",
                dtypeName(dtype));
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
    testMultiStreamAndReset(props.hasHalf ? HIP_R_16F : HIP_R_32F, rng);
    testCaptureAndResetSafety(props.hasHalf ? HIP_R_16F : HIP_R_32F, rng);
    return 0;
}
