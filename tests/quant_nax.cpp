// SPDX-License-Identifier: MIT
// FP64 CPU reference parity tests for Aurora Lily quantized NAX kernels,
// dynamic INT8-activation GEMM, two-bucket sorted / affine grouped MoE, and
// non-NAX row-own sliding-window attention (AURORA_HIP_FORCE_NON_NAX_SWA=1).
#include <aurora/flash_attn.h>
#include <aurora/quant_nax.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

uint16_t f32ToBf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16u) | 0x0040u);
    u += 0x7fffu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

float bf16ToF32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16u;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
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

double dtypeTol(hipDataType dt, double scale = 1.0) {
    if (dt == HIP_R_32F) return 1e-4 * scale;
    if (dt == HIP_R_16F) return 4e-3 * scale;
    return 2.5e-2 * scale;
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

std::vector<float> makeRandom(size_t n, std::mt19937& rng, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void refAffineQuant(const std::vector<float>& src, int64_t rows, int64_t cols, int bits,
                    int groupSize, std::vector<uint32_t>& packed, std::vector<float>& scales,
                    std::vector<float>& biases) {
    const int64_t cpw = 32 / bits;
    const int64_t nGroups = cols / groupSize;
    const int64_t wordsPerRow = cols / cpw;
    const uint32_t mask = (1u << bits) - 1u;
    const double qmax = double(mask);
    packed.assign(size_t(rows * wordsPerRow), 0u);
    scales.assign(size_t(rows * nGroups), 0.0f);
    biases.assign(size_t(rows * nGroups), 0.0f);

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < nGroups; ++g) {
            const int64_t c0 = g * groupSize;
            double vmin = src[size_t(r * cols + c0)];
            double vmax = vmin;
            for (int64_t i = 1; i < groupSize; ++i) {
                double v = src[size_t(r * cols + c0 + i)];
                vmin = std::min(vmin, v);
                vmax = std::max(vmax, v);
            }
            double span = vmax - vmin;
            float sc = span > 0.0 ? float(span / qmax) : 0.0f;
            float bi = float(vmin);
            scales[size_t(r * nGroups + g)] = sc;
            biases[size_t(r * nGroups + g)] = bi;
            for (int64_t i = 0; i < groupSize; ++i) {
                double x = src[size_t(r * cols + c0 + i)];
                uint32_t q = 0u;
                if (sc > 0.0f) {
                    double t = std::clamp((x - double(bi)) / double(sc), 0.0, qmax);
                    q = uint32_t(std::rint(t));
                }
                int64_t col = c0 + i;
                packed[size_t(r * wordsPerRow + col / cpw)] |= (q & mask) << uint32_t((col % cpw) * bits);
            }
        }
    }
}

std::vector<double> refAffineDequant(const std::vector<uint32_t>& packed,
                                     const std::vector<float>& scales,
                                     const std::vector<float>& biases, int64_t rows, int64_t cols,
                                     int bits, int groupSize) {
    const int64_t cpw = 32 / bits;
    const int64_t nGroups = cols / groupSize;
    const int64_t wordsPerRow = cols / cpw;
    const uint32_t mask = (1u << bits) - 1u;
    std::vector<double> out(size_t(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            uint32_t word = packed[size_t(r * wordsPerRow + c / cpw)];
            uint32_t q = (word >> uint32_t((c % cpw) * bits)) & mask;
            int64_t g = c / groupSize;
            out[size_t(r * cols + c)] = double(q) * double(scales[size_t(r * nGroups + g)]) +
                                        double(biases[size_t(r * nGroups + g)]);
        }
    }
    return out;
}

void refQuantInt8Sym(const std::vector<float>& src, int64_t rows, int64_t cols, int groupSize,
                     std::vector<int8_t>& qOut, std::vector<float>& scOut) {
    const int64_t nGroups = cols / groupSize;
    qOut.assign(size_t(rows * cols), 0);
    scOut.assign(size_t(rows * nGroups), 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < nGroups; ++g) {
            int64_t base = r * cols + g * groupSize;
            float amax = 0.0f;
            bool fault = false;
            for (int64_t i = 0; i < groupSize; ++i) {
                float v = src[size_t(base + i)];
                if (!std::isfinite(v)) fault = true;
                else amax = std::max(amax, std::fabs(v));
            }
            if (fault) {
                scOut[size_t(r * nGroups + g)] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            constexpr float kMinAmax = 7.88860905e-31f; // 2^-100
            float sc = amax > kMinAmax ? (amax / 127.0f) : 0.0f;
            float inv = amax > kMinAmax ? (127.0f / amax) : 0.0f;
            scOut[size_t(r * nGroups + g)] = sc;
            for (int64_t i = 0; i < groupSize; ++i) {
                float t = std::clamp(src[size_t(base + i)] * inv, -127.0f, 127.0f);
                qOut[size_t(base + i)] = int8_t(std::rint(t));
            }
        }
    }
}

void testAffineQuantDequant(hipStream_t stream) {
    std::mt19937 rng(101);
    for (hipDataType dt : {HIP_R_32F, HIP_R_16F, HIP_R_16BF}) {
        for (int bits : {4, 8}) {
            for (int gs : {32, 64}) {
                const int64_t rows = 17, cols = 128;
                auto srcRawF = makeRandom(size_t(rows * cols), rng, -2.0f, 2.0f);
                // Force one constant group to exercise span == 0.
                for (int i = 0; i < gs; ++i) srcRawF[size_t(3 * cols + i)] = 0.75f;
                auto srcBytes = packDtype(srcRawF, dt);
                auto srcRt = unpackDtype(srcBytes, dt);

                const int64_t cpw = 32 / bits;
                const int64_t nGroups = cols / gs;
                DevBuf dSrc(srcBytes.size());
                DevBuf dPacked(size_t(rows * cols / cpw) * 4u);
                DevBuf dScales(size_t(rows * nGroups) * 4u);
                DevBuf dBiases(size_t(rows * nGroups) * 4u);
                DevBuf dDst(srcBytes.size());
                dSrc.upload(srcBytes.data(), srcBytes.size());

                CHECK(auroraAffineQuantize(dSrc.ptr, static_cast<uint32_t*>(dPacked.ptr),
                                           static_cast<float*>(dScales.ptr),
                                           static_cast<float*>(dBiases.ptr), dt, rows, cols, bits,
                                           gs, stream));
                CHECK(auroraAffineDequantize(static_cast<const uint32_t*>(dPacked.ptr),
                                             static_cast<const float*>(dScales.ptr),
                                             static_cast<const float*>(dBiases.ptr), dDst.ptr, dt,
                                             rows, cols, bits, gs, stream));
                CHECK(hipStreamSynchronize(stream));

                std::vector<uint32_t> packed(size_t(rows * cols / cpw));
                std::vector<float> scales(size_t(rows * nGroups));
                std::vector<float> biases(size_t(rows * nGroups));
                std::vector<uint8_t> dstBytes(srcBytes.size());
                dPacked.download(packed.data(), packed.size() * 4u);
                dScales.download(scales.data(), scales.size() * 4u);
                dBiases.download(biases.data(), biases.size() * 4u);
                dDst.download(dstBytes.data(), dstBytes.size());
                auto got = unpackDtype(dstBytes, dt);
                auto refDequant = refAffineDequant(packed, scales, biases, rows, cols, bits, gs);

                double maxDqErr = 0.0, maxRecErr = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    maxDqErr = std::max(maxDqErr, std::abs(double(got[i]) - refDequant[i]));
                    maxRecErr = std::max(maxRecErr, std::abs(double(got[i]) - double(srcRt[i])));
                }
                const double quantBound = (bits == 4 ? 0.30 : 0.03) + dtypeTol(dt);
                if (maxDqErr > dtypeTol(dt) || maxRecErr > quantBound) {
                    std::fprintf(stderr, "affine quant/dequant %s q%d gs%d FAIL: dq=%.6g rec=%.6g\n",
                                 dtypeName(dt), bits, gs, maxDqErr, maxRecErr);
                    std::exit(1);
                }
                std::printf("affine_quant_dequant %-4s q%d gs%d PASS (dq=%.3g rec=%.3g)\n",
                            dtypeName(dt), bits, gs, maxDqErr, maxRecErr);
            }
        }
    }
}

void testLinearAffine(hipStream_t stream) {
    std::mt19937 rng(202);
    for (hipDataType dt : {HIP_R_32F, HIP_R_16F, HIP_R_16BF}) {
        for (int bits : {4, 8}) {
            for (int gs : {32, 64}) {
                const int64_t n = 45, k = 128;
                auto wF = makeRandom(size_t(n * k), rng, -1.0f, 1.0f);
                auto biasF = makeRandom(size_t(n), rng, -0.5f, 0.5f);
                std::vector<uint32_t> wPacked;
                std::vector<float> wScales, wBiases;
                refAffineQuant(wF, n, k, bits, gs, wPacked, wScales, wBiases);
                auto wDq = refAffineDequant(wPacked, wScales, wBiases, n, k, bits, gs);

                auto biasBytes = packDtype(biasF, dt);
                auto biasRt = unpackDtype(biasBytes, dt);

                DevBuf dW(wPacked.size() * 4u);
                DevBuf dS(wScales.size() * 4u);
                DevBuf dB(wBiases.size() * 4u);
                DevBuf dOB(biasBytes.size());
                dW.upload(wPacked.data(), wPacked.size() * 4u);
                dS.upload(wScales.data(), wScales.size() * 4u);
                dB.upload(wBiases.data(), wBiases.size() * 4u);
                dOB.upload(biasBytes.data(), biasBytes.size());

                for (int64_t m : {1, 2, 4, 8, 16, 37}) {
                    for (bool withBias : {false, true}) {
                        auto xF = makeRandom(size_t(m * k), rng, -1.0f, 1.0f);
                        auto xBytes = packDtype(xF, dt);
                        auto xRt = unpackDtype(xBytes, dt);
                        DevBuf dX(xBytes.size());
                        DevBuf dY(size_t(m * n) * (dt == HIP_R_32F ? 4u : 2u));
                        dX.upload(xBytes.data(), xBytes.size());

                        CHECK(auroraLinearAffineForward(
                            dX.ptr, static_cast<const uint32_t*>(dW.ptr),
                            static_cast<const float*>(dS.ptr), static_cast<const float*>(dB.ptr),
                            withBias ? dOB.ptr : nullptr, dY.ptr, dt, m, n, k, bits, gs, stream));
                        CHECK(hipStreamSynchronize(stream));

                        std::vector<uint8_t> yBytes(size_t(m * n) * (dt == HIP_R_32F ? 4u : 2u));
                        dY.download(yBytes.data(), yBytes.size());
                        auto got = unpackDtype(yBytes, dt);

                        double maxErr = 0.0, maxRef = 1.0;
                        for (int64_t r = 0; r < m; ++r) {
                            for (int64_t c = 0; c < n; ++c) {
                                double sum = withBias ? double(biasRt[size_t(c)]) : 0.0;
                                for (int64_t kk = 0; kk < k; ++kk) {
                                    sum += double(xRt[size_t(r * k + kk)]) * wDq[size_t(c * k + kk)];
                                }
                                double err = std::abs(double(got[size_t(r * n + c)]) - sum);
                                maxErr = std::max(maxErr, err);
                                maxRef = std::max(maxRef, std::abs(sum));
                            }
                        }
                        double tol = dtypeTol(dt, maxRef) + 1e-3;
                        if (maxErr > tol) {
                            std::fprintf(stderr,
                                         "linear_affine %s q%d gs%d M=%lld bias=%d FAIL: maxErr=%.6g tol=%.6g\n",
                                         dtypeName(dt), bits, gs, (long long)m, int(withBias),
                                         maxErr, tol);
                            std::exit(1);
                        }
                    }
                }
                std::printf("linear_affine %-4s q%d gs%d M={1,2,4,8,16,37} bias={0,1} PASS\n",
                            dtypeName(dt), bits, gs);
            }
        }
    }
}

void testInt8Act(hipStream_t stream) {
    std::mt19937 rng(303);
    for (hipDataType dt : {HIP_R_32F, HIP_R_16F, HIP_R_16BF}) {
        for (int gs : {32, 64}) {
            const int64_t n = 49, k = 128;
            auto wF = makeRandom(size_t(n * k), rng, -1.0f, 1.0f);
            std::vector<int8_t> wQ;
            std::vector<float> wS;
            refQuantInt8Sym(wF, n, k, gs, wQ, wS);

            // Verify GPU symmetric INT8 quantizer against CPU reference.
            {
                auto wBytes = packDtype(wF, dt);
                auto wRt = unpackDtype(wBytes, dt);
                std::vector<int8_t> wQRef;
                std::vector<float> wSRef;
                refQuantInt8Sym(wRt, n, k, gs, wQRef, wSRef);

                DevBuf dW(wBytes.size());
                DevBuf dWQ(wQ.size());
                DevBuf dWS(wS.size() * 4u);
                dW.upload(wBytes.data(), wBytes.size());
                CHECK(auroraQuantizeInt8Symmetric(dW.ptr, static_cast<int8_t*>(dWQ.ptr),
                                                  static_cast<float*>(dWS.ptr), dt, n, k, gs,
                                                  stream));
                CHECK(hipStreamSynchronize(stream));

                std::vector<int8_t> gotQ(wQ.size());
                std::vector<float> gotS(wS.size());
                dWQ.download(gotQ.data(), gotQ.size());
                dWS.download(gotS.data(), gotS.size() * 4u);
                int maxQDiff = 0;
                double maxSDiff = 0.0;
                for (size_t i = 0; i < gotQ.size(); ++i)
                    maxQDiff = std::max(maxQDiff, std::abs(int(gotQ[i]) - int(wQRef[i])));
                for (size_t i = 0; i < gotS.size(); ++i)
                    maxSDiff = std::max(maxSDiff, std::abs(double(gotS[i]) - double(wSRef[i])));
                if (maxQDiff > 1 || maxSDiff > 1e-6) {
                    std::fprintf(stderr, "quant_i8_sym %s gs%d FAIL: qDiff=%d sDiff=%.6g\n",
                                 dtypeName(dt), gs, maxQDiff, maxSDiff);
                    std::exit(1);
                }
            }

            auto biasF = makeRandom(size_t(n), rng, -0.5f, 0.5f);
            auto biasBytes = packDtype(biasF, dt);
            auto biasRt = unpackDtype(biasBytes, dt);

            DevBuf dWQ(wQ.size());
            DevBuf dWS(wS.size() * 4u);
            DevBuf dOB(biasBytes.size());
            dWQ.upload(wQ.data(), wQ.size());
            dWS.upload(wS.data(), wS.size() * 4u);
            dOB.upload(biasBytes.data(), biasBytes.size());

            const int64_t nGroups = k / gs;
            for (int64_t m : {1, 16, 33}) {
                auto xF = makeRandom(size_t(m * k), rng, -1.0f, 1.0f);
                auto xBytes = packDtype(xF, dt);
                auto xRt = unpackDtype(xBytes, dt);
                std::vector<int8_t> xQ;
                std::vector<float> xS;
                refQuantInt8Sym(xRt, m, k, gs, xQ, xS);

                DevBuf dX(xBytes.size());
                DevBuf dY(size_t(m * n) * (dt == HIP_R_32F ? 4u : 2u));
                dX.upload(xBytes.data(), xBytes.size());

                CHECK(auroraLinearInt8ActForward(dX.ptr, static_cast<const int8_t*>(dWQ.ptr),
                                                 static_cast<const float*>(dWS.ptr), dOB.ptr,
                                                 dY.ptr, dt, m, n, k, gs, stream));
                CHECK(hipStreamSynchronize(stream));

                std::vector<uint8_t> yBytes(size_t(m * n) * (dt == HIP_R_32F ? 4u : 2u));
                dY.download(yBytes.data(), yBytes.size());
                auto got = unpackDtype(yBytes, dt);

                double maxErr = 0.0, maxRef = 1.0;
                for (int64_t r = 0; r < m; ++r) {
                    for (int64_t c = 0; c < n; ++c) {
                        double acc = double(biasRt[size_t(c)]);
                        for (int64_t g = 0; g < nGroups; ++g) {
                            int64_t dot = 0;
                            for (int64_t kk = 0; kk < gs; ++kk) {
                                int64_t col = g * gs + kk;
                                dot += int64_t(xQ[size_t(r * k + col)]) *
                                       int64_t(wQ[size_t(c * k + col)]);
                            }
                            acc += double(dot) * double(xS[size_t(r * nGroups + g)]) *
                                   double(wS[size_t(c * nGroups + g)]);
                        }
                        double err = std::abs(double(got[size_t(r * n + c)]) - acc);
                        maxErr = std::max(maxErr, err);
                        maxRef = std::max(maxRef, std::abs(acc));
                    }
                }
                // Allow 1-ULP rounding differences in quant ties during dynamic quantization.
                double tol = dtypeTol(dt, maxRef) + 0.05 * maxRef;
                if (maxErr > tol) {
                    std::fprintf(stderr, "linear_i8_act %s gs%d M=%lld FAIL: maxErr=%.6g tol=%.6g\n",
                                 dtypeName(dt), gs, (long long)m, maxErr, tol);
                    std::exit(1);
                }
            }
            std::printf("int8_act %-4s gs%d M={1,16,33} PASS\n", dtypeName(dt), gs);
        }
    }
}

void testMoeSorted(hipStream_t stream) {
    std::mt19937 rng(404);
    // Cover both unaligned tail (N=48, K=64) and aligned direct-NAX (N=128, K=128)
    // across empty, small-M (<16), exact-tile (16, 32, 64), and inward-slide/multi-tile
    // (17, 37, 80) row counts.
    struct Case {
        const char* tag;
        std::vector<int32_t> counts;
        int K;
        int N;
    };
    const std::vector<Case> cases{
        {"tail_48x64", {0, 1, 32, 0, 4, 64, 2, 0}, 64, 48},
        {"dir_128x128", {0, 1, 5, 15, 16, 17, 32, 37, 64, 80, 0}, 128, 128},
    };

    for (const auto& tc : cases) {
        const int numExperts = int(tc.counts.size());
        std::vector<int32_t> offsets(numExperts + 1, 0);
        for (int e = 0; e < numExperts; ++e) offsets[e + 1] = offsets[e] + tc.counts[e];
        const int totalTokens = offsets[numExperts];
        const int K = tc.K, N = tc.N;

        DevBuf dOff(offsets.size() * 4u);
        dOff.upload(offsets.data(), offsets.size() * 4u);

        for (hipDataType dt : {HIP_R_32F, HIP_R_16F, HIP_R_16BF}) {
            auto aF = makeRandom(size_t(totalTokens) * K, rng, -1.0f, 1.0f);
            auto bF = makeRandom(size_t(numExperts) * N * K, rng, -1.0f, 1.0f);
            auto cInitF = makeRandom(size_t(totalTokens) * N, rng, -0.5f, 0.5f);

            auto aBytes = packDtype(aF, dt);
            auto bBytes = packDtype(bF, dt);
            auto cInitBytes = packDtype(cInitF, dt);
            auto aRt = unpackDtype(aBytes, dt);
            auto bRt = unpackDtype(bBytes, dt);
            auto cInitRt = unpackDtype(cInitBytes, dt);

            DevBuf dA(aBytes.size()), dB(bBytes.size()), dC(cInitBytes.size());
            dA.upload(aBytes.data(), aBytes.size());
            dB.upload(bBytes.data(), bBytes.size());

            for (int smallThreshold : {0, 4}) {
                for (float beta : {0.0f, 1.0f}) {
                    const float alpha = 0.75f;
                    dC.upload(cInitBytes.data(), cInitBytes.size());
                    CHECK(auroraMoeSortedGroupedGemm(dA.ptr, dB.ptr, dC.ptr,
                                                     static_cast<const int32_t*>(dOff.ptr), dt,
                                                     numExperts, K, N, alpha, beta, smallThreshold,
                                                     stream));
                    CHECK(hipStreamSynchronize(stream));

                    std::vector<uint8_t> cBytes(cInitBytes.size());
                    dC.download(cBytes.data(), cBytes.size());
                    auto got = unpackDtype(cBytes, dt);

                    double maxErr = 0.0, maxRef = 1.0;
                    for (int e = 0; e < numExperts; ++e) {
                        for (int r = offsets[e]; r < offsets[e + 1]; ++r) {
                            for (int c = 0; c < N; ++c) {
                                double sum = 0.0;
                                for (int kk = 0; kk < K; ++kk) {
                                    sum += double(aRt[size_t(r * K + kk)]) *
                                           double(bRt[size_t((e * N + c) * K + kk)]);
                                }
                                double expected =
                                    double(alpha) * sum +
                                    (beta != 0.0f ? double(beta) * double(cInitRt[size_t(r * N + c)])
                                                  : 0.0);
                                double err = std::abs(double(got[size_t(r * N + c)]) - expected);
                                maxErr = std::max(maxErr, err);
                                maxRef = std::max(maxRef, std::abs(expected));
                            }
                        }
                    }
                    double tol = dtypeTol(dt, maxRef) + 1e-3;
                    if (maxErr > tol) {
                        std::fprintf(stderr, "moe_sorted %s %s thr=%d beta=%.1f FAIL: maxErr=%.6g tol=%.6g\n",
                                     tc.tag, dtypeName(dt), smallThreshold, beta, maxErr, tol);
                        std::exit(1);
                    }
                }
            }
            std::printf("moe_sorted %-11s %-4s thr={0,4} beta={0,1} PASS\n",
                        tc.tag, dtypeName(dt));
        }
    }
}

void testMoeAffine(hipStream_t stream) {
    std::mt19937 rng(505);
    struct Case {
        const char* tag;
        std::vector<int32_t> counts;
        int K;
        int N;
        bool testUnalignedA;
    };
    const std::vector<Case> cases{
        {"tail_40x128", {0, 1, 32, 3, 48, 0}, 128, 40, false},
        {"dir_128x128", {0, 1, 5, 8, 9, 15, 16, 17, 32, 48, 64, 80, 0}, 128, 128, true},
    };

    for (const auto& tc : cases) {
        const int numExperts = int(tc.counts.size());
        std::vector<int32_t> offsets(numExperts + 1, 0);
        for (int e = 0; e < numExperts; ++e) offsets[e + 1] = offsets[e] + tc.counts[e];
        const int totalTokens = offsets[numExperts];
        const int K = tc.K, N = tc.N;

        DevBuf dOff(offsets.size() * 4u);
        dOff.upload(offsets.data(), offsets.size() * 4u);

        for (hipDataType dt : {HIP_R_32F, HIP_R_16F, HIP_R_16BF}) {
            const size_t eb = dt == HIP_R_32F ? 4u : 2u;
            for (int bits : {4, 8}) {
                for (int gs : {32, 64}) {
                    auto aF = makeRandom(size_t(totalTokens) * K, rng, -1.0f, 1.0f);
                    auto wF = makeRandom(size_t(numExperts) * N * K, rng, -1.0f, 1.0f);
                    std::vector<uint32_t> wPacked;
                    std::vector<float> wScales, wBiases;
                    refAffineQuant(wF, int64_t(numExperts) * N, K, bits, gs, wPacked, wScales,
                                   wBiases);
                    auto wDq = refAffineDequant(wPacked, wScales, wBiases, int64_t(numExperts) * N,
                                                K, bits, gs);

                    auto aBytes = packDtype(aF, dt);
                    auto aRt = unpackDtype(aBytes, dt);
                    DevBuf dA(aBytes.size() + 16u);
                    DevBuf dW(wPacked.size() * 4u);
                    DevBuf dS(wScales.size() * 4u);
                    DevBuf dB(wBiases.size() * 4u);
                    DevBuf dC(size_t(totalTokens) * N * eb);
                    dW.upload(wPacked.data(), wPacked.size() * 4u);
                    dS.upload(wScales.data(), wScales.size() * 4u);
                    dB.upload(wBiases.data(), wBiases.size() * 4u);

                    const int numVariants = (tc.testUnalignedA && dt != HIP_R_32F) ? 2 : 1;
                    for (int variant = 0; variant < numVariants; ++variant) {
                        const size_t aOff = (variant == 1) ? eb : 0u;
                        void* aPtr = static_cast<uint8_t*>(dA.ptr) + aOff;
                        CHECK(hipMemcpy(aPtr, aBytes.data(), aBytes.size(), hipMemcpyHostToDevice));

                        CHECK(auroraMoeAffineGroupedGemm(
                            aPtr, static_cast<const uint32_t*>(dW.ptr),
                            static_cast<const float*>(dS.ptr), static_cast<const float*>(dB.ptr),
                            dC.ptr, static_cast<const int32_t*>(dOff.ptr), dt, numExperts, K, N,
                            bits, gs, stream));
                        CHECK(hipStreamSynchronize(stream));

                        std::vector<uint8_t> cBytes(size_t(totalTokens) * N * eb);
                        dC.download(cBytes.data(), cBytes.size());
                        auto got = unpackDtype(cBytes, dt);

                        double maxErr = 0.0, maxRef = 1.0;
                        for (int e = 0; e < numExperts; ++e) {
                            for (int r = offsets[e]; r < offsets[e + 1]; ++r) {
                                for (int c = 0; c < N; ++c) {
                                    double sum = 0.0;
                                    for (int kk = 0; kk < K; ++kk) {
                                        sum += double(aRt[size_t(r * K + kk)]) *
                                               wDq[size_t((e * N + c) * K + kk)];
                                    }
                                    double err = std::abs(double(got[size_t(r * N + c)]) - sum);
                                    maxErr = std::max(maxErr, err);
                                    maxRef = std::max(maxRef, std::abs(sum));
                                }
                            }
                        }
                        double tol = dtypeTol(dt, maxRef) + 1e-3;
                        if (maxErr > tol) {
                            std::fprintf(stderr,
                                         "moe_affine %s %s q%d gs%d unalignedA=%d FAIL: maxErr=%.6g tol=%.6g\n",
                                         tc.tag, dtypeName(dt), bits, gs, variant, maxErr, tol);
                            std::exit(1);
                        }
                    }
                    std::printf("moe_affine %-11s %-4s q%d gs%d PASS\n",
                                tc.tag, dtypeName(dt), bits, gs);
                }
            }
        }
    }
}

void testNonNaxSwa(hipStream_t stream) {
    std::mt19937 rng(606);
    const std::vector<int32_t> cuQ{0, 19, 34};
    const std::vector<int32_t> cuKV{0, 23, 38};
    const int batch = 2, heads = 8, kvHeads = 2;
    const int maxQ = 19, maxKV = 23;
    const int totalQ = cuQ.back(), totalKV = cuKV.back();

    DevBuf dCuQ(cuQ.size() * 4u), dCuKV(cuKV.size() * 4u);
    dCuQ.upload(cuQ.data(), cuQ.size() * 4u);
    dCuKV.upload(cuKV.data(), cuKV.size() * 4u);

    for (hipDataType dt : {HIP_R_16F, HIP_R_16BF}) {
        for (int dim : {64, 128, 256}) {
            for (int causal : {0, 1}) {
                for (int window : {0, 5}) {
                    const float scale = 1.0f / std::sqrt(float(dim));
                    auto qF = makeRandom(size_t(totalQ) * heads * dim, rng, -1.0f, 1.0f);
                    auto kF = makeRandom(size_t(totalKV) * kvHeads * dim, rng, -1.0f, 1.0f);
                    auto vF = makeRandom(size_t(totalKV) * kvHeads * dim, rng, -1.0f, 1.0f);

                    auto qBytes = packDtype(qF, dt);
                    auto kBytes = packDtype(kF, dt);
                    auto vBytes = packDtype(vF, dt);
                    auto qRt = unpackDtype(qBytes, dt);
                    auto kRt = unpackDtype(kBytes, dt);
                    auto vRt = unpackDtype(vBytes, dt);

                    DevBuf dQ(qBytes.size()), dK(kBytes.size()), dV(vBytes.size());
                    DevBuf dO(qBytes.size()), dLse(size_t(totalQ) * heads * 4u);
                    dQ.upload(qBytes.data(), qBytes.size());
                    dK.upload(kBytes.data(), kBytes.size());
                    dV.upload(vBytes.data(), vBytes.size());

                    CHECK(auroraFlashAttentionVarlenForward(
                        dQ.ptr, dK.ptr, dV.ptr, dO.ptr, static_cast<float*>(dLse.ptr),
                        static_cast<const int32_t*>(dCuQ.ptr),
                        static_cast<const int32_t*>(dCuKV.ptr), dt, batch, heads, kvHeads, maxQ,
                        maxKV, dim, scale, causal, window, stream));
                    CHECK(hipStreamSynchronize(stream));

                    std::vector<uint8_t> oBytes(qBytes.size());
                    std::vector<float> gotLse(size_t(totalQ) * heads);
                    dO.download(oBytes.data(), oBytes.size());
                    dLse.download(gotLse.data(), gotLse.size() * 4u);
                    auto gotO = unpackDtype(oBytes, dt);

                    double maxErr = 0.0, maxLseErr = 0.0;
                    const int group = heads / kvHeads;
                    for (int b = 0; b < batch; ++b) {
                        int nq = cuQ[b + 1] - cuQ[b];
                        int nk = cuKV[b + 1] - cuKV[b];
                        for (int h = 0; h < heads; ++h) {
                            int hk = h / group;
                            for (int r = 0; r < nq; ++r) {
                                int left = r - std::min(r, window);
                                int limit = std::min(nk, r + 1 + (causal ? 0 : window));
                                std::vector<double> scores;
                                double peak = -1e300;
                                for (int j = left; j < limit; ++j) {
                                    double dot = 0.0;
                                    for (int d = 0; d < dim; ++d) {
                                        dot += double(qRt[size_t(((cuQ[b] + r) * heads + h) * dim + d)]) *
                                               double(kRt[size_t(((cuKV[b] + j) * kvHeads + hk) * dim + d)]);
                                    }
                                    double s = dot * double(scale);
                                    scores.push_back(s);
                                    peak = std::max(peak, s);
                                }
                                double mass = 0.0;
                                std::vector<double> acc(size_t(dim), 0.0);
                                for (int j = left; j < limit; ++j) {
                                    double w = std::exp(scores[size_t(j - left)] - peak);
                                    mass += w;
                                    for (int d = 0; d < dim; ++d) {
                                        acc[size_t(d)] +=
                                            w * double(vRt[size_t(((cuKV[b] + j) * kvHeads + hk) * dim + d)]);
                                    }
                                }
                                double refLse = mass > 0.0 ? (peak + std::log(mass)) : 0.0;
                                maxLseErr = std::max(maxLseErr,
                                                     std::abs(double(gotLse[size_t((cuQ[b] + r) * heads + h)]) - refLse));
                                for (int d = 0; d < dim; ++d) {
                                    double expected = mass > 0.0 ? (acc[size_t(d)] / mass) : 0.0;
                                    double got = double(gotO[size_t(((cuQ[b] + r) * heads + h) * dim + d)]);
                                    maxErr = std::max(maxErr, std::abs(got - expected));
                                }
                            }
                        }
                    }
                    double tol = dt == HIP_R_16F ? 3e-3 : 2e-2;
                    if (maxErr > tol || maxLseErr > 5e-3) {
                        std::fprintf(stderr,
                                     "non_nax_swa %s D=%d causal=%d win=%d FAIL: out=%.6g lse=%.6g\n",
                                     dtypeName(dt), dim, causal, window, maxErr, maxLseErr);
                        std::exit(1);
                    }
                }
            }
            std::printf("non_nax_swa %-4s D=%d causal={0,1} win={0,5} GQA=4 PASS\n",
                        dtypeName(dt), dim);
        }
    }
}

void testValidationAndEdgeCases(hipStream_t stream) {
    const int numExperts = 2, K = 64, N = 32;
    const std::vector<int32_t> offsets{0, 0, 0};
    DevBuf dOff(offsets.size() * 4u);
    dOff.upload(offsets.data(), offsets.size() * 4u);
    DevBuf dB(size_t(numExperts) * N * K * sizeof(float));
    DevBuf dW(size_t(numExperts) * N * (K / 8) * sizeof(uint32_t));
    DevBuf dS(size_t(numExperts) * N * (K / 32) * sizeof(float));
    DevBuf dBi(size_t(numExperts) * N * (K / 32) * sizeof(float));
    DevBuf dAC(size_t(K) * sizeof(float));

    // Asymmetric null pointers on A / C must return hipErrorInvalidDevicePointer;
    // both null returns hipSuccess.
    auto checkRc = [](hipError_t got, hipError_t want, const char* what) {
        if (got != want) {
            std::fprintf(stderr, "%s FAIL: got=%d (%s) want=%d (%s)\n", what, int(got),
                         hipGetErrorString(got), int(want), hipGetErrorString(want));
            std::exit(1);
        }
    };

    checkRc(auroraMoeSortedGroupedGemm(dAC.ptr, dB.ptr, nullptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, numExperts,
                                       K, N, 1.0f, 0.0f, 4, stream),
            hipErrorInvalidDevicePointer, "moe_sorted A!=null C==null");
    checkRc(auroraMoeSortedGroupedGemm(nullptr, dB.ptr, dAC.ptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, numExperts,
                                       K, N, 1.0f, 0.0f, 4, stream),
            hipErrorInvalidDevicePointer, "moe_sorted A==null C!=null");
    checkRc(auroraMoeSortedGroupedGemm(nullptr, dB.ptr, nullptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, numExperts,
                                       K, N, 1.0f, 0.0f, 4, stream),
            hipSuccess, "moe_sorted A==null C==null");

    checkRc(auroraMoeAffineGroupedGemm(dAC.ptr, static_cast<const uint32_t*>(dW.ptr),
                                       static_cast<const float*>(dS.ptr),
                                       static_cast<const float*>(dBi.ptr), nullptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, numExperts,
                                       K, N, 4, 32, stream),
            hipErrorInvalidDevicePointer, "moe_affine A!=null C==null");
    checkRc(auroraMoeAffineGroupedGemm(nullptr, static_cast<const uint32_t*>(dW.ptr),
                                       static_cast<const float*>(dS.ptr),
                                       static_cast<const float*>(dBi.ptr), dAC.ptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, numExperts,
                                       K, N, 4, 32, stream),
            hipErrorInvalidDevicePointer, "moe_affine A==null C!=null");
    checkRc(auroraMoeAffineGroupedGemm(nullptr, static_cast<const uint32_t*>(dW.ptr),
                                       static_cast<const float*>(dS.ptr),
                                       static_cast<const float*>(dBi.ptr), nullptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, numExperts,
                                       K, N, 4, 32, stream),
            hipSuccess, "moe_affine A==null C==null");

    // 32-bit element index overflow checks must return hipErrorInvalidValue.
    checkRc(auroraAffineQuantize(dAC.ptr, static_cast<uint32_t*>(dW.ptr),
                                 static_cast<float*>(dS.ptr), static_cast<float*>(dBi.ptr),
                                 HIP_R_32F, 131072, 65536, 4, 32, stream),
            hipErrorInvalidValue, "affine_quant u32 overflow");
    checkRc(auroraLinearAffineForward(dAC.ptr, static_cast<const uint32_t*>(dW.ptr),
                                      static_cast<const float*>(dS.ptr),
                                      static_cast<const float*>(dBi.ptr), nullptr, dAC.ptr,
                                      HIP_R_32F, 131072, 65536, 32, 4, 32, stream),
            hipErrorInvalidValue, "linear_affine m*n u32 overflow");
    checkRc(auroraLinearInt8ActForward(dAC.ptr, static_cast<const int8_t*>(dW.ptr),
                                       static_cast<const float*>(dS.ptr), nullptr, dAC.ptr,
                                       HIP_R_32F, 131072, 65536, 32, 32, stream),
            hipErrorInvalidValue, "linear_i8 m*n u32 overflow");
    checkRc(auroraMoeSortedGroupedGemm(dAC.ptr, dB.ptr, dAC.ptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, 16,
                                       16384, 16384, 1.0f, 0.0f, 4, stream),
            hipErrorInvalidValue, "moe_sorted E*N*K u32 overflow");
    checkRc(auroraMoeAffineGroupedGemm(dAC.ptr, static_cast<const uint32_t*>(dW.ptr),
                                       static_cast<const float*>(dS.ptr),
                                       static_cast<const float*>(dBi.ptr), dAC.ptr,
                                       static_cast<const int32_t*>(dOff.ptr), HIP_R_32F, 256,
                                       262144, 512, 4, 32, stream),
            hipErrorInvalidValue, "moe_affine E*N*wordsPerRow u32 overflow");

    // Non-finite group in auroraAffineQuantize emits scale=0, bias=0, packed=0 consistently.
    std::vector<float> hNan(32, 1.0f);
    hNan[7] = std::numeric_limits<float>::quiet_NaN();
    DevBuf dNanSrc(hNan.size() * 4u), dNanP(4u * 4u), dNanS(4u), dNanBi(4u);
    dNanSrc.upload(hNan.data(), hNan.size() * 4u);
    CHECK(auroraAffineQuantize(dNanSrc.ptr, static_cast<uint32_t*>(dNanP.ptr),
                               static_cast<float*>(dNanS.ptr), static_cast<float*>(dNanBi.ptr),
                               HIP_R_32F, 1, 32, 4, 32, stream));
    CHECK(hipStreamSynchronize(stream));
    float sc = -1.0f, bi = -1.0f;
    uint32_t packed[4]{1u, 1u, 1u, 1u};
    dNanS.download(&sc, sizeof(sc));
    dNanBi.download(&bi, sizeof(bi));
    dNanP.download(packed, sizeof(packed));
    if (sc != 0.0f || bi != 0.0f || packed[0] || packed[1] || packed[2] || packed[3]) {
        std::fprintf(stderr, "affine_quant NaN group FAIL: sc=%g bi=%g p0=0x%x\n", sc, bi,
                     packed[0]);
        std::exit(1);
    }

    std::puts("validation_and_edge_cases PASS");
}

} // namespace

int main() {
    setenv("AURORA_HIP_FORCE_NON_NAX_SWA", "1", 0);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    const auto caps = aurora::coopMatrixCaps();
    std::printf("%s coopMask=0x%x sg=%u disableCoop=%s forceSwa=%s\n",
                props.name, caps.mask, caps.subgroupSize,
                std::getenv("AURORA_HIP_DISABLE_COOPMAT") ? std::getenv("AURORA_HIP_DISABLE_COOPMAT") : "0",
                std::getenv("AURORA_HIP_FORCE_NON_NAX_SWA") ? std::getenv("AURORA_HIP_FORCE_NON_NAX_SWA") : "0");

    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream));

    testAffineQuantDequant(stream);
    testLinearAffine(stream);
    testInt8Act(stream);
    testMoeSorted(stream);
    testMoeAffine(stream);
    testNonNaxSwa(stream);
    testValidationAndEdgeCases(stream);

    CHECK(hipStreamDestroy(stream));
    std::puts("ALL quant_nax / moe_sorted / non_nax_swa tests PASSED");
    return 0;
}
