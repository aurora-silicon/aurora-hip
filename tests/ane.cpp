// SPDX-License-Identifier: MIT
// Unit and parity tests for libaurora_ane:
//  - Analytical GPU+ANE bandwidth contention calibration model
//  - Surface layout math
//  - Live Vulkan GPU parity for pack/unpack (FP32/BF16/FP16, odd shapes,
//    accumulate=1, subviews) and zero-transpose SwiGLU / GeGLU / GELU-ERF
//  - Direct pure-Rust H16/H17 HWX compilation (when AURORA_HAS_LILY_ANE)
//  - Live M4/M5 ANE execution & concurrent split parity (when available)
#include "../src/ane/calibration.hpp"
#include "../src/ane/interop_kernels.hpp"
#include <algorithm>
#include <aurora/ane.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <limits>
#include <vector>

#ifdef AURORA_HAS_LILY_ANE
#include <lily_ane.h>
#endif

namespace {

using BF = hip_bfloat16;
using Half = _Float16;

#define REQUIRE(x)                                                                                 \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #x);                            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define OK(x)                                                                                      \
    do {                                                                                           \
        auto err = (x);                                                                            \
        if (err != hipSuccess) {                                                                   \
            std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #x, hipGetErrorString(err));       \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

template <class T> struct DeviceBuf {
    T* p = nullptr;
    size_t n = 0;

    explicit DeviceBuf(size_t count) : n(count) {
        OK(hipMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(1, n) * sizeof(T)));
    }
    DeviceBuf(const DeviceBuf&) = delete;
    ~DeviceBuf() {
        if (p) {
            OK(hipFree(p));
        }
    }

    void put(const std::vector<T>& v, size_t off = 0) {
        REQUIRE(off + v.size() <= n);
        OK(hipMemcpy(p + off, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    }

    std::vector<T> get(size_t off = 0, size_t count = 0) const {
        if (count == 0) {
            count = n;
        }
        REQUIRE(off + count <= n);
        std::vector<T> out(count);
        OK(hipMemcpy(out.data(), p + off, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }

    void zero() { OK(hipMemset(p, 0, n * sizeof(T))); }
};

template <class T> std::vector<T> randomVec(size_t n, uint32_t seed, float amp = 2.0f) {
    std::vector<T> out(n);
    for (auto& x : out) {
        seed = 1664525u * seed + 1013904223u;
        const float v = (static_cast<float>(seed >> 8) / 8388608.0f - 1.0f) * amp;
        x = static_cast<T>(v);
    }
    return out;
}

double relL2(const std::vector<double>& actual, const std::vector<double>& ref) {
    REQUIRE(actual.size() == ref.size());
    double diff = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = actual[i] - ref[i];
        diff += d * d;
        norm += ref[i] * ref[i];
    }
    return std::sqrt(diff / std::max(norm, 1e-30));
}

template <class T> hipDataType hipType();
template <> hipDataType hipType<float>() { return HIP_R_32F; }
template <> hipDataType hipType<Half>() { return HIP_R_16F; }
template <> hipDataType hipType<BF>() { return HIP_R_16BF; }

template <class T> const char* typeName();
template <> const char* typeName<float>() { return "fp32"; }
template <> const char* typeName<Half>() { return "fp16"; }
template <> const char* typeName<BF>() { return "bf16"; }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

double geluTanh(double x) {
    return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)));
}

double geluErf(double x) {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475244));
}

void testCalibration() {
    // Default shares for H15/H16/H17 and matrix-unit GPUs.
    REQUIRE(std::fabs(auroraAneDefaultChannelShare(15, 0) - 0.78) < 1e-12);
    REQUIRE(std::fabs(auroraAneDefaultChannelShare(16, 0) - 0.84) < 1e-12);
    REQUIRE(std::fabs(auroraAneDefaultChannelShare(17, 0) - 0.80) < 1e-12);
    REQUIRE(std::fabs(auroraAneDefaultChannelShare(17, 1) - 0.50) < 1e-12);

    REQUIRE(std::fabs(auroraAneDefaultTokenShare(15, 0) - 0.70) < 1e-12);
    REQUIRE(std::fabs(auroraAneDefaultTokenShare(16, 0) - 0.75) < 1e-12);
    REQUIRE(std::fabs(auroraAneDefaultTokenShare(17, 0) - 0.75) < 1e-12);
    REQUIRE(std::fabs(auroraAneDefaultTokenShare(17, 1) - 0.55) < 1e-12);

    // Alignment helper.
    REQUIRE(auroraAneAlignSplitUnits(4096, 0.0, 512) == 0);
    REQUIRE(auroraAneAlignSplitUnits(4096, 1.0, 512) == 4096);
    REQUIRE(auroraAneAlignSplitUnits(4096, 0.5, 512) == 2048);
    REQUIRE(auroraAneAlignSplitUnits(4096, 0.84, 512) == 3584);
    REQUIRE(auroraAneAlignSplitUnits(1024, 0.01, 512) == 512);
    REQUIRE(auroraAneAlignSplitUnits(1024, 0.99, 512) == 512);
    REQUIRE(auroraAneAlignSplitUnits(0, 0.5, 512) == 0);

    // Exact analytical two-point contention solver:
    // G(s) = 1000 * (1 - s), A(s) = 500 * s, u = 0.2.
    // Optimal balance: A(s) = G(s) + u * A(s) => 0.8 * 500 * s = 1000 * (1 - s)
    //   => 1400 * s = 1000 => s* = 10/14 = 0.7142857, T* = 357.14ns, gain = 2.8x.
    const double gpuOnly = 1000.0;
    auto makePoint = [](double s, double u) {
        const double g = 1000.0 * (1.0 - s);
        const double a = 500.0 * s;
        return AuroraAneCalibrationPoint{s, a, g, std::max(a, g + u * a)};
    };
    AuroraAneCalibrationPoint low = makePoint(0.4, 0.2);
    AuroraAneCalibrationPoint high = makePoint(0.8, 0.2);
    AuroraAneSplitDecision dec{};
    OK(auroraAneSolveTwoPointSplit(gpuOnly, &low, &high, 0.05, &dec));
    REQUIRE(dec.useAne == 1);
    REQUIRE(std::fabs(dec.contentionFactor - 0.2) < 1e-6);
    REQUIRE(std::fabs(dec.aneShare - (10.0 / 14.0)) < 0.01);
    REQUIRE(dec.predictedGain > 2.5);

    // Negative contention (combinedNs < gpuNs) is clamped to 0.
    AuroraAneCalibrationPoint negLow{0.4, 200.0, 600.0, 580.0};
    AuroraAneCalibrationPoint negHigh{0.8, 400.0, 200.0, 400.0};
    OK(auroraAneSolveTwoPointSplit(gpuOnly, &negLow, &negHigh, 0.05, &dec));
    REQUIRE(dec.contentionFactor >= 0.0);
    REQUIRE(dec.contentionFactor < 1e-9);

    // High minGain threshold rejects ANE.
    OK(auroraAneSolveTwoPointSplit(gpuOnly, &low, &high, 0.90, &dec));
    REQUIRE(dec.useAne == 0);
    REQUIRE(dec.aneShare == 0.0);

    // Degenerate / invalid / noisy inputs are rejected cleanly.
    REQUIRE(auroraAneSolveTwoPointSplit(0.0, &low, &high, 0.05, &dec) == hipErrorInvalidValue);
    REQUIRE(auroraAneSolveTwoPointSplit(gpuOnly, nullptr, &high, 0.05, &dec) ==
            hipErrorInvalidValue);
    AuroraAneCalibrationPoint badOrder = low;
    REQUIRE(auroraAneSolveTwoPointSplit(gpuOnly, &high, &badOrder, 0.05, &dec) ==
            hipErrorInvalidValue);
    AuroraAneCalibrationPoint nonMonoGpu{0.8, 400.0, 700.0, 700.0};
    REQUIRE(auroraAneSolveTwoPointSplit(gpuOnly, &low, &nonMonoGpu, 0.05, &dec) ==
            hipErrorInvalidValue);
    AuroraAneCalibrationPoint nonMonoAne{0.8, 100.0, 200.0, 200.0};
    REQUIRE(auroraAneSolveTwoPointSplit(gpuOnly, &low, &nonMonoAne, 0.05, &dec) ==
            hipErrorInvalidValue);

    // Explicit share <= 0 must return 0 ANE rows even for m < minSplitRows or !dmabufSync.
    REQUIRE(aurora::ane::computeTokenSplitAneRows(true, AURORA_ANE_SPLIT_EXPLICIT,
                                                  0.75, 0.0, 64, 64, 128, 64) == 0);
    REQUIRE(aurora::ane::computeTokenSplitAneRows(false, AURORA_ANE_SPLIT_EXPLICIT,
                                                  0.75, 0.0, 64, 64, 128, 32) == 0);
    REQUIRE(aurora::ane::computeTokenSplitAneRows(true, AURORA_ANE_SPLIT_EXPLICIT,
                                                  0.75, -0.25, 64, 64, 128, 32) == 0);

    std::printf("[PASS] calibration\n");
}

void testSurfaceLayout() {
    REQUIRE(auroraAneSurfaceRowStrideBytes(0) == 0);
    REQUIRE(auroraAneSurfaceRowStrideBytes(1) == 64);
    REQUIRE(auroraAneSurfaceRowStrideBytes(32) == 64);
    REQUIRE(auroraAneSurfaceRowStrideBytes(33) == 128);
    REQUIRE(auroraAneSurfaceRowStrideBytes(37) == 128);
    REQUIRE(auroraAneSurfaceRowStrideBytes(256) == 512);
    REQUIRE(auroraAneSurfaceRowStrideBytes(512) == 1024);

    REQUIRE(auroraAneSurfaceAllocBytes(0, 64) == 0);
    REQUIRE(auroraAneSurfaceAllocBytes(64, 0) == 0);
    REQUIRE(auroraAneSurfaceAllocBytes(1, 1) == 16384);
    REQUIRE(auroraAneSurfaceAllocBytes(95, 37) == 16384);
    REQUIRE(auroraAneSurfaceAllocBytes(256, 64) == 32768);
    REQUIRE(auroraAneSurfaceAllocBytes(257, 64) == 49152);

    // 32-bit element-count overflow guard on packSurface.
    const void* dummyIn = reinterpret_cast<const void*>(uintptr_t(0x1000));
    void* dummyOut = reinterpret_cast<void*>(uintptr_t(0x2000));
    const size_t hugeM = 65536u;
    const size_t hugeC = 65536u; // hugeM * hugeC = 2^32 > UINT32_MAX
    REQUIRE(auroraAnePackSurface(dummyIn, dummyOut, HIP_R_16F, hugeM, hugeC,
                                 auroraAneSurfaceRowStrideBytes(hugeM), nullptr) ==
            hipErrorInvalidValue);

    std::printf("[PASS] surface layout\n");
}

template <class T>
void testPackUnpack(hipStream_t stream, size_t m, size_t channels, size_t rowOffset = 0) {
    const size_t strideBytes = auroraAneSurfaceRowStrideBytes(m);
    const size_t strideU16 = strideBytes / 2u;
    const size_t surfElems = channels * strideU16;
    const size_t srcElems = m * channels;

    const size_t totalSrcElems = (m + rowOffset) * channels;
    std::vector<T> hostSrc = randomVec<T>(totalSrcElems, 12345u + uint32_t(m * 31 + channels));
    std::vector<T> hostInitDst = randomVec<T>(srcElems, 67890u + uint32_t(m * 17 + channels), 1.0f);

    DeviceBuf<T> dSrc(totalSrcElems);
    DeviceBuf<Half> dSurf(surfElems);
    DeviceBuf<T> dDst(srcElems);
    dSrc.put(hostSrc);
    dSurf.zero();
    dDst.put(hostInitDst);

    const T* srcPtr = dSrc.p + rowOffset * channels;
    OK(auroraAnePackSurface(srcPtr, dSurf.p, hipType<T>(), m, channels, strideBytes, stream));
    OK(auroraAneUnpackSurface(dSurf.p, dDst.p, hipType<T>(), m, channels, strideBytes,
                              /*accumulate=*/0, stream));
    OK(hipStreamSynchronize(stream));

    const std::vector<Half> surfHost = dSurf.get();
    const std::vector<T> dstHost = dDst.get();

    // Check packed surface layout & unpacked round-trip against FP64 CPU reference.
    std::vector<double> refSurf(channels * m);
    std::vector<double> gotSurf(channels * m);
    std::vector<double> refDst(srcElems);
    std::vector<double> gotDst(srcElems);
    for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < channels; ++c) {
            const float x = static_cast<float>(hostSrc[(r + rowOffset) * channels + c]);
            const Half h = static_cast<Half>(x);
            refSurf[c * m + r] = static_cast<double>(static_cast<float>(h));
            gotSurf[c * m + r] = static_cast<double>(static_cast<float>(surfHost[c * strideU16 + r]));
            refDst[r * channels + c] = static_cast<double>(static_cast<float>(static_cast<T>(static_cast<float>(h))));
            gotDst[r * channels + c] = static_cast<double>(static_cast<float>(dstHost[r * channels + c]));
        }
    }
    REQUIRE(relL2(gotSurf, refSurf) < 1e-6);
    REQUIRE(relL2(gotDst, refDst) < 1e-6);

    // Verify accumulate = 1.
    dDst.put(hostInitDst);
    OK(auroraAneUnpackSurface(dSurf.p, dDst.p, hipType<T>(), m, channels, strideBytes,
                              /*accumulate=*/1, stream));
    OK(hipStreamSynchronize(stream));
    const std::vector<T> accHost = dDst.get();
    std::vector<double> refAcc(srcElems);
    std::vector<double> gotAcc(srcElems);
    for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < channels; ++c) {
            const size_t idx = r * channels + c;
            const double val = static_cast<double>(static_cast<float>(surfHost[c * strideU16 + r]));
            const double prev = static_cast<double>(static_cast<float>(hostInitDst[idx]));
            refAcc[idx] = prev + val;
            gotAcc[idx] = static_cast<double>(static_cast<float>(accHost[idx]));
        }
    }
    const double accTol = hipType<T>() == HIP_R_32F ? 1e-5
                          : hipType<T>() == HIP_R_16F ? 2e-3
                                                      : 2e-2;
    REQUIRE(relL2(gotAcc, refAcc) <= accTol);
    std::printf("[PASS] pack/unpack %s %zux%zu (rowOff=%zu)\n",
                typeName<T>(), m, channels, rowOffset);
}

void testSurfaceActivations(hipStream_t stream) {
    const size_t m = 37;
    const size_t ff = 95;
    const size_t strideBytes = auroraAneSurfaceRowStrideBytes(m);
    const size_t strideU16 = strideBytes / 2u;

    // Fused [gate; up] surface (gate == up, upChannelOffset == ff).
    std::vector<Half> fused = randomVec<Half>(2 * ff * strideU16, 1111u, 3.0f);
    std::vector<Half> upSep = randomVec<Half>(ff * strideU16, 2222u, 3.0f);

    DeviceBuf<Half> dFused(fused.size());
    DeviceBuf<Half> dUpSep(upSep.size());
    DeviceBuf<Half> dDst(ff * strideU16);
    dFused.put(fused);
    dUpSep.put(upSep);

    auto checkGated = [&](bool isSwiglu, bool splitSurf) {
        dDst.zero();
        const Half* upPtr = splitSurf ? dUpSep.p : dFused.p;
        const size_t upOff = splitSurf ? 0u : ff;
        const auto& upHost = splitSurf ? upSep : fused;
        if (isSwiglu) {
            OK(auroraAneSurfaceSwiglu(dFused.p, strideBytes, upPtr, strideBytes, upOff,
                                      dDst.p, strideBytes, m, ff, stream));
        } else {
            OK(auroraAneSurfaceGeglu(dFused.p, strideBytes, upPtr, strideBytes, upOff,
                                     dDst.p, strideBytes, m, ff, stream));
        }
        OK(hipStreamSynchronize(stream));
        const auto got = dDst.get();
        std::vector<double> gotV(m * ff);
        std::vector<double> refV(m * ff);
        for (size_t c = 0; c < ff; ++c) {
            for (size_t r = 0; r < m; ++r) {
                const double g = static_cast<double>(static_cast<float>(fused[c * strideU16 + r]));
                const double u = static_cast<double>(static_cast<float>(upHost[(upOff + c) * strideU16 + r]));
                const double y = (isSwiglu ? silu(g) : geluTanh(g)) * u;
                refV[c * m + r] = y;
                gotV[c * m + r] = static_cast<double>(static_cast<float>(got[c * strideU16 + r]));
            }
        }
        const double err = relL2(gotV, refV);
        REQUIRE(err < 2e-3);
        std::printf("[PASS] %s (%s) relL2=%.3e\n",
                    isSwiglu ? "swiglu" : "geglu",
                    splitSurf ? "split" : "fused", err);
    };

    checkGated(true, false);
    checkGated(true, true);
    checkGated(false, false);
    checkGated(false, true);

    // GELU-ERF over wide input range.
    std::vector<Half> xSurf(ff * strideU16);
    for (size_t c = 0; c < ff; ++c) {
        for (size_t r = 0; r < m; ++r) {
            const float v = -6.0f + 12.0f * (static_cast<float>(c * m + r) / static_cast<float>(ff * m));
            xSurf[c * strideU16 + r] = static_cast<Half>(v);
        }
    }
    DeviceBuf<Half> dX(xSurf.size());
    dX.put(xSurf);
    dDst.zero();
    OK(auroraAneSurfaceGeluErf(dX.p, strideBytes, dDst.p, strideBytes, m, ff, stream));
    OK(hipStreamSynchronize(stream));
    const auto gotGelu = dDst.get();
    std::vector<double> gotG(m * ff);
    std::vector<double> refG(m * ff);
    for (size_t c = 0; c < ff; ++c) {
        for (size_t r = 0; r < m; ++r) {
            const double x = static_cast<double>(static_cast<float>(xSurf[c * strideU16 + r]));
            refG[c * m + r] = geluErf(x);
            gotG[c * m + r] = static_cast<double>(static_cast<float>(gotGelu[c * strideU16 + r]));
        }
    }
    const double errGelu = relL2(gotG, refG);
    REQUIRE(errGelu < 2e-3);
    std::printf("[PASS] gelu_erf relL2=%.3e\n", errGelu);
}

void testFrozenLinearFallback(hipblasHandle_t blas, hipStream_t stream) {
    const size_t tokens = 32;
    const size_t inF = 64;
    const size_t outF = 48;
    const auto xHost = randomVec<float>(tokens * inF, 303u, 0.5f);
    const auto wHost = randomVec<float>(outF * inF, 404u, 0.5f);
    const auto dyHost = randomVec<float>(tokens * outF, 505u, 0.5f);

    auroraAneFrozenLinear_t fl = nullptr;
    OK(auroraAneFrozenLinearCreate(/*chunkM=*/32, inF, outF, wHost.data(), nullptr,
                                   HIP_R_32F, AURORA_ANE_QUANT_FP16,
                                   /*compileBackwardTranspose=*/1,
                                   /*minAneTokens=*/16, &fl));
    REQUIRE(fl != nullptr);

    DeviceBuf<float> dX(xHost.size());
    DeviceBuf<float> dW(wHost.size());
    DeviceBuf<float> dY(tokens * outF);
    DeviceBuf<float> dDy(dyHost.size());
    DeviceBuf<float> dDx(tokens * inF);
    dX.put(xHost);
    dW.put(wHost);
    dDy.put(dyHost);

    OK(auroraAneFrozenLinearForward(fl, blas, dX.p, dW.p, nullptr, dY.p, HIP_R_32F,
                                    tokens, AURORA_ANE_SPLIT_GPU_ONLY, 0.0, stream));
    OK(auroraAneFrozenLinearBackwardInput(fl, blas, dDy.p, dW.p, dDx.p, HIP_R_32F,
                                          tokens, AURORA_ANE_SPLIT_GPU_ONLY, 0.0, stream));
    OK(hipStreamSynchronize(stream));

    const auto yGot = dY.get();
    const auto dxGot = dDx.get();

    std::vector<double> yGotD(yGot.begin(), yGot.end());
    std::vector<double> yRefD(tokens * outF, 0.0);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t o = 0; o < outF; ++o) {
            double acc = 0.0;
            for (size_t k = 0; k < inF; ++k) {
                acc += double(xHost[t * inF + k]) * double(wHost[o * inF + k]);
            }
            yRefD[t * outF + o] = acc;
        }
    }
    REQUIRE(relL2(yGotD, yRefD) < 1e-4);

    std::vector<double> dxGotD(dxGot.begin(), dxGot.end());
    std::vector<double> dxRefD(tokens * inF, 0.0);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t k = 0; k < inF; ++k) {
            double acc = 0.0;
            for (size_t o = 0; o < outF; ++o) {
                acc += double(dyHost[t * outF + o]) * double(wHost[o * inF + k]);
            }
            dxRefD[t * inF + k] = acc;
        }
    }
    REQUIRE(relL2(dxGotD, dxRefD) < 1e-4);
    auroraAneFrozenLinearDestroy(fl);
    std::printf("[PASS] frozen linear GPU fallback (fwd + bwd dX)\n");
}

template <class T>
void testFrozenLinearBias(hipblasHandle_t blas, hipStream_t stream, double tol) {
    const size_t tokens = 37;
    const size_t inF = 64;
    const size_t outF = 53;
    const auto xHost = randomVec<T>(tokens * inF, 601u, 0.5f);
    const auto wHost = randomVec<T>(outF * inF, 602u, 0.5f);
    const auto bHost = randomVec<T>(outF, 603u, 0.5f);

    auroraAneFrozenLinear_t fl = nullptr;
    OK(auroraAneFrozenLinearCreate(/*chunkM=*/32, inF, outF, wHost.data(), bHost.data(),
                                   hipType<T>(), AURORA_ANE_QUANT_FP16,
                                   /*compileBackwardTranspose=*/0,
                                   /*minAneTokens=*/16, &fl));
    REQUIRE(fl != nullptr);

    DeviceBuf<T> dX(xHost.size());
    DeviceBuf<T> dW(wHost.size());
    DeviceBuf<T> dB(bHost.size());
    DeviceBuf<T> dY(tokens * outF);
    dX.put(xHost);
    dW.put(wHost);
    dB.put(bHost);
    dY.zero();

    OK(auroraAneFrozenLinearForward(fl, blas, dX.p, dW.p, dB.p, dY.p, hipType<T>(),
                                    tokens, AURORA_ANE_SPLIT_GPU_ONLY, 0.0, stream));
    OK(hipStreamSynchronize(stream));
    const auto yGot = dY.get();

    std::vector<double> yGotD(tokens * outF);
    std::vector<double> yRefD(tokens * outF, 0.0);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t o = 0; o < outF; ++o) {
            double acc = static_cast<double>(static_cast<float>(bHost[o]));
            for (size_t k = 0; k < inF; ++k) {
                acc += static_cast<double>(static_cast<float>(xHost[t * inF + k])) *
                       static_cast<double>(static_cast<float>(wHost[o * inF + k]));
            }
            yRefD[t * outF + o] = acc;
            yGotD[t * outF + o] = static_cast<double>(static_cast<float>(yGot[t * outF + o]));
        }
    }
    const double err = relL2(yGotD, yRefD);
    REQUIRE(err <= tol);

    // Direct addBiasRows check on the same dtype.
    std::vector<T> yDirectInit = randomVec<T>(tokens * outF, 604u, 1.0f);
    dY.put(yDirectInit);
    OK(aurora::ane::addBiasRows(dY.p, dB.p, hipType<T>(), tokens, outF, stream));
    OK(hipStreamSynchronize(stream));
    const auto yDirect = dY.get();
    std::vector<double> directGot(tokens * outF);
    std::vector<double> directRef(tokens * outF);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t o = 0; o < outF; ++o) {
            const size_t idx = t * outF + o;
            directRef[idx] = static_cast<double>(static_cast<float>(yDirectInit[idx])) +
                             static_cast<double>(static_cast<float>(bHost[o]));
            directGot[idx] = static_cast<double>(static_cast<float>(yDirect[idx]));
        }
    }
    REQUIRE(relL2(directGot, directRef) <= tol);

    auroraAneFrozenLinearDestroy(fl);
    std::printf("[PASS] frozen linear + addBiasRows (%s) relL2=%.3e\n", typeName<T>(), err);
}

#ifdef AURORA_HAS_LILY_ANE
void testHwxCompileOnly() {
    const uint32_t chips[2] = {LILY_ANE_CHIP_H16, LILY_ANE_CHIP_H17};
    const size_t m = 64;
    const size_t k = 64;
    const size_t n = 64;
    const size_t ff = 128;

    const auto wF32 = randomVec<float>(n * k, 777u, 0.5f);
    std::vector<uint16_t> wF16(n * k);
    for (size_t i = 0; i < wF32.size(); ++i) {
        const _Float16 h = static_cast<_Float16>(wF32[i]);
        std::memcpy(&wF16[i], &h, sizeof(uint16_t));
    }
    std::vector<int8_t> wQ8(n * k);
    std::vector<float> sQ8(n);
    REQUIRE(lily_ane_quantize_per_channel_int8(wF32.data(), n, k, wQ8.data(), sQ8.data()) ==
            LILY_ANE_OK);
    std::vector<int8_t> wQ4(n * k);
    std::vector<float> sQ4(n);
    REQUIRE(lily_ane_quantize_per_channel_int4(wF32.data(), n, k, wQ4.data(), sQ4.data()) ==
            LILY_ANE_OK);

    const auto gateF32 = randomVec<float>(ff * k, 888u, 0.25f);
    const auto upF32 = randomVec<float>(ff * k, 999u, 0.25f);
    const auto downF32 = randomVec<float>(k * ff, 1010u, 0.25f);
    std::vector<uint16_t> gateF16(gateF32.size()), upF16(upF32.size()), downF16(downF32.size());
    for (size_t i = 0; i < gateF32.size(); ++i) {
        _Float16 g = static_cast<_Float16>(gateF32[i]);
        _Float16 u = static_cast<_Float16>(upF32[i]);
        _Float16 d = static_cast<_Float16>(downF32[i]);
        std::memcpy(&gateF16[i], &g, 2);
        std::memcpy(&upF16[i], &u, 2);
        std::memcpy(&downF16[i], &d, 2);
    }
    lily_ane_weight_matrix_t gMat{LILY_ANE_QUANT_FP16, ff, k, gateF16.data(), nullptr, nullptr, 0, nullptr};
    lily_ane_weight_matrix_t uMat{LILY_ANE_QUANT_FP16, ff, k, upF16.data(), nullptr, nullptr, 0, nullptr};
    lily_ane_weight_matrix_t dMat{LILY_ANE_QUANT_FP16, k, ff, downF16.data(), nullptr, nullptr, 0, nullptr};

    for (uint32_t chip : chips) {
        lily_ane_compiled_t* c = nullptr;
        size_t len = 0;

        REQUIRE(lily_ane_compile_linear_fp16(chip, m, k, n, wF16.data(), nullptr, &c) == LILY_ANE_OK);
        REQUIRE(lily_ane_compiled_hwx_data(c, &len) != nullptr && len > 0);
        lily_ane_compiled_destroy(c);

        REQUIRE(lily_ane_compile_linear_int8(chip, m, k, n, wQ8.data(), sQ8.data(), n, nullptr, &c) ==
                LILY_ANE_OK);
        REQUIRE(lily_ane_compiled_hwx_data(c, &len) != nullptr && len > 0);
        lily_ane_compiled_destroy(c);

        REQUIRE(lily_ane_compile_linear_int4(chip, m, k, n, wQ4.data(), sQ4.data(), n, nullptr, &c) ==
                LILY_ANE_OK);
        REQUIRE(lily_ane_compiled_hwx_data(c, &len) != nullptr && len > 0);
        lily_ane_compiled_destroy(c);

        REQUIRE(lily_ane_compile_swiglu_ffn(chip, m, k, ff, &gMat, &uMat, &dMat, &c) == LILY_ANE_OK);
        REQUIRE(lily_ane_compiled_hwx_data(c, &len) != nullptr && len > 0);
        lily_ane_compiled_destroy(c);

        REQUIRE(lily_ane_compile_geglu_ffn(chip, m, k, ff, &gMat, &uMat, &dMat, &c) == LILY_ANE_OK);
        REQUIRE(lily_ane_compiled_hwx_data(c, &len) != nullptr && len > 0);
        lily_ane_compiled_destroy(c);

        REQUIRE(lily_ane_compile_gelu_mlp(chip, m, k, ff, &uMat, &dMat, &c) == LILY_ANE_OK);
        REQUIRE(lily_ane_compiled_hwx_data(c, &len) != nullptr && len > 0);
        lily_ane_compiled_destroy(c);

        std::printf("[PASS] HWX compile validation H%u (FP16/INT8/INT4 + SwiGLU/GeGLU/GELU)\n", chip);
    }
}
#endif

void testLiveAneHardware(hipblasHandle_t blas, hipStream_t stream) {
    AuroraAneDeviceInfo info{};
    OK(auroraAneGetDeviceInfo(&info));
    if (!info.available || !info.compiledWithLilyAne) {
        std::printf("[SKIP] live ANE hardware tests (available=%d, compiledWithLilyAne=%d)\n",
                    info.available, info.compiledWithLilyAne);
        return;
    }
    std::printf("[INFO] live ANE device=%s chip=H%u abi=%u dmabufSync=%d\n",
                info.devicePath, info.chipFamily, info.abiVersion, info.supportsDmaBufSync);

    const size_t chunkM = 64;
    const size_t m = 128;
    const size_t k = 64;
    const size_t n = 64;
    const size_t ff = 128;

    const auto xHost = randomVec<float>(m * k, 1337u, 0.25f);
    const auto wHost = randomVec<float>(n * k, 7331u, 0.25f);

    auroraAneLinear_t lin = nullptr;
    OK(auroraAneLinearCreate(chunkM, k, n, wHost.data(), nullptr, HIP_R_32F,
                             AURORA_ANE_QUANT_FP16, &lin));
    REQUIRE(auroraAneLinearChunkM(lin) == chunkM);
    REQUIRE(auroraAneLinearResidentBytes(lin) > 0);

    DeviceBuf<float> dX(xHost.size());
    DeviceBuf<float> dW(wHost.size());
    DeviceBuf<float> dY(m * n);
    dX.put(xHost);
    dW.put(wHost);

    // Full ANE execution.
    OK(auroraAneLinearForward(lin, blas, dX.p, dW.p, nullptr, dY.p, HIP_R_32F, m,
                              AURORA_ANE_SPLIT_FULL_ANE, 1.0, stream));
    OK(hipStreamSynchronize(stream));
    const auto yFullAne = dY.get();

    std::vector<double> yRef(m * n, 0.0);
    for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (size_t p = 0; p < k; ++p) {
                acc += double(xHost[r * k + p]) * double(wHost[c * k + p]);
            }
            yRef[r * n + c] = acc;
        }
    }
    REQUIRE(relL2(std::vector<double>(yFullAne.begin(), yFullAne.end()), yRef) < 0.02);

    // Concurrent GPU+ANE split execution.
    dY.zero();
    OK(auroraAneLinearForward(lin, blas, dX.p, dW.p, nullptr, dY.p, HIP_R_32F, m,
                              AURORA_ANE_SPLIT_EXPLICIT, 0.5, stream));
    OK(hipStreamSynchronize(stream));
    const auto ySplit = dY.get();
    REQUIRE(relL2(std::vector<double>(ySplit.begin(), ySplit.end()), yRef) < 0.02);

    // Multi-chunk semaphore ring wrap-around: 1024 / 64 = 16 > kSemRingSlots (12).
    const size_t mLong = 1024;
    const auto xLong = randomVec<float>(mLong * k, 4242u, 0.25f);
    DeviceBuf<float> dXLong(xLong.size());
    DeviceBuf<float> dYLong(mLong * n);
    dXLong.put(xLong);
    dYLong.zero();
    OK(auroraAneLinearForward(lin, blas, dXLong.p, dW.p, nullptr, dYLong.p, HIP_R_32F, mLong,
                              AURORA_ANE_SPLIT_FULL_ANE, 1.0, stream));
    OK(hipStreamSynchronize(stream));
    const auto yLong = dYLong.get();
    std::vector<double> yLongRef(mLong * n, 0.0);
    for (size_t r = 0; r < mLong; ++r) {
        for (size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (size_t p = 0; p < k; ++p) {
                acc += double(xLong[r * k + p]) * double(wHost[c * k + p]);
            }
            yLongRef[r * n + c] = acc;
        }
    }
    REQUIRE(relL2(std::vector<double>(yLong.begin(), yLong.end()), yLongRef) < 0.02);
    auroraAneLinearDestroy(lin);

    // Fused SwiGLU / GeGLU / GELU-ERF MLP subgraphs.
    // Use realistic transformer pre-activation scale (rms(g) ~ 0.94, max ~ 3.4)
    // so activations span the ANE's 33-knot piecewise-linear SiLU/GELU LUT
    // instead of sitting entirely inside the single [-0.5, +0.5] knot interval.
    const auto gHost = randomVec<float>(ff * k, 2020u, 0.35f);
    const auto uHost = randomVec<float>(ff * k, 3030u, 0.35f);
    const auto downHost = randomVec<float>(k * ff, 4040u, 0.35f);
    DeviceBuf<float> dX64(chunkM * k);
    DeviceBuf<float> dY64(chunkM * k);
    const auto x64 = randomVec<float>(chunkM * k, 1337u, 1.0f);
    dX64.put(x64);

    auto testSubgraph = [&](int mode) {
        const char* names[3] = {"SwiGLU", "GeGLU", "GELU-ERF"};
        auroraAneSubgraph_t sub = nullptr;
        if (mode == 0) {
            OK(auroraAneSubgraphCreateSwiglu(chunkM, k, ff, gHost.data(), uHost.data(),
                                             downHost.data(), HIP_R_32F, AURORA_ANE_QUANT_FP16, &sub));
        } else if (mode == 1) {
            OK(auroraAneSubgraphCreateGeglu(chunkM, k, ff, gHost.data(), uHost.data(),
                                            downHost.data(), HIP_R_32F, AURORA_ANE_QUANT_FP16, &sub));
        } else {
            OK(auroraAneSubgraphCreateGeluMlp(chunkM, k, ff, uHost.data(),
                                              downHost.data(), HIP_R_32F, AURORA_ANE_QUANT_FP16, &sub));
        }
        REQUIRE(auroraAneSubgraphResidentBytes(sub) > 0);
        OK(auroraAneSubgraphKick(sub, dX64.p, HIP_R_32F, chunkM, stream));
        OK(auroraAneSubgraphFinish(sub, dY64.p, HIP_R_32F, chunkM, 0, stream));
        OK(hipStreamSynchronize(stream));
        const auto got = dY64.get();

        std::vector<double> mid(chunkM * ff, 0.0);
        for (size_t r = 0; r < chunkM; ++r) {
            for (size_t f = 0; f < ff; ++f) {
                double u = 0.0;
                double g = 0.0;
                for (size_t p = 0; p < k; ++p) {
                    u += double(x64[r * k + p]) * double(uHost[f * k + p]);
                    if (mode != 2) {
                        g += double(x64[r * k + p]) * double(gHost[f * k + p]);
                    }
                }
                mid[r * ff + f] = (mode == 0) ? (silu(g) * u)
                                  : (mode == 1) ? (geluTanh(g) * u)
                                                : geluErf(u);
            }
        }
        std::vector<double> ref(chunkM * k, 0.0);
        for (size_t r = 0; r < chunkM; ++r) {
            for (size_t c = 0; c < k; ++c) {
                double acc = 0.0;
                for (size_t f = 0; f < ff; ++f) {
                    acc += mid[r * ff + f] * double(downHost[c * ff + f]);
                }
                ref[r * k + c] = acc;
            }
        }
        const double err = relL2(std::vector<double>(got.begin(), got.end()), ref);
        std::printf("  [live ANE] %s relL2=%.4e\n", names[mode], err);
        REQUIRE(err < 0.03);
        auroraAneSubgraphDestroy(sub);
    };

    testSubgraph(0);
    testSubgraph(1);
    testSubgraph(2);

    // Live frozen linear (fwd + bwd dX).
    auroraAneFrozenLinear_t fl = nullptr;
    OK(auroraAneFrozenLinearCreate(chunkM, k, n, wHost.data(), nullptr, HIP_R_32F,
                                   AURORA_ANE_QUANT_FP16, 1, 32, &fl));
    dY.zero();
    OK(auroraAneFrozenLinearForward(fl, blas, dX.p, dW.p, nullptr, dY.p, HIP_R_32F, m,
                                    AURORA_ANE_SPLIT_EXPLICIT, 0.5, stream));
    DeviceBuf<float> dDy(m * n);
    DeviceBuf<float> dDx(m * k);
    const auto dyHost = randomVec<float>(m * n, 9090u, 0.25f);
    dDy.put(dyHost);
    OK(auroraAneFrozenLinearBackwardInput(fl, blas, dDy.p, dW.p, dDx.p, HIP_R_32F, m,
                                          AURORA_ANE_SPLIT_EXPLICIT, 0.5, stream));
    OK(hipStreamSynchronize(stream));
    const auto yFl = dY.get();
    const auto dxFl = dDx.get();
    REQUIRE(relL2(std::vector<double>(yFl.begin(), yFl.end()), yRef) < 0.02);

    std::vector<double> dxRef(m * k, 0.0);
    for (size_t r = 0; r < m; ++r) {
        for (size_t p = 0; p < k; ++p) {
            double acc = 0.0;
            for (size_t c = 0; c < n; ++c) {
                acc += double(dyHost[r * n + c]) * double(wHost[c * k + p]);
            }
            dxRef[r * k + p] = acc;
        }
    }
    REQUIRE(relL2(std::vector<double>(dxFl.begin(), dxFl.end()), dxRef) < 0.02);
    auroraAneFrozenLinearDestroy(fl);

    std::printf("[PASS] live ANE hardware (linear, split, subgraphs, frozen fwd/bwd)\n");
}

} // namespace

int main() {
    testCalibration();
    testSurfaceLayout();

#ifdef AURORA_HAS_LILY_ANE
    testHwxCompileOnly();
#endif

    hipStream_t stream = nullptr;
    OK(hipStreamCreate(&stream));

    for (auto [m, c] : std::vector<std::pair<size_t, size_t>>{
             {1, 1}, {33, 31}, {37, 95}, {64, 128}}) {
        testPackUnpack<float>(stream, m, c);
        testPackUnpack<Half>(stream, m, c);
        testPackUnpack<BF>(stream, m, c);
    }
    // Non-zero subview offset test.
    testPackUnpack<float>(stream, 37, 95, 7);
    testPackUnpack<Half>(stream, 37, 95, 7);
    testPackUnpack<BF>(stream, 37, 95, 7);

    testSurfaceActivations(stream);

    hipblasHandle_t blas = nullptr;
    REQUIRE(hipblasCreate(&blas) == HIPBLAS_STATUS_SUCCESS);
    testFrozenLinearFallback(blas, stream);
    testFrozenLinearBias<float>(blas, stream, 1e-4);
    testFrozenLinearBias<Half>(blas, stream, 5e-3);
    testFrozenLinearBias<BF>(blas, stream, 3e-2);
    testLiveAneHardware(blas, stream);
    REQUIRE(hipblasDestroy(blas) == HIPBLAS_STATUS_SUCCESS);

    OK(hipStreamDestroy(stream));
    std::printf("[PASS] all ANE tests succeeded\n");
    return 0;
}
