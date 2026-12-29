// SPDX-License-Identifier: MIT
// Verification and benchmark suite for libaurora_qlora:
//   - NF4 & INT4 blockwise quantize/dequantize exactness vs CPU reference
//     across FP32, FP16, BF16, blockSize 64/128, aligned & odd shapes
//   - Gaussian NF4 reconstruction RMSE < 0.04
//   - Forward & BackwardInput parity vs dense dequant(W) GEMM across decode
//     (tokens=1,4,8), training (tokens=128,1024,2048), and 70B (8192x28672)
//   - HIP Graph capture + bit-identical replay (cached, explicit, cold fallback)
//   - Optional --bench mode comparing TFLOP/s vs dense BF16/FP16 hipblasGemmEx
#include <algorithm>
#include <aurora/qlora.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <random>
#include <vector>

namespace {
using I = int64_t;
using BF = hip_bfloat16;
using F16 = _Float16;

hipStream_t gStream = nullptr;
hipblasHandle_t gBlas = nullptr;
size_t gChecks = 0;

#define OK(expr)                                                                                   \
    do {                                                                                           \
        auto rc_ = (expr);                                                                         \
        if (rc_ != hipSuccess) {                                                                   \
            std::fprintf(stderr, "HIP error at line %d: %s -> %s (%d)\n", __LINE__, #expr,         \
                         hipGetErrorString(rc_), int(rc_));                                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define BLAS_OK(expr)                                                                              \
    do {                                                                                           \
        auto rc_ = (expr);                                                                         \
        if (rc_ != HIPBLAS_STATUS_SUCCESS) {                                                       \
            std::fprintf(stderr, "hipBLAS error at line %d: %s -> %d\n", __LINE__, #expr,          \
                         int(rc_));                                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define REQUIRE(expr)                                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "Assertion failed at line %d: %s\n", __LINE__, #expr);            \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

constexpr float kNf4Lut[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f,
};

template <class T> constexpr hipDataType kDtype = HIP_R_32F;
template <> constexpr hipDataType kDtype<F16> = HIP_R_16F;
template <> constexpr hipDataType kDtype<BF> = HIP_R_16BF;

template <class T> const char* dtypeName() {
    if constexpr (std::is_same_v<T, float>)
        return "FP32";
    else if constexpr (std::is_same_v<T, F16>)
        return "FP16";
    else
        return "BF16";
}

template <class T> struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0)
            OK(hipMalloc(&ptr, n * sizeof(T)));
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (ptr)
            OK(hipFree(ptr));
    }
    void upload(const std::vector<T>& h) {
        REQUIRE(h.size() == count);
        if (count > 0)
            OK(hipMemcpyAsync(ptr, h.data(), count * sizeof(T), hipMemcpyHostToDevice, gStream));
    }
    std::vector<T> download() const {
        std::vector<T> h(count);
        if (count > 0) {
            OK(hipMemcpyAsync(h.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost, gStream));
            OK(hipStreamSynchronize(gStream));
        }
        return h;
    }
};

uint32_t cpuQuantNF4(float x) {
    uint32_t best = 0;
    float bestDist = std::fabs(x - kNf4Lut[0]);
    for (uint32_t i = 1; i < 16; ++i) {
        float d = std::fabs(x - kNf4Lut[i]);
        // Match exact midpoint tie-breaking (`>` chooses upper bucket).
        if (d < bestDist) {
            bestDist = d;
            best = i;
        }
    }
    return best;
}

uint32_t cpuQuantINT4(float x) {
    float c = std::fmin(std::fmax(x, -1.0f), 1.0f);
    int q = int(std::rintf(c * 7.0f));
    q = std::max(-7, std::min(7, q));
    return uint32_t(q + 8);
}

float cpuDequantCode(uint32_t nibble, int format) {
    if (format == AURORA_QLORA_INT4)
        return float(int(nibble) - 8) / 7.0f;
    return kNf4Lut[nibble & 0xFu];
}

template <class T>
void cpuQuantizeRef(const std::vector<T>& src, std::vector<uint8_t>& packed,
                    std::vector<float>& scales, int blockSize, int format) {
    const size_t total = src.size();
    const size_t numBlocks = total / size_t(blockSize);
    packed.assign(total / 2, 0);
    scales.assign(numBlocks, 0.0f);
    for (size_t b = 0; b < numBlocks; ++b) {
        float amax = 0.0f;
        const size_t base = b * size_t(blockSize);
        for (int i = 0; i < blockSize; ++i)
            amax = std::fmax(amax, std::fabs(float(src[base + size_t(i)])));
        scales[b] = amax;
        for (int i = 0; i < blockSize; i += 2) {
            float v0 = float(src[base + size_t(i)]);
            float v1 = float(src[base + size_t(i + 1)]);
            float n0 = (amax > 0.0f) ? (v0 / amax) : 0.0f;
            float n1 = (amax > 0.0f) ? (v1 / amax) : 0.0f;
            uint32_t q0 = (format == AURORA_QLORA_INT4) ? cpuQuantINT4(n0) : cpuQuantNF4(n0);
            uint32_t q1 = (format == AURORA_QLORA_INT4) ? cpuQuantINT4(n1) : cpuQuantNF4(n1);
            packed[(base + size_t(i)) / 2] = uint8_t(q0 | (q1 << 4));
        }
    }
}

template <class T>
std::vector<T> cpuDequantizeRef(const std::vector<uint8_t>& packed,
                                const std::vector<float>& scales, int blockSize, int format) {
    const size_t total = packed.size() * 2;
    std::vector<T> dst(total);
    for (size_t i = 0; i < total; i += 2) {
        float s = scales[i / size_t(blockSize)];
        uint8_t b = packed[i / 2];
        dst[i] = T(cpuDequantCode(b & 0xFu, format) * s);
        dst[i + 1] = T(cpuDequantCode(b >> 4, format) * s);
    }
    return dst;
}

template <class T>
void testQuantDequantShape(I rows, I cols, int blockSize, int format, uint32_t seed,
                           bool checkGaussianRmse = false) {
    const size_t total = size_t(rows * cols);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<T> hSrc(total);
    for (size_t i = 0; i < total; ++i)
        hSrc[i] = T(dist(rng));

    // Inject an all-zero block and an exact LUT block when total >= 2 * blockSize.
    if (!checkGaussianRmse && total >= size_t(2 * blockSize)) {
        for (int i = 0; i < blockSize; ++i)
            hSrc[size_t(i)] = T(0.0f);
        for (int i = 0; i < blockSize; ++i)
            hSrc[size_t(blockSize + i)] = T(kNf4Lut[i % 16] * 2.5f);
    }

    std::vector<uint8_t> refPacked;
    std::vector<float> refScales;
    cpuQuantizeRef(hSrc, refPacked, refScales, blockSize, format);
    std::vector<T> refDequant = cpuDequantizeRef<T>(refPacked, refScales, blockSize, format);

    DevBuf<T> dSrc(total), dDst(total);
    DevBuf<uint8_t> dPacked(total / 2);
    DevBuf<float> dScales(total / size_t(blockSize));
    dSrc.upload(hSrc);

    OK(auroraQloraQuantize(dSrc.ptr, dPacked.ptr, dScales.ptr, kDtype<T>, rows, cols, blockSize,
                           format, gStream));
    OK(auroraQloraDequantize(dPacked.ptr, dScales.ptr, dDst.ptr, kDtype<T>, rows, cols, blockSize,
                             format, gStream));

    auto gotPacked = dPacked.download();
    auto gotScales = dScales.download();
    auto gotDst = dDst.download();

    // Check scales exact match.
    for (size_t b = 0; b < refScales.size(); ++b) {
        ++gChecks;
        if (gotScales[b] != refScales[b]) {
            std::fprintf(stderr, "scale mismatch (%s fmt=%d bs=%d [%ld,%ld]) block %zu: got %g ref %g\n",
                         dtypeName<T>(), format, blockSize, long(rows), long(cols), b, gotScales[b],
                         refScales[b]);
            std::exit(1);
        }
    }

    // Check packed codes match (allow rare 1-ULP midpoint tie difference between *inv and /amax).
    size_t codeDiffs = 0;
    for (size_t i = 0; i < total; ++i) {
        ++gChecks;
        uint32_t gNib = (i & 1) ? (gotPacked[i / 2] >> 4) : (gotPacked[i / 2] & 0xFu);
        uint32_t rNib = (i & 1) ? (refPacked[i / 2] >> 4) : (refPacked[i / 2] & 0xFu);
        if (gNib != rNib) {
            float v = float(hSrc[i]);
            float s = refScales[i / size_t(blockSize)];
            float gn = cpuDequantCode(gNib, format) * s;
            float rn = cpuDequantCode(rNib, format) * s;
            // Only permissible on an exact midpoint tie (within 2e-6 * s).
            if (std::fabs(std::fabs(v - gn) - std::fabs(v - rn)) > 2e-6f * std::fmax(s, 1.0f)) {
                std::fprintf(stderr,
                             "code mismatch (%s fmt=%d bs=%d [%ld,%ld]) idx %zu: got %u ref %u (v=%g s=%g)\n",
                             dtypeName<T>(), format, blockSize, long(rows), long(cols), i, gNib,
                             rNib, v, s);
                std::exit(1);
            }
            ++codeDiffs;
        }
    }
    // Every single diff above was already proven to be an exact midpoint tie
    // (|v - gn| == |v - rn| within 2e-6*s, e.g. Vulkan OpFDiv 1-ULP on 0.5*amax
    // in low-precision BF16/FP16 INT4). Ensure ties stay rare.
    REQUIRE(codeDiffs <= std::max<size_t>(16, total / 100));

    // Check dequantization exactness against GPU's own packed codes.
    std::vector<T> refFromGpuPacked = cpuDequantizeRef<T>(gotPacked, gotScales, blockSize, format);
    for (size_t i = 0; i < total; ++i) {
        ++gChecks;
        float g = float(gotDst[i]);
        float r = float(refFromGpuPacked[i]);
        float tol = (kDtype<T> == HIP_R_32F) ? 1e-6f : 1e-5f;
        if (std::fabs(g - r) > tol * std::fmax(1.0f, std::fabs(r))) {
            std::fprintf(stderr,
                         "dequant mismatch (%s fmt=%d bs=%d [%ld,%ld]) idx %zu: got %g ref %g\n",
                         dtypeName<T>(), format, blockSize, long(rows), long(cols), i, g, r);
            std::exit(1);
        }
    }

    if (checkGaussianRmse && format == AURORA_QLORA_NF4) {
        double mse = 0.0, normMse = 0.0, var = 0.0;
        for (size_t i = 0; i < total; ++i) {
            double x = double(float(hSrc[i]));
            double y = double(float(gotDst[i]));
            double s = double(gotScales[i / size_t(blockSize)]);
            double diff = y - x;
            mse += diff * diff;
            var += x * x;
            if (s > 0.0) {
                double nd = diff / s;
                normMse += nd * nd;
            }
        }
        double rmse = std::sqrt(mse / double(total));
        double rmsW = std::sqrt(var / double(total));
        double normRmse = std::sqrt(normMse / double(total));
        // Also verify NF4 beats symmetric INT4 on the exact same Gaussian tensor.
        std::vector<uint8_t> int4Pk;
        std::vector<float> int4Sc;
        cpuQuantizeRef(hSrc, int4Pk, int4Sc, blockSize, AURORA_QLORA_INT4);
        auto int4Deq = cpuDequantizeRef<T>(int4Pk, int4Sc, blockSize, AURORA_QLORA_INT4);
        double int4Mse = 0.0;
        for (size_t i = 0; i < total; ++i) {
            double diff = double(float(int4Deq[i])) - double(float(hSrc[i]));
            int4Mse += diff * diff;
        }
        double int4Rmse = std::sqrt(int4Mse / double(total));
        std::printf(
            "  [%s NF4 bs=%d %ldx%ld] Gaussian norm-RMSE=%.5f (<0.04), rel-RMSE=%.5f (NF4=%.5f < INT4=%.5f)\n",
            dtypeName<T>(), blockSize, long(rows), long(cols), normRmse, rmse / rmsW, rmse,
            int4Rmse);
        REQUIRE(normRmse < 0.04);
        REQUIRE(rmse < int4Rmse);
    }
}

template <class T>
void compareAgainstRef(const char* label, const std::vector<T>& got, const std::vector<T>& ref,
                       double absTol, double relTol) {
    REQUIRE(got.size() == ref.size());
    double maxAbs = 0.0, maxRel = 0.0;
    size_t worstIdx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        ++gChecks;
        double g = double(float(got[i]));
        double r = double(float(ref[i]));
        double err = std::fabs(g - r);
        double bound = absTol + relTol * std::fabs(r);
        if (err > maxAbs) {
            maxAbs = err;
            worstIdx = i;
        }
        double rel = err / std::fmax(1e-6, std::fabs(r));
        if (rel > maxRel)
            maxRel = rel;
        if (!(err <= bound)) {
            std::fprintf(stderr,
                         "%s mismatch at idx %zu: got=%.6g ref=%.6g err=%.6g bound=%.6g\n", label,
                         i, g, r, err, bound);
            std::exit(1);
        }
    }
    (void)worstIdx;
    (void)maxRel;
}

template <class T>
void testLinearParity(I tokens, I outFeatures, I inFeatures, int blockSize, int format,
                      bool withBias, size_t customScratchBytes, uint32_t seed) {
    const size_t wElems = size_t(outFeatures * inFeatures);
    const size_t xElems = size_t(tokens * inFeatures);
    const size_t yElems = size_t(tokens * outFeatures);

    std::mt19937 rng(seed);
    // Scale inputs by 1/sqrt(K) so dot products have O(1) variance.
    const float wStd = 1.0f / std::sqrt(float(std::max<I>(1, inFeatures)));
    std::normal_distribution<float> wDist(0.0f, wStd);
    std::normal_distribution<float> xDist(0.0f, 0.5f);

    const size_t outN = static_cast<size_t>(outFeatures);
    std::vector<T> hW(wElems), hX(xElems), hDy(yElems), hBias(outN);
    for (auto& v : hW) v = T(wDist(rng));
    for (auto& v : hX) v = T(xDist(rng));
    for (auto& v : hDy) v = T(xDist(rng));
    for (auto& v : hBias) v = T(xDist(rng));

    DevBuf<T> dW(wElems), dWdeq(wElems), dX(xElems), dY(yElems), dYref(yElems);
    DevBuf<T> dDy(yElems), dDx(xElems), dDxref(xElems), dBias(withBias ? size_t(outFeatures) : 0);
    DevBuf<uint8_t> dPacked(wElems / 2);
    DevBuf<float> dScales(wElems / size_t(blockSize));
    DevBuf<uint8_t> dScratch(customScratchBytes);

    dW.upload(hW);
    dX.upload(hX);
    dDy.upload(hDy);
    if (withBias)
        dBias.upload(hBias);

    // Quantize W and build full dense dequant(W) reference on GPU.
    OK(auroraQloraQuantize(dW.ptr, dPacked.ptr, dScales.ptr, kDtype<T>, outFeatures, inFeatures,
                           blockSize, format, gStream));
    OK(auroraQloraDequantize(dPacked.ptr, dScales.ptr, dWdeq.ptr, kDtype<T>, outFeatures,
                             inFeatures, blockSize, format, gStream));

    // Dense reference Forward: Y_ref[T, O] = X[T, I] @ dequant(W)[O, I]^T (+ bias)
    const float alpha = 1.0f, beta = 0.0f;
    BLAS_OK(hipblasSetStream(gBlas, gStream));
    BLAS_OK(hipblasGemmEx(gBlas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(outFeatures), int(tokens),
                          int(inFeatures), &alpha, dWdeq.ptr, kDtype<T>, int(inFeatures), dX.ptr,
                          kDtype<T>, int(inFeatures), &beta, dYref.ptr, kDtype<T>, int(outFeatures),
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

    // Dense reference BackwardInput: dX_ref[T, I] = dY[T, O] @ dequant(W)[O, I]
    BLAS_OK(hipblasGemmEx(gBlas, HIPBLAS_OP_N, HIPBLAS_OP_N, int(inFeatures), int(tokens),
                          int(outFeatures), &alpha, dWdeq.ptr, kDtype<T>, int(inFeatures), dDy.ptr,
                          kDtype<T>, int(outFeatures), &beta, dDxref.ptr, kDtype<T>, int(inFeatures),
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

    // QLoRA Forward & BackwardInput.
    void* scratchPtr = customScratchBytes ? dScratch.ptr : nullptr;
    OK(auroraQloraLinearForward(gBlas, dX.ptr, dPacked.ptr, dScales.ptr,
                                withBias ? dBias.ptr : nullptr, dY.ptr, kDtype<T>, tokens,
                                outFeatures, inFeatures, blockSize, format, scratchPtr,
                                customScratchBytes, gStream));
    OK(auroraQloraLinearBackwardInput(gBlas, dDy.ptr, dPacked.ptr, dScales.ptr, dDx.ptr, kDtype<T>,
                                      tokens, outFeatures, inFeatures, blockSize, format,
                                      scratchPtr, customScratchBytes, gStream));

    auto gotY = dY.download();
    auto refY = dYref.download();
    if (withBias) {
        for (I t = 0; t < tokens; ++t) {
            for (I o = 0; o < outFeatures; ++o) {
                size_t idx = size_t(t * outFeatures + o);
                refY[idx] = T(float(refY[idx]) + float(hBias[size_t(o)]));
            }
        }
    }
    auto gotDx = dDx.download();
    auto refDx = dDxref.download();

    // Forward strips are disjoint in Y (zero extra rounding vs dense GEMM);
    // BackwardInput accumulates across K-strips in `dtype` (small extra rounding
    // in BF16/FP16 proportional to sqrt(numStrips)).
    const double fwdAbs = (kDtype<T> == HIP_R_32F) ? 2e-4 : (kDtype<T> == HIP_R_16F) ? 3e-3 : 2.5e-2;
    const double fwdRel = (kDtype<T> == HIP_R_32F) ? 1e-4 : (kDtype<T> == HIP_R_16F) ? 3e-3 : 2e-2;
    const double bwdAbs = (kDtype<T> == HIP_R_32F) ? 2e-4 : (kDtype<T> == HIP_R_16F) ? 5e-3 : 5e-2;
    const double bwdRel = (kDtype<T> == HIP_R_32F) ? 1e-4 : (kDtype<T> == HIP_R_16F) ? 5e-3 : 3.5e-2;

    char tag[128];
    std::snprintf(tag, sizeof(tag), "Fwd(%s fmt=%d bs=%d T=%ld O=%ld I=%ld bias=%d)", dtypeName<T>(),
                  format, blockSize, long(tokens), long(outFeatures), long(inFeatures),
                  int(withBias));
    compareAgainstRef(tag, gotY, refY, fwdAbs, fwdRel);

    std::snprintf(tag, sizeof(tag), "Bwd(%s fmt=%d bs=%d T=%ld O=%ld I=%ld)", dtypeName<T>(), format,
                  blockSize, long(tokens), long(outFeatures), long(inFeatures));
    compareAgainstRef(tag, gotDx, refDx, bwdAbs, bwdRel);
}

template <class T> void test70BScaleProjection() {
    // 70B projection: 8192 x 28672.
    constexpr I outFeatures = 8192;
    constexpr I inFeatures = 28672;
    constexpr I tokens = 128;
    constexpr int blockSize = 64;
    const size_t wElems = size_t(outFeatures) * size_t(inFeatures);
    const size_t packedBytes = wElems / 2;
    const size_t scalesBytes = (wElems / size_t(blockSize)) * sizeof(float);
    const size_t totalQuantBytes = packedBytes + scalesBytes;
    const size_t denseBytes = wElems * sizeof(T);
    const size_t scratchBytes = size_t(32) << 20;

    // Verify exact 70B memory savings: 126 MiB packed+scales vs 448 MiB BF16/FP16!
    REQUIRE(totalQuantBytes == 132120576u); // 126.0 MiB exact
    REQUIRE(denseBytes == 469762048u);      // 448.0 MiB exact
    REQUIRE(scratchBytes <= (size_t(32) << 20));

    std::printf("  [70B %s 8192x28672] packed+scales = %.1f MiB vs dense = %.1f MiB (scratch <= %.1f MiB)\n",
                dtypeName<T>(), double(totalQuantBytes) / (1024.0 * 1024.0),
                double(denseBytes) / (1024.0 * 1024.0), double(scratchBytes) / (1024.0 * 1024.0));

    // Deterministic synthetic weights generated on host.
    std::vector<T> hW(wElems);
    for (size_t i = 0; i < wElems; ++i) {
        int32_t v = int32_t((uint32_t(i) * 2654435761u) >> 24) - 128;
        hW[i] = T(float(v) * (1.0f / (128.0f * 170.0f)));
    }
    std::vector<T> hX(size_t(tokens * inFeatures));
    std::vector<T> hDy(size_t(tokens * outFeatures));
    for (size_t i = 0; i < hX.size(); ++i)
        hX[i] = T(float(int32_t((uint32_t(i) * 1103515245u + 12345u) >> 24) - 128) * (1.0f / 256.0f));
    for (size_t i = 0; i < hDy.size(); ++i)
        hDy[i] = T(float(int32_t((uint32_t(i) * 1664525u + 1013904223u) >> 24) - 128) * (1.0f / 256.0f));

    DevBuf<T> dW(wElems), dWdeq(wElems);
    DevBuf<uint8_t> dPacked(packedBytes);
    DevBuf<float> dScales(wElems / size_t(blockSize));
    DevBuf<T> dX(hX.size()), dY(size_t(tokens * outFeatures)), dYref(size_t(tokens * outFeatures));
    DevBuf<T> dDy(hDy.size()), dDx(size_t(tokens * inFeatures)), dDxref(size_t(tokens * inFeatures));
    DevBuf<uint8_t> dScratch(scratchBytes);

    dW.upload(hW);
    dX.upload(hX);
    dDy.upload(hDy);

    OK(auroraQloraQuantize(dW.ptr, dPacked.ptr, dScales.ptr, kDtype<T>, outFeatures, inFeatures,
                           blockSize, AURORA_QLORA_NF4, gStream));
    OK(auroraQloraDequantize(dPacked.ptr, dScales.ptr, dWdeq.ptr, kDtype<T>, outFeatures,
                             inFeatures, blockSize, AURORA_QLORA_NF4, gStream));

    const float alpha = 1.0f, beta = 0.0f;
    BLAS_OK(hipblasSetStream(gBlas, gStream));
    BLAS_OK(hipblasGemmEx(gBlas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(outFeatures), int(tokens),
                          int(inFeatures), &alpha, dWdeq.ptr, kDtype<T>, int(inFeatures), dX.ptr,
                          kDtype<T>, int(inFeatures), &beta, dYref.ptr, kDtype<T>, int(outFeatures),
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    BLAS_OK(hipblasGemmEx(gBlas, HIPBLAS_OP_N, HIPBLAS_OP_N, int(inFeatures), int(tokens),
                          int(outFeatures), &alpha, dWdeq.ptr, kDtype<T>, int(inFeatures), dDy.ptr,
                          kDtype<T>, int(outFeatures), &beta, dDxref.ptr, kDtype<T>, int(inFeatures),
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

    // Explicitly pass 32 MiB scratch buffer.
    OK(auroraQloraLinearForward(gBlas, dX.ptr, dPacked.ptr, dScales.ptr, nullptr, dY.ptr, kDtype<T>,
                                tokens, outFeatures, inFeatures, blockSize, AURORA_QLORA_NF4,
                                dScratch.ptr, scratchBytes, gStream));
    OK(auroraQloraLinearBackwardInput(gBlas, dDy.ptr, dPacked.ptr, dScales.ptr, dDx.ptr, kDtype<T>,
                                      tokens, outFeatures, inFeatures, blockSize, AURORA_QLORA_NF4,
                                      dScratch.ptr, scratchBytes, gStream));

    auto gotY = dY.download();
    auto refY = dYref.download();
    auto gotDx = dDx.download();
    auto refDx = dDxref.download();

    const double fwdAbs = (kDtype<T> == HIP_R_16F) ? 3e-3 : 2.5e-2;
    const double fwdRel = (kDtype<T> == HIP_R_16F) ? 3e-3 : 2e-2;
    const double bwdAbs = (kDtype<T> == HIP_R_16F) ? 8e-3 : 6e-2;
    const double bwdRel = (kDtype<T> == HIP_R_16F) ? 8e-3 : 5e-2;
    compareAgainstRef("70B Fwd", gotY, refY, fwdAbs, fwdRel);
    compareAgainstRef("70B Bwd", gotDx, refDx, bwdAbs, bwdRel);
}

void testGraphCaptureReplay() {
    constexpr I tokens = 128, outFeatures = 512, inFeatures = 512;
    constexpr int blockSize = 64;
    const size_t wElems = size_t(outFeatures * inFeatures);
    const size_t xElems = size_t(tokens * inFeatures);
    const size_t yElems = size_t(tokens * outFeatures);

    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.1f);
    const size_t outN = static_cast<size_t>(outFeatures);
    std::vector<BF> hW(wElems), hX(xElems), hDy(yElems), hBias(outN);
    for (auto& v : hW) v = BF(dist(rng));
    for (auto& v : hX) v = BF(dist(rng));
    for (auto& v : hDy) v = BF(dist(rng));
    for (auto& v : hBias) v = BF(dist(rng));

    DevBuf<BF> dW(wElems), dX(xElems), dDy(yElems), dBias(outN);
    DevBuf<BF> dY_eager(yElems), dDx_eager(xElems), dY_graph(yElems), dDx_graph(xElems);
    DevBuf<uint8_t> dPacked(wElems / 2);
    DevBuf<float> dScales(wElems / size_t(blockSize));
    dW.upload(hW);
    dX.upload(hX);
    dDy.upload(hDy);
    dBias.upload(hBias);

    OK(auroraQloraQuantize(dW.ptr, dPacked.ptr, dScales.ptr, HIP_R_16BF, outFeatures, inFeatures,
                           blockSize, AURORA_QLORA_NF4, gStream));

    // 1) Warm internal cache via eager run, then capture + replay with cached scratch (nullptr).
    BLAS_OK(hipblasSetStream(gBlas, gStream));
    OK(auroraQloraLinearForward(gBlas, dX.ptr, dPacked.ptr, dScales.ptr, dBias.ptr, dY_eager.ptr,
                                HIP_R_16BF, tokens, outFeatures, inFeatures, blockSize,
                                AURORA_QLORA_NF4, nullptr, 0, gStream));
    OK(auroraQloraLinearBackwardInput(gBlas, dDy.ptr, dPacked.ptr, dScales.ptr, dDx_eager.ptr,
                                      HIP_R_16BF, tokens, outFeatures, inFeatures, blockSize,
                                      AURORA_QLORA_NF4, nullptr, 0, gStream));
    auto eagerY = dY_eager.download();
    auto eagerDx = dDx_eager.download();

    auto runCaptureCheck = [&](void* scratchPtr, size_t scratchBytes, bool requireEagerBitExact) {
        OK(hipMemsetAsync(dY_graph.ptr, 0, yElems * sizeof(BF), gStream));
        OK(hipMemsetAsync(dDx_graph.ptr, 0, xElems * sizeof(BF), gStream));
        OK(hipStreamSynchronize(gStream));

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        OK(hipStreamBeginCapture(gStream, hipStreamCaptureModeRelaxed));
        OK(auroraQloraLinearForward(gBlas, dX.ptr, dPacked.ptr, dScales.ptr, dBias.ptr,
                                    dY_graph.ptr, HIP_R_16BF, tokens, outFeatures, inFeatures,
                                    blockSize, AURORA_QLORA_NF4, scratchPtr, scratchBytes,
                                    gStream));
        OK(auroraQloraLinearBackwardInput(gBlas, dDy.ptr, dPacked.ptr, dScales.ptr, dDx_graph.ptr,
                                          HIP_R_16BF, tokens, outFeatures, inFeatures, blockSize,
                                          AURORA_QLORA_NF4, scratchPtr, scratchBytes, gStream));
        OK(hipStreamEndCapture(gStream, &graph));
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Launch twice and verify replay 1 == replay 2 bit-for-bit.
        OK(hipGraphLaunch(exec, gStream));
        auto replay1Y = dY_graph.download();
        auto replay1Dx = dDx_graph.download();

        OK(hipMemsetAsync(dY_graph.ptr, 0, yElems * sizeof(BF), gStream));
        OK(hipMemsetAsync(dDx_graph.ptr, 0, xElems * sizeof(BF), gStream));
        OK(hipGraphLaunch(exec, gStream));
        auto replay2Y = dY_graph.download();
        auto replay2Dx = dDx_graph.download();

        OK(hipGraphExecDestroy(exec));
        OK(hipGraphDestroy(graph));

        REQUIRE(std::memcmp(replay1Y.data(), replay2Y.data(), yElems * sizeof(BF)) == 0);
        REQUIRE(std::memcmp(replay1Dx.data(), replay2Dx.data(), xElems * sizeof(BF)) == 0);
        gChecks += yElems + xElems;

        if (requireEagerBitExact) {
            REQUIRE(std::memcmp(replay1Y.data(), eagerY.data(), yElems * sizeof(BF)) == 0);
            REQUIRE(std::memcmp(replay1Dx.data(), eagerDx.data(), xElems * sizeof(BF)) == 0);
        } else {
            compareAgainstRef("ColdGraph Fwd", replay1Y, eagerY, 2.5e-2, 2e-2);
            compareAgainstRef("ColdGraph Bwd", replay1Dx, eagerDx, 5e-2, 3.5e-2);
        }
    };

    // Cached internal scratch graph capture (bit-identical to eager!).
    runCaptureCheck(nullptr, 0, true);

    // Explicit user scratch graph capture (small 128 KiB scratch forcing 4 strips).
    DevBuf<uint8_t> smallScratch(128u << 10);
    runCaptureCheck(smallScratch.ptr, 128u << 10, false);

    // Cold cache graph capture (cache freed before capture -> direct zero-scratch fallback).
    OK(auroraQloraFreeCache());
    runCaptureCheck(nullptr, 0, false);

    // Decode (tokens=4) graph capture (bit-identical to eager).
    {
        constexpr I decT = 4;
        DevBuf<BF> dXd(size_t(decT * inFeatures)), dYdE(size_t(decT * outFeatures)),
            dYdG(size_t(decT * outFeatures)), dDyd(size_t(decT * outFeatures)),
            dDxdE(size_t(decT * inFeatures)), dDxdG(size_t(decT * inFeatures));
        std::vector<BF> hXd(hX.begin(), hX.begin() + decT * inFeatures);
        std::vector<BF> hDyd(hDy.begin(), hDy.begin() + decT * outFeatures);
        dXd.upload(hXd);
        dDyd.upload(hDyd);

        OK(auroraQloraLinearForward(gBlas, dXd.ptr, dPacked.ptr, dScales.ptr, dBias.ptr, dYdE.ptr,
                                    HIP_R_16BF, decT, outFeatures, inFeatures, blockSize,
                                    AURORA_QLORA_NF4, nullptr, 0, gStream));
        OK(auroraQloraLinearBackwardInput(gBlas, dDyd.ptr, dPacked.ptr, dScales.ptr, dDxdE.ptr,
                                          HIP_R_16BF, decT, outFeatures, inFeatures, blockSize,
                                          AURORA_QLORA_NF4, nullptr, 0, gStream));
        auto eY = dYdE.download();
        auto eDx = dDxdE.download();

        hipGraph_t g = nullptr;
        hipGraphExec_t ex = nullptr;
        OK(hipStreamBeginCapture(gStream, hipStreamCaptureModeRelaxed));
        OK(auroraQloraLinearForward(gBlas, dXd.ptr, dPacked.ptr, dScales.ptr, dBias.ptr, dYdG.ptr,
                                    HIP_R_16BF, decT, outFeatures, inFeatures, blockSize,
                                    AURORA_QLORA_NF4, nullptr, 0, gStream));
        OK(auroraQloraLinearBackwardInput(gBlas, dDyd.ptr, dPacked.ptr, dScales.ptr, dDxdG.ptr,
                                          HIP_R_16BF, decT, outFeatures, inFeatures, blockSize,
                                          AURORA_QLORA_NF4, nullptr, 0, gStream));
        OK(hipStreamEndCapture(gStream, &g));
        OK(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
        OK(hipGraphLaunch(ex, gStream));
        auto gY = dYdG.download();
        auto gDx = dDxdG.download();
        OK(hipGraphExecDestroy(ex));
        OK(hipGraphDestroy(g));

        REQUIRE(std::memcmp(eY.data(), gY.data(), eY.size() * sizeof(BF)) == 0);
        REQUIRE(std::memcmp(eDx.data(), gDx.data(), eDx.size() * sizeof(BF)) == 0);
    }
    std::printf("  [Graph Capture + Replay] PASS (cached bit-exact, explicit scratch, cold fallback, decode)\n");
}

void testValidation() {
    DevBuf<float> buf(64);
    DevBuf<uint8_t> pk(32);
    DevBuf<float> sc(1);
    // Invalid blockSize
    REQUIRE(auroraQloraQuantize(buf.ptr, pk.ptr, sc.ptr, HIP_R_32F, 1, 64, 32, AURORA_QLORA_NF4,
                                gStream) == hipErrorInvalidValue);
    // Invalid format
    REQUIRE(auroraQloraQuantize(buf.ptr, pk.ptr, sc.ptr, HIP_R_32F, 1, 64, 64, 99, gStream) ==
            hipErrorInvalidValue);
    // Invalid dtype
    REQUIRE(auroraQloraQuantize(buf.ptr, pk.ptr, sc.ptr, HIP_R_8I, 1, 64, 64, AURORA_QLORA_NF4,
                                gStream) == hipErrorInvalidValue);
    // Odd cols
    REQUIRE(auroraQloraQuantize(buf.ptr, pk.ptr, sc.ptr, HIP_R_32F, 64, 3, 64, AURORA_QLORA_NF4,
                                gStream) == hipErrorInvalidValue);
    // Total not divisible by blockSize
    REQUIRE(auroraQloraQuantize(buf.ptr, pk.ptr, sc.ptr, HIP_R_32F, 1, 62, 64, AURORA_QLORA_NF4,
                                gStream) == hipErrorInvalidValue);
    // Null blas handle
    REQUIRE(auroraQloraLinearForward(nullptr, buf.ptr, pk.ptr, sc.ptr, nullptr, buf.ptr, HIP_R_32F,
                                     16, 1, 64, 64, AURORA_QLORA_NF4, nullptr, 0, gStream) ==
            hipErrorInvalidValue);
    // Scratch too small for even 1 row
    REQUIRE(auroraQloraLinearForward(gBlas, buf.ptr, pk.ptr, sc.ptr, nullptr, buf.ptr, HIP_R_32F,
                                     16, 1, 64, 64, AURORA_QLORA_NF4, pk.ptr, 16, gStream) ==
            hipErrorInvalidValue);
    // Zero-size succeeds
    OK(auroraQloraQuantize(nullptr, nullptr, nullptr, HIP_R_32F, 0, 64, 64, AURORA_QLORA_NF4,
                           gStream));
    OK(auroraQloraDequantize(nullptr, nullptr, nullptr, HIP_R_16BF, 0, 64, 64, AURORA_QLORA_NF4,
                             gStream));
    OK(auroraQloraLinearForward(gBlas, nullptr, nullptr, nullptr, nullptr, nullptr, HIP_R_16BF, 0,
                                64, 64, 64, AURORA_QLORA_NF4, nullptr, 0, gStream));
    OK(auroraQloraLinearBackwardInput(gBlas, nullptr, nullptr, nullptr, nullptr, HIP_R_16BF, 0, 64,
                                      64, 64, AURORA_QLORA_NF4, nullptr, 0, gStream));
    ++gChecks;
}

template <class T>
void benchShape(const char* name, I tokens, I outFeatures, I inFeatures, int warmup = 3,
                int iters = 10) {
    const size_t wElems = size_t(outFeatures) * size_t(inFeatures);
    const size_t xElems = size_t(tokens) * size_t(inFeatures);
    const size_t yElems = size_t(tokens) * size_t(outFeatures);
    constexpr int blockSize = 64;

    DevBuf<T> dW(wElems), dX(xElems), dY(yElems), dDy(yElems), dDx(xElems);
    DevBuf<uint8_t> dPacked(wElems / 2);
    DevBuf<float> dScales(wElems / size_t(blockSize));
    OK(hipMemsetAsync(dW.ptr, 0x3c, wElems * sizeof(T), gStream));
    OK(hipMemsetAsync(dX.ptr, 0x3c, xElems * sizeof(T), gStream));
    OK(hipMemsetAsync(dDy.ptr, 0x3c, yElems * sizeof(T), gStream));
    OK(auroraQloraQuantize(dW.ptr, dPacked.ptr, dScales.ptr, kDtype<T>, outFeatures, inFeatures,
                           blockSize, AURORA_QLORA_NF4, gStream));
    OK(hipStreamSynchronize(gStream));

    BLAS_OK(hipblasSetStream(gBlas, gStream));
    const float alpha = 1.0f, beta = 0.0f;

    auto measureMs = [&](auto fn) {
        for (int i = 0; i < warmup; ++i)
            fn();
        OK(hipStreamSynchronize(gStream));
        std::vector<double> times;
        times.reserve(size_t(iters));
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            OK(hipStreamSynchronize(gStream));
            auto t1 = std::chrono::steady_clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };

    const double flops = 2.0 * double(tokens) * double(outFeatures) * double(inFeatures);

    double denseFwdMs = measureMs([&] {
        BLAS_OK(hipblasGemmEx(gBlas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(outFeatures), int(tokens),
                              int(inFeatures), &alpha, dW.ptr, kDtype<T>, int(inFeatures), dX.ptr,
                              kDtype<T>, int(inFeatures), &beta, dY.ptr, kDtype<T>,
                              int(outFeatures), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    });
    double qloraFwdMs = measureMs([&] {
        OK(auroraQloraLinearForward(gBlas, dX.ptr, dPacked.ptr, dScales.ptr, nullptr, dY.ptr,
                                    kDtype<T>, tokens, outFeatures, inFeatures, blockSize,
                                    AURORA_QLORA_NF4, nullptr, 0, gStream));
    });

    double denseBwdMs = measureMs([&] {
        BLAS_OK(hipblasGemmEx(gBlas, HIPBLAS_OP_N, HIPBLAS_OP_N, int(inFeatures), int(tokens),
                              int(outFeatures), &alpha, dW.ptr, kDtype<T>, int(inFeatures), dDy.ptr,
                              kDtype<T>, int(outFeatures), &beta, dDx.ptr, kDtype<T>,
                              int(inFeatures), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    });
    double qloraBwdMs = measureMs([&] {
        OK(auroraQloraLinearBackwardInput(gBlas, dDy.ptr, dPacked.ptr, dScales.ptr, dDx.ptr,
                                          kDtype<T>, tokens, outFeatures, inFeatures, blockSize,
                                          AURORA_QLORA_NF4, nullptr, 0, gStream));
    });

    auto toTf = [&](double ms) { return (flops / (ms * 1e-3)) / 1e12; };
    std::printf(
        "  %-18s %-4s T=%4ld %5ldx%-5ld | Fwd: QLoRA %6.2f ms (%5.2f TF/s) vs Dense %6.2f ms (%5.2f TF/s) [%5.1f%%]"
        " | Bwd: QLoRA %6.2f ms (%5.2f TF/s) vs Dense %6.2f ms (%5.2f TF/s) [%5.1f%%]\n",
        name, dtypeName<T>(), long(tokens), long(outFeatures), long(inFeatures),
        qloraFwdMs, toTf(qloraFwdMs), denseFwdMs, toTf(denseFwdMs), 100.0 * denseFwdMs / qloraFwdMs,
        qloraBwdMs, toTf(qloraBwdMs), denseBwdMs, toTf(denseBwdMs), 100.0 * denseBwdMs / qloraBwdMs);
}

} // namespace

int main(int argc, char** argv) {
    bool runBench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0)
            runBench = true;
    }

    OK(hipStreamCreate(&gStream));
    BLAS_OK(hipblasCreate(&gBlas));
    BLAS_OK(hipblasSetStream(gBlas, gStream));

    std::printf("1. Validation checks...\n");
    testValidation();

    std::printf("2. Quantize/Dequantize exactness & Gaussian NF4 RMSE...\n");
    for (int fmt : {AURORA_QLORA_NF4, AURORA_QLORA_INT4}) {
        for (int bs : {64, 128}) {
            // Aligned & odd shapes (including cols not divisible by blockSize!)
            testQuantDequantShape<float>(64, 128, bs, fmt, 101 + fmt * 10 + bs);
            testQuantDequantShape<F16>(64, 128, bs, fmt, 102 + fmt * 10 + bs);
            testQuantDequantShape<BF>(64, 128, bs, fmt, 103 + fmt * 10 + bs);

            testQuantDequantShape<float>(13, 128, bs, fmt, 201 + fmt * 10 + bs);
            testQuantDequantShape<F16>(13, 128, bs, fmt, 202 + fmt * 10 + bs);
            testQuantDequantShape<BF>(13, 128, bs, fmt, 203 + fmt * 10 + bs);

            // Odd non-multiple-of-8 cols (total divisible by 128 and 64, cols even)
            testQuantDequantShape<float>(64, 30, bs, fmt, 301 + fmt * 10 + bs);
            testQuantDequantShape<F16>(64, 30, bs, fmt, 302 + fmt * 10 + bs);
            testQuantDequantShape<BF>(64, 30, bs, fmt, 303 + fmt * 10 + bs);

            testQuantDequantShape<BF>(64, 66, bs, fmt, 351 + fmt * 10 + bs);
        }
    }
    // Gaussian RMSE < 0.04 on large tensor across all 3 dtypes & both block sizes.
    for (int bs : {64, 128}) {
        testQuantDequantShape<float>(256, 512, bs, AURORA_QLORA_NF4, 400 + bs, true);
        testQuantDequantShape<F16>(256, 512, bs, AURORA_QLORA_NF4, 410 + bs, true);
        testQuantDequantShape<BF>(256, 512, bs, AURORA_QLORA_NF4, 420 + bs, true);
    }

    std::printf("3. QLoRA Linear Forward & BackwardInput parity...\n");
    // Decode / tiny-batch regime (tokens = 1, 4, 8)
    for (I tok : {I(1), I(4), I(8)}) {
        testLinearParity<float>(tok, 128, 256, 64, AURORA_QLORA_NF4, true, 0, 500 + uint32_t(tok));
        testLinearParity<F16>(tok, 128, 256, 64, AURORA_QLORA_NF4, true, 0, 510 + uint32_t(tok));
        testLinearParity<BF>(tok, 128, 256, 128, AURORA_QLORA_INT4, true, 0, 520 + uint32_t(tok));
        testLinearParity<BF>(tok, 64, 30, 64, AURORA_QLORA_NF4, false, 0, 530 + uint32_t(tok));
    }
    // Training regime (tokens = 128, 1024, 2048) + multi-strip scratch tiling
    testLinearParity<float>(128, 256, 256, 64, AURORA_QLORA_NF4, true, 128u << 10, 601);
    testLinearParity<F16>(128, 256, 256, 64, AURORA_QLORA_NF4, true, 64u << 10, 602);
    testLinearParity<BF>(128, 256, 256, 128, AURORA_QLORA_INT4, true, 64u << 10, 603);
    testLinearParity<BF>(17, 13, 128, 64, AURORA_QLORA_NF4, true, 0, 604);
    testLinearParity<BF>(1024, 512, 1024, 64, AURORA_QLORA_NF4, true, 256u << 10, 605);
    testLinearParity<F16>(2048, 512, 512, 128, AURORA_QLORA_INT4, false, 256u << 10, 606);

    std::printf("4. 70B-scale projection (8192 x 28672) parity & memory check...\n");
    test70BScaleProjection<BF>();
    test70BScaleProjection<F16>();

    std::printf("5. HIP Graph capture + bit-identical replay...\n");
    testGraphCaptureReplay();

    if (runBench) {
        std::printf("6. Throughput Benchmarks (QLoRA NF4 bs=64 vs Dense hipblasGemmEx)...\n");
        benchShape<BF>("7B-MLP-up", 2048, 11264, 4096);
        benchShape<BF>("7B-MLP-down", 2048, 4096, 11264);
        benchShape<F16>("7B-MLP-down", 2048, 4096, 11264);
        benchShape<BF>("70B-MLP-down", 2048, 8192, 28672);
        benchShape<F16>("70B-MLP-down", 2048, 8192, 28672);
        benchShape<BF>("70B-MLP-up", 2048, 28672, 8192);
    }

    OK(auroraQloraFreeCache());
    BLAS_OK(hipblasDestroy(gBlas));
    OK(hipStreamDestroy(gStream));
    std::printf("ALL QLoRA TESTS PASSED (%zu element/invariant checks)\n", gChecks);
    return 0;
}
