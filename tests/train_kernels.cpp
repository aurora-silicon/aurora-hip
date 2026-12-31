// SPDX-License-Identifier: MIT
// Double precision references operate on the actual (rounded) inputs.
// Capture each operation or dependent chain before checking device results.
#include <algorithm>
#define AURORA_TRAIN_INTERNAL
#include <aurora/train.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <type_traits>
#include <vector>

namespace {
using I = int64_t;
using BF = hip_bfloat16;
using F16 = _Float16;
hipStream_t stream;
size_t checks = 0;
#define OK(expr)                                                                                   \
    do {                                                                                           \
        auto rc = (expr);                                                                          \
        if (rc != hipSuccess) {                                                                    \
            std::fprintf(stderr, "line %d: %s: %s (%d)\n", __LINE__, #expr, hipGetErrorString(rc), \
                         int(rc));                                                                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)
#define REQUIRE(expr)                                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

template <class T> struct Buffer {
    T* p;
    explicit Buffer(I n) { OK(hipMallocManaged(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { OK(hipFree(p)); }
    T& operator[](I i) { return p[i]; }
    void init(I n, int seed, double bias = 0) {
        for (I i = 0; i < n; ++i)
            p[i] = T(bias + ((i * 137 + seed * 39 + i / 31) % 997 - 498) / 211.);
    }
};

template <class F> void capture(F enqueue, int repeats = 1, const void* expectedKernel = nullptr) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
    enqueue();
    OK(hipStreamEndCapture(stream, &graph));
    if (expectedKernel) {
        size_t count = 0;
        OK(hipGraphGetNodes(graph, nullptr, &count));
        std::vector<hipGraphNode_t> nodes(count);
        OK(hipGraphGetNodes(graph, nodes.data(), &count));
        int found = 0;
        for (auto node : nodes) {
            hipGraphNodeType type;
            OK(hipGraphNodeGetType(node, &type));
            if (type == hipGraphNodeTypeKernel) {
                hipKernelNodeParams params{};
                OK(hipGraphKernelNodeGetParams(node, &params));
                found += params.func == expectedKernel;
            }
        }
        REQUIRE(found == 1);
    }
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < repeats; ++i)
        OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
}

template <class T> constexpr hipDataType dtype = HIP_R_32F;
template <> constexpr hipDataType dtype<F16> = HIP_R_16F;
template <> constexpr hipDataType dtype<BF> = HIP_R_16BF;

template <class T>
void check(const char* label, I i, T actual, double expected, double absTol = 3e-6,
           double relTol = 2e-5) {
    double a = double(actual);
    ++checks;
    double round = dtype<T> == HIP_R_16BF ? .004 : dtype<T> == HIP_R_16F ? .00051 : 0;
    if (dtype<T> == HIP_R_16F)
        absTol += 3.1e-8;
    if (a == expected || (std::isnan(a) && std::isnan(expected)) ||
        (std::isfinite(expected) &&
         std::abs(a - expected) <= absTol + (relTol + round) * std::abs(expected)))
        return;
    std::fprintf(stderr, "%s[%ld] got %.10g expected %.10g\n", label, long(i), a, expected);
    std::exit(1);
}

template <class T> void ce(I n, bool inplace, float smoothing) {
    constexpr I rows = 4;
    auto d = dtype<T>;
    Buffer<T> x(n * rows), dx(n * rows);
    Buffer<I> ids(rows);
    Buffer<float> losses(rows), forward(rows);
    x.init(n * rows, 9);
    x[n + 5] = T(85.f);
    if (d == HIP_R_32F && smoothing) {
        for (I j = 3 * n; j < 4 * n; ++j)
            x[j] = T(double(x[j]) + 1.e6);
    }
    ids[0] = n - 1;
    ids[1] = 5;
    ids[2] = -100;
    ids[3] = 0;
    std::vector<double> ref(n * rows);
    for (I i = 0; i < n * rows; ++i)
        ref[i] = double(x[i]);
    T* grad = inplace ? x.p : dx.p;
    capture([&] {
        OK(auroraCrossEntropyForwardBackward(x.p, ids.p, forward.p, nullptr, d, rows, n, -100,
                                             smoothing, .625f, 0, stream));
        OK(auroraCrossEntropyForwardBackward(x.p, ids.p, losses.p, grad, d, rows, n, -100,
                                             smoothing, .625f, 1, stream));
    });
    for (I r = 0; r < rows; ++r) {
        double* z = ref.data() + r * n;
        double m = *std::max_element(z, z + n), mass = 0, sum = 0;
        for (I j = 0; j < n; ++j) {
            mass += std::exp(z[j] - m);
            sum += z[j];
        }
        I id = ids[r];
        double loss =
            id < 0 ? 0 : std::log(mass) + m - (1. - smoothing) * z[id] - smoothing * sum / n;
        check("loss", r, losses[r], loss, 1e-5);
        check("forward loss", r, forward[r], loss, 1e-5);
        for (I j = 0; j < n; ++j) {
            double expected = id < 0
                                  ? 0
                                  : .625 * (std::exp(z[j] - m) / mass -
                                            (id == j ? 1. - smoothing : 0) - double(smoothing) / n);
            check("CE grad", r * n + j, grad[r * n + j], expected,
                  id < 0 ? 0.0 : 2e-6, 4e-5);
        }
    }
}

template <class T> void ceDevScale(I n, bool inplace, float smoothing, bool useDev, float devVal) {
    constexpr I rows = 6;
    constexpr float hostScale = .625f;
    auto d = dtype<T>;
    Buffer<T> x(n * rows), dx(n * rows);
    Buffer<I> ids(rows);
    Buffer<float> losses(rows), forward(rows), devScale(1), nanScale(1);
    x.init(n * rows, 17);
    dx.init(n * rows, 23, 1.0);
    x[n + 5] = T(85.f);
    devScale[0] = devVal;
    nanScale[0] = NAN;
    ids[0] = n - 1;
    ids[1] = 5;
    ids[2] = -100;
    ids[3] = 0;
    ids[4] = -1; // Out-of-range negative != ignoreIndex -> NaN loss, 0 grad.
    ids[5] = n;  // Out-of-range >= vocab -> NaN loss, 0 grad.
    std::vector<double> ref(n * rows);
    for (I i = 0; i < n * rows; ++i)
        ref[i] = double(x[i]);
    T* grad = inplace ? x.p : dx.p;
    const float* scalePtr = useDev ? devScale.p : nullptr;
    const float* sentinelScale = reinterpret_cast<const float*>(uintptr_t(0x1000));
    // Verify gradScaleDev is never dereferenced when computeGrad == 0 (both an unmapped
    // sentinel pointer and a real NaN buffer) and on zero-row calls.
    const float* fwdScalePtr = useDev ? sentinelScale : nanScale.p;
    capture([&] {
        OK(auroraCrossEntropyForwardBackwardDevScale(nullptr, nullptr, nullptr, nullptr, d, 0, n,
                                                     -100, smoothing, hostScale, sentinelScale, 1,
                                                     stream));
        OK(auroraCrossEntropyForwardBackwardDevScale(x.p, ids.p, forward.p, nullptr, d, rows, n,
                                                     -100, smoothing, hostScale, fwdScalePtr, 0,
                                                     stream));
        OK(auroraCrossEntropyForwardBackwardDevScale(x.p, ids.p, losses.p, grad, d, rows, n, -100,
                                                     smoothing, hostScale, scalePtr, 1, stream));
    });
    double effScale = useDev ? double(hostScale) * double(devVal) : double(hostScale);
    for (I r = 0; r < rows; ++r) {
        double* z = ref.data() + r * n;
        double m = *std::max_element(z, z + n), mass = 0, sum = 0;
        for (I j = 0; j < n; ++j) {
            mass += std::exp(z[j] - m);
            sum += z[j];
        }
        I id = ids[r];
        bool ignored = (id == -100);
        bool outOfRange = !ignored && (id < 0 || id >= n);
        double loss = ignored      ? 0.0
                      : outOfRange ? double(NAN)
                                   : std::log(mass) + m - (1. - smoothing) * z[id] -
                                         smoothing * sum / n;
        check("CE devScale loss", r, losses[r], loss, 1e-5);
        check("CE devScale fwd loss", r, forward[r], loss, 1e-5);
        for (I j = 0; j < n; ++j) {
            double expected = (ignored || outOfRange)
                                  ? 0.0
                                  : effScale * (std::exp(z[j] - m) / mass -
                                                (id == j ? 1. - smoothing : 0) -
                                                double(smoothing) / n);
            check("CE devScale grad", r * n + j, grad[r * n + j], expected,
                  (ignored || outOfRange || effScale == 0.0) ? 0.0 : 2e-6, 4e-5);
        }
    }
}

template <class ResT, class AddT, class WT, class NormT>
void residualRmsNormMixedCase(I rows, I n, bool withWeight, bool withDSumNext, bool withDAddend,
                              bool withDWeight, bool aliasSumToRes, bool aliasDSumToNext,
                              I alignOff = 0, bool aliasDAddendToDNorm = false,
                              const void* expectedKernel = nullptr) {
    constexpr float eps = 1e-5f;
    I total = rows * n;
    Buffer<ResT> res(total + alignOff), sumOut(total + alignOff), dSumNext(total + alignOff),
        dSumOut(total + alignOff);
    Buffer<AddT> addend(total + alignOff), dAddendOut(total + alignOff);
    Buffer<WT> weight(n + alignOff);
    Buffer<NormT> normOut(total + alignOff), dNorm(total + alignOff);
    Buffer<float> rstd(rows), dWeight(n);

    res.init(total + alignOff, 1, .35);
    addend.init(total + alignOff, 2, -.2);
    weight.init(n + alignOff, 3, .8);
    dNorm.init(total + alignOff, 4, .1);
    dSumNext.init(total + alignOff, 5, -.15);

    ResT* resP = res.p + alignOff;
    AddT* addP = addend.p + alignOff;
    WT* wP = withWeight ? weight.p + alignOff : nullptr;
    ResT* sumP = aliasSumToRes ? resP : sumOut.p + alignOff;
    NormT* normP = normOut.p + alignOff;
    NormT* dNormP = dNorm.p + alignOff;
    ResT* dSumNextP = withDSumNext ? dSumNext.p + alignOff : nullptr;
    ResT* dSumOutP = (withDSumNext && aliasDSumToNext) ? dSumNextP : dSumOut.p + alignOff;
    AddT* dAddendP = withDAddend ? dAddendOut.p + alignOff : nullptr;
    if constexpr (std::is_same_v<AddT, NormT>) {
        if (withDAddend && aliasDAddendToDNorm)
            dAddendP = dNormP;
    } else {
        REQUIRE(!aliasDAddendToDNorm);
    }
    float* dWeightP = withDWeight ? dWeight.p : nullptr;

    std::vector<double> resOrig(total), dSumNextOrig(total), dNormOrig(total);
    for (I i = 0; i < total; ++i) {
        resOrig[i] = double(resP[i]);
        dSumNextOrig[i] = withDSumNext ? double(dSumNextP[i]) : 0.0;
        dNormOrig[i] = double(dNormP[i]);
    }

    capture(
        [&] {
            OK(auroraResidualRmsNormForwardMixed(
                resP, addP, wP, sumP, normP, rstd.p, dtype<ResT>, dtype<AddT>, dtype<WT>,
                dtype<NormT>, rows, n, eps, stream));
            OK(auroraResidualRmsNormBackwardMixed(
                dNormP, dSumNextP, sumP, wP, rstd.p, dSumOutP, dAddendP, dWeightP, dtype<ResT>,
                dtype<AddT>, dtype<WT>, dtype<NormT>, rows, n, stream));
        },
        (aliasSumToRes || aliasDSumToNext || aliasDAddendToDNorm) ? 1 : 2, expectedKernel);

    // For the full 125M shape, compare both input gradients exactly with
    // the original trainable kernel. FP32 differences inside tolerance can
    // cross a BF16 rounding boundary and compound through earlier layers.
    if (expectedKernel) {
        REQUIRE(!aliasDSumToNext && !aliasDAddendToDNorm && withDAddend);
        Buffer<ResT> oldSum(total);
        Buffer<AddT> oldAdd(total);
        Buffer<float> oldWeight(n);
        int wt = dtype<WT>, split = 0;
        OK(auroraFill(oldWeight.p, HIP_R_32F, n, 0, stream));
        void* args[] = {&dNormP, &dSumNextP, &sumP, &wP, &rstd.p, &oldSum.p,
                        &oldAdd.p, &oldWeight.p, &wt, &rows, &n, &split};
        auto fn = aurora::train::kernel(aurora::train::ResidualRmsNormGradF32Low, HIP_R_16BF);
        OK(hipLaunchKernel(fn, dim3(256), dim3(aurora::train::block), args, 0, stream));
        OK(hipStreamSynchronize(stream));
        REQUIRE(!std::memcmp(oldSum.p, dSumOutP, total * sizeof(ResT)));
        REQUIRE(!std::memcmp(oldAdd.p, dAddendP, total * sizeof(AddT)));
    }

    std::vector<double> gw(n, 0.0);
    for (I r = 0; r < rows; ++r) {
        double ss = 0.0;
        std::vector<double> sRow(n);
        for (I j = 0; j < n; ++j) {
            I i = r * n + j;
            ResT sRounded = ResT(float(resOrig[i]) + float(addP[i]));
            sRow[j] = double(sRounded);
            check("mixed sumOut", i, sumP[i], sRow[j], 3e-6, 2e-5);
            ss += sRow[j] * sRow[j] / double(n);
        }
        double inv = 1.0 / std::sqrt(ss + double(eps));
        check("mixed rstd", r, rstd[r], inv, 3e-6, 2e-5);
        double dot = 0.0;
        for (I j = 0; j < n; ++j) {
            I i = r * n + j;
            double z = sRow[j] * inv;
            double wv = withWeight ? double(wP[j]) : 1.0;
            check("mixed normOut", i, normP[i], z * wv, 5e-6, 3e-5);
            double g = dNormOrig[i];
            gw[j] += g * z;
            dot += g * wv * z / double(n);
        }
        for (I j = 0; j < n; ++j) {
            I i = r * n + j;
            double z = sRow[j] * inv;
            double wv = withWeight ? double(wP[j]) : 1.0;
            double dx = (dNormOrig[i] * wv - z * dot) * inv;
            double expected = dSumNextOrig[i] + dx;
            check("mixed dSumOut", i, dSumOutP[i], expected, 5e-6, 4e-5);
            if (withDAddend)
                check("mixed dAddendOut", i, dAddendP[i], expected, 5e-6, 4e-5);
        }
    }
    if (withDWeight) {
        double dwAbs = rows > 64 ? 5e-4 : 1e-5;
        for (I j = 0; j < n; ++j)
            check("mixed dWeight", j, dWeightP[j], gw[j], dwAbs, 5e-5);
    }
}

void residualRmsNormMixedSuite() {
    std::puts("checking mixed-dtype fused residual + RMSNorm");
    // Critical autocast combos: FP32 residual + FP32 weight + BF16/FP16 addend & normOut.
    // Aligned multiples of 8 (768, 4096) + multi-row capped-grid dw (>256 rows).
    residualRmsNormMixedCase<float, BF, float, BF>(8, 768, true, true, true, true, false, false);
    residualRmsNormMixedCase<float, BF, float, BF>(4, 4096, true, true, true, true, false, false);
    residualRmsNormMixedCase<float, BF, float, BF>(300, 768, true, true, true, true, false, false);
    // Numerical parity alone also passes if the optimized path never runs.
    hipDeviceProp_t props{};
    OK(hipGetDeviceProperties(&props, 0));
    const void* expected = nullptr;
    if (props.multiProcessorCount > 8 && props.warpSize == 32 && props.hasShuffle &&
        !std::strncmp(props.name, "Apple ", 6))
        expected = aurora::train::kernel(aurora::train::ResidualRmsWeight, HIP_R_16BF);
    residualRmsNormMixedCase<float, BF, float, BF>(2048, 768, true, true, true, true, false, false,
                                                   0, false, expected);
    residualRmsNormMixedCase<float, BF, float, BF>(256, 768, true, true, true, false, false, false);
    // Check the column reduction across partial tiles and ensure the
    // in-place dNorm update cannot race the read of the original gradients.
    residualRmsNormMixedCase<float, BF, float, BF>(257, 768, true, true, true, true, false, true,
                                                   0, true);
    residualRmsNormMixedCase<float, BF, float, BF>(256, 264, false, false, false, true, false, false, 1);
    residualRmsNormMixedCase<float, BF, float, BF>(255, 768, true, true, true, true, false, false);
    residualRmsNormMixedCase<float, BF, float, BF>(257, 769, true, true, true, true, false, false);
    residualRmsNormMixedCase<float, F16, float, F16>(8, 768, true, true, true, true, false, false);
    residualRmsNormMixedCase<float, F16, float, F16>(4, 4096, true, true, true, true, false, false);
    // Optional flags & aliasing: dSumNext == nullptr, sumOut == residual, dSumOut == dSumNext,
    // dAddendOut == dNorm (in-place on F32Low), weight == nullptr, dAddendOut == nullptr,
    // dWeight == nullptr.
    residualRmsNormMixedCase<float, BF, float, BF>(6, 768, true, false, true, true, true, false);
    residualRmsNormMixedCase<float, BF, float, BF>(6, 768, false, true, true, false, true, true);
    residualRmsNormMixedCase<float, F16, float, F16>(6, 768, true, false, false, true, true, false);
    residualRmsNormMixedCase<float, BF, float, BF>(8, 768, true, true, true, true, false, false, 0,
                                                   true);
    residualRmsNormMixedCase<float, BF, float, BF>(7, 131, true, true, true, true, false, false, 0,
                                                   true);
    // Odd / unaligned cols (37, 131) and unaligned pointer offset (+1).
    residualRmsNormMixedCase<float, BF, float, BF>(7, 37, true, true, true, true, false, false);
    residualRmsNormMixedCase<float, BF, float, BF>(7, 131, true, false, true, true, true, false);
    residualRmsNormMixedCase<float, F16, float, F16>(7, 37, true, true, true, true, false, false);
    residualRmsNormMixedCase<float, BF, float, BF>(5, 768, true, true, true, true, false, false, 1);
    // Streaming paths (cols > 6144 = 24 * 256): both F32Low and generic mixed fallback.
    residualRmsNormMixedCase<float, BF, float, BF>(2, 6400, true, true, true, true, false, false);
    residualRmsNormMixedCase<F16, BF, float, float>(2, 6400, true, true, true, true, false, false);
    // Autocast with BF16 weights + generic mixed combinations + same-dtype fast path.
    residualRmsNormMixedCase<float, BF, BF, BF>(8, 768, true, true, true, true, false, false);
    residualRmsNormMixedCase<BF, float, F16, float>(6, 131, true, true, true, true, false, false);
    residualRmsNormMixedCase<BF, BF, BF, BF>(8, 768, true, true, false, true, true, true);

    // Invalid cross-width same-base aliases must return hipErrorInvalidValue without mutating dWeight.
    {
        constexpr I rows = 2, cols = 16;
        Buffer<float> f32A(rows * cols), f32B(rows * cols), f32C(rows * cols), rstd(rows), dw(cols);
        Buffer<BF> bfA(rows * cols), bfB(rows * cols);
        for (I j = 0; j < cols; ++j)
            dw[j] = 4.25f;
        REQUIRE(auroraResidualRmsNormForwardMixed(f32A.p, bfA.p, f32B.p, bfA.p, bfB.p, rstd.p,
                                                  HIP_R_32F, HIP_R_16BF, HIP_R_32F, HIP_R_16BF,
                                                  rows, cols, 1e-5f, stream) ==
                hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormForwardMixed(f32A.p, bfA.p, f32B.p, f32C.p, f32C.p, rstd.p,
                                                  HIP_R_32F, HIP_R_16BF, HIP_R_32F, HIP_R_16BF,
                                                  rows, cols, 1e-5f, stream) ==
                hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormForwardMixed(f32A.p, bfA.p, f32B.p, f32C.p, f32A.p, rstd.p,
                                                  HIP_R_32F, HIP_R_16BF, HIP_R_32F, HIP_R_16BF,
                                                  rows, cols, 1e-5f, stream) ==
                hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormForwardMixed(f32A.p, bfA.p, f32B.p, f32C.p, bfA.p, rstd.p,
                                                  HIP_R_32F, HIP_R_16BF, HIP_R_32F, HIP_R_32F, rows,
                                                  cols, 1e-5f, stream) == hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormBackwardMixed(bfA.p, f32A.p, f32B.p, f32C.p, rstd.p, f32C.p,
                                                   bfA.p, dw.p, HIP_R_32F, HIP_R_32F, HIP_R_32F,
                                                   HIP_R_16BF, rows, cols, stream) ==
                hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormBackwardMixed(bfA.p, f32A.p, f32B.p, f32C.p, rstd.p, f32C.p,
                                                   f32C.p, dw.p, HIP_R_32F, HIP_R_16BF, HIP_R_32F,
                                                   HIP_R_16BF, rows, cols, stream) ==
                hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormBackwardMixed(bfA.p, f32A.p, f32B.p, f32C.p, rstd.p, f32C.p,
                                                   f32A.p, dw.p, HIP_R_32F, HIP_R_16BF, HIP_R_32F,
                                                   HIP_R_16BF, rows, cols, stream) ==
                hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormBackwardMixed(bfA.p, f32A.p, f32B.p, f32C.p, rstd.p, f32C.p,
                                                   f32B.p, dw.p, HIP_R_32F, HIP_R_16BF, HIP_R_32F,
                                                   HIP_R_16BF, rows, cols, stream) ==
                hipErrorInvalidValue);
        REQUIRE(auroraResidualRmsNormBackwardMixed(bfA.p, f32A.p, f32B.p, f32C.p, rstd.p, bfA.p,
                                                   nullptr, dw.p, HIP_R_32F, HIP_R_16BF, HIP_R_32F,
                                                   HIP_R_16BF, rows, cols, stream) ==
                hipErrorInvalidValue);
        for (I j = 0; j < cols; ++j)
            REQUIRE(dw[j] == 4.25f);
    }

    // Zero-row backward with dWeight != nullptr must still zero dWeight via auroraFill.
    {
        constexpr I cols = 128;
        Buffer<float> dw(cols);
        for (I j = 0; j < cols; ++j)
            dw[j] = 3.5f + float(j);
        capture([&] {
            OK(auroraResidualRmsNormForwardMixed(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                 nullptr, HIP_R_32F, HIP_R_16BF, HIP_R_32F,
                                                 HIP_R_16BF, 0, cols, 1e-5f, stream));
            OK(auroraResidualRmsNormBackwardMixed(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                  nullptr, nullptr, dw.p, HIP_R_32F, HIP_R_16BF,
                                                  HIP_R_32F, HIP_R_16BF, 0, cols, stream));
        });
        for (I j = 0; j < cols; ++j)
            check("mixed zero-row dWeight", j, dw[j], 0.0, 0.0, 0.0);
    }
}

template <class T> void normsWithShape(I rows, I n, bool layer, bool affine, I alignOff = 0,
                                      bool frozen = false, const void* expectedKernel = nullptr) {
    constexpr float eps = 1e-5f;
    auto d = dtype<T>;
    Buffer<T> x(rows * n + alignOff), w(n + alignOff), b(n + alignOff), dy(rows * n + alignOff),
        y(rows * n + alignOff), dx(rows * n + alignOff);
    Buffer<float> mean(rows), inv(rows), dw(n), db(n);
    x.init(rows * n + alignOff, 1, .5);
    w.init(n + alignOff, 2);
    b.init(n + alignOff, 3);
    dy.init(rows * n + alignOff, 4);
    T* xp = x.p + alignOff;
    T* wp = affine ? w.p + alignOff : nullptr;
    T* bp = affine ? b.p + alignOff : nullptr;
    T* dyp = dy.p + alignOff;
    T* yp = y.p + alignOff;
    T* dxp = dx.p + alignOff;
    capture(
        [&] {
            if (layer) {
                OK(auroraLayerNormForward(xp, wp, bp, yp, mean.p, inv.p, d, rows, n, eps, stream));
                OK(auroraLayerNormBackward(dyp, xp, wp, mean.p, inv.p, dxp, dw.p, db.p, d, rows, n,
                                           stream));
            } else {
                OK(auroraRmsNormForward(xp, wp, yp, inv.p, d, rows, n, eps, stream));
                OK(auroraRmsNormBackward(dyp, xp, wp, inv.p, dxp, frozen ? nullptr : dw.p, d,
                                          rows, n, stream));
            }
        },
        2, expectedKernel);
    std::vector<double> gw(n), gb(n);
    for (I r = 0; r < rows; ++r) {
        double mu = 0, var = 0, dot = 0, avg = 0;
        if (layer)
            for (I j = 0; j < n; ++j)
                mu += double(xp[r * n + j]) / n;
        for (I j = 0; j < n; ++j)
            var += std::pow(double(xp[r * n + j]) - mu, 2) / n;
        double s = 1 / std::sqrt(var + eps);
        if (layer)
            check("mean", r, mean[r], mu);
        check("rstd", r, inv[r], s);
        for (I j = 0; j < n; ++j) {
            I i = r * n + j;
            double z = (double(xp[i]) - mu) * s, g = double(dyp[i]), a = affine ? double(wp[j]) : 1;
            check("norm", i, yp[i], z * a + (layer && affine ? double(bp[j]) : 0));
            gw[j] += g * z;
            gb[j] += g;
            dot += g * a * z / n;
            avg += g * a / n;
        }
        for (I j = 0; j < n; ++j) {
            I i = r * n + j;
            double g = double(dyp[i]) * (affine ? double(wp[j]) : 1);
            check("norm dx", i, dxp[i],
                  s * (g - (layer ? avg : 0) - (double(xp[i]) - mu) * s * dot));
        }
        // For the BF16 head kernels, reconstruct the device's lanes of
        // eight products with explicit FP32 rounding. Use its rstd so the
        // comparison is independent of the hardware reciprocal square root.
        if (((frozen && n == 128) || (expectedKernel && (n == 64 || n == 128))) &&
            d == HIP_R_16BF && affine && !alignOff) {
            float lanes[16] = {};
            for (int j = 0; j < n; ++j) {
                I i = r * n + j;
                float z = float(xp[i]) * inv[r];
                float v = float(dyp[i]) * float(wp[j]);
                lanes[j / 8] = std::fma(v, z, lanes[j / 8]);
            }
            for (int half = int(n / 16); half; half >>= 1)
                for (int j = 0; j < half; ++j)
                    lanes[j] += lanes[j + half];
            float a = lanes[0] / float(n);
            for (int j = 0; j < n; ++j) {
                I i = r * n + j;
                float z = float(xp[i]) * inv[r];
                float v = float(dyp[i]) * float(wp[j]);
                float expected = float(BF(std::fma(-z, a, v) * inv[r]));
                check("head rms dx", i, float(dxp[i]), expected, 0, 0);
            }
        }
    }
    if (frozen)
        return;
    double dwAbs = rows > 64 ? 4e-4 : 6e-6;
    for (I j = 0; j < n; ++j) {
        check("norm dw", j, dw[j], gw[j], dwAbs, 4e-5);
        if (layer)
            check("norm db", j, db[j], gb[j], dwAbs, 4e-5);
    }
}

template <class T> void norms(bool layer, bool affine) {
    normsWithShape<T>(7, 513, layer, affine, 0);
    // Multi-row-per-block aligned test (rows > 256) exercises vectorized
    // register accumulation and deferred atomicAdd in normGrad.
    normsWithShape<T>(300, 512, layer, affine, 0);
}

template <class T> void activations() {
    constexpr I n = 779;
    auto d = dtype<T>;
    Buffer<T> x(n), up(n), g(n), y(n), dx(n), du(n);
    x.init(n, 1);
    up.init(n, 3);
    g.init(n, 7);
    x[0] = T(0.f);
    for (int kind = 0; kind < 5; ++kind) {
        capture([&] {
            if (kind == 0) {
                OK(auroraSwigluForward(x.p, up.p, y.p, d, n, stream));
                OK(auroraSwigluBackward(g.p, x.p, up.p, dx.p, du.p, d, n, stream));
            } else if (kind == 1) {
                OK(auroraSiluForward(x.p, y.p, d, n, stream));
                OK(auroraSiluBackward(g.p, x.p, dx.p, d, n, stream));
            } else if (kind == 2) {
                OK(auroraReluForward(x.p, y.p, d, n, stream));
                OK(auroraReluBackward(g.p, x.p, dx.p, d, n, stream));
            } else {
                OK(auroraGeluForward(x.p, y.p, d, n, kind - 3, stream));
                OK(auroraGeluBackward(g.p, x.p, dx.p, d, n, kind - 3, stream));
            }
        });
        for (I i = 0; i < n; ++i) {
            double a = double(x[i]), u = double(up[i]), v = double(g[i]);
            auto f = [&](double z) {
                if (kind == 0 || kind == 1)
                    return z / (1. + std::exp(-z)) * (kind ? 1. : u);
                if (kind == 2)
                    return std::max(z, 0.);
                if (kind == 3)
                    return .5 * z * std::erfc(-z / std::sqrt(2.));
                return .5 * z *
                       (1. + std::tanh(std::sqrt(2. / std::acos(-1.)) * (z + .044715 * z * z * z)));
            };
            double der = (kind == 2 && !a) ? 0 : (f(a + 1e-5) - f(a - 1e-5)) / 2e-5;
            check("activation", i, y[i], f(a));
            check("activation dx", i, dx[i], der * v);
            if (!kind)
                check("swiglu dup", i, du[i], v * a / (1. + std::exp(-a)));
        }
    }
}

template <class T> void rotaryShape(I batch, I heads, I seq, I dim, I pairs, I alignOff = 0) {
    I rows = batch * heads * seq, n = rows * dim;
    auto d = dtype<T>;
    Buffer<T> x(n + alignOff), y(n + alignOff), dx(n + alignOff), cs(seq * pairs + alignOff),
        sn(seq * pairs + alignOff);
    x.init(n + alignOff, 11);
    T* xp = x.p + alignOff;
    T* yp = y.p + alignOff;
    T* dxp = dx.p + alignOff;
    T* csp = cs.p + alignOff;
    T* snp = sn.p + alignOff;
    for (I i = 0; i < seq * pairs; ++i) {
        csp[i] = T(std::cos(.31 * i));
        snp[i] = T(std::sin(.31 * i));
    }
    for (int bshd : {0, 1})
        for (int interleaved : {0, 1}) {
            capture([&] {
                OK(auroraRopeForward(xp, csp, snp, yp, d, batch, heads, seq, dim, 2 * pairs,
                                     interleaved, bshd, stream));
                OK(auroraRopeBackward(xp, csp, snp, dxp, d, batch, heads, seq, dim, 2 * pairs,
                                      interleaved, bshd, stream));
            });
            for (I r = 0; r < rows; ++r)
                for (I j = 0; j < dim; ++j) {
                    I i = r * dim + j, pos = (bshd ? r / heads : r) % seq;
                    double a = double(xp[i]), b = 0;
                    if (j < 2 * pairs) {
                        I k = pos * pairs + (interleaved ? j / 2 : j % pairs);
                        bool upper = interleaved ? j % 2 : j >= pairs;
                        I other = i + (upper ? -1 : 1) * (interleaved ? 1 : pairs);
                        a *= double(csp[k]);
                        b = (upper ? 1 : -1) * double(xp[other]) * double(snp[k]);
                    }
                    check("rope", i, yp[i], a + b);
                    check("rope dx", i, dxp[i], a - b);
                }
        }
}

template <class T> void rotary() {
    rotaryShape<T>(2, 3, 7, 19, 7, 0);
    // Vectorized 128-bit and 64-bit aligned RoPE paths (full and partial rotDim).
    rotaryShape<T>(2, 2, 5, 64, 32, 0);
    rotaryShape<T>(2, 2, 5, 64, 16, 0);
    rotaryShape<T>(1, 2, 4, 24, 8, 0);
    rotaryShape<T>(1, 2, 4, 64, 32, 1);
}

template <class T> void embedding() {
    constexpr I rows = 13, dim = 67, count = 93;
    auto d = dtype<T>;
    Buffer<T> w(rows * dim), out(count * dim), g(count * dim);
    Buffer<I> ids(count);
    Buffer<float> grad(rows * dim);
    w.init(rows * dim, 2);
    g.init(count * dim, 9);
    for (I i = 0; i < count; ++i)
        ids[i] = (i * 3) % 9;
    capture(
        [&] {
            OK(auroraEmbeddingForward(w.p, ids.p, out.p, d, rows, dim, count, 3, stream));
            OK(auroraEmbeddingBackward(g.p, ids.p, grad.p, d, rows, dim, count, 3, stream));
        },
        2);
    std::vector<double> ref(rows * dim);
    for (I i = 0; i < count * dim; ++i) {
        I id = ids[i / dim], j = id * dim + i % dim;
        check("embedding", i, out[i], double(w[j]));
        if (id != 3)
            ref[j] += double(g[i]);
    }
    for (I j = 0; j < rows * dim; ++j)
        check("embedding grad", j, grad[j], ref[j], 1.e-5);
}

template <class T, class G> void optimizer(bool master) {
    constexpr I n = 1109;
    constexpr float b1 = .9f, b2 = .999f, lr = .003f, wd = .09f, eps = 1.e-7f, scale = .75f;
    constexpr float bc1 = 1.f - b1 * b1, bc2 = 1.f - b2 * b2;
    auto d = dtype<T>;
    Buffer<T> p(n), extra(n);
    Buffer<G> g(n);
    Buffer<float> m(n), v(n), fp(n), ss(1);
    p.init(n, 1);
    g.init(n, 3);
    m.init(n, 2, .1);
    v.init(n, 6, 2.5);
    fp.init(n, 13);
    extra.init(n, 9);
    std::vector<double> w(n), a(n), b(n);
    double total = 0;
    for (I i = 0; i < n; ++i) {
        w[i] = master ? fp[i] : double(p[i]);
        a[i] = m[i];
        b[i] = v[i];
        total += std::pow(double(g[i]), 2) + std::pow(double(extra[i]), 2);
    }
    capture([&] {
        OK(auroraFill(ss.p, HIP_R_32F, 1, 0, stream));
        OK(auroraGradNormSq(g.p, dtype<G>, n, ss.p, stream));
        OK(auroraGradNormSq(extra.p, d, n, ss.p, stream));
        OK(auroraScaleInplace(g.p, dtype<G>, n, ss.p, 7, stream));
        OK(auroraScaleInplace(extra.p, d, n, ss.p, 7, stream));
    });
    check("norm sq", 0, ss[0], total);
    Buffer<G> raw(n);
    raw.init(n, 3);
    Buffer<T> rawExtra(n);
    rawExtra.init(n, 9);
    double factor = 7 / (std::sqrt(total) + 1.e-6);
    for (I i = 0; i < n; ++i) {
        check("clip", i, g[i], double(raw[i]) * factor);
        check("clip extra", i, extra[i], double(rawExtra[i]) * factor);
    }
    capture([&] {
        OK(auroraAdamWStep(p.p, g.p, m.p, v.p, master ? fp.p : nullptr, d, dtype<G>, n, lr, b1, b2,
                           eps, wd, bc1, bc2, scale, stream));
    });
    for (I i = 0; i < n; ++i) {
        double z = double(g[i]) * scale;
        a[i] = b1 * a[i] + (1. - b1) * z;
        b[i] = b2 * b[i] + (1. - b2) * z * z;
        w[i] = w[i] * (1. - double(lr) * wd) - lr * a[i] / bc1 / (std::sqrt(b[i] / bc2) + eps);
        check("adam m", i, m[i], a[i]);
        check("adam v", i, v[i], b[i]);
        check("adam p", i, p[i], w[i]);
        if (master)
            check("adam master", i, fp[i], w[i]);
    }
}

template <class T> void reductions() {
    constexpr I outer = 3, dim = 521, inner = 5, rows = outer * inner, n = rows * dim;
    auto d = dtype<T>;
    Buffer<T> x(n), y(n), g(n), dx(n);
    Buffer<I> ids(rows);
    x.init(n, 3);
    g.init(n, 4);
    x[inner] = x[256 * inner] = T(5.f);
    for (int op = AURORA_SUM; op <= AURORA_ARGMAX; ++op) {
        capture([&] {
            OK(auroraReduceAxis(x.p, op == AURORA_ARGMAX ? nullptr : y.p, ids.p, d, op, outer, dim,
                                inner, stream));
        });
        for (I r = 0; r < rows; ++r) {
            I base = r / inner * inner * dim + r % inner, best = 0;
            double sum = 0;
            for (I j = 0; j < dim; ++j) {
                double z = double(x[base + j * inner]), v = double(x[base + best * inner]);
                sum += z;
                if (op == AURORA_REDUCE_MIN ? z < v : z > v)
                    best = j;
            }
            if (op >= AURORA_REDUCE_MAX)
                REQUIRE(ids[r] == best);
            if (op != AURORA_ARGMAX)
                check("reduce", r, y[r],
                      op == AURORA_SUM    ? sum
                      : op == AURORA_MEAN ? sum / dim
                                          : double(x[base + best * inner]),
                      2e-5);
        }
    }
    for (int log : {0, 1}) {
        capture([&] {
            OK(auroraSoftmaxForward(x.p, y.p, d, outer, dim, inner, log, stream));
            OK(auroraSoftmaxBackward(g.p, y.p, dx.p, d, outer, dim, inner, log, stream));
        });
        for (I r = 0; r < rows; ++r) {
            I base = r / inner * inner * dim + r % inner;
            double mass = 0, dot = 0;
            for (I j = 0; j < dim; ++j) {
                I i = base + j * inner;
                mass += std::exp(double(x[i]));
                dot += double(g[i]) * (log ? 1. : double(y[i]));
            }
            for (I j = 0; j < dim; ++j) {
                I i = base + j * inner;
                double z = double(x[i]), v = double(y[i]), grad = double(g[i]);
                check("softmax", i, y[i], log ? z - std::log(mass) : std::exp(z) / mass, 2.e-7);
                check("softmax dx", i, dx[i], log ? grad - std::exp(v) * dot : (grad - dot) * v);
            }
        }
    }
}

template <class T> void primitives() {
    constexpr I r = 17, c = 23, n = r * c;
    auto d = dtype<T>;
    Buffer<T> x(n), y(n), out(n);
    Buffer<uint8_t> mask(n);
    x.init(n, 3, 2.5);
    y.init(n, 5, 2.5);
    y[0] = x[0];
    I dims[] = {r, c}, xs[] = {c, 1}, ys[] = {1, r}, bc[] = {0, 1};
    capture([&] { OK(auroraStridedCopy(x.p, out.p, d, 2, dims, xs, ys, n, stream)); });
    for (I i = 0; i < n; ++i)
        check("transpose", i, out[(i % c) * r + i / c], double(x[i]));
    for (int op = AURORA_ADD; op <= AURORA_MIN; ++op) {
        bool pred = op >= AURORA_EQ && op <= AURORA_GE;
        void* dst = pred ? static_cast<void*>(mask.p) : static_cast<void*>(out.p);
        capture(
            [&] { OK(auroraBinaryOp(x.p, y.p, dst, d, op, .75f, 0, 2, dims, xs, bc, n, stream)); });
        for (I i = 0; i < n; ++i) {
            double a = double(x[i]), b = double(y[i % c]);
            double ref[] = {a + .75 * b,    a - .75 * b,    a * b,          a / b,
                            std::pow(a, b), double(a == b), double(a != b), double(a < b),
                            double(a <= b), double(a > b),  double(a >= b), std::max(a, b),
                            std::min(a, b)};
            if (pred)
                REQUIRE(mask[i] == ref[op]);
            else
                check("binary", i, out[i], ref[op]);
        }
    }
    capture([&] {
        OK(auroraBinaryOp(x.p, nullptr, out.p, d, AURORA_SUB, .75f, 2, 0, nullptr, nullptr, nullptr,
                          n, stream));
    });
    for (I i = 0; i < n; ++i)
        check("scalar", i, out[i], double(x[i]) - 1.5);
    capture([&] { OK(auroraUnaryOp(x.p, out.p, d, AURORA_CLAMP, 2.f, .5f, n, stream)); });
    for (I i = 0; i < n; ++i)
        check("reversed clamp", i, out[i], .5);
    for (int op = AURORA_NEG; op <= AURORA_CLAMP; ++op) {
        bool pred = op == AURORA_ISNAN || op == AURORA_ISINF;
        if (pred) {
            x[0] = T(NAN);
            x[1] = T(INFINITY);
        }
        void* dst = pred ? static_cast<void*>(mask.p) : static_cast<void*>(out.p);
        capture([&] { OK(auroraUnaryOp(x.p, dst, d, op, .5f, 2.f, n, stream)); });
        for (I i = 0; i < n; ++i) {
            double a = double(x[i]);
            if (pred) {
                REQUIRE(mask[i] == (op == AURORA_ISNAN ? std::isnan(a) : std::isinf(a)));
                continue;
            }
            double ref[] = {-a,
                            std::abs(a),
                            std::exp(a),
                            std::log(a),
                            std::sqrt(a),
                            1 / std::sqrt(a),
                            std::sin(a),
                            std::cos(a),
                            std::tanh(a),
                            1 / (1 + std::exp(-a)),
                            1 / a,
                            0,
                            0,
                            std::clamp(a, .5, 2.)};
            check("unary", i, out[i], ref[op]);
        }
        if (pred)
            x.init(n, 3, 2.5);
    }
    for (I i = 0; i < n; ++i)
        mask[i] = i % 3 == 0;
    capture([&] { OK(auroraWhere(mask.p, x.p, y.p, out.p, d, n, stream)); });
    for (I i = 0; i < n; ++i)
        check("where", i, out[i], double(mask[i] ? x[i] : y[i]));
}

void casting() {
    constexpr I n = 387;
    Buffer<I> src(n), dst(n), other(n);
    Buffer<uint8_t> mask(n);
    Buffer<int> result(n), raw(n);
    int types[] = {HIP_R_32F, HIP_R_16F,    HIP_R_16BF, HIP_R_8U,
                   HIP_R_32I, AURORA_R_64I, AURORA_BOOL};
    for (I i = 0; i < n; ++i)
        raw[i] = i % 199;
    for (int a : types)
        for (int b : types) {
            capture([&] {
                OK(auroraCast(raw.p, src.p, HIP_R_32I, a, n, stream));
                OK(auroraCast(src.p, dst.p, a, b, n, stream));
                OK(auroraCast(dst.p, result.p, b, HIP_R_32I, n, stream));
            });
            for (I i = 0; i < n; ++i)
                REQUIRE(result[i] ==
                        ((a == AURORA_BOOL || b == AURORA_BOOL) ? int(raw[i] != 0) : raw[i]));
        }
    for (I i = 0; i < n; ++i)
        mask[i] = i % 2;
    for (int a : types) {
        capture([&] {
            OK(auroraCast(raw.p, src.p, HIP_R_32I, a, n, stream));
            OK(auroraFill(other.p, a, n, 0, stream));
            OK(auroraWhere(mask.p, src.p, other.p, dst.p, a, n, stream));
            OK(auroraCast(dst.p, result.p, a, HIP_R_32I, n, stream));
        });
        for (I i = 0; i < n; ++i)
            REQUIRE(result[i] == (mask[i] ? (a == AURORA_BOOL ? int(raw[i] != 0) : raw[i]) : 0));
    }
    // Float casts must preserve fractions, signs and values below one
    // when converting to bool. Integer round trips alone would miss this.
    Buffer<float> vals(n), back(n);
    vals.init(n, 2);
    for (int a : types) {
        capture([&] {
            OK(auroraCast(vals.p, src.p, HIP_R_32F, a, n, stream));
            OK(auroraCast(src.p, back.p, a, HIP_R_32F, n, stream));
        });
        for (I i = 0; i < n; ++i) {
            float v = vals[i];
            float ref = a == HIP_R_32F     ? v
                        : a == HIP_R_16F   ? float(F16(v))
                        : a == HIP_R_16BF  ? float(BF(v))
                        : a == AURORA_BOOL ? float(v != 0)
                        : a == HIP_R_8U    ? float(uint8_t(int(v)))
                                           : float(int(v));
            check("float cast", i, back[i], ref, 0, 0);
        }
    }
    for (int a : types) {
        capture([&] {
            OK(auroraFill(src.p, a, n, -7.5, stream));
            OK(auroraCast(src.p, result.p, a, HIP_R_32I, n, stream));
        });
        for (I i = 0; i < n; ++i)
            REQUIRE(result[i] == (a == AURORA_BOOL ? 1 : a == HIP_R_8U ? 249 : -7));
    }
    I dims[8] = {1, 1, 1, 1, 1, 1, 3, 5}, from[8] = {0, 0, 0, 0, 0, 0, 0, -1},
      to[8] = {0, 0, 0, 0, 0, 0, 5, 1};
    for (I i = 0; i < n; ++i)
        src[i] = (I(1) << 46) + i;
    capture([&] {
        OK(auroraStridedCopy(src.p + 4, dst.p, AURORA_R_64I, 8, dims, from, to, 15, stream));
        OK(auroraCast(src.p, result.p, AURORA_R_64I, HIP_R_32I, n, stream));
    });
    for (I i = 0; i < 15; ++i)
        REQUIRE(dst[i] == src[4 - i % 5]);
    for (I i = 0; i < n; ++i)
        REQUIRE(result[i] == i);
    REQUIRE(auroraStridedCopy(src.p, dst.p, HIP_R_32I, 9, dims, from, to, 15, stream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraStridedCopy(src.p, dst.p, HIP_R_32I, 8, dims, from, to, 17, stream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraCast(src.p, dst.p, HIP_R_64F, HIP_R_32F, n, stream) == hipErrorInvalidValue);
    REQUIRE(auroraRopeForward(src.p, src.p, src.p, dst.p, HIP_R_32F, 1, 2, 3, 8, 7, 0, 1, stream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraSoftmaxForward(src.p, dst.p, HIP_R_32F, INT64_MAX, 2, 3, 0, stream) ==
            hipErrorInvalidValue);
    OK(auroraFill(nullptr, HIP_R_32F, 0, 1, stream));
    // Zero-work calls with huge non-zero trailing dimensions must return hipSuccess
    // without overflowing hint size calculations.
    OK(auroraRopeForward(nullptr, nullptr, nullptr, nullptr, HIP_R_32F, 0, 1, INT64_MAX, 4, 2, 0,
                         0, stream));
    OK(auroraRmsNormForward(nullptr, nullptr, nullptr, nullptr, HIP_R_32F, 0, INT64_MAX, 1e-5f,
                            stream));
    OK(auroraCrossEntropyForwardBackwardDevScale(nullptr, nullptr, nullptr, nullptr, HIP_R_32F, 0,
                                                 INT64_MAX, -100, 0.f, 1.f, nullptr, 1, stream));
}

// Keep the large allocation and timing loop opt-in for parallel CI.
void wideAddress() {
    I stride = (I(1) << 32) / sizeof(float) + 1;
    float* x = nullptr;
    auto allocStatus = hipMalloc(&x, (stride + 1) * sizeof(float));
    if (allocStatus == hipErrorOutOfMemory) {
        (void)hipGetLastError();
        std::puts(
            "Skipping >4 GiB single-buffer offset (allocation unsupported or insufficient memory)");
        stride = 7;
        OK(hipMalloc(&x, (stride + 1) * sizeof(float)));
        REQUIRE(uintptr_t(x) > UINT32_MAX);
    } else
        OK(allocStatus);
    Buffer<float> out(2);
    I size = 2, one = 1;
    capture([&] {
        OK(auroraFill(x, HIP_R_32F, 2, 3, stream));
        OK(auroraFill(x + stride, HIP_R_32F, 1, 19, stream));
        OK(auroraStridedCopy(x, out.p, HIP_R_32F, 1, &size, &stride, &one, 2, stream));
    });
    REQUIRE(out[0] == 3 && out[1] == 19);
    OK(hipFree(x));
    std::puts(stride == 7 ? "BDA pointer above 4 GiB passed" : "BDA offset above 4 GiB passed");
}

template <class F> void benchmark(const char* name, int d, I n, I bytes, F enqueue) {
    using Clock = std::chrono::steady_clock;
    constexpr int loops = 10;
    double ms[7];
    for (int i = 0; i < 3; ++i)
        enqueue();
    OK(hipStreamSynchronize(stream));
    for (double& sample : ms) {
        auto begin = Clock::now();
        for (int i = 0; i < loops; ++i)
            enqueue();
        OK(hipStreamSynchronize(stream));
        sample = std::chrono::duration<double, std::milli>(Clock::now() - begin).count() / loops;
    }
    std::sort(ms, ms + 7);
    std::printf("%s dtype=%d median %.4f ms, %.2f G elements/s, %.2f effective GB/s\n", name, d,
                ms[3], n / ms[3] / 1.e6, bytes / ms[3] / 1.e6);
}

template <class T> void unalignedFallbacks() {
    constexpr I n = 259;
    auto d = dtype<T>;
    // Test unaligned base pointers (offset by 1 element) across vectorized kernels.
    normsWithShape<T>(5, 64, false, true, 1);
    Buffer<T> x(n + 1), up(n + 1), y(n + 1), dx(n + 1), dup(n + 1), p(n + 1), g(n + 1);
    Buffer<float> m(n + 1), v(n + 1), ss(1), loss(2);
    Buffer<I> ids(2);
    x.init(n + 1, 5);
    up.init(n + 1, 6);
    p.init(n + 1, 7);
    g.init(n + 1, 8);
    m.init(n + 1, 2, .1);
    v.init(n + 1, 4, 2.0);
    ids[0] = 3;
    ids[1] = 17;
    capture([&] {
        OK(auroraCrossEntropyForwardBackward(x.p + 1, ids.p, loss.p, dx.p + 1, d, 2, 64, -100, 0.f,
                                             1.f, 1, stream));
        OK(auroraSwigluForward(x.p + 1, up.p + 1, y.p + 1, d, n, stream));
        OK(auroraFill(ss.p, HIP_R_32F, 1, 0, stream));
        OK(auroraGradNormSq(g.p + 1, d, n, ss.p, stream));
        OK(auroraScaleInplace(g.p + 1, d, n, ss.p, 1.f, stream));
        OK(auroraAdamWStep(p.p + 1, g.p + 1, m.p + 1, v.p + 1, nullptr, d, d, n, 1e-3f, .9f, .999f,
                           1e-7f, .01f, .19f, .001999f, 1.f, stream));
    });
    double total = 0;
    Buffer<T> gOrig(n + 1);
    gOrig.init(n + 1, 8);
    for (I i = 0; i < n; ++i)
        total += std::pow(double(gOrig[i + 1]), 2);
    check("unaligned normSq", 0, ss[0], total);
    for (I i = 0; i < n; ++i) {
        double a = double(x[i + 1]), u = double(up[i + 1]);
        check("unaligned swiglu", i, y[i + 1], a / (1. + std::exp(-a)) * u);
    }
}

template <class T> void performanceCE(I rows, I vocab) {
    I n = rows * vocab;
    constexpr auto d = dtype<T>;
    T *x, *dx;
    I* ids;
    float* loss;
    OK(hipMalloc(&x, n * sizeof(T)));
    OK(hipMalloc(&dx, n * sizeof(T)));
    OK(hipMalloc(&ids, rows * sizeof(I)));
    OK(hipMalloc(&loss, rows * sizeof(float)));
    {
        Buffer<T> staging(n);
        staging.init(n, 7);
        OK(hipMemcpy(x, staging.p, n * sizeof(T), hipMemcpyHostToDevice));
        Buffer<I> idStage(rows);
        for (I i = 0; i < rows; ++i)
            idStage[i] = (i * 7919) % vocab;
        OK(hipMemcpy(ids, idStage.p, rows * sizeof(I), hipMemcpyHostToDevice));
    }
    char label[64];
    std::snprintf(label, sizeof(label), "CE %ldx%ld fwd+bwd", long(rows), long(vocab));
    benchmark(label, d, n, 3 * n * sizeof(T), [&] {
        OK(auroraCrossEntropyForwardBackward(x, ids, loss, dx, d, rows, vocab, -100, 0, 1, 1,
                                             stream));
    });
    OK(hipFree(x));
    OK(hipFree(dx));
    OK(hipFree(ids));
    OK(hipFree(loss));
}

template <class T> void performanceNorm(I rows, I cols) {
    I n = rows * cols;
    constexpr auto d = dtype<T>;
    T *x, *w, *y, *dy, *dx;
    float *inv, *dw;
    OK(hipMalloc(&x, n * sizeof(T)));
    OK(hipMalloc(&w, cols * sizeof(T)));
    OK(hipMalloc(&y, n * sizeof(T)));
    OK(hipMalloc(&dy, n * sizeof(T)));
    OK(hipMalloc(&dx, n * sizeof(T)));
    OK(hipMalloc(&inv, rows * sizeof(float)));
    OK(hipMalloc(&dw, cols * sizeof(float)));
    OK(auroraFill(x, d, n, 0.5, stream));
    OK(auroraFill(w, d, cols, 1.0, stream));
    OK(auroraFill(dy, d, n, 0.25, stream));
    OK(hipStreamSynchronize(stream));
    char label[64];
    std::snprintf(label, sizeof(label), "RMSNorm %ldx%ld fwd", long(rows), long(cols));
    benchmark(label, d, n, 2 * n * sizeof(T), [&] {
        OK(auroraRmsNormForward(x, w, y, inv, d, rows, cols, 1e-5f, stream));
    });
    std::snprintf(label, sizeof(label), "RMSNorm %ldx%ld bwd", long(rows), long(cols));
    benchmark(label, d, n, 3 * n * sizeof(T), [&] {
        OK(auroraRmsNormBackward(dy, x, w, inv, dx, dw, d, rows, cols, stream));
    });
    OK(hipFree(x));
    OK(hipFree(w));
    OK(hipFree(y));
    OK(hipFree(dy));
    OK(hipFree(dx));
    OK(hipFree(inv));
    OK(hipFree(dw));
}

template <class T> void performanceSwiGLU(I rows, I cols) {
    I n = rows * cols;
    constexpr auto d = dtype<T>;
    T *x, *up, *y, *dy, *dx, *dup;
    OK(hipMalloc(&x, n * sizeof(T)));
    OK(hipMalloc(&up, n * sizeof(T)));
    OK(hipMalloc(&y, n * sizeof(T)));
    OK(hipMalloc(&dy, n * sizeof(T)));
    OK(hipMalloc(&dx, n * sizeof(T)));
    OK(hipMalloc(&dup, n * sizeof(T)));
    OK(auroraFill(x, d, n, 0.5, stream));
    OK(auroraFill(up, d, n, 0.25, stream));
    OK(auroraFill(dy, d, n, 0.125, stream));
    OK(hipStreamSynchronize(stream));
    char label[64];
    std::snprintf(label, sizeof(label), "SwiGLU %ldx%ld fwd", long(rows), long(cols));
    benchmark(label, d, n, 3 * n * sizeof(T),
              [&] { OK(auroraSwigluForward(x, up, y, d, n, stream)); });
    std::snprintf(label, sizeof(label), "SwiGLU %ldx%ld bwd", long(rows), long(cols));
    benchmark(label, d, n, 5 * n * sizeof(T),
              [&] { OK(auroraSwigluBackward(dy, x, up, dx, dup, d, n, stream)); });
    OK(hipFree(x));
    OK(hipFree(up));
    OK(hipFree(y));
    OK(hipFree(dy));
    OK(hipFree(dx));
    OK(hipFree(dup));
}

template <class T> void performanceAdam(I n) {
    constexpr auto d = dtype<T>;
    T *p, *g;
    float *m, *v;
    OK(hipMalloc(&p, n * sizeof(T)));
    OK(hipMalloc(&g, n * sizeof(T)));
    OK(hipMalloc(&m, n * sizeof(float)));
    OK(hipMalloc(&v, n * sizeof(float)));
    OK(auroraFill(p, d, n, 0.5, stream));
    OK(auroraFill(g, d, n, 0.01, stream));
    OK(auroraFill(m, HIP_R_32F, n, 0.0, stream));
    OK(auroraFill(v, HIP_R_32F, n, 1e-4, stream));
    OK(hipStreamSynchronize(stream));
    I bytes = 3 * n * sizeof(T) + 4 * n * sizeof(float);
    benchmark("AdamW 16M", d, n, bytes, [&] {
        OK(auroraAdamWStep(p, g, m, v, nullptr, d, d, n, 1e-3f, .9f, .999f, 1e-8f, .01f, .1f,
                           .001f, 1.f, stream));
    });
    OK(hipFree(p));
    OK(hipFree(g));
    OK(hipFree(m));
    OK(hipFree(v));
}

template <class T> void performanceGradNormSq(I n) {
    constexpr auto d = dtype<T>;
    T* x;
    float* total;
    OK(hipMalloc(&x, n * sizeof(T)));
    OK(hipMalloc(&total, sizeof(float)));
    OK(auroraFill(x, d, n, 0.25, stream));
    OK(auroraFill(total, HIP_R_32F, 1, 0.0, stream));
    OK(hipStreamSynchronize(stream));
    benchmark("GradNormSq 16M", d, n, n * sizeof(T),
              [&] { OK(auroraGradNormSq(x, d, n, total, stream)); });
    OK(hipFree(x));
    OK(hipFree(total));
}

void performanceAll() {
    performanceCE<BF>(128, 151936);
    performanceCE<F16>(128, 151936);
    performanceCE<float>(128, 151936);
    performanceCE<BF>(1024, 151936);
    performanceCE<F16>(1024, 151936);
    performanceCE<float>(1024, 151936);
    performanceNorm<BF>(4096, 4096);
    performanceNorm<float>(4096, 4096);
    performanceSwiGLU<BF>(4096, 11264);
    performanceAdam<float>(16LL * 1024 * 1024);
    performanceAdam<BF>(16LL * 1024 * 1024);
    performanceGradNormSq<float>(16LL * 1024 * 1024);
}

template <class T> void suite() {
    std::printf("checking dtype %d\n", int(dtype<T>));
    activations<T>();
    for (bool layer : {false, true})
        for (bool affine : {false, true})
            norms<T>(layer, affine);
    ce<T>(31, false, 0);
    ce<T>(151936, true, .1f);
    ce<T>(256003, false, 0);
    ceDevScale<T>(31, false, 0.f, true, 0.25f);
    ceDevScale<T>(31, true, 0.1f, true, 0.25f);
    ceDevScale<T>(257, false, 0.1f, true, 0.0f);
    ceDevScale<T>(257, true, 0.f, false, 0.0f);
    rotary<T>();
    embedding<T>();
    optimizer<T, float>(true);
    optimizer<T, F16>(true);
    optimizer<T, BF>(true);
    optimizer<T, T>(false);
    reductions<T>();
    primitives<T>();
    unalignedFallbacks<T>();
}
} // namespace
int main(int argc, char** argv) {
    std::setbuf(stdout, nullptr);
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s, wave %d, compute units %d\n", prop.name, prop.warpSize,
                prop.multiProcessorCount);
    OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    bool benchOnly = false;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--bench-only"))
            benchOnly = true;
    if (!benchOnly) {
        suite<float>();
        suite<F16>();
        suite<BF>();
        // Qwen3 query/key heads. Exercise partial groups in both directions
        // and the unaligned, trainable and unweighted fallback paths.
        for (I rows : {1, 7, 9, 16, 33, 257})
            normsWithShape<BF>(rows, 128, false, true, 0, true);
        normsWithShape<BF>(17, 128, false, true, 1, true);
        normsWithShape<BF>(17, 128, false, true, 0);
        normsWithShape<BF>(17, 128, false, false, 0, true);
        // Trainable Qwen3 heads use the same explicit FMA order as the
        // frozen path on Apple GPUs, with a separate column reduction.
        const bool columns = prop.warpSize == 32 && prop.hasShuffle &&
                             !std::strncmp(prop.name, "Apple ", 6);
        auto expected = [&](hipDataType d, bool head = false) {
            if (!columns || (!head && prop.multiProcessorCount <= 8))
                return static_cast<const void*>(nullptr);
            return aurora::train::kernel(aurora::train::RmsWeight, d);
        };
        normsWithShape<BF>(8192, 64, false, true, 0, false, expected(HIP_R_16BF, true));
        normsWithShape<BF>(1025, 128, false, true, 0, false, expected(HIP_R_16BF, true));
        normsWithShape<BF>(257, 64, false, true, 1);
        normsWithShape<BF>(255, 128, false, true);
        normsWithShape<float>(2048, 768, false, true, 0, false, expected(HIP_R_32F));
        normsWithShape<BF>(257, 264, false, true, 1, false, expected(HIP_R_16BF));
        residualRmsNormMixedSuite();
        casting();
        std::printf("%zu numerical checks passed\n", checks);
    }
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--wide"))
            wideAddress();
        else if (!std::strcmp(argv[i], "--bench") || !std::strcmp(argv[i], "--bench-only"))
            performanceAll();
        else
            return 2;
    }
    OK(hipStreamDestroy(stream));
}
