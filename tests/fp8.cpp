// SPDX-License-Identifier: MIT
// Independent FP8 references, GEMM and linear parity, graph replay and optional
// interleaved --bench comparisons with dense hipBLAS.
#define AURORA_FP8_INTERNAL
#include "../src/internal.hpp"
#include <algorithm>
#include <aurora/fp8.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <limits>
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

// Decode using the definition, and round by searching the actual codebook.
// These do not use the GPU's exponent rebias or mantissa rounding formulas.
float decode(unsigned code) {
    unsigned mag = code & 127;
    int exponent = mag / 8;
    int mantissa = mag % 8;
    float x = mag == 127 ? std::numeric_limits<float>::quiet_NaN()
                         : std::ldexp(float(exponent ? 8 + mantissa : mantissa),
                                      std::max(1, exponent) - 10);
    return code & 128 ? -x : x;
}

uint8_t encode(double value) {
    unsigned sign = std::signbit(value) ? 128 : 0;
    if (std::isnan(value))
        return sign | 127;
    double x = std::abs(value);
    unsigned lo = 0, hi = 126;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        double boundary = (double(decode(mid)) + decode(mid + 1)) / 2;
        if (x > boundary || (x == boundary && (mid & 1)))
            lo = mid + 1;
        else
            hi = mid;
    }
    return sign | lo;
}

template <class T> void exact(const std::vector<T>& got, const std::vector<T>& expected) {
    REQUIRE(got.size() == expected.size());
    for (size_t i = 0; i < got.size(); ++i) {
        if constexpr (std::is_same_v<T, float>) {
            if (std::isnan(got[i]) && std::isnan(expected[i]))
                continue;
        }
        if (std::memcmp(&got[i], &expected[i], sizeof(T))) {
            std::fprintf(stderr, "Bit mismatch at %zu: got %a expected %a\n", i,
                         double(float(got[i])), double(float(expected[i])));
            std::exit(1);
        }
    }
    gChecks += got.size();
}

float decode5(unsigned code) {
    int e = (code & 127) / 4, f = code % 4;
    float x =
        e == 31 ? (f ? NAN : INFINITY) : std::ldexp(float(e ? 4 + f : f), std::max(1, e) - 17);
    return code & 128 ? -x : x;
}

void codebook5() {
    std::vector<uint8_t> codes(256);
    std::vector<float> values(256), ones{1, 1};
    for (unsigned i = 0; i < 256; ++i) {
        codes[i] = i;
        values[i] = decode5(i);
    }
    DevBuf<uint8_t> packed(256);
    DevBuf<float> scales(2), dense(256);
    for (int bs : {128, 0}) {
        packed.upload(codes);
        scales.upload(ones);
        OK(auroraFp8DequantizeE5M2(packed.ptr, scales.ptr, dense.ptr, HIP_R_32F, 2, 128, bs,
                                   gStream));
        exact(dense.download(), values);
        OK(hipMemsetAsync(packed.ptr, 0, 256, gStream));
        OK(auroraFp8QuantizeE5M2(dense.ptr, packed.ptr, scales.ptr, HIP_R_32F, 2, 128, bs,
                                 gStream));
        exact(scales.download(), ones);
        auto roundtrip = packed.download();
        for (unsigned i = 0; i < 256; ++i) {
            if (std::isnan(values[i]))
                REQUIRE(std::isnan(decode5(roundtrip[i])));
            else
                REQUIRE(roundtrip[i] == i);
        }
        gChecks += 256;
    }
    std::vector<float> inputs{57344};
    std::vector<uint8_t> expected{123};
    for (unsigned i = 0; i < 123; ++i) {
        float mid = (decode5(i) + decode5(i + 1)) / 2;
        for (int sign : {0, 128}) {
            for (int delta : {-1, 0, 1}) {
                float v = delta ? std::nextafter(mid, delta < 0 ? 0.f : INFINITY) : mid;
                inputs.push_back(sign ? -v : v);
                expected.push_back(sign + i + (delta > 0 || (delta == 0 && (i & 1))));
            }
        }
    }
    DevBuf<float> x(inputs.size());
    DevBuf<uint8_t> y(inputs.size());
    x.upload(inputs);
    OK(auroraFp8QuantizeE5M2(x.ptr, y.ptr, scales.ptr, HIP_R_32F, 1, inputs.size(), 0, gStream));
    exact(y.download(), expected);
    std::puts("PASS all 256 E5M2 encodings and all finite RNE boundaries");
}

bool enabled(int af = 0, int bf = 0) {
    const auto caps = aurora::coopMatrixCaps();
    return (caps.mask & aurora::coopMatFp8[af][bf]) && caps.subgroupSize == 32 &&
           !std::getenv("AURORA_HIP_DISABLE_FP8_COOPMAT");
}

void codebook() {
    std::vector<uint8_t> codes(256);
    std::vector<float> values(256), ones{1, 1};
    for (unsigned i = 0; i < 256; ++i) {
        codes[i] = i;
        values[i] = decode(i);
        REQUIRE(encode(values[i]) == i);
    }
    DevBuf<uint8_t> packed(256);
    DevBuf<float> scales(2), dense(256);
    for (int bs : {128, 0}) {
        packed.upload(codes);
        scales.upload(ones);
        OK(auroraFp8DequantizeE4M3(packed.ptr, scales.ptr, dense.ptr, HIP_R_32F, 2, 128, bs,
                                   gStream));
        exact(dense.download(), values);
        OK(hipMemsetAsync(packed.ptr, 0, 256, gStream));
        OK(auroraFp8QuantizeE4M3(dense.ptr, packed.ptr, scales.ptr, HIP_R_32F, 2, 128, bs,
                                 gStream));
        exact(scales.download(), ones);
        auto roundtrip = packed.download();
        REQUIRE(roundtrip.size() == 256);
        for (size_t i = 0; i < 256; ++i) {
            if ((codes[i] & 127) == 127)
                REQUIRE((roundtrip[i] & 127) == 127);
            else
                REQUIRE(roundtrip[i] == codes[i]);
        }
        gChecks += 256;
    }

    // The 448 anchor forces a unit scale. Check both signs and both
    // immediate FP32 neighbors at every finite rounding boundary.
    std::vector<float> inputs{448.0f, INFINITY, -INFINITY};
    for (unsigned i = 0; i < 126; ++i) {
        float mid = (decode(i) + decode(i + 1)) / 2;
        for (float v : {std::nextafter(mid, 0.f), mid, std::nextafter(mid, INFINITY)}) {
            inputs.push_back(v);
            inputs.push_back(-v);
        }
    }
    std::vector<uint8_t> expected;
    for (float x : inputs)
        expected.push_back(encode(x));
    DevBuf<float> x(inputs.size());
    DevBuf<uint8_t> y(inputs.size());
    x.upload(inputs);
    OK(auroraFp8QuantizeE4M3(x.ptr, y.ptr, scales.ptr, HIP_R_32F, 1, inputs.size(), 0, gStream));
    exact(y.download(), expected);
    std::puts("PASS all 256 signed E4M3FN encodings and all finite RNE boundaries");
}

// Vary the scale through the entire FP32 exponent range. The second value
// stresses ties when the exact quotient is close to a code boundary.
void scaledEdges() {
    std::vector<float> values, refScales;
    std::vector<uint8_t> codes;
    auto add = [&](float a, float b) {
        float scale = std::max(std::numeric_limits<float>::denorm_min(), float(double(a) / 448.0));
        refScales.push_back(scale);
        for (float value : {a, b, -b, -0.0f}) {
            values.push_back(value);
            codes.push_back(encode(double(value) / scale));
        }
    };
    add(0x1.81p-2f, 0x1.3c4p-3f);
    for (int exp = -149; exp <= 127; ++exp) {
        float a = std::ldexp(1.0f, exp);
        add(a, a * 0.5f);
        add(a * 1.75f, a * 0.25f);
    }
    DevBuf<float> dense(values.size()), scales(refScales.size());
    DevBuf<uint8_t> packed(codes.size() + 1);
    dense.upload(values);
    OK(hipMemsetAsync(packed.ptr, 0xa5, packed.count, gStream));
    OK(auroraFp8QuantizeE4M3(dense.ptr, packed.ptr + 1, scales.ptr, HIP_R_32F, refScales.size(), 4,
                             0, gStream));
    codes.insert(codes.begin(), 0xa5);
    exact(scales.download(), refScales);
    exact(packed.download(), codes);
    std::puts("PASS scaled E4M3FN rounding across FP32 exponents and unaligned output");
}

template <class T>
std::vector<T> quantize(const std::vector<T>& weights, DevBuf<T>& src, DevBuf<uint8_t>& packed,
                        DevBuf<float>& scales, I rows, I cols, int bs) {
    I groups = bs ? (cols + 127) / 128 : 1;
    src.upload(weights);
    DevBuf<T> dequant(weights.size());
    OK(auroraFp8QuantizeE4M3(src.ptr, packed.ptr, scales.ptr, kDtype<T>, rows, cols, bs, gStream));
    OK(auroraFp8DequantizeE4M3(packed.ptr, scales.ptr, dequant.ptr, kDtype<T>, rows, cols, bs,
                               gStream));
    auto gotScales = scales.download();
    auto gotCodes = packed.download();
    std::vector<T> result(weights.size());
    for (I row = 0; row < rows; ++row) {
        for (I j = 0; j < groups; ++j) {
            I base = row * cols + j * bs;
            I end = std::min((row + 1) * cols, base + (bs ? bs : cols));
            double amax = 0;
            for (I i = base; i < end; ++i)
                amax = std::max(amax, std::abs(double(float(weights[i]))));
            float scale = gotScales[row * groups + j];
            double refScale = amax ? amax / 448.0 : 1.0;
            REQUIRE(scale == float(refScale));
            for (I i = base; i < end; ++i) {
                uint8_t ref = encode(double(float(weights[i])) / scale);
                if (gotCodes[i] != ref) {
                    std::fprintf(stderr,
                                 "Code mismatch %s bs=%d idx=%ld val=%a scale=%a got=%u ref=%u\n",
                                 dtypeName<T>(), bs, long(i), double(float(weights[i])),
                                 double(scale), gotCodes[i], ref);
                    std::exit(1);
                }
                result[i] = T(float(double(decode(ref)) * scale));
            }
        }
    }
    exact(dequant.download(), result);
    return result;
}

template <class T> void checkDot(T got, double ref, const char* op, I index) {
    const double eps = kDtype<T> == HIP_R_32F ? 2e-5 : kDtype<T> == HIP_R_16F ? .002 : .016;
    if (!(std::abs(double(float(got)) - ref) <= eps * (1 + std::abs(ref)))) {
        std::fprintf(stderr, "%s %s index %ld got %.9g expected %.9g\n", op, dtypeName<T>(),
                     long(index), double(float(got)), ref);
        std::exit(1);
    }
    ++gChecks;
}

// Quantize each group along logical K, including the strided groups in
// backward W. Keep the decoded values in FP32 until final output rounding.
template <class T>
std::vector<float> rounded(const std::vector<T>& x, I outer, I k, bool transpose = false) {
    std::vector<float> result(x.size());
    for (I i = 0; i < outer; ++i) {
        auto index = [&](I j) { return transpose ? j * outer + i : i * k + j; };
        for (I first = 0; first < k; first += 128) {
            I end = std::min(first + 128, k);
            float amax = 0;
            for (I j = first; j < end; ++j)
                amax = std::max(amax, std::abs(float(x[index(j)])));
            float scale = amax ? float(double(amax) / 448) : 1;
            for (I j = first; j < end; ++j)
                result[index(j)] = decode(encode(double(float(x[index(j)])) / scale)) * scale;
        }
    }
    return result;
}

// Run the backward repack on non-FP8 devices as well. Exercise a nonzero
// column offset, a partial final K block and varying source row scales.
void reblock() {
    I k = 144, n = 384, width = 256;
    std::mt19937 rng(730);
    std::vector<uint8_t> w(k * n);
    std::vector<float> scales(k * (n / 128)), dense(k * width);
    for (auto& u : w)
        u = (rng() & 128) | (rng() % 127);
    for (auto& v : scales)
        v = (1 + rng() % 63) / 127.f;
    for (I i = 0; i < k; ++i)
        for (I j = 0; j < width; ++j)
            dense[i * width + j] = decode(w[i * n + 128 + j]) * scales[i * 3 + 1 + j / 128];
    DevBuf<uint8_t> dw(w.size()), out(k * width);
    DevBuf<float> ds(scales.size()), os(2 * width);
    dw.upload(w);
    ds.upload(scales);
    auto* src = dw.ptr + 128;
    auto* sc = ds.ptr + 1;
    void* args[] = {&src, &sc, &out.ptr, &os.ptr, &k, &n, &width};
    OK(hipLaunchKernel(aurora::fp8::kernel(aurora::fp8::Reblock, HIP_R_32F), dim3(3),
                       dim3(aurora::fp8::kBlock), args, 0, gStream));
    auto packed = out.download();
    auto scale = os.download();
    std::vector<float> actual(k * width);
    for (I i = 0; i < k; ++i)
        for (I j = 0; j < width; ++j)
            actual[i * width + j] = decode(packed[i * width + j]) * scale[j * 2 + i / 128];
    exact(actual, rounded(dense, width, k, true));
    std::puts("PASS backward E4M3 weight reblocking");
}

template <class T> void linear(I tokens, I rows, I cols, int bs, bool bias, bool split) {
    std::mt19937 rng(unsigned(tokens * 1000 + rows + bs));
    std::normal_distribution<float> dist(0, 0.125f);
    std::vector<T> w(rows * cols), x(tokens * cols), dy(tokens * rows), b(rows);
    for (auto* v : {&w, &x, &dy, &b})
        for (auto& a : *v)
            a = T(dist(rng));
    std::fill_n(w.begin(), cols, T(0.0f));
    DevBuf<T> dw(w.size()), input(x.size()), grad(dy.size()), db(b.size()), y(dy.size()),
        dx(x.size());
    DevBuf<uint8_t> packed(w.size()), scratch(split ? 64 * cols * sizeof(T) + 16384 : 0);
    DevBuf<float> scales(rows * (bs ? (cols + 127) / 128 : 1));
    auto dense = quantize(w, dw, packed, scales, rows, cols, bs);
    input.upload(x);
    grad.upload(dy);
    db.upload(b);

    auto run = [&] {
        OK(auroraFp8LinearForward(gBlas, input.ptr, packed.ptr, scales.ptr, bias ? db.ptr : nullptr,
                                  y.ptr, kDtype<T>, tokens, rows, cols, bs, scratch.ptr,
                                  scratch.count, gStream));
        OK(auroraFp8LinearBackwardInput(gBlas, grad.ptr, packed.ptr, scales.ptr, dx.ptr, kDtype<T>,
                                        tokens, rows, cols, bs, scratch.ptr, scratch.count,
                                        gStream));
    };
    // Capture before eager execution to cover cold scratch and replay after
    // destroying the original graph. Poison both outputs between replays.
    OK(hipStreamSynchronize(gStream));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(gStream, hipStreamCaptureModeGlobal));
    OK(auroraFp8QuantizeE4M3(dw.ptr, packed.ptr, scales.ptr, kDtype<T>, rows, cols, bs, gStream));
    run();
    OK(hipStreamEndCapture(gStream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    auto before = aurora::fp8::nativeSubmissions();
    run();
    auto count = aurora::fp8::nativeSubmissions() - before;
    auto forward = y.download();
    auto backward = dx.download();
    for (int i = 0; i < 2; ++i) {
        OK(hipMemsetAsync(y.ptr, 0xff, y.count * sizeof(T), gStream));
        OK(hipMemsetAsync(dx.ptr, 0xff, dx.count * sizeof(T), gStream));
        OK(hipMemsetAsync(packed.ptr, 0xff, packed.count, gStream));
        OK(hipGraphLaunch(exec, gStream));
        exact(y.download(), forward);
        exact(dx.download(), backward);
    }
    OK(hipGraphExecDestroy(exec));
    bool fp8 = std::getenv("AURORA_HIP_FP8_COOPMAT_LINEAR") && enabled() && bs == 128 &&
               !(tokens % 16 || rows % 16 || cols % 128);
    REQUIRE(fp8 ? count >= 2 : count == 0);
    std::vector<float> qx, qw, qdy, qwt;
    if (fp8) {
        qx = rounded(x, tokens, cols);
        qw = rounded(w, rows, cols);
        qdy = rounded(dy, tokens, rows);
        qwt = rounded(qw, cols, rows, true);
    }
    for (I t = 0; t < tokens; ++t) {
        std::vector<double> accum(cols);
        for (I o = 0; o < rows; ++o) {
            double sum = bias ? float(b[o]) : 0;
            for (I k = 0; k < cols; ++k) {
                double weight = float(dense[o * cols + k]);
                if (fp8) {
                    sum += double(qw[o * cols + k]) * qx[t * cols + k];
                    accum[k] += double(qwt[o * cols + k]) * qdy[t * rows + o];
                } else {
                    sum += weight * float(x[t * cols + k]);
                    accum[k] += weight * float(dy[t * rows + o]);
                }
            }
            checkDot(forward[t * rows + o], sum, "Forward", t * rows + o);
        }
        for (I k = 0; k < cols; ++k)
            checkDot(backward[t * cols + k], accum[k], "BackwardInput", t * cols + k);
    }
}

template <class T> void parity() {
    {
        bool had = std::getenv("AURORA_HIP_FP8_COOPMAT_LINEAR") != nullptr;
        if (!had)
            REQUIRE(!setenv("AURORA_HIP_FP8_COOPMAT_LINEAR", "1", 1));
        linear<T>(16, 144, 128, 128, true, false);
        if (!had)
            REQUIRE(!unsetenv("AURORA_HIP_FP8_COOPMAT_LINEAR"));
    }
    for (int bs : {0, 128}) {
        for (I t : {1, 4, 8, 64, 512}) {
            linear<T>(t, 131, 145, bs, true, t == 64);
            linear<T>(t, 128, 256, bs, false, t == 512);
        }
        std::printf(
            "PASS %s bs=%d T=1,4,8,64,512 aligned/odd FP64 parity and bitwise graph replay\n",
            dtypeName<T>(), bs);
    }
}

// Always exercise the software implementation, even on a native device.
// A forced fallback is scoped so benchmarks see the original environment.
struct DisableNative {
    bool changed;
    explicit DisableNative(bool disable)
        : changed(disable && !std::getenv("AURORA_HIP_DISABLE_FP8_COOPMAT")) {
        if (changed)
            REQUIRE(!setenv("AURORA_HIP_DISABLE_FP8_COOPMAT", "1", 1));
    }
    ~DisableNative() {
        if (changed)
            REQUIRE(!unsetenv("AURORA_HIP_DISABLE_FP8_COOPMAT"));
    }
};

template <class T> void gemm(int af, int bf, int ta, int tb, I m, I n, I k, int bs, bool useBias) {
    I groups = bs == 128 ? (k + 127) / 128 : 1;
    std::mt19937 rng(27 + m + n + k);
    std::vector<uint8_t> a(m * k), b(k * n);
    std::vector<float> sa(bs < 0 ? 1 : m * groups), sb(bs < 0 ? 1 : n * groups);
    std::vector<T> c(m * n), bias(n);
    auto fill = [&](auto& v, int format) {
        for (auto& x : v)
            x = (rng() & 128) | ((format ? 48 : 32) + rng() % (format ? 16 : 32));
    };
    fill(a, af);
    fill(b, bf);
    for (auto* v : {&sa, &sb})
        for (auto& x : *v)
            x = (1 + rng() % 8) * 0.125f;
    for (auto* v : {&c, &bias})
        for (auto& x : *v)
            x = T((int(rng() % 15) - 7) * 0.125f);
    DevBuf<uint8_t> da(a.size()), db(b.size());
    DevBuf<float> dsa(sa.size()), dsb(sb.size());
    DevBuf<T> dc(c.size()), dbias(n);
    da.upload(a);
    db.upload(b);
    dc.upload(c);
    dbias.upload(bias);
    dsa.upload(sa);
    dsb.upload(sb);
    std::vector<double> pure(c.size()), scaled(c.size());
    std::vector<float> av(a.size()), bv(b.size());
    for (size_t i = 0; i < a.size(); ++i)
        av[i] = af ? decode5(a[i]) : decode(a[i]);
    for (size_t i = 0; i < b.size(); ++i)
        bv[i] = bf ? decode5(b[i]) : decode(b[i]);
    for (I i = 0; i < m; ++i)
        for (I j = 0; j < n; ++j) {
            double total = 0, dot = 0;
            for (I p = 0; p < k; ++p) {
                double prod =
                    double(av[ta ? p * m + i : i * k + p]) * bv[tb ? j * k + p : p * n + j];
                I g = bs == 128 ? p / 128 : 0;
                dot += prod;
                total += prod * sa[bs < 0 ? 0 : i * groups + g] * sb[bs < 0 ? 0 : j * groups + g];
            }
            pure[i * n + j] = 0.75 * dot - 0.5 * float(c[i * n + j]);
            scaled[i * n + j] = total + (useBias ? float(bias[j]) : 0.f);
        }
    auto check = [&](const auto& expected, const char* label) {
        auto got = dc.download();
        for (I i = 0; i < m * n; ++i)
            checkDot(got[i], expected[i], label, i);
        return got;
    };
    auto rc = auroraFp8GemmNative(da.ptr, db.ptr, dc.ptr, af, bf, kDtype<T>, ta, tb, m, n, k, .75f,
                                  -.5f, gStream);
    bool native = enabled(af, bf) && !((m | n | k) & 15);
    if (native) {
        OK(rc);
        check(pure, "Native GEMM");
    } else
        REQUIRE(rc == hipErrorNotSupported);
    auto run = [&] {
        OK(auroraFp8BlockGemm(da.ptr, dsa.ptr, db.ptr, dsb.ptr, useBias ? dbias.ptr : nullptr,
                              dc.ptr, af, bf, kDtype<T>, ta, tb, m, n, k, bs, gStream));
    };
    for (int pass = 0; pass <= (native ? 1 : 0); ++pass) {
        DisableNative force(pass);
        auto prior = aurora::fp8::nativeSubmissions();
        run();
        REQUIRE((aurora::fp8::nativeSubmissions() != prior) == (native && !pass));
        auto eager = check(scaled, "Block GEMM");
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        OK(hipStreamBeginCapture(gStream, hipStreamCaptureModeGlobal));
        run();
        OK(hipStreamEndCapture(gStream, &graph));
        OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        OK(hipGraphDestroy(graph));
        for (int replay = 0; replay < 2; ++replay) {
            OK(hipMemsetAsync(dc.ptr, 0xff, c.size() * sizeof(T), gStream));
            OK(hipGraphLaunch(exec, gStream));
            exact(dc.download(), eager);
        }
        OK(hipGraphExecDestroy(exec));
    }
}

template <class T> void gemms() {
    for (int af : {0, 1})
        for (int bf : {0, 1})
            for (int op : {0, 1, 2})
                gemm<T>(af, bf, op == 2, op == 1, 64, 64, 144, 128, true);
    gemm<T>(0, 1, 0, 0, 17, 21, 135, 128, false);
    gemm<T>(0, 0, 0, 1, 16, 32, 16, -1, false);
    gemm<T>(1, 0, 1, 0, 128, 64, 128, 0, true);
    gemm<T>(0, 0, 0, 1, 128, 64, 256, 128, false);
    std::printf("PASS %s FP8 GEMM supported modes, block FP64 parity and graph replay\n",
                dtypeName<T>());
}

void validation() {
    REQUIRE(auroraFp8QueryCaps(nullptr) == hipErrorInvalidValue);
    REQUIRE(auroraFp8QuantizeE5M2(nullptr, nullptr, nullptr, HIP_R_32F, 0, 128, 16, gStream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraFp8DequantizeE5M2(nullptr, nullptr, nullptr, HIP_R_32F, -1, 128, 128, gStream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraFp8RecommendedScratchBytes(131, 145, HIP_R_32F) == 131 * 145 * 4);
    REQUIRE(auroraFp8RecommendedScratchBytes(28672, 8192, HIP_R_16BF) == 32u << 20);
    REQUIRE(auroraFp8RecommendedScratchBytes(INT64_MAX, 2, HIP_R_16BF) == 0);
    REQUIRE(auroraFp8RecommendedScratchBytes(1, 2, HIP_R_8I) == 0);
    REQUIRE(auroraFp8QuantizeE4M3(nullptr, nullptr, nullptr, HIP_R_32F, 0, 128, 64, gStream) ==
            hipErrorInvalidValue);
    REQUIRE(auroraFp8DequantizeE4M3(nullptr, nullptr, nullptr, HIP_R_16F, -1, 0, 128, gStream) ==
            hipErrorInvalidValue);
    OK(auroraFp8QuantizeE4M3(nullptr, nullptr, nullptr, HIP_R_16F, 0, 15, 128, gStream));
    OK(auroraFp8DequantizeE4M3(nullptr, nullptr, nullptr, HIP_R_32F, 15, 0, 0, gStream));
    DevBuf<float> buf(128);
    DevBuf<uint8_t> codes(128);
    REQUIRE(auroraFp8GemmNative(codes.ptr, codes.ptr, buf.ptr, -1, 0, HIP_R_32F, 0, 1, 16, 16, 16,
                                1, 0, gStream) == hipErrorInvalidValue);
    REQUIRE(auroraFp8BlockGemm(codes.ptr, buf.ptr, codes.ptr, buf.ptr, nullptr, buf.ptr, 0, 0,
                               HIP_R_32F, 0, 1, 16, 16, 16, 64, gStream) == hipErrorInvalidValue);
    REQUIRE(auroraFp8LinearForward(gBlas, buf.ptr, codes.ptr, buf.ptr, nullptr, buf.ptr, HIP_R_32F,
                                   9, 1, 128, 128, buf.ptr, 511, gStream) == hipErrorInvalidValue);
}

enum class Path { Dense, Tiled, Native };
template <class F> void compare(double flops, const std::vector<Path>& paths, F run) {
    constexpr const char* labels[] = {"dense hipBLAS", "tiled-dequant FP8", "FP8 CoopMat"};
    std::vector<std::vector<double>> times(paths.size());
    OK(hipStreamSynchronize(gStream));
    for (int round = 0; round < 9; ++round) {
        for (size_t j = 0; j < paths.size(); ++j) {
            size_t mode = (round + j) % paths.size();
            DisableNative force(paths[mode] == Path::Tiled);
            bool setLin = paths[mode] == Path::Native && !std::getenv("AURORA_HIP_FP8_COOPMAT_LINEAR");
            if (setLin)
                REQUIRE(!setenv("AURORA_HIP_FP8_COOPMAT_LINEAR", "1", 1));
            auto before = aurora::fp8::nativeSubmissions();
            auto start = std::chrono::steady_clock::now();
            run(paths[mode]);
            OK(hipStreamSynchronize(gStream));
            if (setLin)
                REQUIRE(!unsetenv("AURORA_HIP_FP8_COOPMAT_LINEAR"));
            double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            bool hit = aurora::fp8::nativeSubmissions() != before;
            REQUIRE(hit == (paths[mode] == Path::Native));
            if (round >= 2)
                times[mode].push_back(ms);
        }
    }
    for (size_t i = 0; i < paths.size(); ++i) {
        auto& v = times[i];
        std::sort(v.begin(), v.end());
        std::printf("  %s %.3f ms [%.3f,%.3f] %.3f TFLOP/s\n", labels[int(paths[i])], v[3],
                    v.front(), v.back(), flops / (v[3] * 1e9));
    }
}

template <class T> void pureBench() {
    constexpr int n = 4096, count = n * n;
    DevBuf<uint8_t> a(count), b(count);
    DevBuf<BF> da(count), db(count), dense(count);
    DevBuf<T> c(count);
    float one = 1, zero = 0;
    for (int af : {0, 1}) {
        if (!enabled(af, 0))
            continue;
        // Use identical finite input values in both formats.
        OK(hipMemsetAsync(a.ptr, af ? 0x34 : 0x28, count, gStream));
        OK(hipMemsetAsync(b.ptr, 0x28, count, gStream));
        std::vector<BF> values(count, BF(0.25f));
        da.upload(values);
        db.upload(values);
        for (int op : {0, 1, 2}) {
            int ta = op == 2, tb = op == 1;
            std::printf("4096^3 %s x E4M3 %s -> %s vs BF16 hipBLAS\n", af ? "E5M2" : "E4M3",
                        ta   ? "TN"
                        : tb ? "NT"
                             : "NN",
                        dtypeName<T>());
            compare(2.0 * n * n * n, {Path::Dense, Path::Native}, [&](Path mode) {
                if (mode == Path::Native) {
                    OK(auroraFp8GemmNative(a.ptr, b.ptr, c.ptr, af, 0, kDtype<T>, ta, tb, n, n, n,
                                           1, 0, gStream));
                } else {
                    BLAS_OK(hipblasGemmEx(
                        gBlas, tb ? HIPBLAS_OP_T : HIPBLAS_OP_N, ta ? HIPBLAS_OP_T : HIPBLAS_OP_N,
                        n, n, n, &one, db.ptr, HIP_R_16BF, n, da.ptr, HIP_R_16BF, n, &zero,
                        dense.ptr, HIP_R_16BF, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                }
            });
        }
    }
}

template <class T> void bench(const char* label, int rows, int cols) {
    constexpr int tokens = 2048, bs = 128;
    constexpr auto dtype = kDtype<T>;
    const size_t count = size_t(rows) * cols;
    const size_t denseBytes = count * sizeof(T);
    const size_t packedBytes = count + sizeof(float) * (count / bs);
    const size_t scratch = auroraFp8RecommendedScratchBytes(rows, cols, dtype);
    const double flops = 2.0 * tokens * count;
    constexpr double mib = 1048576.0;
    DevBuf<T> w(count), x(tokens * cols), dy(tokens * rows), y(tokens * rows), dx(tokens * cols);
    DevBuf<uint8_t> packed(count);
    DevBuf<float> scales(count / bs);
    // Nonuniform finite inputs. Exclude one-time weight conversion and all
    // uploads from timing. Include activation quantization and W reblocking.
    {
        std::vector<T> values(count);
        uint32_t state = 7;
        for (auto& a : values) {
            state = state * 1664525u + 1013904223u;
            a = T((int(state >> 24) - 128) * 0x1p-12f);
        }
        w.upload(values);
        OK(hipStreamSynchronize(gStream));
    }
    OK(hipMemsetAsync(x.ptr, 0x3b, x.count * sizeof(T), gStream));
    OK(hipMemsetAsync(dy.ptr, 0x3b, dy.count * sizeof(T), gStream));
    OK(auroraFp8QuantizeE4M3(w.ptr, packed.ptr, scales.ptr, dtype, rows, cols, bs, gStream));
    OK(auroraFp8DequantizeE4M3(packed.ptr, scales.ptr, w.ptr, dtype, rows, cols, bs, gStream));
    OK(hipStreamSynchronize(gStream));
    std::printf("%s %s T=%d O=%d I=%d weights %.2f vs %.2f MiB (%.2f%% saved), scratch %.2f MiB\n",
                label, dtypeName<T>(), tokens, rows, cols, packedBytes / mib, denseBytes / mib,
                100.0 * (denseBytes - packedBytes) / denseBytes, scratch / mib);
    for (bool backward : {false, true}) {
        const float one = 1, zero = 0;
        std::puts(backward ? " BwdInput" : " Forward");
        std::vector<Path> paths = {Path::Dense, Path::Tiled};
        if (enabled())
            paths.push_back(Path::Native);
        compare(flops, paths, [&](Path mode) {
            if (mode == Path::Dense) {
                BLAS_OK(hipblasGemmEx(gBlas, backward ? HIPBLAS_OP_N : HIPBLAS_OP_T, HIPBLAS_OP_N,
                                      backward ? cols : rows, tokens, backward ? rows : cols, &one,
                                      w.ptr, dtype, cols, backward ? dy.ptr : x.ptr, dtype,
                                      backward ? rows : cols, &zero, backward ? dx.ptr : y.ptr,
                                      dtype, backward ? cols : rows, HIPBLAS_COMPUTE_32F,
                                      HIPBLAS_GEMM_DEFAULT));
            } else if (backward) {
                OK(auroraFp8LinearBackwardInput(gBlas, dy.ptr, packed.ptr, scales.ptr, dx.ptr,
                                                dtype, tokens, rows, cols, bs, nullptr, 0,
                                                gStream));
            } else {
                OK(auroraFp8LinearForward(gBlas, x.ptr, packed.ptr, scales.ptr, nullptr, y.ptr,
                                          dtype, tokens, rows, cols, bs, nullptr, 0, gStream));
            }
        });
    }
}

template <class T> void benchmark() {
    bench<T>("7B-MLP-up", 14336, 4096);
    bench<T>("70B-MLP-up", 28672, 8192);
    bench<T>("70B-MLP-down", 8192, 28672);
}
} // namespace
int main(int argc, char** argv) {
    OK(hipStreamCreate(&gStream));
    BLAS_OK(hipblasCreate(&gBlas));
    BLAS_OK(hipblasSetStream(gBlas, gStream));
    AuroraFp8Caps caps{}, listed{};
    OK(auroraFp8QueryCaps(&caps));
    OK(aurora::fp8::queryCaps(&listed, true));
    REQUIRE(!std::memcmp(&caps, &listed, sizeof(caps)));
    std::printf(
        "hasExtShaderFloat8=%d hasCoopMatFp8E4M3=%d hasCoopMatFp8E5M2=%d coopMatFp8Count=%d\n",
        caps.hasExtShaderFloat8, caps.hasCoopMatFp8E4M3, caps.hasCoopMatFp8E5M2,
        caps.coopMatFp8Count);
    validation();
    codebook();
    codebook5();
    scaledEdges();
    reblock();
    const auto mask = aurora::coopMatrixCaps().mask & aurora::coopMatFp8Mask;
    if (!caps.hasExtShaderFloat8 || std::getenv("AURORA_HIP_DISABLE_FP8_COOPMAT"))
        REQUIRE(!mask);
    std::printf("Enabled FP8 mask 0x%x\n", mask);
    if (!mask)
        std::puts("SKIP native FP8 cooperative matrices (unavailable or disabled)");
    gemms<float>();
    gemms<F16>();
    gemms<BF>();
    parity<float>();
    parity<F16>();
    parity<BF>();
    std::printf("ALL FP8 TESTS PASSED (%zu checks)\n", gChecks);
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) {
        std::puts("Two warmup rounds, seven interleaved rounds, median [min,max]");
        if (enabled() || enabled(1, 0)) {
            pureBench<float>();
            pureBench<BF>();
        } else
            std::puts("SKIP 4096^3 native FP8 benchmarks");
        std::puts("E4M3FN linear bs=128");
        benchmark<BF>();
        benchmark<F16>();
    }
    BLAS_OK(hipblasDestroy(gBlas));
    OK(hipStreamDestroy(gStream));
    return 0;
}
