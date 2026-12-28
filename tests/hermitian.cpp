// Use the SDK's HIP-compatible complex typedef so both libraries can share
// input vectors. Build the reference with std::complex<double>.
#ifndef ROCM_MATHLIBS_API_USE_HIP_COMPLEX
#define ROCM_MATHLIBS_API_USE_HIP_COMPLEX
#endif
#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>

#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define HIP(call) CHECK((call) == hipSuccess)
#define BLAS(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)
#define ROC(call) CHECK((call) == rocblas_status_success)

namespace {
using Complex = std::complex<double>;
using Values = std::vector<hipComplex>;
const float nanValue = std::numeric_limits<float>::quiet_NaN();
const auto poison = make_hipComplex(nanValue, nanValue);
hipComplex pack(Complex z) { return make_hipComplex(float(z.real()), float(z.imag())); }
Complex unpack(hipComplex z) { return {hipCrealf(z), hipCimagf(z)}; }

struct Buffer {
    hipComplex* data{};
    size_t count;
    explicit Buffer(size_t n) : count(n) { HIP(hipMalloc(&data, n * sizeof(hipComplex))); }
    ~Buffer() { HIP(hipFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void write(const Values& v) {
        CHECK(v.size() == count);
        HIP(hipMemcpy(data, v.data(), count * sizeof(hipComplex), hipMemcpyHostToDevice));
    }
    void check(const Values& v) {
        CHECK(v.size() == count);
        Values got(count);
        HIP(hipMemcpy(got.data(), data, count * sizeof(hipComplex), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            if (std::isnan(v[i].x)) CHECK(std::isnan(got[i].x) && std::isnan(got[i].y));
            else CHECK(unpack(got[i]) == unpack(v[i]));
        }
    }
};

int at(int i, int length, int step) {
    return 1 + (step < 0 ? length - 1 - i : i) * std::abs(step);
}

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool upper, int n, int inc) {
    const auto fill = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto rocFill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    const int lda = n + 5;
    Buffer x((n - 1) * std::abs(inc) + 3), a(lda * n + 6), b(a.count);
    float* coeff{};
    HIP(hipMalloc(&coeff, 3 * sizeof(float)));
    constexpr float fixed = -0.75f;
    float alpha = fixed;
    auto submit = [&]() {
        BLAS(hipblasCher(h, fill, n, &alpha, x.data + 1, inc, a.data + 3, lda));
        ROC(rocblas_cher(r, rocFill, n, coeff + 1, x.data + 1, inc, b.data + 3, lda));
    };
    // Use distinct finite guards in the unused triangle and column gaps.
    // The imaginary diagonal is deliberately undefined before the first update.
    Values host(a.count, pack({-31, 47})), device(b.count, pack({71, -27}));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (upper ? i > j : i < j) continue;
            int k = 3 + i + j * lda;
            host[k] = pack({(i % 11 - 5) / 8., i == j ? nanValue : (j % 9 - 4) / 4.});
            device[k] = pack({(j % 7 - 3) / 4., i == j ? 19. : (i % 17 - 8) / 8.});
        }
    }
    a.write(host);
    b.write(device);
#ifndef __HIP_PLATFORM_AMD__
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    submit();
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = nanValue;
#endif
    // Accumulate successive updates. All inputs are dyadic so exact checks
    // against the double-precision outer product are possible.
    for (int pass = 0; pass < 3; ++pass) {
        float scales[] = {71.f, pass == 0 ? 1.25f : pass == 1 ? 0.f : -0.5f, -83.f};
        Values input(x.count, poison);
        std::vector<Complex> u(n);
        for (int i = 0; i < n; ++i) {
            u[i] = {((i + pass) % 9 - 4) / 4., ((5 * i + pass) % 11 - 5) / 8.};
            input[at(i, n, inc)] = pack(u[i]);
        }
        x.write(input);
        HIP(hipMemcpy(coeff, scales, sizeof(scales), hipMemcpyHostToDevice));
#ifdef __HIP_PLATFORM_AMD__
        submit();
#else
        HIP(hipGraphLaunch(exec, stream));
#endif
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (upper ? i > j : i < j) continue;
                int k = 3 + i + j * lda;
                if (i == j) {
                    host[k].y = 0;
                    device[k].y = 0;
                }
                Complex term = u[i] * std::conj(u[j]);
                host[k] = pack(unpack(host[k]) + double(fixed) * term);
                device[k] = pack(unpack(device[k]) + double(scales[1]) * term);
            }
        }
        a.check(host);
        b.check(device);
        x.check(input);
        float got[3];
        HIP(hipMemcpy(got, coeff, sizeof(got), hipMemcpyDeviceToHost));
        for (int i = 0; i < 3; ++i) CHECK(got[i] == scales[i]);
    }
#ifndef __HIP_PLATFORM_AMD__
    HIP(hipGraphExecDestroy(exec));
#endif
    alpha = 0;
    HIP(hipMemcpy(coeff + 1, &alpha, sizeof(alpha), hipMemcpyHostToDevice));
    x.write(Values(x.count, poison));
    submit();
    HIP(hipStreamSynchronize(stream));
    a.check(host);
    b.check(device);
    HIP(hipFree(coeff));
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    const float one = 1, zero = 0;
    Buffer a(16), x(4);
    BLAS(hipblasCher(h, upper, 0, nullptr, nullptr, 1, nullptr, 1));
    BLAS(hipblasCher(h, upper, 4, &zero, nullptr, 1, nullptr, 4));
    CHECK(hipblasCher(h, HIPBLAS_FILL_MODE_FULL, 4, &one, x.data, 1, a.data, 4)
          == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasCher(h, upper, 4, &one, x.data, 1, a.data, 3) == bad);
    CHECK(hipblasCher(h, upper, 4, &one, x.data, 1, a.data + 1, 4) == bad);
    CHECK(hipblasCher(h, upper, 4, &one, x.data, -2, a.data, 4) == bad);
    CHECK(hipblasCher(h, upper, 4, &one, a.data + 1, -1, a.data, 4) == bad);
    float* scale = reinterpret_cast<float*>(a.data) + 31;
    CHECK(rocblas_cher(r, rocblas_fill_upper, 4, scale, x.data, 0, a.data, 4)
          == rocblas_status_invalid_size);
    CHECK(rocblas_cher(r, rocblas_fill_upper, 4, scale, x.data, 1, a.data, 4)
          == rocblas_status_invalid_pointer);
    HIP(hipMemcpy(scale, &zero, sizeof(zero), hipMemcpyHostToDevice));
    ROC(rocblas_cher(r, rocblas_fill_lower, 4, scale, nullptr, -1, nullptr, 4));
}
#endif
} // namespace

int main() {
    hipStream_t stream{};
    hipblasHandle_t h{};
    rocblas_handle r{};
    HIP(hipStreamCreate(&stream));
    BLAS(hipblasCreate(&h));
    ROC(rocblas_create_handle(&r));
    BLAS(hipblasSetStream(h, stream));
    ROC(rocblas_set_stream(r, stream));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    for (bool upper : {false, true}) {
        run(h, r, stream, upper, 137, -3);
        run(h, r, stream, upper, 19, 2);
        run(h, r, stream, upper, 1, -1);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS Hermitian rank-one checks passed");
}
