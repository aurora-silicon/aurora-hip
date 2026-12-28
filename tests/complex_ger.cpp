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

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool conjugate,
         int m, int n, int ix, int iy, bool shared = false) {
    const int lda = m + 5;
    Buffer x((m - 1) * std::abs(ix) + 3), y((n - 1) * std::abs(iy) + 3);
    Buffer a(lda * n + 6), b(a.count), coeff(3);
    const Complex fixed(-0.75, 0.5);
    auto alpha = pack(fixed);
    auto hipGer = conjugate ? hipblasCgerc : hipblasCgeru;
    auto rocGer = conjugate ? rocblas_cgerc : rocblas_cgeru;
    CHECK(!shared || (m == n && ix == iy));
    auto submit = [&]() {
        auto yp = shared ? x.data + 1 : y.data + 1;
        BLAS(hipGer(h, m, n, &alpha, x.data + 1, ix, yp, iy, a.data + 3, lda));
        ROC(rocGer(r, m, n, coeff.data + 1, x.data + 1, ix, yp, iy, b.data + 3, lda));
    };
    // Finite padding sentinels detect writes outside the logical matrix.
    Values host(a.count, pack({-31, 47})), device(b.count, pack({71, -27}));
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int k = 3 + i + j * lda;
            host[k] = pack({(i % 11 - 5) / 8., (j % 9 - 4) / 4.});
            device[k] = pack({(j % 7 - 3) / 4., (i % 17 - 8) / 8.});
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
    alpha = poison;
#endif
    // Accumulate on the previous result. Small dyadic inputs make every
    // intermediate exactly representable despite different product orders.
    for (int pass = 0; pass < 3; ++pass) {
        Complex scale = pass == 0 ? Complex(0, 1.25) : pass == 1 ? Complex() : Complex(-0.5, -0.25);
        Values scales{poison, pack(scale), poison}, left(x.count, poison), right(y.count, poison);
        std::vector<Complex> u(m), v(n);
        for (int i = 0; i < m; ++i) {
            u[i] = {((i + pass) % 9 - 4) / 4., ((5 * i + pass) % 11 - 5) / 8.};
            left[at(i, m, ix)] = pack(u[i]);
        }
        for (int j = 0; j < n; ++j) {
            v[j] = shared ? u[j] : Complex(((3 * j + pass) % 13 - 6) / 8., (j % 7 - 3) / 4.);
            right[at(j, n, iy)] = pack(v[j]);
        }
        x.write(left);
        if (!shared) y.write(right);
        coeff.write(scales);
#ifdef __HIP_PLATFORM_AMD__
        submit();
#else
        HIP(hipGraphLaunch(exec, stream));
#endif
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                int k = 3 + i + j * lda;
                Complex term = u[i] * (conjugate ? std::conj(v[j]) : v[j]);
                host[k] = pack(unpack(host[k]) + fixed * term);
                device[k] = pack(unpack(device[k]) + scale * term);
            }
        }
        a.check(host);
        b.check(device);
        x.check(left);
        if (!shared) y.check(right);
        coeff.check(scales);
    }
#ifndef __HIP_PLATFORM_AMD__
    HIP(hipGraphExecDestroy(exec));
#endif
    alpha = pack(0);
    coeff.write({poison, alpha, poison});
    x.write(Values(x.count, poison));
    submit();
    HIP(hipStreamSynchronize(stream));
    a.check(host);
    b.check(device);
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    const auto one = pack(1), zero = pack(0);
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    Buffer a(12), x(4), y(3), s(2);
    s.write({zero, one});
    for (auto call : {hipblasCgeru, hipblasCgerc}) {
        BLAS(call(h, 4, 0, nullptr, nullptr, 1, nullptr, 1, nullptr, 4));
        BLAS(call(h, 4, 3, &zero, nullptr, -1, nullptr, 1, nullptr, 4));
        CHECK(call(h, 4, 3, &one, x.data, 1, y.data, 1, a.data, 3) == bad);
        CHECK(call(h, 4, 3, &one, x.data, 1, y.data, 1, a.data + 1, 4) == bad);
        CHECK(call(h, 4, 3, &one, x.data, -2, y.data, 1, a.data, 4) == bad);
        CHECK(call(h, 4, 3, &one, x.data, -1, y.data, 0, a.data, 4) == bad);
        CHECK(call(h, 4, 3, &one, a.data + 1, -1, y.data, 1, a.data, 4) == bad);
        CHECK(call(h, 4, 3, &one, x.data, -1, a.data + 5, -2, a.data, 4) == bad);
    }
    for (auto call : {rocblas_cgeru, rocblas_cgerc}) {
        ROC(call(r, 4, 3, s.data, nullptr, 1, nullptr, 1, nullptr, 4));
        CHECK(call(r, 4, 3, s.data, x.data, 0, y.data, 1, a.data, 4) == rocblas_status_invalid_size);
        CHECK(call(r, 4, 3, a.data + 11, x.data, 1, y.data, 1, a.data, 4)
              == rocblas_status_invalid_pointer);
        CHECK(call(r, 4, 3, s.data + 1, x.data, 1, nullptr, 1, a.data, 4)
              == rocblas_status_invalid_pointer);
    }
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
    for (bool conjugate : {false, true}) {
        run(h, r, stream, conjugate, 137, 11, -3, 2);
        run(h, r, stream, conjugate, 7, 131, 2, -3);
        run(h, r, stream, conjugate, 1, 1, -1, -1);
        run(h, r, stream, conjugate, 17, 17, -2, -2, true);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS complex rank-one checks passed");
}
