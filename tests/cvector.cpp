// Dyadic inputs keep dot products exact across different reduction orders.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#if __has_include(<cublas_v2.h>) && !defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#define CHECK_CUBLAS_ALIAS 1
#endif
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)
#define OK(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)

namespace {
using Z = std::complex<double>;
hipComplex gpu(Z z) { return make_hipComplex(float(z.real()), float(z.imag())); }
Z cpu(hipComplex z) { return {z.x, z.y}; }

template <class T> struct Buffer {
    T* ptr{};
    explicit Buffer(size_t n) { CHECK(hipMallocManaged(&ptr, n * sizeof(T)) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
};

void product(hipblasHandle_t h, hipStream_t stream, bool device) {
    constexpr int n = 1031;
    Buffer<hipComplex> x(2 * n + 3), y(3 * n + 4), values(5);
    Buffer<float> norm(3);
    std::vector<Z> u(2 * n + 3, Z(77, -33)), v(3 * n + 4, Z(27, -45));
    const Z factor(0.5, -0.25);
    values.ptr[1] = gpu(factor);
    hipComplex alpha = gpu(factor), dotu{}, dotc{};
    float length{};
    for (int i = 0; i < n; ++i) {
        u[1 + i * 2] = Z((i % 7 - 3) / 4.0, (i % 5 - 1) / 8.0);
        v[2 + i * 3] = Z((i % 9 - 4) / 8.0, (i % 11 - 5) / 4.0);
    }
    std::transform(u.begin(), u.end(), x.ptr, gpu);
    std::transform(v.begin(), v.end(), y.ptr, gpu);
    OK(hipblasSetPointerMode(h, device ? HIPBLAS_POINTER_MODE_DEVICE : HIPBLAS_POINTER_MODE_HOST));
    const auto* coeff = device ? values.ptr + 1 : &alpha;
    OK(hipblasCscal(h, n, coeff, x.ptr + 1, 2));
    OK(hipblasCaxpy(h, n, coeff, x.ptr + 1, -2, y.ptr + 2, 3));
    OK(hipblasCdotu(h, n, x.ptr + 1, -2, y.ptr + 2, 3, device ? values.ptr + 2 : &dotu));
    OK(hipblasCdotc(h, n, x.ptr + 1, -2, y.ptr + 2, 3, device ? values.ptr + 3 : &dotc));
    OK(hipblasScnrm2(h, n, x.ptr + 1, 2, device ? norm.ptr + 1 : &length));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    Z expectedU{}, expectedC{};
    double sq = 0;
    for (int i = 0; i < n; ++i) {
        Z& a = u[1 + 2 * (n - 1 - i)];
        Z& b = v[2 + 3 * i];
        a *= factor;
        b += factor * a;
        expectedU += a * b;
        expectedC += std::conj(a) * b;
        sq += std::norm(a);
    }
    CHECK(cpu(device ? values.ptr[2] : dotu) == expectedU);
    CHECK(cpu(device ? values.ptr[3] : dotc) == expectedC);
    CHECK(std::abs((device ? norm.ptr[1] : length) - std::sqrt(sq)) < 1e-5 * std::sqrt(sq));
    for (size_t i = 0; i < u.size(); ++i)
        CHECK(cpu(x.ptr[i]) == u[i]);
    for (size_t i = 0; i < v.size(); ++i)
        CHECK(cpu(y.ptr[i]) == v[i]);
}

void replay(hipblasHandle_t h, hipStream_t stream) {
    Buffer<hipComplex> storage(8);
    Buffer<float> norm(1);
    auto a = storage.ptr, x = a + 1, y = a + 3, out = a + 5;
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    OK(hipblasCscal(h, 2, a, x, 1));
    OK(hipblasCaxpy(h, 2, a, x, 1, y, -1));
    OK(hipblasCdotu(h, 2, x, 1, y, -1, out));
    OK(hipblasCdotc(h, 2, x, 1, y, -1, out + 1));
    OK(hipblasScnrm2(h, 2, y, 1, norm.ptr));
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    for (int pass = 0; pass < 3; ++pass) {
        Z alpha(pass, 1 - pass);
        a[0] = gpu(alpha);
        Z plain{}, conjugate{};
        double ssq = 0;
        for (int i = 0; i < 2; ++i) {
            Z u(i + 1, -pass), v(2 - i, 3);
            x[i] = gpu(u);
            y[1 - i] = gpu(v);
            u *= alpha;
            v += alpha * u;
            plain += u * v;
            conjugate += std::conj(u) * v;
            ssq += std::norm(v);
        }
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(cpu(out[0]) == plain && cpu(out[1]) == conjugate);
        CHECK(std::abs(norm.ptr[0] - std::sqrt(ssq)) < 1e-5);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
}

void validate(hipblasHandle_t h) {
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    Buffer<hipComplex> data(4);
    hipComplex z = gpu({1, 2});
    float length = 1;
    OK(hipblasCdotu(h, 0, nullptr, 1, nullptr, 1, &z));
    CHECK(cpu(z) == Z{});
    OK(hipblasScnrm2(h, 4, nullptr, -1, &length));
    CHECK(length == 0);
    OK(hipblasCscal(h, 4, nullptr, nullptr, -1));
    CHECK(hipblasCdotc(h, 3, data.ptr, 2, data.ptr, 1, &z) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasCdotu(h, 1, data.ptr, 0, data.ptr, 1, &z) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasCaxpy(h, 2, &z, data.ptr, 1, data.ptr, 0) == HIPBLAS_STATUS_INVALID_VALUE);
    for (float scale : {1e-30f, 1e30f}) {
        data.ptr[0] = make_hipComplex(3 * scale, -4 * scale);
        OK(hipblasScnrm2(h, 1, data.ptr, 1, &length));
        CHECK(std::abs(length / scale - 5.0f) < 1e-5f);
    }
#ifdef CHECK_CUBLAS_ALIAS
    cuComplex alpha = make_cuComplex(0, 1);
    data.ptr[0] = make_cuComplex(1, 2);
    data.ptr[1] = make_cuComplex(3, 4);
    CHECK(cublasCscal(h, 1, &alpha, data.ptr, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasCaxpy(h, 1, &alpha, data.ptr, 1, data.ptr + 1, 1) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasCdotu(h, 1, data.ptr, 1, data.ptr + 1, 1, &z) == CUBLAS_STATUS_SUCCESS);
    CHECK(cpu(z) == Z(-6, -2));
    CHECK(cublasCdotc(h, 1, data.ptr, 1, data.ptr + 1, 1, &z) == CUBLAS_STATUS_SUCCESS);
    CHECK(cpu(z) == Z(-2, -6));
    CHECK(cublasScnrm2(h, 1, data.ptr, 1, &length) == CUBLAS_STATUS_SUCCESS);
    CHECK(std::abs(length - std::sqrt(5.0f)) < 1e-5f);
#endif
}
} // namespace

int main() {
    hipblasHandle_t h{};
    hipStream_t stream{};
    OK(hipblasCreate(&h));
    product(h, nullptr, false);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(hipblasSetStream(h, stream));
    product(h, stream, true);
    replay(h, stream);
    validate(h);
    OK(hipblasDestroy(h));
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("FP32 complex vector operations and graph replay matched CPU references");
}
