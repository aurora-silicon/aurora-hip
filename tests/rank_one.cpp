// Cross-SDK symmetric matrix-vector checks with poisoned triangle and padding.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>

#include <cmath>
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
using Values = std::vector<float>;
const float poison = std::numeric_limits<float>::quiet_NaN();

struct Buffer {
    float* data{};
    size_t count;
    explicit Buffer(size_t n) : count(n) { HIP(hipMalloc(&data, n * sizeof(float))); }
    ~Buffer() { HIP(hipFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void write(const Values& input) {
        CHECK(count == input.size());
        HIP(hipMemcpy(data, input.data(), count * sizeof(float), hipMemcpyHostToDevice));
    }
    void check(const Values& expected) {
        Values got(count);
        HIP(hipMemcpy(got.data(), data, count * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            if (std::isnan(expected[i])) CHECK(std::isnan(got[i]));
            else CHECK(std::abs(got[i] - expected[i]) <= 1e-5f * (1 + std::abs(expected[i])));
        }
    }
};

int indexOf(int i, int n, int inc) {
    return 1 + (inc < 0 ? n - 1 - i : i) * std::abs(inc);
}

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool upper, int n, int ix, int iy) {
    const int lda = n + 5;
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    Buffer a(lda * n + 4), x(n * std::abs(ix) + 2), y(n * std::abs(iy) + 2), z(y.count), coeff(4);
    float alpha = -0.75f, beta = 0.25f;
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSsymv(h, uplo, n, &alpha, a.data + 3, lda, x.data + 1, ix, &beta, y.data + 1, iy));
    ROC(rocblas_ssymv(r, fill, n, coeff.data + 1, a.data + 3, lda, x.data + 1, ix,
                      coeff.data + 2, z.data + 1, iy));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = beta = poison;
    for (int pass = 0; pass < 3; ++pass) {
        Values dense(n * n), matrix(a.count, poison), input(x.count, poison);
        Values host(y.count, -117), device(z.count, -119);
        Values scales{-88, pass == 2 ? 0.f : 1.5f, pass == 0 ? 0.f : -0.5f, -89};
        for (int i = 0; i < n; ++i) {
            input[indexOf(i, n, ix)] = float((i * 17 + pass) % 19 - 9) / 8;
            host[indexOf(i, n, iy)] = float(i % 11 - 5) / 4;
            device[indexOf(i, n, iy)] = pass ? float(i % 13 - 6) / 8 : poison;
            for (int j = 0; j <= i; ++j) {
                float value = float((i * 17 + j * 7 + pass * 11) % 23 - 11) / 16;
                dense[i * n + j] = dense[j * n + i] = value;
                matrix[3 + (upper ? j + i * lda : i + j * lda)] = value;
            }
        }
        a.write(matrix);
        x.write(input);
        y.write(host);
        z.write(device);
        coeff.write(scales);
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            double sum = 0;
            for (int j = 0; j < n; ++j)
                sum += double(dense[i * n + j]) * input[indexOf(j, n, ix)];
            int k = indexOf(i, n, iy);
            host[k] = float(-0.75 * sum + 0.25 * host[k]);
            device[k] = float(scales[1] * sum + (scales[2] ? scales[2] * device[k] : 0));
        }
        y.check(host);
        z.check(device);
        a.check(matrix);
        x.check(input);
        coeff.check(scales);
    }
    HIP(hipGraphExecDestroy(exec));
    const float zero = 0, minus = -1;
    Values out(y.count, 7);
    y.write(out);
    a.write(Values(a.count, poison));
    x.write(Values(x.count, poison));
    BLAS(hipblasSsymv(h, uplo, n, &zero, a.data + 3, lda, x.data + 1, ix, &minus, y.data + 1, iy));
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < n; ++i) out[indexOf(i, n, iy)] = -7;
    y.check(out);
#ifndef __HIP_PLATFORM_AMD__
    const float one = 1;
    BLAS(hipblasSsymv(h, uplo, 0, nullptr, nullptr, 1, nullptr, 1, nullptr, nullptr, 1));
    CHECK(hipblasSsymv(h, HIPBLAS_FILL_MODE_FULL, n, &one, a.data, lda, x.data, ix, &one,
                       y.data, iy) == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasSsymv(h, uplo, n, &one, a.data, n - 1, x.data, ix, &one,
                       y.data, iy) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(hipblasSsymv(h, uplo, n, &one, a.data, lda, x.data, ix, &one,
                       x.data, ix) == HIPBLAS_STATUS_INVALID_VALUE);
    if (n > 1)
        CHECK(hipblasSsymv(h, uplo, n, &one, a.data + a.count - 1, lda, x.data, ix, &one,
                           y.data, iy) == HIPBLAS_STATUS_INVALID_VALUE);
    CHECK(rocblas_ssymv(r, fill, n, coeff.data, a.data, lda, x.data, 0, coeff.data + 1,
                         y.data, iy) == rocblas_status_invalid_size);
    CHECK(rocblas_ssymv(r, fill, n, y.data, a.data, lda, x.data, ix, coeff.data + 1,
                         y.data, iy) == rocblas_status_invalid_pointer);
#endif
}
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
    run(h, r, stream, true, 137, -2, 3);
    run(h, r, stream, false, 33, 3, -2);
    run(h, r, stream, false, 1, -1, -1);
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS symmetric matrix-vector and graph checks passed");
}
