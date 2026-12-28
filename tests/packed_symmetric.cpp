// Pack columns sequentially and compute the reference in dense storage.
// Exercise products before updates so an incorrect graph ordering is visible.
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

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool upper,
         int n, int ix, int iy) {
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    Buffer a(n * (n + 1) / 2 + 5), b(a.count), x((n - 1) * std::abs(ix) + 3);
    Buffer y((n - 1) * std::abs(iy) + 3), z(y.count), coeff(4);
    float alpha = -0.75f, beta = 0.5f;
    auto submit = [&]() {
        BLAS(hipblasSspmv(h, uplo, n, &alpha, a.data + 3, x.data + 1, ix, &beta, y.data + 1, iy));
        BLAS(hipblasSspr(h, uplo, n, &alpha, x.data + 1, ix, a.data + 3));
        ROC(rocblas_sspmv(r, fill, n, coeff.data + 1, b.data + 3, x.data + 1, ix,
                          coeff.data + 2, z.data + 1, iy));
        ROC(rocblas_sspr(r, fill, n, coeff.data + 1, x.data + 1, ix, b.data + 3));
    };
#ifndef __HIP_PLATFORM_AMD__
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    submit();
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = beta = poison;
#endif
    for (int pass = 0; pass < 3; ++pass) {
        Values dense(n * n), input(x.count, poison), host(y.count, -77), device(z.count, 83);
        Values scales{-97, pass == 2 ? 0.f : 1.25f, pass == 0 ? 0.f : -0.25f, 99};
        for (int i = 0; i < n; ++i) {
            input[indexOf(i, n, ix)] = float((i * 13 + pass * 3) % 19 - 7) / 4;
            host[indexOf(i, n, iy)] = float(i % 17 - 8) / 4;
            device[indexOf(i, n, iy)] = pass ? float(i % 13 - 6) / 8 : poison;
            for (int j = 0; j <= i; ++j)
                dense[i * n + j] = dense[j * n + i] = float((i * 17 + j * 11 + pass * 5) % 23 - 9) / 8;
        }
        auto pack = [&](float scale) {
            Values result(a.count, poison);
            size_t offset = 3;
            for (int j = 0; j < n; ++j)
                for (int i = upper ? 0 : j; i < (upper ? j + 1 : n); ++i)
                    result[offset++] = dense[i * n + j] +
                        scale * input[indexOf(i, n, ix)] * input[indexOf(j, n, ix)];
            CHECK(offset + 2 == a.count);
            return result;
        };
        a.write(pack(0));
        b.write(pack(0));
        x.write(input);
        y.write(host);
        z.write(device);
        coeff.write(scales);
#ifdef __HIP_PLATFORM_AMD__
        submit();
#else
        HIP(hipGraphLaunch(exec, stream));
#endif
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            double dot = 0;
            for (int j = 0; j < n; ++j)
                dot += double(dense[i * n + j]) * input[indexOf(j, n, ix)];
            int k = indexOf(i, n, iy);
            host[k] = float(-0.75 * dot + 0.5 * host[k]);
            device[k] = float(scales[1] * dot + (scales[2] ? scales[2] * device[k] : 0));
        }
        y.check(host);
        z.check(device);
        a.check(pack(-0.75f));
        b.check(pack(scales[1]));
        x.check(input);
        coeff.check(scales);
    }
#ifndef __HIP_PLATFORM_AMD__
    HIP(hipGraphExecDestroy(exec));
#endif
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    constexpr int huge = std::numeric_limits<int>::max();
    const float one = 1, zero = 0;
    Buffer a(10), x(4), y(4), scale(2);
    scale.write({0, 1});
    BLAS(hipblasSspmv(h, upper, 0, nullptr, nullptr, nullptr, 1, nullptr, nullptr, 1));
    BLAS(hipblasSspr(h, upper, 0, nullptr, nullptr, 1, nullptr));
    BLAS(hipblasSspmv(h, upper, 4, &zero, nullptr, nullptr, 1, &one, nullptr, 1));
    BLAS(hipblasSspr(h, upper, 4, &zero, nullptr, 1, nullptr));
    CHECK(hipblasSspr(h, upper, huge, &one, x.data, 1, a.data) == bad);
    CHECK(hipblasSspr(h, upper, 4, &one, x.data, 1, a.data + 1) == bad);
    CHECK(hipblasSspr(h, upper, 4, &one, a.data + 2, -1, a.data) == bad);
    CHECK(hipblasSspmv(h, upper, 4, &one, a.data + 1, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSspmv(h, upper, 4, &one, a.data, x.data, -1, &one, x.data, 1) == bad);
    CHECK(hipblasSspmv(h, upper, 4, &one, a.data, x.data, 1, &one, a.data + 2, -1) == bad);
    CHECK(rocblas_sspmv(r, rocblas_fill_lower, 4, scale.data, a.data,
                        x.data, 1, scale.data + 1, y.data, 0) == rocblas_status_invalid_size);
    CHECK(rocblas_sspr(r, rocblas_fill_upper, 4, a.data, x.data, 1, a.data)
          == rocblas_status_invalid_pointer);
    CHECK(rocblas_sspr(r, rocblas_fill_full, 4, scale.data, x.data, 1, a.data)
          == rocblas_status_invalid_value);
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
    BLAS(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    for (bool upper : {false, true}) {
        run(h, r, stream, upper, 139, -2, 3);
        run(h, r, stream, upper, 34, 3, -2);
        run(h, r, stream, upper, 7, -1, -1);
        run(h, r, stream, upper, 1, 1, 1);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS packed symmetric and graph checks passed");
}
