// Cross-check symmetric band storage with row-major dense products. NaNs
// poison the unused corners, leading-dimension padding and stride gaps.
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
         int n, int bandwidth, int ix, int iy, int padding) {
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    const int lda = bandwidth + 1 + padding;
    Buffer a(lda * n + 5), x((n - 1) * std::abs(ix) + 3);
    Buffer y((n - 1) * std::abs(iy) + 3), z(y.count), coeff(4);
    float alpha = -0.75f, beta = 0.5f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSsbmv(h, uplo, n, bandwidth, &alpha, a.data + 3, lda, x.data + 1, ix,
                      &beta, y.data + 1, iy));
#ifndef __HIP_PLATFORM_AMD__
    ROC(rocblas_ssbmv(r, fill, n, bandwidth, coeff.data + 1, a.data + 3, lda, x.data + 1,
                       ix, coeff.data + 2, z.data + 1, iy));
#endif
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = beta = poison;
    for (int pass = 0; pass < 3; ++pass) {
        Values dense(n * n, 0), packed(a.count, poison), input(x.count, poison);
        Values host(y.count, -77), device(z.count, 83);
        Values scales{-97, pass == 2 ? 0.f : 1.25f, pass == 0 ? 0.f : -0.25f, 99};
        // Populate one diagonal at a time, then mirror it into a
        // separate, ordinary row-major matrix for the reference.
        for (int d = 0; d <= bandwidth; ++d) {
            for (int i = 0; i + d < n; ++i) {
                int j = i + d;
                float v = float((i * 17 + j * 11 + pass * 5) % 23 - 9) / 8;
                dense[i * n + j] = dense[j * n + i] = v;
                int index = upper ? bandwidth - d + j * lda : d + i * lda;
                packed[3 + index] = v;
            }
        }
        for (int j = 0; j < n; ++j)
            input[indexOf(j, n, ix)] = float((j * 13 + pass * 3) % 19 - 7) / 4;
        for (int i = 0; i < n; ++i) {
            host[indexOf(i, n, iy)] = float(i % 17 - 8) / 4;
            device[indexOf(i, n, iy)] = pass ? float(i % 13 - 6) / 8 : poison;
        }
        a.write(packed);
        x.write(input);
        y.write(host);
        z.write(device);
        coeff.write(scales);
        HIP(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        ROC(rocblas_ssbmv(r, fill, n, bandwidth, coeff.data + 1, a.data + 3, lda, x.data + 1,
                           ix, coeff.data + 2, z.data + 1, iy));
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
        a.check(packed);
        x.check(input);
        coeff.check(scales);
    }
    HIP(hipGraphExecDestroy(exec));

    // Zero alpha must suppress reads even from entirely poisoned arrays.
    const float zero = 0, minus = -1;
    Values expected(y.count, 7);
    a.write(Values(a.count, poison));
    x.write(Values(x.count, poison));
    y.write(expected);
    z.write(expected);
    coeff.write({1, zero, minus, 1});
    BLAS(hipblasSsbmv(h, uplo, n, bandwidth, &zero, a.data + 3, lda, x.data + 1, ix,
                      &minus, y.data + 1, iy));
    ROC(rocblas_ssbmv(r, fill, n, bandwidth, coeff.data + 1, a.data + 3, lda, x.data + 1,
                       ix, coeff.data + 2, z.data + 1, iy));
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < n; ++i) expected[indexOf(i, n, iy)] = -7;
    y.check(expected);
    z.check(expected);
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r, hipStream_t stream) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    constexpr int huge = std::numeric_limits<int>::max();
    const float one = 1, zero = 0;
    Buffer a(12), x(4), y(4), scale(2);
    scale.write({0, 1});
    BLAS(hipblasSsbmv(h, upper, 0, 2, nullptr, nullptr, 3, nullptr, 1, nullptr, nullptr, 1));
    BLAS(hipblasSsbmv(h, upper, 4, 2, &zero, nullptr, 3, nullptr, 1, &one, nullptr, 1));
    CHECK(hipblasSsbmv(h, upper, 4, -1, &one, a.data, 3, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSsbmv(h, upper, 4, huge, &one, a.data, huge, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSsbmv(h, upper, 4, 2, &one, a.data, 2, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSsbmv(h, upper, 4, 2, &one, a.data + 1, 3, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSsbmv(h, upper, 4, 2, &one, a.data, 3, x.data, -2, &one, y.data, 1) == bad);
    CHECK(hipblasSsbmv(h, upper, 4, 2, &one, a.data, 3, x.data, -1, &one, x.data, 1) == bad);
    CHECK(hipblasSsbmv(h, upper, 4, 2, &one, a.data, 3, x.data, 1, &one, a.data + 2, -1) == bad);
    CHECK(rocblas_ssbmv(r, rocblas_fill_lower, 4, 2, scale.data, a.data, 3,
                         x.data, 1, scale.data + 1, y.data, 0) == rocblas_status_invalid_size);
    CHECK(rocblas_ssbmv(r, rocblas_fill_lower, 4, 2, y.data, a.data, 3,
                         x.data, 1, scale.data + 1, y.data, 1) == rocblas_status_invalid_pointer);
    CHECK(hipblasSsbmv(h, HIPBLAS_FILL_MODE_FULL, 4, 2, &one, a.data, 3, x.data, 1,
                       &one, y.data, 1) == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(rocblas_ssbmv(r, rocblas_fill_full, 4, 2, scale.data, a.data, 3,
                        x.data, 1, scale.data + 1, y.data, 1) == rocblas_status_invalid_value);
    y.write(Values(4, 9));
    ROC(rocblas_ssbmv(r, rocblas_fill_lower, 4, 2, scale.data, nullptr, 3, nullptr, 1,
                       scale.data, y.data, 1));
    HIP(hipStreamSynchronize(stream));
    y.check(Values(4, 0));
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
        run(h, r, stream, upper, 139, 5, -2, 3, 4);
        run(h, r, stream, upper, 35, 7, 3, -2, 0);
        run(h, r, stream, upper, 7, 0, -1, -1, 0);
        run(h, r, stream, upper, 19, 18, 1, 2, 3);
        run(h, r, stream, upper, 1, 0, -1, 1, 0);
        run(h, r, stream, upper, 5, 8, 1, -2, 2);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r, stream);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS symmetric band and graph checks passed");
}
