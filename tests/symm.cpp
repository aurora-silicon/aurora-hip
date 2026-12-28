// Compare both sides and triangles with dense FP64 products. The unused
// triangle is poisoned, and the output padding must remain intact.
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
            else CHECK(got[i] == expected[i]);
        }
    }
};

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, int m, int n,
         bool right, bool upper) {
    const int order = right ? n : m;
    const int lda = order + 5, ldb = m + 3, ldc = m + 7;
    const auto side = right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto which = right ? rocblas_side_right : rocblas_side_left;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    Buffer a(lda * order + 4), b(ldb * n + 5), host(ldc * n + 6), device(host.count), coeff(4);
    float alpha = -0.75f, beta = 0.5f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSsymm(h, side, uplo, m, n, &alpha, a.data + 1, lda, b.data + 2, ldb,
                      &beta, host.data + 3, ldc));
#ifndef __HIP_PLATFORM_AMD__
    ROC(rocblas_ssymm(r, which, fill, m, n, coeff.data + 1, a.data + 1, lda, b.data + 2,
                       ldb, coeff.data + 2, device.data + 3, ldc));
#endif
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = beta = poison;
    for (int pass = 0; pass < 3; ++pass) {
        Values stored(a.count, poison), general(b.count, poison);
        Values symmetric(order * order), dense(m * n);
        Values first(host.count, -91), second(device.count, 97);
        Values scales{103, pass == 2 ? 0.f : 1.25f, pass == 0 ? 0.f : -0.25f, -109};
        for (int i = 0; i < order; ++i) {
            for (int j = 0; j <= i; ++j) {
                float value = float((i * 11 + j * 17 + pass * 3) % 23 - 11) / 8;
                symmetric[i * order + j] = symmetric[j * order + i] = value;
                stored[1 + (upper ? j + i * lda : i + j * lda)] = value;
            }
        }
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                dense[i * n + j] = float((i * 13 + j * 5 + pass * 7) % 19 - 9) / 4;
                general[2 + i + j * ldb] = dense[i * n + j];
                first[3 + i + j * ldc] = float((i * 7 + j * 3) % 13 - 6) / 8;
                second[3 + i + j * ldc] = pass ? float((i * 5 + j * 11) % 17 - 8) / 4 : poison;
            }
        }
        a.write(stored);
        b.write(general);
        host.write(first);
        device.write(second);
        coeff.write(scales);
        HIP(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        // Exercise the native device coefficient path outside capture.
        ROC(rocblas_ssymm(r, which, fill, m, n, coeff.data + 1, a.data + 1, lda, b.data + 2,
                           ldb, coeff.data + 2, device.data + 3, ldc));
#endif
        HIP(hipStreamSynchronize(stream));

        // Form the ordinary row-major matrix product. All test inputs are
        // small dyadic fractions so the reference is exact in FP32 as well.
        const auto& left = right ? dense : symmetric;
        const auto& rhs = right ? symmetric : dense;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double sum = 0;
                for (int k = 0; k < order; ++k)
                    sum += double(left[i * order + k]) * rhs[k * n + j];
                int pos = 3 + i + j * ldc;
                first[pos] = float(-0.75 * sum + 0.5 * first[pos]);
                second[pos] = float(scales[1] * sum + (scales[2] ? scales[2] * second[pos] : 0));
            }
        }
        host.check(first);
        device.check(second);
        a.check(stored);
        b.check(general);
        coeff.check(scales);
    }
    HIP(hipGraphExecDestroy(exec));

    // Neither input may contribute NaNs when alpha is zero.
    Values expected(host.count, 8);
    host.write(expected);
    device.write(expected);
    a.write(Values(a.count, poison));
    b.write(Values(b.count, poison));
    const float zero = 0, halfScale = 0.5f;
    coeff.write({1, zero, halfScale, 1});
    BLAS(hipblasSsymm(h, side, uplo, m, n, &zero, a.data + 1, lda, b.data + 2, ldb,
                      &halfScale, host.data + 3, ldc));
    ROC(rocblas_ssymm(r, which, fill, m, n, coeff.data + 1, a.data + 1, lda, b.data + 2,
                       ldb, coeff.data + 2, device.data + 3, ldc));
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) expected[3 + i + j * ldc] = 4;
    host.check(expected);
    device.check(expected);
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto left = HIPBLAS_SIDE_LEFT;
    constexpr auto right = HIPBLAS_SIDE_RIGHT;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    const float one = 1, zero = 0;
    Buffer a(16), b(8), c(8), scale(2);
    scale.write({zero, one});
    BLAS(hipblasSsymm(h, left, upper, 0, 4, nullptr, nullptr, 1, nullptr, 1, nullptr, nullptr, 1));
    BLAS(hipblasSsymm(h, right, upper, 2, 4, &zero, nullptr, 4, nullptr, 2, &one, nullptr, 2));
    CHECK(hipblasSsymm(h, HIPBLAS_SIDE_BOTH, upper, 2, 4, &one, a.data, 4, b.data, 2,
                       &zero, c.data, 2) == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasSsymm(h, right, upper, 2, 4, &one, a.data, 2, b.data, 2, &zero, c.data, 2) == bad);
    CHECK(hipblasSsymm(h, left, upper, 4, 2, &one, a.data, 4, b.data, 3, &zero, c.data, 4) == bad);
    CHECK(hipblasSsymm(h, left, upper, 4, 2, &one, a.data + 1, 4, b.data, 4, &zero, c.data, 4) == bad);
    CHECK(hipblasSsymm(h, left, upper, 4, 2, &one, a.data, 4, b.data, 4, &zero, a.data + 2, 4) == bad);
    CHECK(hipblasSsymm(h, left, upper, 4, 2, &one, a.data, 4, b.data, 4, &zero, b.data, 4) == bad);
    CHECK(rocblas_ssymm(r, rocblas_side_right, rocblas_fill_upper, 2, 4, scale.data + 1,
                        a.data, 3, b.data, 2, scale.data, c.data, 2) == rocblas_status_invalid_size);
    CHECK(rocblas_ssymm(r, rocblas_side_left, rocblas_fill_full, 4, 2, scale.data + 1,
                        a.data, 4, b.data, 4, scale.data, c.data, 4) == rocblas_status_invalid_value);
    CHECK(rocblas_ssymm(r, rocblas_side_left, rocblas_fill_lower, 4, 2, scale.data + 1,
                        a.data, 4, b.data, 4, c.data, c.data, 4) == rocblas_status_invalid_pointer);
    c.write(Values(8, 13));
    ROC(rocblas_ssymm(r, rocblas_side_left, rocblas_fill_lower, 4, 2, scale.data,
                       nullptr, 4, nullptr, 4, scale.data, c.data, 4));
    hipStream_t stream{};
    ROC(rocblas_get_stream(r, &stream));
    HIP(hipStreamSynchronize(stream));
    c.check(Values(8, 0));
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
    for (bool right : {false, true}) {
        for (bool upper : {false, true}) {
            run(h, r, stream, 37, 19, right, upper);
            run(h, r, stream, 7, 23, right, upper);
            run(h, r, stream, right ? 13 : 1, right ? 1 : 13, right, upper);
        }
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS SYMM side, triangle and replay checks passed");
}
