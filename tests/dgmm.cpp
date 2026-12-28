// Row and column scaling with signed, zero and padded vector strides.
// Verify both the result and all regions outside the destination matrix.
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

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, int m, int n, bool right, int inc) {
    const int length = right ? n : m;
    const int lda = m + 5, ldc = m + 3;
    const auto side = right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
    const auto which = right ? rocblas_side_right : rocblas_side_left;
    Buffer a(lda * n + 4), x(4 + (length - 1) * std::abs(inc)), c(ldc * n + 6), inplace(a.count);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSdgmm(h, side, m, n, a.data + 1, lda, x.data + 2, inc, c.data + 3, ldc));
#ifndef __HIP_PLATFORM_AMD__
    ROC(rocblas_sdgmm(r, which, m, n, inplace.data + 1, lda, x.data + 2, inc,
                       inplace.data + 1, lda));
#endif
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        Values matrix(a.count, -113), diagonal(x.count, poison), out(c.count, 107);
        Values factors(length);
        for (int i = 0; i < length; ++i) {
            factors[i] = inc ? float((i * 5 + pass * 7) % 17 - 8) / 4 : (pass ? 1.25f : -0.5f);
            int storage = inc < 0 ? length - 1 - i : i;
            diagonal[2 + storage * std::abs(inc)] = factors[i];
        }
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                matrix[1 + i + j * lda] = float((i * 11 + j * 7 + pass * 3) % 23 - 11) / 8;
                out[3 + i + j * ldc] = poison;
            }
        }
        a.write(matrix);
        inplace.write(matrix);
        x.write(diagonal);
        c.write(out);
        HIP(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        ROC(rocblas_sdgmm(r, which, m, n, inplace.data + 1, lda, x.data + 2, inc,
                           inplace.data + 1, lda));
#endif
        HIP(hipStreamSynchronize(stream));

        Values updated(matrix);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                const int index = 1 + i + j * lda;
                float expected = matrix[index] * factors[right ? j : i];
                out[3 + i + j * ldc] = expected;
                updated[index] = expected;
            }
        }
        a.check(matrix);
        x.check(diagonal);
        c.check(out);
        inplace.check(updated);
    }
    HIP(hipGraphExecDestroy(exec));
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    Buffer a(32), x(4), c(16);
    constexpr auto left = HIPBLAS_SIDE_LEFT, right = HIPBLAS_SIDE_RIGHT;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    BLAS(hipblasSdgmm(h, left, 0, 4, nullptr, 0, nullptr, 0, nullptr, 0));
    ROC(rocblas_sdgmm(r, rocblas_side_right, 3, 0, nullptr, 3, nullptr, -2, nullptr, 3));
    CHECK(hipblasSdgmm(nullptr, left, 4, 2, a.data, 4, x.data, 1, c.data, 4)
          == HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(hipblasSdgmm(h, HIPBLAS_SIDE_BOTH, 4, 2, a.data, 4, x.data, 1, c.data, 4)
          == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasSdgmm(h, left, 4, 2, a.data, 3, x.data, 1, c.data, 4) == bad);
    CHECK(hipblasSdgmm(h, left, 4, 2, a.data, 4, nullptr, 1, c.data, 4) == bad);
    CHECK(hipblasSdgmm(h, left, 4, 2, a.data, 4, x.data, -2, c.data, 4) == bad);
    CHECK(hipblasSdgmm(h, right, 2, 4, a.data, 2, x.data, 2, c.data, 2) == bad);
    CHECK(hipblasSdgmm(h, right, 2, 4, a.data, 2, x.data, 1, c.data + 9, 2) == bad);
    CHECK(hipblasSdgmm(h, left, 4, 2, a.data, 4, x.data, 1, a.data + 1, 4) == bad);
    CHECK(hipblasSdgmm(h, left, 4, 2, a.data, 4, x.data, 1, a.data, 5) == bad);
    CHECK(hipblasSdgmm(h, left, 4, 2, a.data, 4, c.data + 7, 0, c.data, 4) == bad);
    CHECK(rocblas_sdgmm(r, rocblas_side_both, 4, 2, a.data, 4, x.data, 1, c.data, 4)
          == rocblas_status_invalid_value);
    CHECK(rocblas_sdgmm(r, rocblas_side_left, 4, 2, a.data, 4, x.data, 1, c.data, 3)
          == rocblas_status_invalid_size);
    CHECK(rocblas_sdgmm(r, rocblas_side_right, 2, 4, a.data, 2, x.data, -3, c.data, 2)
          == rocblas_status_invalid_pointer);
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
    // A diagonal always resides on the device, independent of pointer mode.
    ROC(rocblas_set_pointer_mode(r, rocblas_pointer_mode_device));
    for (bool right : {false, true}) {
        for (int stride : {1, 3, -1, -2, 0}) run(h, r, stream, 37, 19, right, stride);
        run(h, r, stream, right ? 11 : 1, right ? 1 : 11, right, -3);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS DGMM side, stride, in-place and replay checks passed");
}
