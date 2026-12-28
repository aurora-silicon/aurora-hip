// Cross-check packed band storage with row-major dense products. NaNs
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

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, hipblasOperation_t op,
         int m, int n, int kl, int ku, int ix, int iy, int padding) {
    const bool trans = op != HIPBLAS_OP_N;
    const auto mode = !trans ? rocblas_operation_none :
        op == HIPBLAS_OP_T ? rocblas_operation_transpose : rocblas_operation_conjugate_transpose;
    const int lda = kl + ku + 1 + padding;
    const int rows = trans ? n : m, inner = trans ? m : n;
    Buffer a(lda * n + 5), x((inner - 1) * std::abs(ix) + 3);
    Buffer y((rows - 1) * std::abs(iy) + 3), z(y.count), coeff(4);
    float alpha = -0.75f, beta = 0.5f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasSgbmv(h, op, m, n, kl, ku, &alpha, a.data + 3, lda, x.data + 1, ix,
                      &beta, y.data + 1, iy));
#ifndef __HIP_PLATFORM_AMD__
    ROC(rocblas_sgbmv(r, mode, m, n, kl, ku, coeff.data + 1, a.data + 3, lda, x.data + 1,
                       ix, coeff.data + 2, z.data + 1, iy));
#endif
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = beta = poison;
    for (int pass = 0; pass < 3; ++pass) {
        Values dense(m * n, 0), packed(a.count, poison), input(x.count, poison);
        Values host(y.count, -77), device(z.count, 83);
        Values scales{-97, pass == 2 ? 0.f : 1.25f, pass == 0 ? 0.f : -0.25f, 99};
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                if (i - j > kl || j - i > ku) continue;
                float v = float((i * 17 + j * 11 + pass * 5) % 23 - 9) / 8;
                dense[i * n + j] = v;
                packed[3 + ku + i - j + j * lda] = v;
            }
        }
        for (int j = 0; j < inner; ++j)
            input[indexOf(j, inner, ix)] = float((j * 13 + pass * 3) % 19 - 7) / 4;
        for (int i = 0; i < rows; ++i) {
            host[indexOf(i, rows, iy)] = float(i % 17 - 8) / 4;
            device[indexOf(i, rows, iy)] = pass ? float(i % 13 - 6) / 8 : poison;
        }
        a.write(packed);
        x.write(input);
        y.write(host);
        z.write(device);
        coeff.write(scales);
        HIP(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        ROC(rocblas_sgbmv(r, mode, m, n, kl, ku, coeff.data + 1, a.data + 3, lda, x.data + 1,
                           ix, coeff.data + 2, z.data + 1, iy));
#endif
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < rows; ++i) {
            double dot = 0;
            for (int j = 0; j < inner; ++j)
                dot += double(dense[trans ? j * n + i : i * n + j]) * input[indexOf(j, inner, ix)];
            int k = indexOf(i, rows, iy);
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
    BLAS(hipblasSgbmv(h, op, m, n, kl, ku, &zero, a.data + 3, lda, x.data + 1, ix,
                      &minus, y.data + 1, iy));
    ROC(rocblas_sgbmv(r, mode, m, n, kl, ku, coeff.data + 1, a.data + 3, lda, x.data + 1,
                       ix, coeff.data + 2, z.data + 1, iy));
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < rows; ++i) expected[indexOf(i, rows, iy)] = -7;
    y.check(expected);
    z.check(expected);
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r, hipStream_t stream) {
    constexpr auto op = HIPBLAS_OP_N;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    constexpr int huge = std::numeric_limits<int>::max();
    const float one = 1, zero = 0;
    Buffer a(12), x(4), y(4), scale(2);
    scale.write({0, 1});
    BLAS(hipblasSgbmv(h, op, 0, 4, 1, 1, nullptr, nullptr, 3, nullptr, 1, nullptr, nullptr, 1));
    BLAS(hipblasSgbmv(h, op, 4, 4, 1, 1, &zero, nullptr, 3, nullptr, 1, &one, nullptr, 1));
    CHECK(hipblasSgbmv(h, op, 4, 4, -1, 1, &one, a.data, 3, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSgbmv(h, op, 4, 4, huge, 1, &one, a.data, huge, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSgbmv(h, op, 4, 4, 1, 1, &one, a.data, 2, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSgbmv(h, op, 4, 4, 1, 1, &one, a.data + 1, 3, x.data, 1, &one, y.data, 1) == bad);
    CHECK(hipblasSgbmv(h, op, 4, 4, 1, 1, &one, a.data, 3, x.data, -2, &one, y.data, 1) == bad);
    CHECK(hipblasSgbmv(h, op, 4, 4, 1, 1, &one, a.data, 3, x.data, -1, &one, x.data, 1) == bad);
    CHECK(hipblasSgbmv(h, op, 4, 4, 1, 1, &one, a.data, 3, x.data, 1, &one, a.data + 2, -1) == bad);
    CHECK(rocblas_sgbmv(r, rocblas_operation_none, 4, 4, 1, 1, scale.data, a.data, 3,
                         x.data, 1, scale.data + 1, y.data, 0) == rocblas_status_invalid_size);
    CHECK(rocblas_sgbmv(r, rocblas_operation_none, 4, 4, 1, 1, y.data, a.data, 3,
                         x.data, 1, scale.data + 1, y.data, 1) == rocblas_status_invalid_pointer);
    y.write(Values(4, 9));
    ROC(rocblas_sgbmv(r, rocblas_operation_none, 4, 4, 1, 1, scale.data, nullptr, 3, nullptr, 1,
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
    for (auto op : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C}) {
        run(h, r, stream, op, 139, 37, 5, 2, -2, 3, 4);
        run(h, r, stream, op, 21, 137, 1, 7, 3, -2, 0);
        run(h, r, stream, op, 7, 7, 0, 0, -1, -1, 0);
        run(h, r, stream, op, 3, 5, 4, 6, 1, 1, 2);
    }
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r, stream);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS banded matrix-vector and graph checks passed");
}
