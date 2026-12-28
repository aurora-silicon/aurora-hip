// Check triangular products against dense FP64 multiplication. NaN
// padding, ignored triangle and unit diagonal expose unintended reads.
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

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool right,
         bool upper, bool unit, hipblasOperation_t op, bool inplace) {
    constexpr int m = 21, n = 13, ldb = m + 3, ldc = m + 7;
    const int order = right ? n : m;
    const int lda = order + 5;
    const auto side = right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto diag = unit ? HIPBLAS_DIAG_UNIT : HIPBLAS_DIAG_NON_UNIT;
    const auto which = right ? rocblas_side_right : rocblas_side_left;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    const auto diagonal = unit ? rocblas_diagonal_unit : rocblas_diagonal_non_unit;
    const auto trans = op == HIPBLAS_OP_N ? rocblas_operation_none :
        op == HIPBLAS_OP_T ? rocblas_operation_transpose : rocblas_operation_conjugate_transpose;

    Buffer a(lda * order + 4), b(ldb * n + 5), host(ldc * n + 6);
    Buffer device(inplace ? b.count : host.count), coeff(3);
    auto input = inplace ? device.data + 2 : b.data + 2;
    auto output = inplace ? device.data + 2 : device.data + 3;
    const int ld = inplace ? ldb : ldc;
    float alpha = -0.75f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    BLAS(hipblasStrmm(h, side, uplo, op, diag, m, n, &alpha, a.data + 1, lda,
                      b.data + 2, ldb, host.data + 3, ldc));
#ifndef __HIP_PLATFORM_AMD__
    ROC(rocblas_strmm(r, which, fill, trans, diagonal, m, n, coeff.data + 1, a.data + 1,
                       lda, input, ldb, output, ld));
#endif
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    alpha = poison;
    for (int pass = 0; pass < 2; ++pass) {
        Values stored(a.count, poison), general(b.count, -103), first(host.count, 107);
        Values triangular(order * order, 0), dense(m * n);
        Values scales{101, pass ? -0.5f : 1.25f, -109};
        for (int i = 0; i < order; ++i) {
            for (int j = 0; j < order; ++j) {
                if (upper ? i > j : i < j) continue;
                float value = 1;
                if (!unit || i != j) {
                    value = float((i * 11 + j * 17 + pass * 3) % 23 - 11) / 8;
                    stored[1 + i + j * lda] = value;
                }
                triangular[op == HIPBLAS_OP_N ? i * order + j : j * order + i] = value;
            }
        }
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                dense[i * n + j] = float((i * 13 + j * 5 + pass * 7) % 19 - 9) / 4;
                general[2 + i + j * ldb] = dense[i * n + j];
                first[3 + i + j * ldc] = poison;
            }
        }
        Values second = inplace ? general : first;
        a.write(stored);
        b.write(general);
        host.write(first);
        device.write(second);
        coeff.write(scales);
        HIP(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        // Native device-pointer calls run directly outside graph capture.
        ROC(rocblas_strmm(r, which, fill, trans, diagonal, m, n, coeff.data + 1, a.data + 1,
                           lda, input, ldb, output, ld));
#endif
        HIP(hipStreamSynchronize(stream));

        // Ordinary row-major multiplication, independent of the GPU's
        // direction of traversal. Dyadic test data gives exact FP32 results.
        const auto& left = right ? dense : triangular;
        const auto& rhs = right ? triangular : dense;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) {
                double sum = 0;
                for (int k = 0; k < order; ++k)
                    sum += double(left[i * order + k]) * rhs[k * n + j];
                first[3 + i + j * ldc] = float(-0.75 * sum);
                second[(inplace ? 2 : 3) + i + j * ld] = float(scales[1] * sum);
            }
        }
        host.check(first);
        device.check(second);
        a.check(stored);
        b.check(general);
        coeff.check(scales);
    }
    HIP(hipGraphExecDestroy(exec));

    const float zero = 0;
    Values first(host.count, 87), second(device.count, -91);
    a.write(Values(a.count, poison));
    b.write(Values(b.count, poison));
    host.write(first);
    device.write(second);
    coeff.write({-1, zero, 1});
    BLAS(hipblasStrmm(h, side, uplo, op, diag, m, n, &zero, a.data + 1, lda,
                      b.data + 2, ldb, host.data + 3, ldc));
    ROC(rocblas_strmm(r, which, fill, trans, diagonal, m, n, coeff.data + 1,
                       a.data + 1, lda, input, ldb, output, ld));
    HIP(hipStreamSynchronize(stream));
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            first[3 + i + j * ldc] = 0;
            second[(inplace ? 2 : 3) + i + j * ld] = 0;
        }
    }
    host.check(first);
    device.check(second);
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r, hipStream_t stream) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto left = HIPBLAS_SIDE_LEFT, right = HIPBLAS_SIDE_RIGHT;
    constexpr auto op = HIPBLAS_OP_N;
    constexpr auto diag = HIPBLAS_DIAG_NON_UNIT;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    const float one = 1;
    Buffer a(16), b(16), c(8), scale(2);
    scale.write({0, 1});
    BLAS(hipblasStrmm(h, left, upper, op, diag, 0, 4, nullptr, nullptr, 1, nullptr, 1, nullptr, 1));
    CHECK(hipblasStrmm(h, HIPBLAS_SIDE_BOTH, upper, op, diag, 2, 4, &one, a.data, 4,
                       b.data, 2, c.data, 2) == HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasStrmm(h, right, upper, op, diag, 2, 4, &one, a.data, 2, b.data, 2, c.data, 2) == bad);
    CHECK(hipblasStrmm(h, left, upper, op, diag, 4, 2, &one, a.data, 4, b.data, 4, b.data, 5) == bad);
    CHECK(hipblasStrmm(h, left, upper, op, diag, 4, 2, &one, a.data, 4, b.data, 4, b.data + 1, 4) == bad);
    CHECK(hipblasStrmm(h, left, upper, op, diag, 4, 2, &one, a.data, 4, b.data, 4, a.data + 2, 4) == bad);
    CHECK(hipblasStrmm(h, left, upper, op, diag, 4, 2, &one, a.data, 4, b.data, 4, c.data + 1, 4) == bad);
    CHECK(rocblas_strmm(r, rocblas_side_right, rocblas_fill_upper, rocblas_operation_none,
        rocblas_diagonal_unit, 2, 4, scale.data + 1, a.data, 3, b.data, 2, c.data, 2)
        == rocblas_status_invalid_size);
    CHECK(rocblas_strmm(r, rocblas_side_left, rocblas_fill_lower, rocblas_operation_none,
        rocblas_diagonal_unit, 4, 2, scale.data + 1, a.data, 4, b.data, 4, b.data, 5)
        == rocblas_status_invalid_value);
    CHECK(rocblas_strmm(r, rocblas_side_left, rocblas_fill_lower, rocblas_operation_none,
        rocblas_diagonal_unit, 4, 2, c.data, a.data, 4, b.data, 4, c.data, 4)
        == rocblas_status_invalid_pointer);
    c.write(Values(8, 42));
    ROC(rocblas_strmm(r, rocblas_side_left, rocblas_fill_lower, rocblas_operation_none,
        rocblas_diagonal_unit, 4, 2, scale.data, nullptr, 4, nullptr, 4, c.data, 4));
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
    for (bool right : {false, true})
        for (bool upper : {false, true})
            for (bool unit : {false, true})
                for (auto op : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C})
                    for (bool inplace : {false, true}) run(h, r, stream, right, upper, unit, op, inplace);
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r, stream);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS TRMM side, diagonal, transpose, in-place and replay checks passed");
}
