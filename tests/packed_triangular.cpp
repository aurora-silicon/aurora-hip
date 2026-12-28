// Form dense products and exact right-hand sides independently of the
// GPU column-update algorithm. Unused matrix storage contains NaNs.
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
            else CHECK(std::abs(got[i] - expected[i]) <= 2e-5f * (1 + std::abs(expected[i])));
        }
    }
};

int position(int i, int n, int inc) {
    return 2 + (inc < 0 ? n - 1 - i : i) * std::abs(inc);
}

void run(hipblasHandle_t h, rocblas_handle r, hipStream_t stream, bool upper, bool unit,
         hipblasOperation_t op, int n, int inc) {
    const auto uplo = upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    const auto diag = unit ? HIPBLAS_DIAG_UNIT : HIPBLAS_DIAG_NON_UNIT;
    const auto fill = upper ? rocblas_fill_upper : rocblas_fill_lower;
    const auto diagonal = unit ? rocblas_diagonal_unit : rocblas_diagonal_non_unit;
    const auto trans = op == HIPBLAS_OP_N ? rocblas_operation_none :
        op == HIPBLAS_OP_T ? rocblas_operation_transpose : rocblas_operation_conjugate_transpose;
    Buffer a(n * (n + 1) / 2 + 4), mv((n - 1) * std::abs(inc) + 5), sv(mv.count);
    Buffer rmv(mv.count), rsv(mv.count);
    auto submit = [&]() {
        BLAS(hipblasStpmv(h, uplo, op, diag, n, a.data + 1, mv.data + 2, inc));
        BLAS(hipblasStpsv(h, uplo, op, diag, n, a.data + 1, sv.data + 2, inc));
        ROC(rocblas_stpmv(r, fill, trans, diagonal, n, a.data + 1, rmv.data + 2, inc));
        ROC(rocblas_stpsv(r, fill, trans, diagonal, n, a.data + 1, rsv.data + 2, inc));
    };
#ifndef __HIP_PLATFORM_AMD__
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    submit();
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
#endif
    for (int pass = 0; pass < 2; ++pass) {
        Values matrix(a.count, poison), dense(n * n, 0);
        Values input(mv.count, -97), solution(sv.count, 89);
        for (int i = 0; i < n; ++i) {
            input[position(i, n, inc)] = float((i * 17 + pass * 7) % 23 - 11) / 8;
            solution[position(i, n, inc)] = float((i * 11 + pass * 13) % 29 - 14) / 16;
            for (int j = 0; j < n; ++j) {
                if (upper ? i > j : i < j) continue;
                float v = 1;
                if (!unit || i != j) {
                    // Keep the matrix well conditioned. The stored
                    // diagonal alternates signs to test actual division.
                    v = i == j ? (i % 2 ? -2.f : 2.f)
                               : float((i * 13 + j * 5 + pass) % 7 - 3) / 1024;
                }
                dense[op == HIPBLAS_OP_N ? i * n + j : j * n + i] = v;
            }
        }
        // Append each stored column in order. Reserve a slot even for
        // implicit ones, leaving it poisoned to detect diagonal reads.
        size_t offset = 1;
        for (int j = 0; j < n; ++j) {
            for (int i = upper ? 0 : j; i < (upper ? j + 1 : n); ++i) {
                if (!unit || i != j)
                    matrix[offset] = dense[op == HIPBLAS_OP_N ? i * n + j : j * n + i];
                ++offset;
            }
        }
        CHECK(offset + 3 == matrix.size());
        auto product = [&](const Values& v) {
            Values result(v);
            for (int i = 0; i < n; ++i) {
                double sum = 0;
                for (int j = 0; j < n; ++j)
                    sum += double(dense[i * n + j]) * v[position(j, n, inc)];
                result[position(i, n, inc)] = float(sum);
            }
            return result;
        };
        const auto expected = product(input);
        const auto rhs = product(solution);
        a.write(matrix);
        mv.write(input);
        rmv.write(input);
        sv.write(rhs);
        rsv.write(rhs);
#ifdef __HIP_PLATFORM_AMD__
        submit();
#else
        HIP(hipGraphLaunch(exec, stream));
#endif
        HIP(hipStreamSynchronize(stream));
        mv.check(expected);
        rmv.check(expected);
        sv.check(solution);
        rsv.check(solution);
        a.check(matrix);
    }
#ifndef __HIP_PLATFORM_AMD__
    HIP(hipGraphExecDestroy(exec));
#endif
}

#ifndef __HIP_PLATFORM_AMD__
void errors(hipblasHandle_t h, rocblas_handle r) {
    constexpr auto upper = HIPBLAS_FILL_MODE_UPPER;
    constexpr auto unit = HIPBLAS_DIAG_UNIT;
    constexpr auto op = HIPBLAS_OP_N;
    constexpr auto bad = HIPBLAS_STATUS_INVALID_VALUE;
    Buffer a(10), x(4);
    for (auto call : {hipblasStpmv, hipblasStpsv}) {
        BLAS(call(h, upper, op, unit, 0, nullptr, nullptr, 1));
        CHECK(call(nullptr, upper, op, unit, 4, a.data, x.data, 1) == HIPBLAS_STATUS_NOT_INITIALIZED);
        CHECK(call(h, HIPBLAS_FILL_MODE_FULL, op, unit, 4, a.data, x.data, 1)
              == HIPBLAS_STATUS_INVALID_ENUM);
        CHECK(call(h, upper, op, unit, -1, a.data, x.data, 1) == bad);
        CHECK(call(h, upper, op, unit, std::numeric_limits<int>::max(), a.data, x.data, 1) == bad);
        CHECK(call(h, upper, op, unit, 4, a.data, x.data, 0) == bad);
        CHECK(call(h, upper, op, unit, 4, a.data, x.data, -2) == bad);
        CHECK(call(h, upper, op, unit, 4, a.data + 1, x.data, 1) == bad);
        CHECK(call(h, upper, op, unit, 4, a.data, a.data + 2, -2) == bad);
    }
    for (auto call : {rocblas_stpmv, rocblas_stpsv}) {
        CHECK(call(r, rocblas_fill_full, rocblas_operation_none, rocblas_diagonal_unit,
                   4, a.data, x.data, 1) == rocblas_status_invalid_value);
        CHECK(call(r, rocblas_fill_upper, rocblas_operation_transpose, rocblas_diagonal_unit,
                   4, a.data, x.data, 0) == rocblas_status_invalid_size);
        CHECK(call(r, rocblas_fill_lower, rocblas_operation_none, rocblas_diagonal_non_unit,
                   4, a.data, nullptr, 1) == rocblas_status_invalid_pointer);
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
    for (bool upper : {false, true}) {
        for (bool unit : {false, true}) {
            for (auto op : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C}) {
                run(h, r, stream, upper, unit, op, 137, -3);
                run(h, r, stream, upper, unit, op, 19, 2);
            }
        }
    }
    run(h, r, stream, true, true, HIPBLAS_OP_N, 1, -1);
    run(h, r, stream, false, false, HIPBLAS_OP_T, 257, 1);
#ifndef __HIP_PLATFORM_AMD__
    errors(h, r);
#endif
    ROC(rocblas_destroy_handle(r));
    BLAS(hipblasDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipBLAS and rocBLAS packed triangular products and solves passed");
}
