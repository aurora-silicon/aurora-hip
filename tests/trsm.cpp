// Form B from a known solution by independent double-precision matrix
// multiplication. NaNs expose any read of an unused triangle or unit diagonal.
#include <hipblas/hipblas.h>
#if __has_include(<cublas_v2.h>) && !defined(__HIP_PLATFORM_AMD__)
#include <cublas_v2.h>
#define CHECK_CUBLAS_ALIAS 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
constexpr float guard = -197.75f;
constexpr float poison = std::numeric_limits<float>::quiet_NaN();

struct Buffer {
    float* ptr{};
    explicit Buffer(size_t count) {
        CHECK(hipMallocManaged(&ptr, count * sizeof(float)) == hipSuccess);
    }
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void solve(hipblasHandle_t h, hipStream_t stream, hipblasSideMode_t side, hipblasFillMode_t uplo,
           hipblasOperation_t trans, hipblasDiagType_t diag, int order, int systems, bool device,
           bool capture = false) {
    const bool right = side == HIPBLAS_SIDE_RIGHT;
    const bool lower = uplo == HIPBLAS_FILL_MODE_LOWER;
    const bool unit = diag == HIPBLAS_DIAG_UNIT;
    const int m = right ? systems : order;
    const int n = right ? order : systems;
    const int lda = order + 3, ldb = m + 5;
    std::vector<float> matrix(lda * order + 2, poison);
    std::vector<float> rhs(ldb * n + 4, guard);
    Buffer a(matrix.size()), b(rhs.size()), factor(2);
    float alpha = -0.75f;
    factor.ptr[1] = alpha;

    // This reference returns zeros outside the triangle regardless of
    // what occupies those locations in the GPU allocation.
    auto coefficient = [=](int i, int j) -> double {
        if (i == j)
            return unit ? 1.0 : 1.5 + 0.125 * (i % 4);
        if ((i > j) != lower)
            return 0.0;
        return ((5 * i + 3 * j) % 13 - 6) / 512.0;
    };
    auto op = [&](int i, int j) {
        return trans == HIPBLAS_OP_N ? coefficient(i, j) : coefficient(j, i);
    };
    auto solution = [](int i, int j) { return ((13 * i + 7 * j) % 23 - 11) / 8.0; };
    for (int j = 0; j < order; ++j)
        for (int i = 0; i < order; ++i)
            if ((i == j && !unit) || (i != j && (i > j) == lower))
                matrix[1 + i + j * lda] = float(coefficient(i, j));
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            // The independent systems repeat every 23 columns (rows for right solves).
            if ((right ? i : j) >= 23) {
                rhs[3 + i + j * ldb] = rhs[3 + i + j * ldb - 23 * (right ? 1 : ldb)];
                continue;
            }
            double product = 0;
            for (int p = 0; p < order; ++p)
                product += right ? solution(i, p) * op(p, j) : op(i, p) * solution(p, j);
            rhs[3 + i + j * ldb] = float(product / alpha);
        }
    std::copy(matrix.begin(), matrix.end(), a.ptr);
    std::copy(rhs.begin(), rhs.end(), b.ptr);
    OK(hipblasSetPointerMode(h, device ? HIPBLAS_POINTER_MODE_DEVICE : HIPBLAS_POINTER_MODE_HOST));
    const float* scale = device ? factor.ptr + 1 : &alpha;
    if (capture) CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    OK(hipblasStrsm(h, side, uplo, trans, diag, m, n, scale, a.ptr + 1, lda, b.ptr + 3, ldb));
    hipGraphExec_t exec{};
    if (capture) {
        hipGraph_t graph{};
        CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
        CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
        CHECK(hipGraphDestroy(graph) == hipSuccess);
        if (device) {
            factor.ptr[1] = 0;
            std::fill_n(b.ptr, rhs.size(), poison);
            CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
            CHECK(hipStreamSynchronize(stream) == hipSuccess);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < m; ++i) CHECK(b.ptr[3 + i + j * ldb] == 0);
            std::copy(rhs.begin(), rhs.end(), b.ptr);
            factor.ptr[1] = alpha;
        }
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
    }
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    if (capture) CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(std::memcmp(matrix.data(), a.ptr, matrix.size() * sizeof(float)) == 0);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i)
            CHECK(std::abs(b.ptr[3 + i + j * ldb] - solution(i, j)) < 2e-5);
        for (int i = m; i < ldb; ++i)
            CHECK(b.ptr[3 + i + j * ldb] == guard);
    }
    CHECK(b.ptr[0] == guard && b.ptr[1] == guard && b.ptr[2] == guard &&
          b.ptr[rhs.size() - 1] == guard);
    // Reverse the solve with an in-place product. Each off-diagonal
    // update must consume the other panel before overwriting its input.
    if (order >= 64) {
        const float inverse = 1.f / alpha;
        OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
        OK(hipblasStrmm(h, side, uplo, trans, diag, m, n, &inverse,
                        a.ptr + 1, lda, b.ptr + 3, ldb, b.ptr + 3, ldb));
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        for (size_t i = 0; i < rhs.size(); ++i) CHECK(std::abs(rhs[i] - b.ptr[i]) < 5e-5);
    }
}

void replay(hipblasHandle_t h, hipStream_t stream, bool device) {
    // Solve X A = alpha B for A = [[2,3],[0,-4]]. Put A and B in
    // separate subviews of one allocation and change their contents on replay.
    Buffer storage(14);
    auto a = storage.ptr;
    auto b = storage.ptr + 6;
    auto coefficient = storage.ptr + 13;
    float host = 0.5f;
    OK(hipblasSetPointerMode(h, device ? HIPBLAS_POINTER_MODE_DEVICE : HIPBLAS_POINTER_MODE_HOST));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    OK(hipblasStrsm(h, HIPBLAS_SIDE_RIGHT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N,
                    HIPBLAS_DIAG_NON_UNIT, 3, 2, device ? coefficient : &host, a, 2, b, 3));
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    host = 99;
    for (int pass = 1; pass <= 3; ++pass) {
        const float alpha = device ? float(pass - 2) : 0.5f;
        *coefficient = alpha;
        a[0] = 2;
        a[1] = poison;
        a[2] = float(pass + 2);
        a[3] = -4;
        for (int i = 0; i < 6; ++i)
            b[i] = alpha == 0 ? poison : float(i + pass);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        for (int i = 0; i < 3; ++i) {
            float x = alpha * (i + pass) / 2;
            float y = (alpha * (i + 3 + pass) - x * a[2]) / -4;
            CHECK(b[i] == x && b[i + 3] == y);
        }
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
}

void validation(hipblasHandle_t h, hipStream_t stream) {
    constexpr auto left = HIPBLAS_SIDE_LEFT;
    constexpr auto lower = HIPBLAS_FILL_MODE_LOWER;
    constexpr auto normal = HIPBLAS_OP_N;
    constexpr auto unit = HIPBLAS_DIAG_UNIT;
    constexpr auto invalid = HIPBLAS_STATUS_INVALID_VALUE;
    Buffer storage(16);
    auto a = storage.ptr;
    auto b = a + 6;
    float alpha = 1;
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    OK(hipblasStrsm(h, left, lower, normal, unit, 0, 3, nullptr, nullptr, 1, nullptr, 1));
    CHECK(hipblasStrsm(nullptr, left, lower, normal, unit, 2, 2, &alpha, a, 2, b, 2) ==
          HIPBLAS_STATUS_NOT_INITIALIZED);
    CHECK(hipblasStrsm(h, HIPBLAS_SIDE_BOTH, lower, normal, unit, 2, 2, &alpha, a, 2, b, 2) ==
          HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasStrsm(h, left, HIPBLAS_FILL_MODE_FULL, normal, unit, 2, 2, &alpha, a, 2, b, 2) ==
          HIPBLAS_STATUS_INVALID_ENUM);
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, &alpha, a, 1, b, 2) == invalid);
    CHECK(hipblasStrsm(h, HIPBLAS_SIDE_RIGHT, lower, normal, unit, 2, 3, &alpha, a, 2, b, 2) ==
          invalid);
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, &alpha, a, 2, b, 1) == invalid);
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, &alpha, a, 2, a + 1, 2) == invalid);
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, &alpha, a, 2, b + 7, 2) == invalid);
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, &alpha, nullptr, 2, b, 2) == invalid);
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, nullptr, a, 2, b, 2) == invalid);
    alpha = 0;
    std::fill_n(b, 6, poison);
    OK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, &alpha, nullptr, 2, b, 3));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(b[0] == 0 && b[1] == 0 && b[3] == 0 && b[4] == 0 && std::isnan(b[2]) && std::isnan(b[5]));
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_DEVICE));
    a[0] = 0;
    std::fill_n(b, 4, poison);
    OK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, a, nullptr, 2, b, 2));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 0);
    a[0] = 1;
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, a, nullptr, 2, b, 2) == invalid);
    CHECK(hipblasStrsm(h, left, lower, normal, unit, 2, 2, b, a, 2, b, 2) == invalid);
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
#ifdef CHECK_CUBLAS_ALIAS
    alpha = 2;
    a[0] = poison;
    a[1] = 3;
    a[2] = poison;
    a[3] = poison;
    b[0] = 1;
    b[1] = 4;
    CHECK(cublasStrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_UNIT, 2,
                      1, &alpha, a, 2, b, 2) == CUBLAS_STATUS_SUCCESS);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(b[0] == -22 && b[1] == 8);
#endif
}
} // namespace

int main() {
    hipblasHandle_t h{};
    hipStream_t stream{};
    OK(hipblasCreate(&h));
    solve(h, nullptr, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_LOWER, HIPBLAS_OP_N,
          HIPBLAS_DIAG_NON_UNIT, 1, 1, false);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(hipblasSetStream(h, stream));
    for (auto side : {HIPBLAS_SIDE_LEFT, HIPBLAS_SIDE_RIGHT})
        for (auto uplo : {HIPBLAS_FILL_MODE_UPPER, HIPBLAS_FILL_MODE_LOWER})
            for (auto op : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C})
                for (auto diag : {HIPBLAS_DIAG_NON_UNIT, HIPBLAS_DIAG_UNIT}) {
                    solve(h, stream, side, uplo, op, diag, 11, 131, diag == HIPBLAS_DIAG_UNIT);
                    if (op != HIPBLAS_OP_C)
                        for (int size : {128, 256, 512})
                            solve(h, stream, side, uplo, op, diag, size, size, false, size == 256);
                    bool right = side == HIPBLAS_SIDE_RIGHT;
                    solve(h, stream, side, uplo, op, diag, right ? 93 : 137, right ? 137 : 93,
                          op == HIPBLAS_OP_C, true);
                }
    solve(h, stream, HIPBLAS_SIDE_RIGHT, HIPBLAS_FILL_MODE_LOWER, HIPBLAS_OP_T,
          HIPBLAS_DIAG_NON_UNIT, 133, 3, true);
    replay(h, stream, false);
    replay(h, stream, true);
    validation(h, stream);
    // The table is read on the handle stream, including nonzero offsets.
    Buffer matrices(12), scratch(2048);
    const float* coefficients[] = {matrices.ptr, matrices.ptr + 4};
    float* rhs[] = {matrices.ptr + 8, matrices.ptr + 10};
    matrices.ptr[1] = 2;
    matrices.ptr[5] = -1;
    rhs[0][0] = 3;
    rhs[0][1] = 10;
    rhs[1][0] = 5;
    rhs[1][1] = 1;
    float alpha = 1;
    OK(hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST));
    OK(hipblasStrsmBatched(h, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_LOWER, HIPBLAS_OP_N,
                           HIPBLAS_DIAG_UNIT, 2, 1, &alpha, coefficients, 2, rhs, 2, 2));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(rhs[0][1] == 4 && rhs[1][1] == 6);
    OK(hipblasSetWorkspace(h, scratch.ptr, 2048 * sizeof(float)));
    float sum = 0;
    OK(hipblasSasum(h, 4, rhs[0], 1, &sum));
    CHECK(sum == 18);
    OK(hipblasSetWorkspace(h, nullptr, 0));
    CHECK(hipMemset(scratch.ptr, 0, sizeof(float)) == hipSuccess);
    OK(hipblasDestroy(h));
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("FP32 triangular solves and graph replay matched known solutions");
}
