// Form A = L Lᵀ and B = A X independently in double precision. The opposite
// triangle is deliberately invalid, and padding must survive graph replay.
#include <hip/hip_runtime.h>
#include <hipsolver/hipsolver.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(call) CHECK((call) == HIPSOLVER_STATUS_SUCCESS)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
template<class T> struct Buffer {
    T* ptr{};
    size_t size;
    explicit Buffer(size_t n) : size(n) { HIP(hipMalloc(&ptr, size * sizeof(T))); }
    void write(const std::vector<T>& v) {
        CHECK(v.size() == size);
        HIP(hipMemcpy(ptr, v.data(), size * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read() {
        std::vector<T> v(size);
        HIP(hipMemcpy(v.data(), ptr, size * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
    ~Buffer() { HIP(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void near(float value, double expected, double tol) {
    if (!(std::abs(value - expected) <= tol * (1 + std::abs(expected)))) {
        std::fprintf(stderr, "expected %.10g, got %.10g\n", expected, value);
        std::exit(1);
    }
}

void run(hipsolverHandle_t h, hipStream_t stream, int n, int nrhs, bool upper) {
    const auto uplo = upper ? HIPSOLVER_FILL_MODE_UPPER : HIPSOLVER_FILL_MODE_LOWER;
    const int lda = n + 3, ldb = n + 5;
    Buffer<float> a(n * lda + 2), b(nrhs * ldb + 4);
    Buffer<int> info(4);
    int factorSpace = -1, solveSpace = -1;
    OK(hipsolverSpotrf_bufferSize(h, uplo, n, a.ptr + 1, lda, &factorSpace));
    OK(hipsolverSpotrs_bufferSize(h, uplo, n, nrhs, a.ptr + 1, lda, b.ptr + 3, ldb, &solveSpace));
    CHECK(factorSpace == 0 && solveSpace == 0);
    OK(hipsolverDnSpotrf_bufferSize(h, uplo, n, a.ptr + 1, lda, &factorSpace));
    CHECK(factorSpace == 0);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (upper) {
        OK(hipsolverDnSpotrf(h, uplo, n, a.ptr + 1, lda, nullptr, 0, info.ptr + 1));
        OK(hipsolverDnSpotrs(h, uplo, n, nrhs, a.ptr + 1, lda, b.ptr + 3, ldb, info.ptr + 2));
    } else {
        OK(hipsolverSpotrf(h, uplo, n, a.ptr + 1, lda, nullptr, factorSpace, info.ptr + 1));
        OK(hipsolverSpotrs(h, uplo, n, nrhs, a.ptr + 1, lda, b.ptr + 3, ldb,
                           nullptr, solveSpace, info.ptr + 2));
    }
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<double> l(n * n), mat(n * n), x(nrhs * n);
        std::vector<float> data(a.size, -197), rhs(b.size, -199);
        for (int i = 0; i < n; ++i) {
            l[i * n + i] = pass ? 1.6 + (i % 9) * 0.05 : 2.0;
            for (int j = 0; j < i; ++j)
                l[i * n + j] = ((i * 19 + j * 7 + pass) % 9 - 4) / 128.;
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) {
                double v = 0;
                for (int k = 0; k <= j; ++k) v += l[i * n + k] * l[j * n + k];
                mat[i * n + j] = mat[j * n + i] = float(v);
                data[1 + (upper ? j + i * lda : i + j * lda)] = float(v);
            }
        for (int col = 0; col < nrhs; ++col) {
            for (int i = 0; i < n; ++i) x[col * n + i] = ((i * 5 + col * 7 + pass) % 17 - 8) / 8.;
            for (int i = 0; i < n; ++i) {
                double v = 0;
                for (int j = 0; j < n; ++j) v += mat[i * n + j] * x[col * n + j];
                rhs[3 + col * ldb + i] = float(v);
            }
        }
        a.write(data);
        b.write(rhs);
        info.write({37, -1, -1, 38});
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(info.read() == std::vector<int>({37, 0, 0, 38}));
        auto factor = a.read();
        auto solution = b.read();
        CHECK(factor.front() == -197 && factor.back() == -197);
        CHECK(solution[0] == -199 && solution[1] == -199 && solution[2] == -199 && solution.back() == -199);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < lda; ++i) {
                const auto v = factor[1 + j * lda + i];
                if (i >= n || (upper ? i > j : i < j)) CHECK(v == -197);
                else near(v, upper ? l[j * n + i] : l[i * n + j], 8e-6);
            }
        for (int col = 0; col < nrhs; ++col)
            for (int i = 0; i < ldb; ++i) {
                int idx = 3 + col * ldb + i;
                if (i >= n) {
                    CHECK(solution[idx] == -199);
                    continue;
                }
                near(solution[idx], x[col * n + i], 2e-5);
                double residual = -rhs[idx];
                for (int j = 0; j < n; ++j)
                    residual += mat[i * n + j] * solution[3 + col * ldb + j];
                near(float(residual), 0, 6e-5);
            }
    }
    HIP(hipGraphExecDestroy(exec));
}

void edges(hipsolverHandle_t h, hipStream_t stream) {
    constexpr auto lower = HIPSOLVER_FILL_MODE_LOWER;
    Buffer<float> a(9);
    Buffer<int> info(3);
    info.write({9, -1, 10});
    // The leading 2x2 block is positive definite, but its Schur complement
    // at pivot 3 is negative even though all original diagonals are positive.
    a.write({4, 2, 4, -1, 5, 2, -1, -1, 3});
    OK(hipsolverSpotrf(h, lower, 3, a.ptr, 3, nullptr, 0, info.ptr + 1));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read() == std::vector<int>({9, 3, 10}));
    CHECK(a.read() == std::vector<float>({2, 1, 2, -1, 2, 0, -1, -1, -1}));
    a.write({0, 1, 2, 3, 4, 5, 6, 7, 8});
    OK(hipsolverSpotrf(h, lower, 3, a.ptr, 3, nullptr, 0, info.ptr + 1));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read()[1] == 1);
    CHECK(a.read() == std::vector<float>({0, 1, 2, 3, 4, 5, 6, 7, 8}));
    OK(hipsolverSpotrf(h, lower, 0, nullptr, 1, nullptr, 0, info.ptr + 1));
    OK(hipsolverSpotrs(h, lower, 3, 0, nullptr, 3, nullptr, 3, nullptr, 0, info.ptr + 2));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read() == std::vector<int>({9, 0, 0}));
    int work;
    CHECK(hipsolverSpotrf_bufferSize(h, lower, 257, nullptr, 257, &work) == HIPSOLVER_STATUS_NOT_SUPPORTED);
    CHECK(hipsolverSpotrf_bufferSize(h, lower, 2, nullptr, 1, &work) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrs_bufferSize(h, lower, 2, -1, nullptr, 2, nullptr, 2, &work)
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrf(h, lower, 3, a.ptr + 1, 3, nullptr, 0, info.ptr) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrf(h, lower, 3, a.ptr, 3, nullptr, 0, reinterpret_cast<int*>(a.ptr))
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrs(h, lower, 3, 1, a.ptr, 3, a.ptr, 3, nullptr, 0, info.ptr)
          == HIPSOLVER_STATUS_INVALID_VALUE);
}
} // namespace

int main() {
    hipsolverHandle_t h{};
    hipStream_t stream{}, selected{};
    HIP(hipStreamCreate(&stream));
    OK(hipsolverCreate(&h));
    OK(hipsolverSetStream(h, stream));
    OK(hipsolverDnGetStream(h, &selected));
    CHECK(selected == stream);
    for (bool upper : {false, true}) {
        run(h, stream, 1, 1, upper);
        run(h, stream, 17, 5, upper);
        run(h, stream, 256, 3, upper);
    }
    edges(h, stream);
    OK(hipsolverDestroy(h));
    OK(hipsolverDnCreate(&h));
    OK(hipsolverDnSetStream(h, stream));
    OK(hipsolverGetStream(h, &selected));
    CHECK(selected == stream);
    OK(hipsolverDnDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipSOLVER Cholesky factor, solve, residual, device info and graph checks passed");
}
