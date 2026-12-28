// Recover P, L and U from device output and reconstruct P*A in double
// precision. Check both solve directions against known solutions and residuals.
#include <hip/hip_runtime.h>
#include <hipsolver/hipsolver.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(call) CHECK((call) == HIPSOLVER_STATUS_SUCCESS)
#define HIP(call) CHECK((call) == hipSuccess)

namespace {
template<class T> struct Buffer {
    T* base{};
    size_t size;
    explicit Buffer(size_t count) : size(count + 2) { HIP(hipMalloc(&base, size * sizeof(T))); }
    T* ptr() const { return base + 1; }
    void write(const std::vector<T>& values) {
        CHECK(values.size() == size);
        HIP(hipMemcpy(base, values.data(), size * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> values(size);
        HIP(hipMemcpy(values.data(), base, size * sizeof(T), hipMemcpyDeviceToHost));
        return values;
    }
    ~Buffer() { HIP(hipFree(base)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void closeEnough(double value, double reference, double tolerance) {
    if (!(std::abs(value - reference) <= tolerance * (1 + std::abs(reference)))) {
        std::fprintf(stderr, "expected %.10g, got %.10g\n", reference, value);
        std::exit(1);
    }
}

void run(hipsolverHandle_t handle, hipStream_t stream, int m, int n,
         hipsolverOperation_t op, bool dense) {
    const int k = std::min(m, n), lda = m + 3, ldb = n + 4, nrhs = n == 65 ? 1031 : n > 256 ? 17 : 3;
    const bool solve = m == n;
    Buffer<float> a(n * lda), b(nrhs * ldb);
    Buffer<int> pivots(k), info(2);
    int work = -1;
    OK(hipsolverSgetrf_bufferSize(handle, m, n, a.ptr(), lda, &work));
    CHECK(work == 0);
    OK(hipsolverDnSgetrf_bufferSize(handle, m, n, a.ptr(), lda, &work));
    CHECK(work == 0);
    if (solve) {
        OK(hipsolverSgetrs_bufferSize(handle, op, n, nrhs, a.ptr(), lda, pivots.ptr(),
                                      b.ptr(), ldb, &work));
        CHECK((work > 0) == (n > 64));
    }
    Buffer<float> scratch(work);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (dense) {
        OK(hipsolverDnSgetrf(handle, m, n, a.ptr(), lda, nullptr, pivots.ptr(), info.ptr()));
        if (solve)
            OK(hipsolverDnSgetrs(handle, op, n, nrhs, a.ptr(), lda, pivots.ptr(), b.ptr(), ldb,
                                 info.ptr() + 1));
    } else {
        OK(hipsolverSgetrf(handle, m, n, a.ptr(), lda, nullptr, 0, pivots.ptr(), info.ptr()));
        if (solve)
            OK(hipsolverSgetrs(handle, op, n, nrhs, a.ptr(), lda, pivots.ptr(), b.ptr(), ldb,
                               scratch.ptr(), work, info.ptr() + 1));
    }
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        // Move each dominant entry to a different row. Cycles longer than
        // two distinguish applying the row swaps from reversing them.
        int shift = pass + 1;
        std::vector<float> original(a.size, -799), rhs(b.size, -801);
        std::vector<double> solution(n * nrhs);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                const double off = ((i * 7 + j * 17 + pass) % 19 - 9) / 2048.;
                original[1 + i + j * lda] = float(j < k && i == (j + shift) % m
                    ? (j % 2 ? -2.5 : 3.25) + off : off);
            }
        auto matrix = [&](int i, int j) -> double {
            return original[1 + (op == HIPSOLVER_OP_N ? i + j * lda : j + i * lda)];
        };
        if (solve) {
            for (int r = 0; r < nrhs; ++r) {
                for (int j = 0; j < n; ++j)
                    solution[j + r * n] = ((j * 11 + 5 * r + pass) % 23 - 11) / 8.;
                for (int i = 0; i < n; ++i) {
                    double sum = 0;
                    for (int j = 0; j < n; ++j) sum += matrix(i, j) * solution[j + r * n];
                    rhs[1 + i + r * ldb] = float(sum);
                }
            }
        }
        a.write(original);
        b.write(rhs);
        pivots.write(std::vector<int>(pivots.size, -21));
        info.write({22, -1, -1, 23});
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(info.read() == std::vector<int>({22, 0, solve ? 0 : -1, 23}));
        auto perm = pivots.read();
        CHECK(perm.front() == -21 && perm.back() == -21);
        std::vector<int> order(m);
        std::iota(order.begin(), order.end(), 0);
        for (int j = 0; j < k; ++j) {
            int p = perm[1 + j] - 1;
            CHECK(p >= j && p < m);
            std::swap(order[j], order[p]);
            CHECK(order[j] == (j + shift) % m);
        }
        auto factor = a.read();
        double error = 0, norm = 0;
        CHECK(factor.front() == -799 && factor.back() == -799);
        for (int j = 0; j < n; ++j) {
            for (int i = m; i < lda; ++i) CHECK(factor[1 + i + j * lda] == -799);
            for (int i = 0; i < m; ++i) {
                double reconstructed = 0;
                for (int t = 0; t <= std::min(i, j); ++t) {
                    double l = t == i ? 1. : factor[1 + i + t * lda];
                    double u = factor[1 + t + j * lda];
                    reconstructed += l * u;
                }
                double v = original[1 + order[i] + j * lda];
                closeEnough(reconstructed, v, 1e-5);
                error += (reconstructed - v) * (reconstructed - v);
                norm += v * v;
            }
        }
        CHECK(std::sqrt(error / norm) < 1e-5);
        auto answer = b.read();
        CHECK(answer.front() == -801 && answer.back() == -801);
        if (solve) {
            for (int r = 0; r < nrhs; ++r) {
                for (int i = n; i < ldb; ++i) CHECK(answer[1 + i + r * ldb] == -801);
                for (int i = 0; i < n; ++i) {
                    closeEnough(answer[1 + i + r * ldb], solution[i + r * n], 2e-5);
                    double product = 0;
                    for (int j = 0; j < n; ++j) product += matrix(i, j) * answer[1 + j + r * ldb];
                    closeEnough(product, rhs[1 + i + r * ldb], 5e-5);
                }
            }
        } else {
            CHECK(answer == rhs);
        }
    }
    HIP(hipGraphExecDestroy(exec));
}

void edges(hipsolverHandle_t h, hipStream_t stream) {
    Buffer<float> a(9), b(3);
    Buffer<int> p(3), info(1);
    // Equal-magnitude first candidates, a zero second pivot and a final
    // nonzero diagonal. Complete the factorization after the singular pivot.
    a.write({-3, 2, -2, 0, 1, -1, 0, 2, 1, 3, -4});
    p.write({15, -1, -1, -1, 16});
    info.write({17, -1, 18});
    OK(hipsolverSgetrf(h, 3, 3, a.ptr(), 3, nullptr, 0, p.ptr(), info.ptr()));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read() == std::vector<int>({17, 2, 18}));
    CHECK(p.read() == std::vector<int>({15, 1, 2, 3, 16}));
    CHECK(a.read() == std::vector<float>({-3, 2, -1, 0, 1, 0, 0, 2, 3, 3, -4}));
    b.write({31, 1, 2, 3, 32});
    p.write({15, 1, 4, 3, 16});
    OK(hipsolverSgetrs(h, HIPSOLVER_OP_N, 3, 1, a.ptr(), 3, p.ptr(), b.ptr(), 3, nullptr, 0, info.ptr()));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read()[1] == -7);
    CHECK(b.read() == std::vector<float>({31, 1, 2, 3, 32}));
    OK(hipsolverSgetrf(h, 0, 3, nullptr, 1, nullptr, 0, nullptr, info.ptr()));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read()[1] == 0);
    int work;
    OK(hipsolverSgetrf_bufferSize(h, 4096, 4096, nullptr, 4096, &work));
    constexpr int n = 300;
    Buffer<float> large(n * n), rhs(n);
    Buffer<int> ipiv(n);
    std::vector<float> data(large.size);
    for (int i = 0; i < n; ++i) data[1 + i * (n + 1)] = i == 137 || i == 272 ? 0 : 1;
    data[1 + 257] = -1; // Tie with row 1 across two iterations of the reduction.
    large.write(data);
    OK(hipsolverSgetrf(h, n, n, large.ptr(), n, nullptr, 0, ipiv.ptr(), info.ptr()));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read()[1] == 138);
    auto pivots = ipiv.read();
    for (int i = 1; i <= n; ++i) CHECK(pivots[i] == i);
    pivots[n] = 0;
    ipiv.write(pivots);
    std::vector<float> original(rhs.size, 3);
    rhs.write(original);
    for (auto op : {HIPSOLVER_OP_N, HIPSOLVER_OP_T}) {
        OK(hipsolverDnSgetrs(h, op, n, 1, large.ptr(), n, ipiv.ptr(), rhs.ptr(), n, info.ptr()));
        HIP(hipStreamSynchronize(stream));
        CHECK(info.read()[1] == -7 && rhs.read() == original);
    }
    CHECK(hipsolverSgetrf_bufferSize(h, 3, 2, nullptr, 2, &work) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSgetrf(h, 3, 3, a.ptr(), 3, nullptr, 0, p.ptr() + 2, info.ptr())
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSgetrf(h, 3, 3, a.ptr(), 3, nullptr, 0, p.ptr(), p.ptr() + 1)
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSgetrs(h, HIPSOLVER_OP_T, 3, 1, a.ptr(), 3, p.ptr(), a.ptr(), 3, nullptr, 0, info.ptr())
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSgetrs(h, HIPSOLVER_OP_N, 3, 1, a.ptr(), 3, p.ptr(), b.ptr(), 2, nullptr, 0, info.ptr())
          == HIPSOLVER_STATUS_INVALID_VALUE);
}
} // namespace

int main() {
    hipsolverHandle_t h{};
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    OK(hipsolverCreate(&h));
    OK(hipsolverSetStream(h, stream));
    run(h, stream, 7, 13, HIPSOLVER_OP_N, false);
    run(h, stream, 13, 7, HIPSOLVER_OP_N, true);
    run(h, stream, 1, 1, HIPSOLVER_OP_N, true);
    for (auto op : {HIPSOLVER_OP_N, HIPSOLVER_OP_T, HIPSOLVER_OP_C})
        run(h, stream, 17, 17, op, op == HIPSOLVER_OP_T);
    run(h, stream, 256, 256, HIPSOLVER_OP_N, false);
    run(h, stream, 131, 131, HIPSOLVER_OP_T, true);
    run(h, stream, 65, 65, HIPSOLVER_OP_T, false);
    // Cross from an unbounded panel to a register tile, then from 512
    // lanes to 256. A short last subpanel also exercises the cleanup.
    run(h, stream, 4097, 17, HIPSOLVER_OP_N, false);
    run(h, stream, 2049, 15, HIPSOLVER_OP_N, true);
    run(h, stream, 600, 400, HIPSOLVER_OP_N, false);
    run(h, stream, 400, 600, HIPSOLVER_OP_N, true);
    run(h, stream, 300, 300, HIPSOLVER_OP_C, false);
    run(h, stream, 512, 512, HIPSOLVER_OP_T, true);
    run(h, stream, 768, 768, HIPSOLVER_OP_N, true);
    run(h, stream, 1024, 1024, HIPSOLVER_OP_N, false);
    edges(h, stream);
    OK(hipsolverDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipSOLVER pivoted LU, rectangular reconstruction and solve checks passed");
}
