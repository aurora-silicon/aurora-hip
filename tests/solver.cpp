// Form A = L Lᵀ and B = A X independently in double precision. The opposite
// triangle is deliberately invalid, and padding must survive graph replay.
#include <hip/hip_runtime.h>
#include <hipsolver/hipsolver.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    CHECK((factorSpace > 0) == (n > 64) && solveSpace == 0);
    Buffer<float> work(factorSpace);
    OK(hipsolverDnSpotrf_bufferSize(h, uplo, n, a.ptr + 1, lda, &factorSpace));
    CHECK(factorSpace == int(work.size));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (upper) {
        OK(hipsolverDnSpotrf(h, uplo, n, a.ptr + 1, lda, nullptr, 0, info.ptr + 1));
        OK(hipsolverDnSpotrs(h, uplo, n, nrhs, a.ptr + 1, lda, b.ptr + 3, ldb, info.ptr + 2));
    } else {
        OK(hipsolverSpotrf(h, uplo, n, a.ptr + 1, lda, work.ptr, factorSpace, info.ptr + 1));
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
        double error = 0, norm = 0;
        auto entry = [&](int i, int j) -> double {
            return factor[1 + (upper ? j + i * lda : i + j * lda)];
        };
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) {
                double product = 0;
                for (int t = 0; t <= j; ++t) product += entry(i, t) * entry(j, t);
                double v = mat[i * n + j], diff = product - v;
                norm += (i == j ? 1 : 2) * v * v;
                error += (i == j ? 1 : 2) * diff * diff;
            }
        CHECK(std::sqrt(error / norm) < 1e-5);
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
    OK(hipsolverSpotrf_bufferSize(h, lower, 4096, nullptr, 4096, &work));
    CHECK(work > 0);
    constexpr int n = 300;
    Buffer<float> bad(n * n);
    std::vector<float> matrix(n * n);
    for (int j = 0; j < n; ++j) matrix[j * (n + 1)] = j == 146 || j == 280 ? -1 : 4;
    for (auto uplo : {lower, HIPSOLVER_FILL_MODE_UPPER}) {
        bad.write(matrix);
        OK(hipsolverSpotrf(h, uplo, n, bad.ptr, n, nullptr, 0, info.ptr));
        HIP(hipStreamSynchronize(stream));
        CHECK(info.read()[0] == 147);
        CHECK(bad.read().back() == 4);
    }
    OK(hipsolverSpotrf_bufferSize(h, lower, n, nullptr, n, &work));
    CHECK(hipsolverSpotrf(h, lower, n, bad.ptr, n, bad.ptr, work, info.ptr)
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrf_bufferSize(h, lower, 2, nullptr, 1, &work) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrs_bufferSize(h, lower, 2, -1, nullptr, 2, nullptr, 2, &work)
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrf(h, lower, 3, a.ptr + 1, 3, nullptr, 0, info.ptr) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrf(h, lower, 3, a.ptr, 3, nullptr, 0, reinterpret_cast<int*>(a.ptr))
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSpotrs(h, lower, 3, 1, a.ptr, 3, a.ptr, 3, nullptr, 0, info.ptr)
          == HIPSOLVER_STATUS_INVALID_VALUE);
}

// Opt in with test_solver --bench. Time only the factorization graph with
// device events. Restore the dense SPD input before every sample.
void benchmark(hipsolverHandle_t h, hipStream_t stream, int n) {
    constexpr auto lower = HIPSOLVER_FILL_MODE_LOWER;
    Buffer<float> a(size_t(n) * n), tau(n);
    Buffer<int> pivots(n), info(1);
    std::vector<float> data(a.size);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            data[j * n + i] = i == j ? 2.f : float(((i + j + i * j) % 19) - 9) / (10 * n);
    int chol, qr;
    OK(hipsolverSpotrf_bufferSize(h, lower, n, a.ptr, n, &chol));
    OK(hipsolverSgeqrf_bufferSize(h, n, n, a.ptr, n, &qr));
    Buffer<float> work(std::max(qr, chol));
    hipEvent_t start{}, stop{};
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    auto measure = [&](const char* name, double multiplier, auto factor) {
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        OK(factor());
        HIP(hipStreamEndCapture(stream, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP(hipGraphDestroy(graph));
        std::vector<float> samples;
        for (int iteration = -2; iteration < 7; ++iteration) {
            a.write(data);
            HIP(hipEventRecord(start, stream));
            HIP(hipGraphLaunch(exec, stream));
            HIP(hipEventRecord(stop, stream));
            HIP(hipEventSynchronize(stop));
            float ms;
            HIP(hipEventElapsedTime(&ms, start, stop));
            CHECK(ms > 0 && info.read()[0] == 0);
            if (iteration >= 0) samples.push_back(ms * 1000);
        }
        // A dense projection checks every column without a cubic host
        // reconstruction at benchmark sizes. The CTests check full norms.
        auto fact = a.read();
        std::vector<double> x(n), expected(n), y(n), z(n);
        for (int i = 0; i < n; ++i) x[i] = std::sin(0.53 * i);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) expected[i] += data[j * n + i] * x[j];
        if (multiplier == 1) {
            for (int j = 0; j < n; ++j)
                for (int i = j; i < n; ++i) y[j] += fact[j * n + i] * x[i];
        } else {
            for (int j = 0; j < n; ++j)
                for (int i = 0; i <= j; ++i) y[i] += fact[j * n + i] * x[j];
        }
        if (multiplier == 4) {
            auto coeff = tau.read();
            z = y;
            for (int j = n - 1; j >= 0; --j) {
                double dot = z[j];
                for (int i = j + 1; i < n; ++i) dot += fact[j * n + i] * z[i];
                z[j] -= coeff[j] * dot;
                for (int i = j + 1; i < n; ++i) z[i] -= coeff[j] * dot * fact[j * n + i];
            }
        } else {
            if (multiplier == 2) {
                auto ipiv = pivots.read();
                for (int i = 0; i < n; ++i) {
                    CHECK(ipiv[i] > i && ipiv[i] <= n);
                    std::swap(expected[i], expected[ipiv[i] - 1]);
                }
            }
            for (int j = 0; j < n; ++j)
                for (int i = j; i < n; ++i)
                    z[i] += (multiplier == 2 && i == j ? 1 : fact[j * n + i]) * y[j];
        }
        double norm = 0, error = 0;
        for (int i = 0; i < n; ++i) {
            norm += expected[i] * expected[i];
            error += (z[i] - expected[i]) * (z[i] - expected[i]);
        }
        CHECK(std::sqrt(error / norm) < 1e-5);
        std::sort(samples.begin(), samples.end());
        double us = samples[samples.size() / 2];
        std::printf("%s n=%d median %.1f us (%.1f..%.1f), %.2f GFLOP/s, projected error %.3g\n", name, n, us,
                    samples.front(), samples.back(), multiplier * n * n * n / (3000 * us), std::sqrt(error / norm));
        HIP(hipGraphExecDestroy(exec));
    };
    measure("POTRF", 1, [&] { return hipsolverSpotrf(h, lower, n, a.ptr, n, work.ptr, chol, info.ptr); });
    measure("GETRF", 2, [&] { return hipsolverSgetrf(h, n, n, a.ptr, n, nullptr, 0, pivots.ptr, info.ptr); });
    measure("GEQRF", 4, [&] { return hipsolverSgeqrf(h, n, n, a.ptr, n, tau.ptr, work.ptr, qr, info.ptr); });
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) {
    hipsolverHandle_t h{};
    hipStream_t stream{}, selected{};
    HIP(hipStreamCreate(&stream));
    OK(hipsolverCreate(&h));
    OK(hipsolverSetStream(h, stream));
    OK(hipsolverDnGetStream(h, &selected));
    CHECK(selected == stream);
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        hipDeviceProp_t props{};
        HIP(hipGetDeviceProperties(&props, 0));
        std::puts(props.name);
        for (int n : {512, 1024, 4096}) benchmark(h, stream, n);
        OK(hipsolverDestroy(h));
        HIP(hipStreamDestroy(stream));
        return 0;
    }
    for (bool upper : {false, true}) {
        run(h, stream, 1, 1, upper);
        run(h, stream, 17, 5, upper);
        run(h, stream, 65, 83, upper);
        run(h, stream, 256, 3, upper);
        run(h, stream, 300, 17, upper);
        run(h, stream, upper ? 768 : 512, 17, upper);
        if (!upper) run(h, stream, 1024, 17, upper);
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
