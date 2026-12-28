// Compare the eigendecomposition to the original dense matrix in double
// precision. Poison the unused triangle and replay each graph on new data.
#include <rocsolver/rocsolver.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define HIP(call) CHECK((call) == hipSuccess)
#define OK(call) CHECK((call) == HIPSOLVER_STATUS_SUCCESS)

namespace {
template<class T> struct Buffer {
    T* ptr{};
    size_t count;
    explicit Buffer(size_t n) : count(n) { HIP(hipMalloc(&ptr, n * sizeof(T))); }
    void write(const std::vector<T>& data) {
        CHECK(data.size() == count);
        HIP(hipMemcpy(ptr, data.data(), count * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> out(count);
        HIP(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
    ~Buffer() { HIP(hipFree(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void verify(int n, int lda, const std::vector<float>& a, const std::vector<float>& v,
            const std::vector<float>& d) {
    double norm = 0, err = 0, orth = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            double av = 0, dot = 0;
            for (int k = 0; k < n; ++k) {
                av += double(a[k * n + i]) * v[j * lda + k];
                dot += double(v[i * lda + k]) * v[j * lda + k];
            }
            double diff = av - double(d[j]) * v[j * lda + i];
            err += diff * diff;
            norm += double(a[j * n + i]) * a[j * n + i];
            orth += (dot - (i == j)) * (dot - (i == j));
        }
    }
    double residual = std::sqrt(err / (norm ? norm : 1));
    std::printf("n=%d residual %.3g orthogonality %.3g\n", n, residual, std::sqrt(orth));
    CHECK(residual < 1e-5 && std::sqrt(orth) < 1e-5);
}

void run(hipsolverHandle_t h, rocblas_handle roc, hipStream_t stream, int n, bool upper, bool bench) {
    int lda = n + 3, size, query;
    auto fill = upper ? HIPSOLVER_FILL_MODE_UPPER : HIPSOLVER_FILL_MODE_LOWER;
    auto mode = HIPSOLVER_EIG_MODE_VECTOR;
    OK(hipsolverSsyevd_bufferSize(h, mode, fill, n, nullptr, lda, nullptr, &size));
    OK(hipsolverDnSsyevd_bufferSize(h, mode, fill, n, nullptr, lda, nullptr, &query));
    CHECK(size > 0 && size == query);
    Buffer<float> a(lda * n), d(n), e(n), work(size);
    Buffer<int> info(1);
    std::vector<std::vector<float>> reference;
    for (bool vectors : {true, false}) {
        mode = vectors ? HIPSOLVER_EIG_MODE_VECTOR : HIPSOLVER_EIG_MODE_NOVECTOR;
        OK(hipsolverSsyevd_bufferSize(h, mode, fill, n, nullptr, lda, nullptr, &size));
        CHECK(hipsolverSsyevd(h, mode, fill, n, a.ptr, lda, d.ptr, work.ptr, size - 1, info.ptr)
              == HIPSOLVER_STATUS_INVALID_VALUE);
        CHECK(hipsolverSsyevd(h, mode, fill, n, a.ptr, lda, a.ptr, nullptr, 0, info.ptr)
              == HIPSOLVER_STATUS_INVALID_VALUE);
        hipGraph_t graph{};
        hipGraphExec_t exec{};
        HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        if (upper && n % 2 == 0) {
            CHECK(rocsolver_ssyevd(roc, vectors ? rocblas_evect_original : rocblas_evect_none,
                rocblas_fill_upper, n, a.ptr, lda, d.ptr, e.ptr, info.ptr) == rocblas_status_success);
        } else if (vectors && !upper) {
            OK(hipsolverSsyevd(h, mode, fill, n, a.ptr, lda, d.ptr, work.ptr, size, info.ptr));
        } else {
            OK(hipsolverDnSsyevd(h, mode, fill, n, a.ptr, lda, d.ptr, nullptr, 0, info.ptr));
        }
        HIP(hipStreamEndCapture(stream, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        HIP(hipGraphDestroy(graph));
        hipEvent_t start{}, stop{};
        HIP(hipEventCreate(&start));
        HIP(hipEventCreate(&stop));
        for (int test = 0; test < (bench ? 1 : 4); ++test) {
            std::vector<float> original(n * n), input(lda * n, -321), expected(n);
            std::mt19937 rng(123 + n);
            for (int j = 0; j < n; ++j) {
                for (int i = j; i < n; ++i) {
                    float x = (int(rng() % 2001) - 1000) / 1000.f;
                    if (test == 1 && i == j) x -= n + 1;
                    if (test == 2) x = i == j ? float(j % 5 - 2) : 0;
                    // A rank-one perturbation of -I has n-1 repeated eigenvalues.
                    if (test == 3) x = 2.f / n - (i == j);
                    original[j * n + i] = original[i * n + j] = x;
                    input[j * lda + i] = upper && i != j ? NAN : x;
                    input[i * lda + j] = !upper && i != j ? NAN : x;
                }
                if (test == 2) expected[j] = float(j % 5 - 2);
                if (test == 3) expected[j] = j == 0 ? 1.f : -1.f;
            }
            std::vector<float> times;
            for (int iter = bench ? -2 : 0; iter < (bench ? 7 : 1); ++iter) {
                a.write(input);
                info.write({-1});
                HIP(hipEventRecord(start, stream));
                HIP(hipGraphLaunch(exec, stream));
                HIP(hipEventRecord(stop, stream));
                HIP(hipEventSynchronize(stop));
                CHECK(info.read()[0] == 0);
                float ms;
                HIP(hipEventElapsedTime(&ms, start, stop));
                if (iter >= 0) times.push_back(ms);
            }
            if (bench) {
                std::sort(times.begin(), times.end());
                std::printf("SYEVD %s n=%d median %.3f ms (%.3f..%.3f)\n",
                            vectors ? "V" : "N", n, times[3], times.front(), times.back());
            }
            auto v = a.read(), w = d.read();
            CHECK(std::is_sorted(w.begin(), w.end()));
            if (vectors) reference.push_back(w);
            std::sort(expected.begin(), expected.end());
            double norm = 0;
            for (float x : original) norm += double(x) * x;
            norm = std::max(1.0, std::sqrt(norm));
            for (int j = 0; j < n; ++j) {
                CHECK(std::isfinite(w[j]));
                CHECK(std::abs(w[j] - reference[test][j]) < 1e-5 * norm);
                if (test >= 2) CHECK(std::abs(w[j] - expected[j]) < 1e-5 * norm);
                for (int i = n; i < lda; ++i) CHECK(v[j * lda + i] == -321);
            }
            if (vectors) verify(n, lda, original, v, w);
        }
        HIP(hipEventDestroy(start));
        HIP(hipEventDestroy(stop));
        HIP(hipGraphExecDestroy(exec));
    }
}
} // namespace

int main(int argc, char** argv) {
    hipsolverHandle_t h{};
    rocblas_handle roc{};
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    OK(hipsolverCreate(&h));
    OK(hipsolverSetStream(h, stream));
    CHECK(rocblas_create_handle(&roc) == rocblas_status_success);
    CHECK(rocblas_set_stream(roc, stream) == rocblas_status_success);
    constexpr auto mode = HIPSOLVER_EIG_MODE_VECTOR;
    constexpr auto lower = HIPSOLVER_FILL_MODE_LOWER;
    int size;
    CHECK(hipsolverSsyevd_bufferSize(h, mode, lower, 513, nullptr, 513, nullptr, &size)
          == HIPSOLVER_STATUS_NOT_SUPPORTED);
    CHECK(hipsolverSsyevd_bufferSize(h, mode, lower, 3, nullptr, 2, nullptr, &size)
          == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(rocsolver_ssyevd(roc, rocblas_evect_tridiagonal, rocblas_fill_lower, 0, nullptr, 0,
                           nullptr, nullptr, nullptr) == rocblas_status_invalid_value);
    Buffer<int> info(1);
    info.write({-1});
    OK(hipsolverSsyevd(h, mode, lower, 0, nullptr, 1, nullptr, nullptr, 0, info.ptr));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read()[0] == 0);
    Buffer<float> bad(4), d(2);
    bad.write({NAN, 1, 1, 0});
    OK(hipsolverSsyevd(h, mode, lower, 2, bad.ptr, 2, d.ptr, nullptr, 0, info.ptr));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read()[0] > 0);
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        for (int n : {64, 128, 256}) run(h, roc, stream, n, false, true);
    } else {
        for (int n : {1, 2, 7, 16, 32, 64, 128, 256, 512})
            for (bool upper : {false, true}) run(h, roc, stream, n, upper, false);
    }
    CHECK(rocblas_destroy_handle(roc) == rocblas_status_success);
    OK(hipsolverDestroy(h));
    HIP(hipStreamDestroy(stream));
}
