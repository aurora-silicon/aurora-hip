// Rebuild each Q column from the packed Householder vectors on the CPU,
// then check QᵀQ and the reconstruction Q R independently in double precision.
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
    T* base{};
    size_t size;
    explicit Buffer(size_t count) : size(count + 2) { HIP(hipMalloc(&base, size * sizeof(T))); }
    T* ptr() const { return base + 1; }
    void write(const std::vector<T>& data) {
        CHECK(data.size() == size);
        HIP(hipMemcpy(base, data.data(), size * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> v(size);
        HIP(hipMemcpy(v.data(), base, size * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
    ~Buffer() { HIP(hipFree(base)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void near(double value, double reference, double tol = 2e-5) {
    if (!(std::abs(value - reference) <= tol * (1 + std::abs(reference)))) {
        std::fprintf(stderr, "expected %.9g, got %.9g\n", reference, value);
        std::exit(1);
    }
}

void run(hipsolverHandle_t h, hipStream_t stream, int m, int n, bool full, bool dense) {
    const int k = std::min(m, n), cols = full ? m : k, lda = m + 3;
    Buffer<float> a(lda * n), q(lda * cols), tau(k);
    Buffer<int> info(2);
    int factorSpace = -1, qSpace = -1;
    if (dense) {
        OK(hipsolverDnSgeqrf_bufferSize(h, m, n, a.ptr(), lda, &factorSpace));
        OK(hipsolverDnSorgqr_bufferSize(h, m, cols, k, q.ptr(), lda, tau.ptr(), &qSpace));
    } else {
        OK(hipsolverSgeqrf_bufferSize(h, m, n, a.ptr(), lda, &factorSpace));
        OK(hipsolverSorgqr_bufferSize(h, m, cols, k, q.ptr(), lda, tau.ptr(), &qSpace));
    }
    CHECK(factorSpace >= 0 && (n <= 64 || factorSpace > 0));
    CHECK((qSpace > 0) == (m > 64));
    Buffer<float> work(std::max(factorSpace, qSpace));
    work.write(std::vector<float>(work.size, -13));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (dense)
        OK(hipsolverDnSgeqrf(h, m, n, a.ptr(), lda, tau.ptr(), nullptr, 0, info.ptr()));
    else
        OK(hipsolverSgeqrf(h, m, n, a.ptr(), lda, tau.ptr(), work.ptr(), factorSpace, info.ptr()));
    // Retain R for reconstruction. Only the first k columns contain reflectors.
    HIP(hipMemcpyAsync(q.ptr(), a.ptr(), k * lda * sizeof(float), hipMemcpyDeviceToDevice, stream));
    if (dense)
        OK(hipsolverDnSorgqr(h, m, cols, k, q.ptr(), lda, tau.ptr(), nullptr, 0, info.ptr() + 1));
    else
        OK(hipsolverSorgqr(h, m, cols, k, q.ptr(), lda, tau.ptr(), work.ptr(), qSpace, info.ptr() + 1));
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<float> input(a.size, 123);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                double v = std::sin(0.37 * (i + 1) * (j + 2) + pass) / 8;
                if (i == j) v += (i % 2 ? 2 : -2);
                if (pass && j == 1) v = 0; // Exact rank deficiency.
                input[1 + j * lda + i] = float(v);
            }
        a.write(input);
        q.write(std::vector<float>(q.size, 124));
        tau.write(std::vector<float>(tau.size, 125));
        info.write({26, -1, -1, 27});
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        CHECK(info.read() == std::vector<int>({26, 0, 0, 27}));
        auto fact = a.read(), coeff = tau.read(), result = q.read();
        auto guard = work.read();
        CHECK(guard.front() == -13 && guard.back() == -13);
        CHECK(fact.front() == 123 && fact.back() == 123);
        CHECK(result.front() == 124 && result.back() == 124);
        CHECK(coeff.front() == 125 && coeff.back() == 125);
        for (int j = 0; j < n; ++j)
            for (int i = m; i < lda; ++i) CHECK(fact[1 + j * lda + i] == 123);
        for (int j = 0; j < k; ++j) {
            float t = coeff[j + 1];
            CHECK(t == 0 || (t >= 1 && t <= 2.000001f));
        }
        if (pass && k > 1) CHECK(coeff[2] == 0);
        for (int col = 0; col < cols; ++col) {
            std::vector<double> ref(m);
            ref[col] = 1;
            for (int j = k - 1; j >= 0; --j) {
                double dot = ref[j];
                for (int r = j + 1; r < m; ++r) dot += fact[1 + j * lda + r] * ref[r];
                ref[j] -= coeff[1 + j] * dot;
                for (int r = j + 1; r < m; ++r)
                    ref[r] -= double(coeff[1 + j]) * fact[1 + j * lda + r] * dot;
            }
            for (int i = 0; i < m; ++i) near(result[1 + col * lda + i], ref[i]);
            for (int i = m; i < lda; ++i) CHECK(result[1 + col * lda + i] == (col < k ? 123 : 124));
            for (int j = 0; j <= col; ++j) {
                double inner = 0;
                for (int r = 0; r < m; ++r)
                    inner += double(result[1 + col * lda + r]) * result[1 + j * lda + r];
                near(inner, j == col ? 1 : 0);
            }
        }
        double error = 0, norm = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                double product = 0;
                for (int r = 0; r <= j && r < k; ++r)
                    product += double(result[1 + r * lda + i]) * fact[1 + j * lda + r];
                double v = input[1 + j * lda + i];
                near(product, v);
                error += (product - v) * (product - v);
                norm += v * v;
            }
        CHECK(std::sqrt(error / norm) < 1e-5);
    }
    HIP(hipGraphExecDestroy(exec));
}

// Compare ORMQR to explicit Q for a partial panel and padded RHS. Neither
// the packed reflectors nor tau may be overwritten by an application.
void apply(hipsolverHandle_t h, hipStream_t stream) {
    constexpr int order = 300, k = 147, rhs = 17;
    Buffer<float> a(order * k), q(order * order), tau(k);
    Buffer<int> info(1);
    std::vector<float> packed(a.size, -1);
    for (int j = 0; j < k; ++j)
        for (int i = 0; i < order; ++i)
            packed[1 + j * order + i] = float((i == j ? 3 : 0) + std::cos(.12 * i * (j + 1)));
    a.write(packed);
    OK(hipsolverSgeqrf(h, order, k, a.ptr(), order, tau.ptr(), nullptr, 0, info.ptr()));
    HIP(hipMemcpyAsync(q.ptr(), a.ptr(), k * order * sizeof(float), hipMemcpyDeviceToDevice, stream));
    OK(hipsolverSorgqr(h, order, order, k, q.ptr(), order, tau.ptr(), nullptr, 0, info.ptr()));
    HIP(hipStreamSynchronize(stream));
    auto explicitQ = q.read(), reflectors = a.read(), coeffs = tau.read();
    for (bool right : {false, true}) {
        auto side = right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
        int m = right ? rhs : order, n = right ? order : rhs, ldc = m + 2;
        Buffer<float> c(ldc * n);
        std::vector<float> input(c.size, 92);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) input[1 + j * ldc + i] = float(std::sin(i + j * .07));
        for (auto op : {HIPBLAS_OP_N, HIPBLAS_OP_T, HIPBLAS_OP_C}) {
            int size;
            OK(hipsolverSormqr_bufferSize(h, side, op, m, n, k, a.ptr(), order, tau.ptr(),
                                          c.ptr(), ldc, &size));
            Buffer<float> work(size);
            CHECK(hipsolverSormqr(h, side, op, m, n, k, a.ptr(), order, tau.ptr(), c.ptr(),
                                  ldc, work.ptr(), size - 1, info.ptr()) == HIPSOLVER_STATUS_INVALID_VALUE);
            c.write(input);
            OK(hipsolverSormqr(h, side, op, m, n, k, a.ptr(), order, tau.ptr(), c.ptr(),
                               ldc, work.ptr(), size, info.ptr()));
            HIP(hipStreamSynchronize(stream));
            CHECK(info.read()[1] == 0);
            auto result = c.read();
            CHECK(result.front() == 92 && result.back() == 92);
            for (int j = 0; j < n; ++j)
                for (int i = 0; i < ldc; ++i) {
                    if (i >= m) {
                        CHECK(result[1 + j * ldc + i] == 92);
                        continue;
                    }
                    double dot = 0;
                    for (int r = 0; r < order; ++r) {
                        int row = right ? r : i, col = right ? j : r;
                        if (op != HIPBLAS_OP_N) std::swap(row, col);
                        dot += double(explicitQ[1 + col * order + row]) *
                               input[1 + (right ? r * ldc + i : j * ldc + r)];
                    }
                    near(result[1 + j * ldc + i], dot);
                }
        }
    }
    CHECK(a.read() == reflectors && tau.read() == coeffs);
}

void edges(hipsolverHandle_t h, hipStream_t stream) {
    Buffer<float> a(4), tau(1);
    Buffer<int> info(1);
    // Both unscaled sums of squares fall outside the normal FP32 range.
    for (float scale : {1e-30f, 1e30f}) {
        a.write({91, 3 * scale, 4 * scale, 0, 0, 92});
        OK(hipsolverSgeqrf(h, 2, 1, a.ptr(), 2, tau.ptr(), nullptr, 0, info.ptr()));
        HIP(hipStreamSynchronize(stream));
        auto packed = a.read();
        near(packed[1] / scale, -5);
        near(packed[2], 0.5);
        near(tau.read()[1], 1.6);
        OK(hipsolverSorgqr(h, 2, 2, 1, a.ptr(), 2, tau.ptr(), nullptr, 0, info.ptr()));
        HIP(hipStreamSynchronize(stream));
        auto q = a.read();
        near(q[1], -0.6);
        near(q[2], -0.8);
        near(q[3], -0.8);
        near(q[4], 0.6);
    }
    OK(hipsolverSorgqr(h, 2, 2, 0, a.ptr(), 2, nullptr, nullptr, 0, info.ptr()));
    HIP(hipStreamSynchronize(stream));
    CHECK(a.read() == std::vector<float>({91, 1, 0, 0, 1, 92}));
    OK(hipsolverSgeqrf(h, 0, 4, nullptr, 1, nullptr, nullptr, 0, info.ptr()));
    HIP(hipStreamSynchronize(stream));
    CHECK(info.read()[1] == 0);
    int work;
    OK(hipsolverSgeqrf_bufferSize(h, 4096, 4096, nullptr, 4096, &work));
    CHECK(work > 0);
    CHECK(hipsolverSorgqr_bufferSize(h, 2, 3, 1, nullptr, 2, nullptr, &work) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSorgqr_bufferSize(h, 3, 2, 3, nullptr, 3, nullptr, &work) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSgeqrf(h, 2, 2, a.ptr(), 2, a.ptr(), nullptr, 0, info.ptr()) == HIPSOLVER_STATUS_INVALID_VALUE);
    CHECK(hipsolverSorgqr(h, 2, 2, 1, a.ptr() + 2, 2, tau.ptr(), nullptr, 0, info.ptr())
          == HIPSOLVER_STATUS_INVALID_VALUE);
}
} // namespace

int main() {
    hipStream_t stream{};
    hipsolverHandle_t h{};
    HIP(hipStreamCreate(&stream));
    OK(hipsolverCreate(&h));
    OK(hipsolverSetStream(h, stream));
    run(h, stream, 1, 1, false, false);
    run(h, stream, 7, 13, false, true);
    run(h, stream, 19, 7, false, false);
    run(h, stream, 19, 7, true, true);
    run(h, stream, 4097, 17, false, false);
    run(h, stream, 2049, 15, false, true);
    run(h, stream, 256, 13, true, false);
    run(h, stream, 256, 256, false, true);
    run(h, stream, 19, 300, false, false);
    run(h, stream, 300, 19, true, false);
    run(h, stream, 300, 300, false, false);
    run(h, stream, 600, 400, true, false);
    run(h, stream, 400, 600, false, true);
    run(h, stream, 512, 512, false, true);
    run(h, stream, 768, 768, false, false);
    run(h, stream, 1024, 1024, false, false);
    apply(h, stream);
    edges(h, stream);
    OK(hipsolverDestroy(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipSOLVER Householder QR reconstruction, orthogonality and graph checks passed");
}
