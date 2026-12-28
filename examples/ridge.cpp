// Fit three ridge regressions with one factorization. All arrays are column-major.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { if (auto err = (call)) { \
    std::fprintf(stderr, "%s failed with status %d\n", #call, int(err)); std::exit(1); \
} } while (false)

template<class T> struct Buffer {
    T* ptr{};
    explicit Buffer(size_t n) { if (n) CHECK(hipMalloc(&ptr, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& x) : Buffer(x.size()) {
        CHECK(hipMemcpy(ptr, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr) CHECK(hipFree(ptr)); }
};

int main() {
    constexpr int rows = 257, cols = 17, rhs = 3;
    constexpr float lambda = 0.75f, one = 1, zero = 0;
    std::vector<float> x(rows * cols), y(rows * rhs), gram(cols * cols), weights(cols * rhs);
    for (int j = 0; j < cols; ++j) {
        gram[j + cols * j] = lambda;
        for (int i = 0; i < rows; ++i)
            x[i + rows * j] = std::cos((i + .5) * (j + 1) * .036) + .15;
    }
    for (int j = 0; j < rhs; ++j)
        for (int i = 0; i < rows; ++i)
            y[i + rows * j] = std::sin(i * .013 * (j + 2)) + x[i + rows * (j + 3)];

    hipblasHandle_t blas;
    hipsolverHandle_t solver;
    CHECK(hipblasCreate(&blas));
    CHECK(hipsolverCreate(&solver));
    Buffer<float> a(x), b(y), g(gram), w(weights.size());
    Buffer<int> info(1);
    CHECK(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, cols, cols, rows,
                       &one, a.ptr, rows, a.ptr, rows, &one, g.ptr, cols));
    CHECK(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, cols, rhs, rows,
                       &one, a.ptr, rows, b.ptr, rows, &zero, w.ptr, cols));
    int factorSize, solveSize;
    constexpr auto lower = HIPSOLVER_FILL_MODE_LOWER;
    CHECK(hipsolverSpotrf_bufferSize(solver, lower, cols, g.ptr, cols, &factorSize));
    CHECK(hipsolverSpotrs_bufferSize(solver, lower, cols, rhs, g.ptr, cols, w.ptr, cols, &solveSize));
    Buffer<float> work(std::max(factorSize, solveSize));
    auto checkInfo = [&] {
        int code;
        CHECK(hipMemcpy(&code, info.ptr, sizeof(code), hipMemcpyDeviceToHost));
        if (code) { std::fprintf(stderr, "Solver info %d\n", code); std::exit(1); }
    };
    CHECK(hipsolverSpotrf(solver, lower, cols, g.ptr, cols, work.ptr, factorSize, info.ptr));
    checkInfo();
    CHECK(hipsolverSpotrs(solver, lower, cols, rhs, g.ptr, cols, w.ptr, cols,
                          work.ptr, solveSize, info.ptr));
    checkInfo();
    CHECK(hipMemcpy(weights.data(), w.ptr, weights.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipsolverDestroy(solver));
    CHECK(hipblasDestroy(blas));

    // Check the gradient directly in double precision without forming X^T X.
    double worst = 0;
    for (int j = 0; j < rhs; ++j) {
        std::vector<double> grad(cols);
        for (int i = 0; i < rows; ++i) {
            double residual = -y[i + rows * j];
            for (int k = 0; k < cols; ++k)
                residual += double(x[i + rows * k]) * weights[k + cols * j];
            for (int k = 0; k < cols; ++k) grad[k] += x[i + rows * k] * residual;
        }
        for (int k = 0; k < cols; ++k) {
            double error = std::abs(grad[k] + lambda * double(weights[k + cols * j])) / rows;
            if (!std::isfinite(error)) return 1;
            worst = std::max(worst, error);
        }
    }
    std::printf("Ridge regression, %d targets, maximum normalized gradient %.3g\n", rhs, worst);
    return worst > 2.e-6;
}
