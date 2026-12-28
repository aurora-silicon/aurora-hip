// Fit three polynomials to noisy samples using a thin QR decomposition.
// All matrices are column-major. Check orthogonality and stationarity.
#include "device_buffer.hpp"
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#include <algorithm>
#include <cmath>

int main() {
    constexpr int m = 193, n = 13, rhs = 3;
    std::vector<float> design(m * n), targets(m * rhs), weights(n * rhs), gram(n * n, -99);
    for (int i = 0; i < m; ++i) {
        double x = (2. * i + 1) / m - 1;
        // Chebyshev basis on an equispaced grid.
        for (int j = 0; j < n; ++j)
            design[i + j * m] = std::cos(j * std::acos(x));
        for (int j = 0; j < rhs; ++j)
            targets[i + j * m] = std::sin((j + 1) * 2 * x) + .01 * std::cos(37 * x + j);
    }
    hipsolverHandle_t solver;
    hipblasHandle_t blas;
    CHECK(hipsolverCreate(&solver));
    CHECK(hipblasCreate(&blas));
    Buffer<float> q(design), r(n * n), tau(n), y(targets), w(weights.size()), g(gram);
    Buffer<int> info(1);
    int factorBytes, expandBytes;
    CHECK(hipsolverDnSgeqrf_bufferSize(solver, m, n, q.ptr, m, &factorBytes));
    CHECK(hipsolverDnSorgqr_bufferSize(solver, m, n, n, q.ptr, m, tau.ptr, &expandBytes));
    Buffer<float> scratch(std::max(factorBytes, expandBytes));
    auto verify = [&] {
        int code;
        CHECK(hipMemcpy(&code, info.ptr, sizeof(code), hipMemcpyDeviceToHost));
        if (code) { std::fprintf(stderr, "QR status %d\n", code); std::exit(1); }
    };
    CHECK(hipsolverDnSgeqrf(solver, m, n, q.ptr, m, tau.ptr, scratch.ptr, factorBytes, info.ptr));
    verify();
    // Preserve the leading square before ORGQR replaces the reflectors with Q.
    CHECK(hipMemcpy2D(r.ptr, n * sizeof(float), q.ptr, m * sizeof(float),
                      n * sizeof(float), n, hipMemcpyDeviceToDevice));
    CHECK(hipsolverDnSorgqr(solver, m, n, n, q.ptr, m, tau.ptr, scratch.ptr, expandBytes, info.ptr));
    verify();
    const float one = 1, zero = 0;
    CHECK(hipblasSsyrk(blas, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_T, n, m,
                       &one, q.ptr, m, &zero, g.ptr, n));
    CHECK(hipblasSgemm(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, rhs, m, &one, q.ptr, m,
                        y.ptr, m, &zero, w.ptr, n));
    CHECK(hipblasStrsm(blas, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N,
                       HIPBLAS_DIAG_NON_UNIT, n, rhs, &one, r.ptr, n, w.ptr, n));
    CHECK(hipMemcpy(gram.data(), g.ptr, gram.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(weights.data(), w.ptr, weights.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipblasDestroy(blas));
    CHECK(hipsolverDestroy(solver));

    double orthogonal = 0, gradient = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            double value = gram[i + j * n];
            if (!std::isfinite(value) || (i > j && value != -99)) return 1;
            if (i <= j) orthogonal = std::max(orthogonal, std::abs(value - (i == j)));
        }
    for (int col = 0; col < rhs; ++col) {
        std::vector<double> grad(n);
        for (int i = 0; i < m; ++i) {
            double residual = -targets[i + m * col];
            for (int j = 0; j < n; ++j)
                residual += double(design[i + m * j]) * weights[j + n * col];
            for (int j = 0; j < n; ++j) grad[j] += design[i + m * j] * residual / m;
        }
        for (double v : grad) {
            if (!std::isfinite(v)) return 1;
            gradient = std::max(gradient, std::abs(v));
        }
    }
    std::printf("Least squares QR, max orthogonality error %.3g, normalized gradient %.3g\n",
                orthogonal, gradient);
    return orthogonal > 3.e-6 || gradient > 2.e-6;
}
