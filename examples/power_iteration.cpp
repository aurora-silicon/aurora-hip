// Recover a dominant spatial mode from a Hermitian covariance matrix.
// Orthogonal Fourier modes give us an exact eigenpair independent of BLAS.
#define ROCM_MATHLIBS_API_USE_HIP_COMPLEX
#include <hip/hip_complex.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define BLAS(call) CHECK((call) == HIPBLAS_STATUS_SUCCESS)
#define HIP(call) CHECK((call) == hipSuccess)

int main() {
    constexpr int n = 65;
    constexpr float floorPower = 0.25f;
    constexpr int bins[] = {7, 19, 53};
    constexpr float powers[] = {8, 3, 1};
    const auto one = make_hipComplex(1, 0), zero = make_hipComplex(0, 0);
    hipblasHandle_t handle{};
    BLAS(hipblasCreate(&handle));
    hipComplex *matrix{}, *x{}, *y{};
    constexpr size_t bytes = n * sizeof(hipComplex);
    HIP(hipMalloc(&matrix, n * bytes));
    HIP(hipMalloc(&x, bytes));
    HIP(hipMalloc(&y, bytes));

    // Keep the unused upper half poisoned throughout all three updates.
    std::vector<hipComplex> a(n * n, make_hipComplex(NAN, NAN)), v(n);
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i)
            a[i + j * n] = make_hipComplex(i == j ? floorPower : 0, 0);
    HIP(hipMemcpy(matrix, a.data(), n * bytes, hipMemcpyHostToDevice));
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < n; ++i) {
            auto z = std::polar(1.0 / std::sqrt(n), 2 * std::acos(-1.) * bins[k] * i / n);
            v[i] = make_hipComplex(z.real(), z.imag());
        }
        HIP(hipMemcpy(x, v.data(), bytes, hipMemcpyHostToDevice));
        BLAS(hipblasCher(handle, HIPBLAS_FILL_MODE_LOWER, n, &powers[k], x, 1, matrix, n));
    }

    // An impulse has nonzero projection onto every Fourier mode.
    HIP(hipMemset(x, 0, bytes));
    HIP(hipMemcpy(x, &one, sizeof(one), hipMemcpyHostToDevice));
    auto apply = [&] {
        BLAS(hipblasChemv(handle, HIPBLAS_FILL_MODE_LOWER, n, &one, matrix, n,
                          x, 1, &zero, y, 1));
    };
    for (int iteration = 0; iteration < 16; ++iteration) {
        apply();
        float norm{};
        BLAS(hipblasScnrm2(handle, n, y, 1, &norm));
        CHECK(norm > 0 && std::isfinite(norm));
        auto scale = make_hipComplex(1 / norm, 0);
        BLAS(hipblasCscal(handle, n, &scale, y, 1));
        std::swap(x, y);
    }
    apply();
    hipComplex lambda{};
    BLAS(hipblasCdotc(handle, n, x, 1, y, 1, &lambda));
    CHECK(std::abs(lambda.x - (powers[0] + floorPower)) < 2e-5 && std::abs(lambda.y) < 2e-5);
    auto shift = make_hipComplex(-lambda.x, -lambda.y);
    BLAS(hipblasCaxpy(handle, n, &shift, x, 1, y, 1));
    float residual{};
    BLAS(hipblasScnrm2(handle, n, y, 1, &residual));
    CHECK(residual < 2e-5);
    HIP(hipMemcpy(v.data(), x, bytes, hipMemcpyDeviceToHost));
    std::complex<double> overlap{};
    for (int i = 0; i < n; ++i)
        overlap += std::complex<double>(v[i].x, v[i].y) *
                   std::polar(1.0 / std::sqrt(n), -2 * std::acos(-1.) * bins[0] * i / n);
    CHECK(std::abs(std::abs(overlap) - 1) < 2e-6);
    std::printf("Power iteration recovered bin %d, eigenvalue %.7g, residual %.4g\n",
                bins[0], lambda.x, residual);
    HIP(hipFree(y));
    HIP(hipFree(x));
    HIP(hipFree(matrix));
    BLAS(hipblasDestroy(handle));
}
