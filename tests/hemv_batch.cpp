// Compare two APIs against a dense CPU reconstruction. Poison the unstored
// half and the imaginary diagonal, and check the unused slots in every vector.
#define ROCM_MATHLIBS_API_USE_HIP_COMPLEX
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include <hipblas/hipblas.h>
#include <rocblas/rocblas.h>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)

using C = std::complex<double>;
using V = std::vector<hipComplex>;
static C unpack(hipComplex z) { return {z.x, z.y}; }
static hipComplex pack(C z) { return make_hipComplex(z.real(), z.imag()); }

int main() {
    constexpr int n = 17, batches = 7, ld = n + 2, sa = ld * n + 1, sx = 2 * n + 1, sy = 3 * n + 4;
    const auto alpha = pack({1, -2}), beta = pack({-1, 1});
    V a(batches * sa, pack({NAN, NAN})), x(batches * sx, pack({NAN, NAN}));
    V y(batches * sy, pack({5, -7}));
    for (int b = 0; b < batches; ++b) {
        for (int j = 0; j < n; ++j) {
            x[b * sx + 2 * j] = pack(C(b - j, j % 4));
            for (int i = 0; i <= j; ++i)
                a[b * sa + i + j * ld] = pack(C(b + j - i, i == j ? NAN : i + j));
        }
    }
    auto bytes = [](const V& v) { return v.size() * sizeof(hipComplex); };
    auto upload = [&](const V& v) {
        hipComplex* p{};
        CHECK(hipMalloc(&p, bytes(v)) == hipSuccess);
        CHECK(hipMemcpy(p, v.data(), bytes(v), hipMemcpyHostToDevice) == hipSuccess);
        return p;
    };
    auto da = upload(a), dx = upload(x), dy = upload(y);
    hipblasHandle_t h{};
    rocblas_handle r{};
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(rocblas_create_handle(&r) == rocblas_status_success);
    for (int pass = 0; pass < 2; ++pass) {
        const int stride = pass ? 0 : sa;
        if (!pass)
            CHECK(hipblasChemvStridedBatched(h, HIPBLAS_FILL_MODE_UPPER, n, &alpha,
                da, ld, stride, dx, -2, sx, &beta, dy, 3, sy, batches) == HIPBLAS_STATUS_SUCCESS);
        else
            CHECK(rocblas_chemv_strided_batched(r, rocblas_fill_upper, n, &alpha,
                da, ld, stride, dx, -2, sx, &beta, dy, 3, sy, batches) == rocblas_status_success);
        V actual(y.size());
        CHECK(hipMemcpy(actual.data(), dy, bytes(y), hipMemcpyDeviceToHost) == hipSuccess);
        for (int b = 0; b < batches; ++b) {
            for (int i = 0; i < n; ++i) {
                C sum{};
                for (int j = 0; j < n; ++j) {
                    C z((pass ? 0 : b) + std::abs(j - i), i == j ? 0 : i < j ? i + j : -i - j);
                    sum += z * unpack(x[b * sx + 2 * (n - 1 - j)]);
                }
                auto& target = y[b * sy + 3 * i];
                target = pack(unpack(alpha) * sum + unpack(beta) * unpack(target));
            }
        }
        for (size_t i = 0; i < y.size(); ++i) CHECK(unpack(actual[i]) == unpack(y[i]));
    }
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipblasChemvStridedBatched(h, HIPBLAS_FILL_MODE_UPPER, n, &alpha,
        da, ld, sa, dx, -2, sx, &beta, dy, 3, 1, batches) == HIPBLAS_STATUS_INVALID_VALUE);
#endif
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(rocblas_destroy_handle(r) == rocblas_status_success);
    for (auto p : {da, dx, dy}) CHECK(hipFree(p) == hipSuccess);
    std::puts("Hermitian strided batches and broadcast passed");
}
