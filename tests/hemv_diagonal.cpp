// Optional differential probe for the ignored imaginary part of a Hermitian
// diagonal. Build with either HIP toolchain and link hipBLAS.
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)

int main() {
    constexpr int limit = 257;
    constexpr size_t bytes = limit * sizeof(hipComplex);
    hipComplex *a{}, *x{}, *y{};
    CHECK(hipMalloc(&a, bytes * limit) == hipSuccess);
    CHECK(hipMalloc(&x, bytes) == hipSuccess);
    CHECK(hipMalloc(&y, bytes) == hipSuccess);
    hipblasHandle_t handle{};
    CHECK(hipblasCreate(&handle) == HIPBLAS_STATUS_SUCCESS);
    const auto one = make_hipComplex(1, 0), zero = make_hipComplex(0, 0);
    std::vector<hipComplex> v(limit, make_hipComplex(2, -3)), out(limit);
    CHECK(hipMemcpy(x, v.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
    int failures = 0;
    for (bool poison : {false, true}) {
        std::vector<hipComplex> identity(limit * limit, zero);
        for (int i = 0; i < limit; ++i)
            identity[i * (limit + 1)] = make_hipComplex(1, poison ? NAN : 57.f);
        CHECK(hipMemcpy(a, identity.data(), bytes * limit, hipMemcpyHostToDevice) == hipSuccess);
        for (auto fill : {HIPBLAS_FILL_MODE_LOWER, HIPBLAS_FILL_MODE_UPPER}) {
            int failed = 0;
            for (int n = 1; n <= limit; ++n) {
                CHECK(hipMemset(y, 0, bytes) == hipSuccess);
                CHECK(hipblasChemv(handle, fill, n, &one, a, limit, x, 1, &zero, y, 1)
                      == HIPBLAS_STATUS_SUCCESS);
                CHECK(hipMemcpy(out.data(), y, bytes, hipMemcpyDeviceToHost) == hipSuccess);
                for (int i = 0; i < limit; ++i) {
                    auto expected = i < n ? v[i] : zero;
                    if (out[i].x != expected.x || out[i].y != expected.y) {
                        ++failed;
                        break;
                    }
                }
            }
            std::printf("%s %s diagonal: %d of %d sizes failed\n",
                        fill == HIPBLAS_FILL_MODE_LOWER ? "lower" : "upper",
                        poison ? "NaN" : "finite", failed, limit);
            failures += failed;
        }
    }
    CHECK(hipblasDestroy(handle) == HIPBLAS_STATUS_SUCCESS);
    for (auto p : {a, x, y}) CHECK(hipFree(p) == hipSuccess);
    return failures ? 1 : 0;
}
