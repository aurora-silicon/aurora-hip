// Positive-path cross-library probe for both native AMD and Aurora HIP.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <miopen/miopen.h>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main() {
    constexpr int n = 2 * 3 * 5 * 17;
    hipStream_t stream{};
    miopenHandle_t m{};
    hipblasHandle_t h{};
    miopenTensorDescriptor_t desc{};
    float* x{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    CHECK(miopenCreateWithStream(&m, stream) == miopenStatusSuccess);
    CHECK(hipblasCreate(&h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasSetStream(h, stream) == HIPBLAS_STATUS_SUCCESS);
    CHECK(miopenCreateTensorDescriptor(&desc) == miopenStatusSuccess);
    CHECK(miopenSet4dTensorDescriptor(desc, miopenFloat, 2, 3, 5, 17) == miopenStatusSuccess);
    CHECK(hipMalloc(&x, n * sizeof(float)) == hipSuccess);
    float fill = 2, scale = -3;
    CHECK(miopenSetTensor(m, desc, x, &fill) == miopenStatusSuccess);
    CHECK(miopenScaleTensor(m, desc, x, &scale) == miopenStatusSuccess);
    float patch[] = {5, -7, 7};
    CHECK(hipMemcpyAsync(x + 333, patch, sizeof(patch), hipMemcpyHostToDevice, stream) == hipSuccess);
    int hi{}, lo{};
    CHECK(hipblasIsamax(h, n, x, 1, &hi) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipblasIsamin(h, n, x, 1, &lo) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hi == 335 && lo == 334);
    float result[n];
    CHECK(hipMemcpy(result, x, sizeof(result), hipMemcpyDeviceToHost) == hipSuccess);
    for (int i = 0; i < n; ++i)
        CHECK(result[i] == (i >= 333 && i < 336 ? patch[i - 333] : -6.f));
    CHECK(hipFree(x) == hipSuccess);
    CHECK(miopenDestroyTensorDescriptor(desc) == miopenStatusSuccess);
    CHECK(miopenDestroy(m) == miopenStatusSuccess);
    CHECK(hipblasDestroy(h) == HIPBLAS_STATUS_SUCCESS);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("MIOpen fill and scale to hipBLAS extrema passed");
}
