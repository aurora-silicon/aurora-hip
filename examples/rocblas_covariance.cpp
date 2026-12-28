// Batched sample covariance from centered data in column-major layout.
#include "device_buffer.hpp"
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>

int main() {
    constexpr int samples = 257, dimensions = 13, batches = 5;
    constexpr int stride = dimensions * samples, square = dimensions * dimensions;
    std::vector<float> data(stride * batches), matrices(square * batches), ones(samples, 1);
    for (int i = 0; i < int(data.size()); ++i)
        data[i] = std::sin(i * .034) + std::cos(i * .079) + float((i / samples) % 7);
    Buffer<float> x(data), gram(matrices.size()), unit(ones), means(dimensions);
    rocblas_handle handle{};
    CHECK(rocblas_create_handle(&handle));
    const float average = 1.f / samples, zero = 0, subtract = -1, scale = 1.f / (samples - 1);
    const auto t = rocblas_operation_transpose, n = rocblas_operation_none;
    for (int i = 0; i < batches; ++i) {
        float* matrix = x.ptr + i * stride;
        CHECK(rocblas_sgemv(handle, t, samples, dimensions, &average, matrix, samples,
                            unit.ptr, 1, &zero, means.ptr, 1));
        CHECK(rocblas_sger(handle, samples, dimensions, &subtract, unit.ptr, 1, means.ptr, 1,
                           matrix, samples));
    }
    CHECK(rocblas_sgemm_strided_batched(handle, t, n, dimensions, dimensions, samples, &scale,
        x.ptr, samples, stride, x.ptr, samples, stride, &zero, gram.ptr, dimensions, square, batches));
    CHECK(hipMemcpy(matrices.data(), gram.ptr, matrices.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(rocblas_destroy_handle(handle));
    double worst = 0;
    for (int batch = 0; batch < batches; ++batch) {
        for (int j = 0; j < dimensions; ++j)
            for (int i = 0; i < dimensions; ++i) {
                double sx = 0, sy = 0, xy = 0;
                for (int k = 0; k < samples; ++k) {
                    double a = data[batch * stride + i * samples + k];
                    double b = data[batch * stride + j * samples + k];
                    sx += a;
                    sy += b;
                    xy += a * b;
                }
                double expected = (xy - sx * sy / samples) / (samples - 1);
                double got = matrices[batch * square + j * dimensions + i];
                if (!std::isfinite(got)) return 1;
                worst = std::max(worst, std::abs(got - expected));
            }
    }
    std::printf("rocBLAS covariance, %d batches, max absolute error %.3g\n", batches, worst);
    return worst > 3e-6;
}
