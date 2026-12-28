// Standalone CUDA source compiled via hipcc -lcufft.
#include <cmath>
#include <cstdio>
#include <cufft.h>

int main() {
    constexpr int rows = 4, cols = 8;
    cufftComplex host[rows * cols]{};
    host[cols] = {1.0f, 0.0f};
    cufftComplex* data{};
    cudaStream_t stream{};
    cufftHandle plan{};
    if (cudaStreamCreate(&stream) != cudaSuccess ||
        cudaMalloc(&data, sizeof(host)) != cudaSuccess ||
        cudaMemcpy(data, host, sizeof(host), cudaMemcpyHostToDevice) != cudaSuccess ||
        cufftPlan2d(&plan, rows, cols, CUFFT_C2C) != CUFFT_SUCCESS ||
        cufftSetStream(plan, stream) != CUFFT_SUCCESS ||
        cufftExecC2C(plan, data, data, CUFFT_FORWARD) != CUFFT_SUCCESS ||
        cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(host, data, sizeof(host), cudaMemcpyDeviceToHost) != cudaSuccess)
        return 1;
    const cufftComplex phases[] = {{1, 0}, {0, -1}, {-1, 0}, {0, 1}};
    for (int i = 0; i < rows * cols; ++i) {
        const auto expected = phases[i / cols];
        if (!(std::hypot(host[i].x - expected.x, host[i].y - expected.y) < 1e-5f))
            return 2;
    }
    if (cufftExecC2C(plan, data, data, CUFFT_INVERSE) != CUFFT_SUCCESS ||
        cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(host, data, sizeof(host), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cufftDestroy(plan) != CUFFT_SUCCESS || cudaFree(data) != cudaSuccess ||
        cudaStreamDestroy(stream) != cudaSuccess)
        return 3;
    for (int i = 0; i < rows * cols; ++i) {
        const float expected = i == cols ? float(rows * cols) : 0.0f;
        if (!(std::hypot(host[i].x - expected, host[i].y) < 1e-4f))
            return 4;
    }
    std::puts("cuFFT 2D forward and inverse passed");
}
