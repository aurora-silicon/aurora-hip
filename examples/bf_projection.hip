// Project BF16 token embeddings through a dense layer, with FP32 bias and ReLU.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { if (auto err = (call)) { \
    std::fprintf(stderr, "%s failed with status %d\n", #call, int(err)); std::exit(1); \
} } while (false)

__global__ void activate(const float* values, const float* bias, __hip_bfloat16* out,
                         unsigned features, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = values[i] + bias[i % features];
        out[i] = __float2bfloat16(x > 0.0f ? x : 0.0f);
    }
}

template<class T> T* upload(const std::vector<T>& values) {
    T* device;
    CHECK(hipMalloc(&device, values.size() * sizeof(T)));
    CHECK(hipMemcpy(device, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice));
    return device;
}

int main() {
#ifndef __HIP_PLATFORM_AMD__
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!props.hasHalf) return 77;
#endif
    constexpr int tokens = 37, hidden = 67, features = 29, count = tokens * features;
    // Dyadic values make each partial sum exactly representable in FP32.
    std::vector<__hip_bfloat16> x(tokens * hidden), w(features * hidden), y(count);
    std::vector<float> bias(features);
    for (int i = 0; i < tokens * hidden; ++i)
        x[i] = __float2bfloat16(float((i * 71 + i / 5) % 211 - 105) / 128);
    for (int i = 0; i < features * hidden; ++i)
        w[i] = __float2bfloat16(float((i * 43 + i / 7) % 197 - 98) / 128);
    for (int i = 0; i < features; ++i) bias[i] = float(i - 14) / 64;

    auto dx = upload(x), dw = upload(w);
    auto db = upload(bias);
    __hip_bfloat16* dy;
    float* z;
    CHECK(hipMalloc(&dy, count * sizeof(*dy)));
    CHECK(hipMalloc(&z, count * sizeof(*z)));
    hipblasHandle_t handle;
    CHECK(hipblasCreate(&handle));
    float one = 1, zero = 0;
    CHECK(hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, features, tokens, hidden,
                        &one, dw, HIP_R_16BF, hidden, dx, HIP_R_16BF, hidden,
                        &zero, z, HIP_R_32F, features, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    activate<<<(count + 63) / 64, 64>>>(z, db, dy, features, count);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(y.data(), dy, count * sizeof(*dy), hipMemcpyDeviceToHost));
    CHECK(hipblasDestroy(handle));
    CHECK(hipFree(dx));
    CHECK(hipFree(dw));
    CHECK(hipFree(db));
    CHECK(hipFree(dy));
    CHECK(hipFree(z));

    for (int i = 0; i < count; ++i) {
        double sum = bias[i % features];
        for (int j = 0; j < hidden; ++j)
            sum += double(__bfloat162float(x[i / features * hidden + j])) *
                   __bfloat162float(w[i % features * hidden + j]);
        float expected = __bfloat162float(__float2bfloat16(float(std::max(sum, 0.))));
        if (__bfloat162float(y[i]) != expected) {
            std::fprintf(stderr, "BF16 mismatch at %d, got %g expected %g\n",
                         i, __bfloat162float(y[i]), expected);
            return 1;
        }
    }
    std::printf("BF16 projection matched all %d activations exactly\n", count);
}
