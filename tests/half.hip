// Bind odd half-element starts around a float buffer and use the results from
// both a native FP16 expression and an FP32-only buffer with FP16 temporaries.
#include <cstdio>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

__global__ void combine_half(const __half* input, unsigned n, float* widened, half* packed,
                             float scale) {
    unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        half bias = __float2half(widened[i]);
        __half value = (input[i] + bias) * half(scale);
        packed[i] = value;
        widened[i] = __half2float(value);
    }
}

__device__ inline float round_trip(float value) { return __half2float(__float2half_rn(value)); }

__global__ void round_store(const float* data, half* packed, unsigned n) {
    unsigned i = threadIdx.x;
    if (i < n)
        packed[i] = __float2half_rn(data[i]);
}

__global__ void round_values(float* data, unsigned n) {
    unsigned i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n)
        data[i] = round_trip(data[i]);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    if (!props.hasHalf) {
        std::puts("Skipping FP16 because the device lacks half support");
        return 77;
    }

    constexpr unsigned n = 133;
    half input[n + 2], packed[n + 4];
    float host[n + 2];
    for (auto& v : packed)
        v = half(-42.0f);
    for (unsigned i = 0; i < n + 2; ++i) {
        input[i] = half((float(i) - 64.0f) * 0.125f);
        host[i] = float(i % 7) * 0.0625f;
    }
    half *x, *y;
    float* z;
    CHECK(hipMalloc(&x, sizeof(input)) == hipSuccess);
    CHECK(hipMalloc(&y, sizeof(packed)) == hipSuccess);
    CHECK(hipMalloc(&z, sizeof(host)) == hipSuccess);
    CHECK(hipMemcpy(x, input, sizeof(input), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(y, packed, sizeof(packed), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(z, host, sizeof(host), hipMemcpyHostToDevice) == hipSuccess);

    auto* bad = reinterpret_cast<half*>(reinterpret_cast<char*>(x) + 1);
    CHECK(hipLaunchKernelGGL(combine_half, 1, 1, 0, nullptr, bad, 1, z, y, 1.0f) ==
          hipErrorInvalidValue);
    CHECK(hipGetLastError() == hipErrorInvalidValue);
    combine_half<<<3, 64>>>(x + 1, n, z + 1, y + 3, 1.5f);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(packed, y, sizeof(packed), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(host, z, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(host[0] == 0.0f && host[n + 1] == float((n + 1) % 7) * 0.0625f);
    CHECK(packed[0] == -42 && packed[1] == -42 && packed[2] == -42 && packed[n + 3] == -42);
    for (unsigned i = 0; i < n; ++i) {
        float reference = (float(input[i + 1]) + float((i + 1) % 7) * 0.0625f) * 1.5f;
        CHECK(float(packed[i + 3]) == reference && host[i + 1] == reference);
    }

    // Include both directions, even and odd ties, signed zeros, subnormals,
    // the transition to normal values and the rounding threshold for infinity.
    const float samples[] = {
        1.0001f,        1.0009f,        -3.0002f,        -3.0019f,        0.25f,      65504.0f,
        1.00048828125f, 1.00146484375f, -1.00048828125f, -1.00146484375f, 0.0f,       -0.0f,
        0x1p-25f,       -0x1p-25f,      0x1.000002p-25f, 0x1p-24f,        0x1.8p-24f, 0x1.ffcp-15f,
        0x1p-14f,       65519.0f,       65520.0f,        -65520.0f,
    };
    constexpr unsigned count = sizeof(samples) / sizeof(float);
    CHECK(hipMemcpy(z, samples, sizeof(samples), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipLaunchKernelGGL(round_store, 1, 32, 0, nullptr, z, y, count) == hipSuccess);
    CHECK(hipMemcpy(packed, y, count * sizeof(half), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipLaunchKernelGGL(round_values, 1, 32, 0, nullptr, z, count) == hipSuccess);
    CHECK(hipMemcpy(host, z, sizeof(samples), hipMemcpyDeviceToHost) == hipSuccess);
    for (unsigned i = 0; i < count; ++i) {
        const volatile half rounded = half(samples[i]);
        const float expected = float(rounded);
        const float stored = float(packed[i]);
        if (std::memcmp(&host[i], &expected, sizeof(float)) != 0 ||
            std::memcmp(&stored, &expected, sizeof(float)) != 0) {
            std::fprintf(stderr, "input[%u]=%a GPU temp=%a stored=%a CPU=%a\n", i, samples[i],
                         host[i], stored, expected);
            return 1;
        }
    }
    CHECK(hipFree(z) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    std::puts("FP16 subviews, arithmetic and narrowing passed");
}
