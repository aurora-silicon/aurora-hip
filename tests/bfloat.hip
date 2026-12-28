// BF16 has a two-byte stride. Check both conversion directions on odd subviews.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

__global__ void compress(const float* input, __hip_bfloat16* output, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        output[i] = __float2bfloat16(input[i]);
}

__global__ void expand(const __hip_bfloat16* input, float* output, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        __hip_bfloat16 item = input[i];
        output[i] = __bfloat162float(item);
    }
}

__global__ void scale_bf(__hip_bfloat16* values, float gain, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = __hip_bfloat16(float(values[i]) * gain);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
#ifndef __HIP_PLATFORM_AMD__
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    if (!props.hasHalf)
        return 77;
#endif
    static_assert(sizeof(__hip_bfloat16) == 2);
    // Signed zeros, ties with even and odd retained bits, adjacent values,
    // signed infinities, and rounding the maximum finite float to infinity.
    const std::uint32_t inputs[] = {0,          0x80000000, 0x3f808000, 0x3f818000,
                                    0xbf808000, 0xbf818000, 0x3f807fff, 0x3f808001,
                                    0x7f800000, 0xff800000, 0x7f7fffff};
    const std::uint16_t expected[] = {0,      0x8000, 0x3f80, 0x3f82, 0xbf80, 0xbf82,
                                      0x3f80, 0x3f81, 0x7f80, 0xff80, 0x7f80};
    constexpr unsigned n = sizeof(inputs) / sizeof(inputs[0]);
    float* floats;
    __hip_bfloat16* packed;
    std::uint16_t bits[n + 2] = {};
    std::uint32_t widened[n];
    CHECK(hipMalloc(&floats, sizeof(inputs)) == hipSuccess);
    CHECK(hipMalloc(&packed, sizeof(bits)) == hipSuccess);
    CHECK(hipMemset(packed, 0x55, sizeof(bits)) == hipSuccess);
    CHECK(hipMemcpy(floats, inputs, sizeof(inputs), hipMemcpyHostToDevice) == hipSuccess);
    compress<<<2, 8>>>(floats, packed + 1, n);
    CHECK(hipGetLastError() == hipSuccess);
    expand<<<2, 8>>>(packed + 1, floats, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(bits, packed, sizeof(bits), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(widened, floats, sizeof(widened), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(bits[0] == 0x5555 && bits[n + 1] == 0x5555);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(bits[i + 1] == expected[i]);
        CHECK(widened[i] == (std::uint32_t(expected[i]) << 16));
        float value;
        std::memcpy(&value, inputs + i, sizeof(value));
        float host = __bfloat162float(__float2bfloat16(value));
        CHECK(std::memcmp(&host, widened + i, sizeof(host)) == 0);
    }
    scale_bf<<<1, 8>>>(packed + 1, 2.0f, 8);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(bits, packed, sizeof(bits), hipMemcpyDeviceToHost) == hipSuccess);
    for (unsigned i = 2; i < 8; ++i)
        CHECK(bits[i + 1] == expected[i] + 0x80);
    CHECK(hipFree(floats) == hipSuccess);
    CHECK(hipFree(packed) == hipSuccess);
    std::puts("Bfloat16 narrowing, widening, subviews and FP32 scaling passed");
}
