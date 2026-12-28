// Four-byte half pairs and eight-byte float pairs use distinct subview strides.
#include <cstdio>
#include <cmath>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

__global__ void packed_math(const __half2* input, half2* output, float2* widened, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        half2 a = input[i];
        half2 bias = __floats2half2_rn(0.25f, -0.5f);
        __half2 y = __hfma2(a, __float2half2_rn(2.0f), bias);
        half2 swapped = __halves2half2(__high2half(a), __low2half(a));
        half2 delta = __hmul2(swapped, __half2half2(__float2half(0.5f)));
        output[i] = __hadd2(y, delta);
        widened[i] = __half22float2(__hsub2(y, delta));
    }
}

__global__ void dot_pairs(const half2* input, float2* output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    half2 weight = __floats2half2_rn(0.25f, -0.5f);
    output[i] = make_float2(amd_mixed_dot(input[i], weight, 0.125f, false),
                            amd_mixed_dot(input[i], weight, 0.125f, true));
}

__global__ void round_pairs(float2* values) {
    unsigned i = threadIdx.x;
    half2 pair = __float22half2_rn(values[i]);
    values[i] = make_float2(__low2float(pair), __high2float(pair));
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
    static_assert(sizeof(half2) == 4 && alignof(half2) == 4);
    constexpr unsigned n = 131;
    half2 input[n + 2], output[n + 2];
    float2 widened[n + 2];
    for (unsigned i = 0; i < n + 2; ++i) {
        input[i] = __floats2half2_rn(float(i) - 64.0f, float(i % 13) - 5.0f);
        output[i] = __float2half2_rn(-999.0f);
        widened[i] = make_float2(-999.0f, -999.0f);
    }
    half2 *x, *y;
    float2* z;
    CHECK(hipMalloc(&x, sizeof(input)) == hipSuccess);
    CHECK(hipMalloc(&y, sizeof(output)) == hipSuccess);
    CHECK(hipMalloc(&z, sizeof(widened)) == hipSuccess);
    CHECK(hipMemcpy(x, input, sizeof(input), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(y, output, sizeof(output), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(z, widened, sizeof(widened), hipMemcpyHostToDevice) == hipSuccess);
    packed_math<<<3, 64>>>(x + 1, y + 1, z + 1, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(output, y, sizeof(output), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(widened, z, sizeof(widened), hipMemcpyDeviceToHost) == hipSuccess);
    for (unsigned i = 0; i < n + 2; ++i) {
        float2 result = __half22float2(output[i]);
        if (i == 0 || i == n + 1) {
            CHECK(result.x == -999.0f && result.y == -999.0f);
            CHECK(widened[i].x == -999.0f && widened[i].y == -999.0f);
            continue;
        }
        float a = float(i) - 64.0f, b = float(i % 13) - 5.0f;
        CHECK(result.x == 2.0f * a + 0.25f + 0.5f * b);
        CHECK(result.y == 2.0f * b - 0.5f + 0.5f * a);
        CHECK(widened[i].x == 2.0f * a + 0.25f - 0.5f * b);
        CHECK(widened[i].y == 2.0f * b - 0.5f - 0.5f * a);
    }
    dot_pairs<<<3, 64>>>(x + 1, z + 1, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(widened, z, sizeof(widened), hipMemcpyDeviceToHost) == hipSuccess);
    for (unsigned i = 1; i <= n; ++i) {
        float value = .25f * (float(i) - 64.f) - .5f * (float(i % 13) - 5.f) + .125f;
        // Native gfx1151 preserves out-of-unit-range finite results for
        // both flag values, with small rounding differences in fdot2.
        CHECK(std::abs(widened[i].x - value) < 4.e-6f);
        CHECK(std::abs(widened[i].y - value) < 4.e-6f);
    }
    widened[0] = make_float2(1.00048828125f, -1.00146484375f);
    CHECK(hipMemcpy(z, widened, sizeof(float2), hipMemcpyHostToDevice) == hipSuccess);
    round_pairs<<<1, 1>>>(z);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(widened, z, sizeof(float2), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(widened[0].x == 1.0f && widened[0].y == -1.001953125f);
    CHECK(hipFree(x) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(z) == hipSuccess);
    std::puts("Packed half arithmetic, subviews and ties-to-even conversions passed");
}
