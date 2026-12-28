// Compare classification and each rounding mode with the default host FP environment.
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <limits>

__global__ void classify_round(const float* input, int* flags, float* output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = input[i];
        flags[i] = int(isnan(x)) + 2 * int(isinf(x)) + 4 * int(isfinite(x));
        output[3u * i] = truncf(x);
        output[3u * i + 1u] = roundf(x);
        output[3u * i + 2u] = nearbyintf(x);
    }
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const float samples[] = {
        0.0f,
        -0.0f,
        0.25f,
        -0.25f,
        0.5f,
        -0.5f,
        1.5f,
        -1.5f,
        2.5f,
        -2.5f,
        0x1.fffffep-2f,
        -0x1.fffffep-2f,
        0x1.000002p-1f,
        -0x1.000002p-1f,
        8388606.5f,
        -8388607.5f,
        8388608.0f,
        -8388608.0f,
        std::numeric_limits<float>::max(),
        inf,
        -inf,
        nan,
        -nan,
    };
    constexpr unsigned n = sizeof(samples) / sizeof(samples[0]);
    float *input, *output;
    int* flags;
    CHECK(hipMallocManaged(&input, sizeof(samples)) == hipSuccess);
    CHECK(hipMallocManaged(&output, 3 * sizeof(samples)) == hipSuccess);
    CHECK(hipMallocManaged(&flags, n * sizeof(int)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        input[i] = samples[i];
    classify_round<<<1, 32>>>(input, flags, output, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        float x = samples[i];
        CHECK(flags[i] == (std::isnan(x) ? 1 : std::isinf(x) ? 2 : 4));
        float expected[] = {std::trunc(x), std::round(x), std::nearbyint(x)};
        for (unsigned j = 0; j < 3; ++j) {
            float got = output[3 * i + j];
            if (std::isnan(expected[j])
                    ? std::isnan(got)
                    : got == expected[j] && std::signbit(got) == std::signbit(expected[j]))
                continue;
            std::fprintf(stderr, "x=%a op=%u got=%a expected=%a\n", x, j, got, expected[j]);
            return 1;
        }
    }
    CHECK(hipFree(flags) == hipSuccess);
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Floating-point classes, signed zeros and rounding modes passed");
}
