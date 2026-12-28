// Tiny nonzero inputs catch cancellation in exp(x)-1 and log(1+x).
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <limits>

__global__ void special_math(const float* input, float* output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = input[i];
        float s, c;
        sincosf(x, &s, &c);
        output[5u * i] = s;
        output[5u * i + 1u] = c;
        output[5u * i + 2u] = expm1f(x);
        output[5u * i + 3u] = log1pf(x);
        output[5u * i + 4u] = copysignf(1.0f, x);
    }
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static bool matches(float got, float expected) {
    if (std::isnan(expected))
        return std::isnan(got);
    if (expected == 0.0f || std::isinf(expected))
        return got == expected && std::signbit(got) == std::signbit(expected);
    return std::fabs(got - expected) <= 4.0e-6f * std::fabs(expected);
}

int main() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    const float samples[] = {
        0.0f,
        -0.0f,
        1.0e-12f,
        -1.0e-12f,
        0x1p-24f,
        -0x1p-24f,
        1.0e-5f,
        -1.0e-5f,
        0.125f,
        -0.125f,
        0.5f,
        -0.5f,
        0x1.000002p-1f,
        -0x1.000002p-1f,
        1.0f,
        -1.0f,
        -0x1.fffffep-1f,
        -0x1.000002p0f,
        2.0f,
        -2.0f,
        4.0f,
        inf,
        -inf,
        std::numeric_limits<float>::quiet_NaN(),
    };
    constexpr unsigned n = sizeof(samples) / sizeof(samples[0]);
    float *input, *output;
    CHECK(hipMallocManaged(&input, sizeof(samples)) == hipSuccess);
    CHECK(hipMallocManaged(&output, 5 * sizeof(samples)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        input[i] = samples[i];
    special_math<<<1, 32>>>(input, output, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        double x = samples[i];
        float expected[] = {float(std::sin(x)), float(std::cos(x)), float(std::expm1(x)),
                            float(std::log1p(x)), float(std::copysign(1.0, x))};
        for (unsigned j = 0; j < 5; ++j) {
            float got = output[5 * i + j];
#ifdef __HIP_PLATFORM_AMD__
            // Native gfx1151 returns positive zero here even with -fsigned-zeros.
            // Keep the stricter sign check on the Aurora implementation.
            if (j == 2 && x == 0 && std::signbit(x) && got == 0 && !std::signbit(got)) {
                std::puts("Native AMD expm1f(-0) returned +0");
                continue;
            }
#endif
            if (!matches(got, expected[j])) {
                std::fprintf(stderr, "x=%a op=%u got=%a expected=%a\n", x, j, got, expected[j]);
                return 1;
            }
        }
    }
    CHECK(hipFree(input) == hipSuccess);
    CHECK(hipFree(output) == hipSuccess);
    std::puts("FP32 sine, cosine, sign copy, expm1 and log1p passed");
}
