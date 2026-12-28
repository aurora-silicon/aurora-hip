// Exercise the HIP fast FP32 spellings independently of compiler fast-math flags.
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <limits>

__global__ void fast_math(const float* input, float* output, unsigned n, unsigned finite_count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float x = input[i];
    unsigned base = 13u * i;
    output[base] = __saturatef(x);
    if (i >= finite_count)
        return;
    float positive = 1.5f + x;
    float s, c;
    __sincosf(x, &s, &c);
    output[base + 1u] = __expf(x);
    output[base + 2u] = __exp10f(x);
    output[base + 3u] = __logf(positive);
    output[base + 4u] = __log2f(positive);
    output[base + 5u] = __log10f(positive);
    output[base + 6u] = __fdividef(x, positive);
    output[base + 7u] = __powf(positive, 1.75f);
    output[base + 8u] = __sinf(x);
    output[base + 9u] = __cosf(x);
    output[base + 10u] = __tanf(x);
    output[base + 11u] = s;
    output[base + 12u] = c;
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
    const float samples[] = {
        -1.25f, -1.0f, -0.75f, -0.375f, -0.0625f, -1.e-5f, -0.0f, 0.0f,
        1.e-5f, 0.0625f, 0.375f, 0.75f, 1.0f, 1.25f,
        -inf, inf, std::numeric_limits<float>::quiet_NaN(),
    };
    constexpr unsigned n = sizeof(samples) / sizeof(samples[0]);
    constexpr unsigned finite_count = n - 3;
    float *input, *output;
    CHECK(hipMallocManaged(&input, sizeof(samples)) == hipSuccess);
    CHECK(hipMallocManaged(&output, 13 * sizeof(samples)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        input[i] = samples[i];
    fast_math<<<1, 32>>>(input, output, n, finite_count);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        double x = samples[i];
        float clipped = x < 0 ? 0.0f : (x > 1 ? 1.0f : samples[i]);
        float got = output[13 * i];
        if (std::isnan(clipped) ? !std::isnan(got)
                               : got != clipped || std::signbit(got) != std::signbit(clipped)) {
            std::fprintf(stderr, "__saturatef(%a) got %a expected %a\n", x, got, clipped);
            return 1;
        }
        if (i >= finite_count)
            continue;
        double p = 1.5f + samples[i];
        const double expected[] = {
            std::exp(x), std::pow(10.0, x), std::log(p), std::log2(p), std::log10(p),
            x / p, std::pow(p, 1.75), std::sin(x), std::cos(x), std::tan(x), std::sin(x), std::cos(x),
        };
        for (unsigned j = 0; j < 12; ++j) {
            double actual = output[13 * i + 1 + j];
            double tolerance = 2.e-5 * (1.0 + std::fabs(expected[j]));
            if (!(std::fabs(actual - expected[j]) <= tolerance)) {
                std::fprintf(stderr, "x=%a slot=%u got %a expected %a\n", x, j + 1, actual, expected[j]);
                return 1;
            }
        }
    }
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Fast FP32 builtins and saturation boundaries passed");
}
