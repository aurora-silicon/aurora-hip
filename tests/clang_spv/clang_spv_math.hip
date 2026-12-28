// Keep the inputs opaque to the device compiler so all intrinsics are lowered.
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void evaluate(const float* in, float* out, const unsigned* bits, unsigned* words) {
    unsigned i = threadIdx.x;
    float x = in[i];
    float* y = out + 14 * i;
    y[0] = fmaf(x, x, -1.0f);
    y[1] = expf(x);
    y[2] = logf(x);
    y[3] = sqrtf(x);
    y[4] = rsqrtf(x);
    y[5] = sinf(x);
    y[6] = cosf(x);
    y[7] = fmaxf(x, 1.0f);
    y[8] = fminf(x, 1.0f);
    y[9] = fabsf(x - 1.0f);
    y[10] = floorf(x - 1.0f);
    y[11] = ceilf(x - 1.0f);
    y[12] = truncf(x - 1.0f);
    y[13] = roundf(x - 1.0f);
    unsigned word = bits[i];
    words[3 * i] = __clz(word);
    words[3 * i + 1] = __popc(word);
    words[3 * i + 2] = __brev(word);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr float inputs[] = {0.125f, 0.5f, 1.0f, 1.5f, 2.5f, 3.75f};
    constexpr unsigned bits[] = {0, 1, 0x80000000, 0xffffffff, 0x01234567, 0xaaaa0000};
    constexpr unsigned n = sizeof(inputs) / sizeof(float);
    float *in, *out;
    unsigned *src, *words;
    CHECK(hipMallocManaged(&in, sizeof(inputs)) == hipSuccess);
    CHECK(hipMallocManaged(&out, 14 * sizeof(inputs)) == hipSuccess);
    CHECK(hipMallocManaged(&src, sizeof(bits)) == hipSuccess);
    CHECK(hipMallocManaged(&words, 3 * sizeof(bits)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        in[i] = inputs[i];
        src[i] = bits[i];
    }
    evaluate<<<1, n>>>(in, out, src, words);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        double x = inputs[i], z = x - 1;
        double expected[] = {std::fma(x, x, -1.0), std::exp(x),  std::log(x),   std::sqrt(x),
                             1 / std::sqrt(x),     std::sin(x),  std::cos(x),   std::fmax(x, 1.0),
                             std::fmin(x, 1.0),    std::abs(z),  std::floor(z), std::ceil(z),
                             std::trunc(z),        std::round(z)};
        for (unsigned j = 0; j < 14; ++j)
            CHECK(std::abs(out[14 * i + j] - expected[j]) <= 2e-6 * (1 + std::abs(expected[j])));
        unsigned reverse = 0;
        for (unsigned j = 0; j < 32; ++j)
            reverse |= ((bits[i] >> j) & 1) << (31 - j);
        CHECK(words[3 * i] == unsigned(bits[i] ? __builtin_clz(bits[i]) : 32));
        CHECK(words[3 * i + 1] == unsigned(__builtin_popcount(bits[i])));
        CHECK(words[3 * i + 2] == reverse);
    }
    CHECK(hipFree(in) == hipSuccess);
    CHECK(hipFree(out) == hipSuccess);
    CHECK(hipFree(src) == hipSuccess);
    CHECK(hipFree(words) == hipSuccess);
    std::puts("FP32 math and integer bit intrinsics passed");
}
