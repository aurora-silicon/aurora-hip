// Use nonzero float2 subviews and compare the device operations against
// independent double-precision host complex arithmetic.
#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>
#include <cmath>
#include <complex>
#include <cstdio>

__global__ void complex_math(const hipFloatComplex* input, hipComplex* output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    hipComplex a = input[i];
    hipFloatComplex b = make_hipFloatComplex(1.5f, -0.75f);
    unsigned j = 8u * i;
    output[j] = make_hipComplex(hipCrealf(a), hipCimagf(a));
    output[j + 1u] = hipConjf(a);
    output[j + 2u] = hipCaddf(a, b);
    output[j + 3u] = hipCsubf(a, b);
    output[j + 4u] = hipCmulf(a, hipConjf(b));
    output[j + 5u] = make_hipFloatComplex(hipCabsf(a), hipCsqabsf(a));
    output[j + 6u] = hipCdivf(a, b);
    output[j + 7u] = hipCfmaf(a, b, hipConjf(a));
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    constexpr unsigned n = 131;
    hipFloatComplex *input{}, *output{};
    CHECK(hipMallocManaged(&input, (n + 2) * sizeof(*input)) == hipSuccess);
    CHECK(hipMallocManaged(&output, (8 * n + 2) * sizeof(*output)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        input[i + 1] = make_hipFloatComplex(float(int(i % 17) - 8) / 4.f,
                                           float(int(i % 13) - 6) / 8.f);
    output[0] = output[8 * n + 1] = make_hipFloatComplex(91.f, -37.f);
    complex_math<<<3, 64>>>(input + 1, output + 1, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        using C = std::complex<double>;
        C a(input[i + 1].x, input[i + 1].y), b(1.5, -0.75);
        C expected[] = {a, std::conj(a), a + b, a - b, a * std::conj(b),
                        C(std::abs(a), std::norm(a)), a / b, a * b + std::conj(a)};
        for (unsigned op = 0; op < 8; ++op) {
            auto got = output[1 + 8 * i + op];
            C value(got.x, got.y);
            if (!(std::abs(value - expected[op]) <= 2e-6 * (1 + std::abs(expected[op])))) {
                std::fprintf(stderr, "sample %u op %u got (%g,%g) expected (%g,%g)\n",
                             i, op, got.x, got.y, expected[op].real(), expected[op].imag());
                return 1;
            }
        }
    }
    CHECK(output[0].x == 91.f && output[0].y == -37.f);
    CHECK(output[8 * n + 1].x == 91.f && output[8 * n + 1].y == -37.f);
    CHECK(hipFree(input) == hipSuccess);
    CHECK(hipFree(output) == hipSuccess);
    std::puts("HIP FP32 complex arithmetic and subviews passed");
}
