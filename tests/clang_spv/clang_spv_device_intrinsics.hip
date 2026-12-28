// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <cassert>
#include <cmath>
#include <cstdio>

__global__ void conversions(float* input, float* out) {
    int i = threadIdx.x;
    float x = input[i];
    assert(x >= 0);
    half2 a = __floats2half2_rn(x, x + 1);
    half2 b = __shfl_xor_sync(0xffffffffu, a, 1, 32);
    auto bf = __floats2bfloat162_rn(__low2float(b), __high2float(b));
    float2 v = __bfloat1622float2(__hfma2(bf, bf, bf));
    auto small = __hip_fp8_e4m3(x);
    out[4*i] = v.x;
    out[4*i+1] = v.y;
    out[4*i+2] = float(small);
    out[4*i+3] = std::abs(i - 16) + std::pow(x, 2) + __uint_as_float(__float_as_uint(x));
}

__global__ void counters(half* halves, unsigned* bits, double* sum) {
    unsigned i = threadIdx.x;
    atomicAdd_block(halves + (i & 1), half(0.5f));
    atomicOr_system(bits, 1u << i);
    unsafeAtomicAdd(sum, 0.25);
}

#define OK(call) do { if (auto rc = (call)) { std::fprintf(stderr, "%d: %d\n", __LINE__, int(rc)); return 1; } } while (0)
int main() {
    float *input, *out;
    half* halves;
    unsigned* bits;
    double* sum;
    OK(hipMallocManaged(&input, 32 * sizeof(float)));
    OK(hipMallocManaged(&out, 128 * sizeof(float)));
    OK(hipMallocManaged(&halves, 2 * sizeof(half)));
    OK(hipMallocManaged(&bits, sizeof(unsigned)));
    OK(hipMallocManaged(&sum, sizeof(double)));
    for (int i = 0; i < 32; ++i) input[i] = float(i & 7);
    halves[0] = 1;
    halves[1] = 2;
    *bits = 0;
    *sum = 1;
    conversions<<<1, 32>>>(input, out);
    OK(hipGetLastError());
    counters<<<1, 32>>>(halves, bits, sum);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 32; ++i) {
        float x = input[i], y = input[i ^ 1];
        if (out[4*i] != y*(y+1) || out[4*i+1] != (y+1)*(y+2) || out[4*i+2] != x ||
            std::abs(out[4*i+3] - (std::abs(i-16) + x*x + x)) > 1e-4f) {
            std::fprintf(stderr, "conversion mismatch at lane %d\n", i);
            return 1;
        }
    }
    if (halves[0] != 9 || halves[1] != 10 || *bits != 0xffffffffu || *sum != 9) return 2;
    OK(hipFree(sum));
    OK(hipFree(bits));
    OK(hipFree(halves));
    OK(hipFree(out));
    OK(hipFree(input));
    std::puts("Device conversions, shuffle and atomic updates passed");
}
