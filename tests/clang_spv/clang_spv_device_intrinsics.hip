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

__global__ void simd_cmpeq4(const unsigned* a, const unsigned* b, unsigned* out) {
    unsigned i = threadIdx.x;
    out[i] = __vcmpeq4(a[i], b[i]);
}

// Regression: Mesa NIR's (~f2f64 (f2f32 a)) rule must not fold away explicit
// double -> float -> double narrowing.
__global__ void double_narrow_roundtrip(const double* in, double* out) {
    float narrowed = float(in[0]);
    out[0] = double(narrowed);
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
    unsigned *va, *vb, *vc;
    OK(hipMallocManaged(&va, 8 * sizeof(unsigned)));
    OK(hipMallocManaged(&vb, 8 * sizeof(unsigned)));
    OK(hipMallocManaged(&vc, 8 * sizeof(unsigned)));
    const unsigned ta[8] = {
        0x00000000u, 0xffffffffu, 0x01020304u, 0x807f00ffu,
        0x1e201e41u, 0x7f80fe01u, 0x12345678u, 0x80808080u,
    };
    const unsigned tb[8] = {
        0x00000000u, 0x00000000u, 0x01ff0300u, 0x007f80ffu,
        0x1e1e1e1eu, 0x7f7ffe02u, 0x92345678u, 0x00800080u,
    };
    const unsigned expected[8] = {
        0xffffffffu, 0x00000000u, 0xff00ff00u, 0x00ff00ffu,
        0xff00ff00u, 0xff00ff00u, 0x00ffffffu, 0x00ff00ffu,
    };
    for (int i = 0; i < 8; ++i) { va[i] = ta[i]; vb[i] = tb[i]; }
    simd_cmpeq4<<<1, 8>>>(va, vb, vc);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    for (int i = 0; i < 8; ++i) {
        if (vc[i] != expected[i]) {
            std::fprintf(stderr, "__vcmpeq4 mismatch at %d: got 0x%08x want 0x%08x\n", i, vc[i], expected[i]);
            return 3;
        }
    }
    OK(hipFree(vc));
    OK(hipFree(vb));
    OK(hipFree(va));
    double *din, *dout;
    OK(hipMallocManaged(&din, sizeof(double)));
    OK(hipMallocManaged(&dout, sizeof(double)));
    *din = 0x1.0020000000001p0;
    *dout = 0.0;
    double_narrow_roundtrip<<<1, 1>>>(din, dout);
    OK(hipGetLastError());
    OK(hipDeviceSynchronize());
    if (*dout != 0x1.002p0) {
        std::fprintf(stderr, "double->float->double folded: got %.17g want %.17g\n", *dout, 0x1.002p0);
        return 4;
    }
    OK(hipFree(dout));
    OK(hipFree(din));
    OK(hipFree(sum));
    OK(hipFree(bits));
    OK(hipFree(halves));
    OK(hipFree(out));
    OK(hipFree(input));
    std::puts("Device conversions, shuffle and atomic updates passed");
}
