// SPDX-License-Identifier: MIT
// AURORA_HIP_WMMA=1 tools/hipcc --clang-spv -O3 tests/clang_spv/clang_spv_wmma.cu -o wmma
// AURORA_HIP_WMMA=1 ./wmma
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>

using H = _Float16 __attribute__((ext_vector_type(16)));
using B = short __attribute__((ext_vector_type(16)));
using I = int __attribute__((ext_vector_type(4)));
using F = float __attribute__((ext_vector_type(8)));
using J = int __attribute__((ext_vector_type(8)));

enum Mode { F32, F16, BF16, S8, U8S8 };
constexpr int waves = 4, blocks = 3, count = waves * blocks * 256;

template<Mode mode>
__global__ void multiply(const int* a, const int* b, const int* c, int* out) {
    int lane = threadIdx.x, col = lane % 16;
    int tile = (blockIdx.x * waves + threadIdx.y) * 256;
    a += tile;
    b += tile;
    c += tile;
    out += tile;
    H ha{}, hb{}, hc{};
    B ba{}, bb{};
    I ia{}, ib{};
    F fc{};
    J ic{};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        int x = a[col * 16 + k], y = b[k * 16 + col];
        if constexpr (mode == BF16) {
            ba[k] = short(__builtin_bit_cast(unsigned, float(x)) >> 16);
            bb[k] = short(__builtin_bit_cast(unsigned, float(y)) >> 16);
        } else if constexpr (mode == S8 || mode == U8S8) {
            ia[k/4] |= (unsigned(x) & 255u) << (8 * (k%4));
            ib[k/4] |= (unsigned(y) & 255u) << (8 * (k%4));
        } else {
            ha[k] = x;
            hb[k] = y;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int v = c[(2*i + lane/16) * 16 + col];
        fc[i] = v;
        hc[2*i] = v;
        hc[2*i+1] = -v;
        ic[i] = v;
    }
    if constexpr (mode == F32)
        fc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ha, hb, fc);
    if constexpr (mode == F16) {
        hc = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(ha, hb, hc, false);
        hc = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(ha, hb, hc, true);
    }
    if constexpr (mode == BF16)
        fc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ba, bb, fc);
    if constexpr (mode == S8 || mode == U8S8)
        ic = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(mode == S8, ia, true, ib, ic, mode == S8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = (2*i + lane/16) * 16 + col;
        if constexpr (mode == F16) {
            out[j] = __builtin_bit_cast(unsigned short, _Float16(hc[2*i]));
            out[count+j] = __builtin_bit_cast(unsigned short, _Float16(hc[2*i+1]));
        } else if constexpr (mode == S8 || mode == U8S8) {
            out[j] = ic[i];
        } else {
            out[j] = __builtin_bit_cast(int, float(fc[i]));
        }
    }
}

#define CHECK(call) do { if (auto error = (call)) { \
    std::fprintf(stderr, "%d: %s\n", __LINE__, hipGetErrorString(error)); return 1; } } while (0)

template<Mode mode>
int check(const char* name, int* a, bool supported = true) {
    int *b = a + count, *c = b + count, *out = c + count;
    multiply<mode><<<blocks, dim3(32, waves)>>>(a, b, c, out);
    auto rc = hipGetLastError();
    if (!supported && rc == hipErrorNotSupported) {
        std::printf("%s skipped (device shape unavailable)\n", name);
        return 0;
    }
    CHECK(rc);
    CHECK(hipDeviceSynchronize());
    for (int n = 0; n < count; ++n) {
        int base = n / 256 * 256, dot = 0;
        for (int k = 0; k < 16; ++k) {
            int x = a[base + (n % 256 / 16) * 16 + k];
            int y = b[base + k * 16 + n % 16];
            dot += (mode == U8S8 ? (x & 255) : x) * y;
        }
        for (int h = 0; h < (mode == F16 ? 2 : 1); ++h) {
            long long sum = dot + (h ? -1LL : 1LL) * c[n];
            int expected = sum > INT_MAX ? INT_MAX : sum < INT_MIN ? INT_MIN : int(sum);
            if constexpr (mode == F16)
                expected = __builtin_bit_cast(unsigned short, _Float16(expected));
            if constexpr (mode == F32 || mode == BF16)
                expected = __builtin_bit_cast(int, float(expected));
            if (out[h*count+n] != expected) {
                std::fprintf(stderr, "%s [%d,%d] got %x expected %x\n", name, h, n,
                             out[h*count+n], expected);
                return 1;
            }
        }
    }
    std::printf("%s passed\n", name);
    return 0;
}

int main() {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    std::printf("%s, %s, wave%d\n", props.name, props.gcnArchName, props.warpSize);
    if (props.warpSize != 32 || std::strcmp(props.gcnArchName, "gfx1100")) return 2;
    int* a;
    CHECK(hipMallocManaged(&a, 5 * count * sizeof(int)));
    // Independent nonsymmetric magnitudes. Signs factor by row and column
    // so the 16 products reinforce each other. Native RDNA3 WMMA can differ
    // from a scalar sum by several ulps under cancellation even for integers.
    unsigned seed = 379;
    for (int i = 0; i < 3 * count; ++i) {
        seed = seed * 1664525u + 1013904223u;
        int row = i % 256 / 16, col = i % 16;
        a[i] = (int((seed >> 16) % 6) + 1) * ((row ^ col) & 1 ? -1 : 1);
    }
    int failed = check<F32>("FP16-F32", a);
    failed |= check<F16>("FP16-F16", a);
    failed |= check<BF16>("BF16-F32", a, props.coopMatMask & aurora::CoopMatBF16_16x16x16_F32);
    failed |= check<S8>("S8-S8-I32 sat", a);
    failed |= check<U8S8>("U8-S8-I32", a);
    for (int i = 0; i < count; ++i)
        a[2*count+i] = ((i/16 ^ i) & 1) ? INT_MIN + 8 : INT_MAX - 8;
    failed |= check<S8>("S8-S8-I32 overflow", a);
    CHECK(hipFree(a));
    return failed;
}
