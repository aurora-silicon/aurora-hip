// The same host oracle checks Clang-to-Vulkan and native HIP.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>

struct Params {
    unsigned char mask;
    // The next field has three bytes of padding before it.
    unsigned n;
    float scale;
    float bias[2];
};

struct Offset {
    float value;
};

template <unsigned Shift>
__global__ void transform(const __half* input, Params p, half* out, unsigned parity, Offset offset) {
    extern __shared__ float scratch[];
    unsigned lane = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + lane;
    scratch[lane] = __half2float(input[i]) * p.scale + p.bias[(lane ^ parity) & 1];
    __syncthreads();
    if (i < p.n) {
        half x = __float2half_rn(scratch[lane ^ p.mask]);
        out[i] = (x + __float2half(offset.value)) * __float2half(float(Shift));
    }
}

__global__ void reverse_block(const half* input, _Float16* out, Params p, _Float16 bias) {
    extern __shared__ float scratch[];
    unsigned lane = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + lane;
    scratch[lane] = __half2float(input[i]);
    __syncthreads();
    if (i < p.n)
        out[i] = (_Float16)scratch[blockDim.x - 1 - lane] + bias;
}

__global__ void copy_half(const __half* input, half* output) {
    output[threadIdx.x] = input[threadIdx.x];
}

// This kernel must remain runnable even when half support is disabled.
__global__ void unpack(Params p, float* output) {
    output[threadIdx.x] = p.bias[threadIdx.x] * p.scale;
}

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr); return 1; \
} } while (0)

int main() {
    constexpr unsigned n = 128;
    Params p{3, n, 0.5f, {-1.25f, 0.75f}};
    Offset offset{0.25f};
    __half *input, *tmp;
    _Float16* output;
    float* check;
    CHECK(hipMallocManaged(&input, (n + 1) * sizeof(__half)) == hipSuccess);
    CHECK(hipMallocManaged(&tmp, (n + 1) * sizeof(__half)) == hipSuccess);
    CHECK(hipMallocManaged(&output, (n + 1) * sizeof(_Float16)) == hipSuccess);
    CHECK(hipMallocManaged(&check, 2 * sizeof(float)) == hipSuccess);
    unpack<<<1, 2>>>(p, check);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(check[0] == -0.625f && check[1] == 0.375f);
    for (unsigned i = 0; i <= n; ++i)
        input[i] = __float2half(float(i) * 0.25f);
    // Odd half offsets exercise the runtime's two-byte subview units.
    transform<2><<<2, 64, 64 * sizeof(float)>>>(input + 1, p, tmp + 1, 1, offset);
    if (std::getenv("AURORA_HIP_DISABLE_FP16")) {
        CHECK(hipGetLastError() == hipErrorNotSupported);
        std::puts("FP16 launch rejected as expected");
    } else {
        CHECK(hipGetLastError() == hipSuccess);
        reverse_block<<<4, 32, 32 * sizeof(float)>>>(tmp + 1, output + 1, p, (_Float16)0.5f);
        CHECK(hipGetLastError() == hipSuccess);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        for (unsigned i = 0; i < n; ++i) {
            unsigned j = i ^ 31 ^ p.mask;
            float x = float(j + 1) * 0.125f + p.bias[(j ^ 1) & 1];
            CHECK(float(output[i + 1]) == (x + offset.value) * 2 + 0.5f);
        }
        copy_half<<<1, n>>>(input + 1, tmp);
        CHECK(hipGetLastError() == hipSuccess);
        CHECK(hipDeviceSynchronize() == hipSuccess);
        for (unsigned i = 0; i < n; ++i)
            CHECK(__half2float(tmp[i]) == __half2float(input[i + 1]));
        std::puts("FP16, POD parameters and dynamic shared memory passed");
    }
    CHECK(hipFree(check) == hipSuccess);
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(tmp) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
}
