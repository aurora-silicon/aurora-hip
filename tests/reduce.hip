// A partial final block must still reach every barrier. Each workgroup
// contributes one atomic add, so a single output exercises cross-block sharing.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>

__global__ void reduce(const unsigned int* input, unsigned int* total, unsigned int n) {
    __shared__ unsigned int scratch[64];
    unsigned int lane = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + lane;
    scratch[lane] = i < n ? input[i] : 0u;
    __syncthreads();
    for (unsigned int stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        __syncthreads();
    }
    if (lane == 0u) atomicAdd(&total[0], scratch[0]);
}

__global__ void roots(const int* input, float* result, int bias) {
    unsigned int i = threadIdx.x;
    result[i] = sqrtf(fabsf(float(input[i] + bias)));
}

#define CHECK(expr) do { \
    hipError_t err = (expr); \
    if (err != hipSuccess) { \
        std::fprintf(stderr, "%s failed with %s\n", #expr, hipGetErrorString(err)); \
        return 1; \
    } \
} while (0)

int main() {
    constexpr unsigned n = 1027;
    unsigned host[n], expected = 0, result = 0;
    for (unsigned i = 0; i < n; ++i) {
        host[i] = (i * 71u + 23u) % 101u;
        expected += host[i];
    }
    unsigned *input, *total;
    CHECK(hipMalloc(&input, sizeof(host)));
    CHECK(hipMalloc(&total, sizeof(result)));
    CHECK(hipMemcpy(input, host, sizeof(host), hipMemcpyHostToDevice));
    CHECK(hipMemset(total, 0, sizeof(result)));
    reduce<<<(n + 63) / 64, 64>>>(input, total, n);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(&result, total, sizeof(result), hipMemcpyDeviceToHost));
    CHECK(hipFree(total));
    CHECK(hipFree(input));
    if (result != expected) {
        std::fprintf(stderr, "sum %u, expected %u\n", result, expected);
        return 1;
    }

    int values[] = {-17, -10, 3, 0};
    float roots_host[4], expected_roots[] = {4, 3, 2, 1};
    int* signed_input;
    float* output;
    CHECK(hipMalloc(&signed_input, sizeof(values)));
    CHECK(hipMalloc(&output, sizeof(roots_host)));
    CHECK(hipMemcpy(signed_input, values, sizeof(values), hipMemcpyHostToDevice));
    roots<<<dim3(1, 1), dim3(4, 1), 0, nullptr>>>(signed_input, output, 1);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(roots_host, output, sizeof(roots_host), hipMemcpyDeviceToHost));
    CHECK(hipFree(output));
    CHECK(hipFree(signed_input));
    for (unsigned i = 0; i < 4; ++i) {
        if (!(std::fabs(roots_host[i] - expected_roots[i]) <= 1e-5f)) {
            std::fprintf(stderr, "root[%u] = %g, expected %g\n", i, roots_host[i], expected_roots[i]);
            return 1;
        }
    }
    std::printf("Reduction passed (%u elements, sum %u), signed roots passed\n", n, result);
}
