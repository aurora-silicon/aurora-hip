// Keep the grid and block fixed while varying only the specialized allocation.
// Read the last word so undersized pipeline reuse cannot silently go unnoticed.
#include <hip/hip_runtime.h>

#include <cstdio>

__global__ void reverse_block(unsigned* out, unsigned words) {
    __shared__ unsigned bias[2][2];
    extern __shared__ unsigned int scratch[];
    unsigned lane = threadIdx.x;
    if (lane == 0u)
        bias[1][1] = blockIdx.x * words;
    scratch[words - 1u - lane] = lane;
    __syncthreads();
    out[blockIdx.x * blockDim.x + lane] = bias[1][1] + scratch[words - blockDim.x + lane];
}

__global__ void ordinary(unsigned* out) { out[0] = 0u; }

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned groups = 3, threads = 64;
    unsigned host[groups * threads], *out = nullptr;
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    CHECK(hipMalloc(&out, sizeof(host)) == hipSuccess);

    // The fixed array uses 16 bytes. Overflow by one word while staying
    // below the single-allocation limit, then test a size_t overflow case.
    const size_t maximum = props.sharedMemPerBlock - 16;
    for (size_t bytes : {size_t(0), size_t(6), maximum + 4, SIZE_MAX - 3}) {
        CHECK(hipLaunchKernelGGL(reverse_block, 1, 1, bytes, nullptr, out, 1u) ==
              hipErrorInvalidConfiguration);
        CHECK(hipGetLastError() == hipErrorInvalidConfiguration);
    }
    CHECK(hipLaunchKernelGGL(ordinary, 1, 1, 4, nullptr, out) == hipErrorNotSupported);
    CHECK(hipGetLastError() == hipErrorNotSupported);

    for (unsigned words : {threads, 2u * threads, 97u, unsigned(maximum / 4), threads}) {
        reverse_block<<<groups, threads, words * sizeof(unsigned)>>>(out, words);
        CHECK(hipGetLastError() == hipSuccess);
        CHECK(hipMemcpy(host, out, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
        for (unsigned i = 0; i < groups * threads; ++i)
            CHECK(host[i] == (i / threads) * words + threads - 1 - (i % threads));
    }
    CHECK(hipFree(out) == hipSuccess);
    std::puts("Dynamic shared sizes and combined static budget passed");
}
