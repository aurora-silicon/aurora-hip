// Each dynamic shared array starts at byte zero. Use the last words in
// the allocation so changing its launch size also changes every index.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

__global__ void alias_words(unsigned* out, unsigned words) {
    extern __shared__ float values[];
    extern __shared__ unsigned bits[];
    extern __shared__ int signed_words[];
    extern __shared__ unsigned other[];
    __shared__ unsigned bias[2];
    unsigned lane = threadIdx.x;
    unsigned own = words - blockDim.x + lane;
    unsigned peer = words - 1u - lane;
    unsigned j = 4u * (blockIdx.x * blockDim.x + lane);
    if (lane == 0u) bias[0] = blockIdx.x * blockDim.x;
    values[own] = float(lane) + 0.5f;
    __syncthreads();
    out[j] = bits[peer];
    __syncthreads();
    signed_words[own] = -int(1u + lane + bias[0]);
    __syncthreads();
    out[j + 1u] = other[peer];
    __syncthreads();
    bits[own] = __float_as_uint(float(lane) + 1.5f);
    __syncthreads();
    out[j + 2u] = unsigned(values[peer] * 2.0f);
    __syncthreads();
    other[own] = lane + 5u;
    __syncthreads();
    out[j + 3u] = unsigned(signed_words[peer]);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    constexpr unsigned groups = 3, threads = 64;
    unsigned host[4 * groups * threads], *out{};
    CHECK(hipMalloc(&out, sizeof(host)) == hipSuccess);
    const unsigned sizes[] = {threads, 97u, 2 * threads};
    for (unsigned words : sizes) {
        alias_words<<<groups, threads, words * sizeof(unsigned)>>>(out, words);
        CHECK(hipGetLastError() == hipSuccess);
        CHECK(hipMemcpy(host, out, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
        for (unsigned i = 0; i < groups * threads; ++i) {
            unsigned peer = threads - 1 - i % threads;
            float value = float(peer) + 0.5f;
            unsigned bits;
            std::memcpy(&bits, &value, sizeof(bits));
            CHECK(host[4 * i] == bits);
            CHECK(host[4 * i + 1] == 0u - (1u + peer + (i / threads) * threads));
            CHECK(host[4 * i + 2] == 2u * peer + 3u);
            CHECK(host[4 * i + 3] == peer + 5u);
        }
    }
    CHECK(hipFree(out) == hipSuccess);
    std::puts("HIP dynamic shared arrays alias one allocation across types and sizes");
}
