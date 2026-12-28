// Fences order accesses by the caller. Use a block rendezvous for the
// peer read and an atomic ticket for the last publisher across blocks.
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void peer_read(unsigned* stage, unsigned* out) {
    __shared__ unsigned scratch[128];
    unsigned lane = threadIdx.x;
    unsigned base = blockIdx.x * 128u;
    unsigned peer = (lane + 65u) % 128u;
    stage[base + lane] = 3u * (base + lane) + 1u;
    scratch[lane] = lane + 7u;
    __threadfence_block();
    __syncthreads();
    __threadfence_block();
    out[base + lane] = stage[base + peer] + scratch[peer];
}

__global__ void publish(unsigned* stage, unsigned* count, unsigned* out) {
    if (threadIdx.x != 0u) return;
    unsigned block = blockIdx.x;
    stage[block] = 17u * block + 3u;
    __threadfence();
    unsigned ticket = atomicAdd(count, 1u);
    if (ticket == gridDim.x - 1u) {
        __threadfence();
        unsigned total = 0u;
        for (unsigned i = 0u; i < gridDim.x; ++i) total += stage[i];
        out[0] = total;
    }
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
int main() {
    constexpr unsigned blocks = 37, lanes = 128;
    unsigned host[blocks * lanes], *stage{}, *count{}, *out{};
    CHECK(hipMalloc(&stage, sizeof(host)) == hipSuccess);
    CHECK(hipMalloc(&out, sizeof(host)) == hipSuccess);
    CHECK(hipMalloc(&count, sizeof(unsigned)) == hipSuccess);
    peer_read<<<blocks, lanes>>>(stage, out);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host, out, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
    for (unsigned i = 0; i < blocks * lanes; ++i) {
        unsigned peer = (i + 65) % lanes;
        CHECK(host[i] == 3 * (i / lanes * lanes + peer) + peer + 8);
    }

    CHECK(hipMemset(count, 0, sizeof(unsigned)) == hipSuccess);
    publish<<<blocks, 64>>>(stage, count, out);
    CHECK(hipGetLastError() == hipSuccess);
    unsigned published{}, total{};
    CHECK(hipMemcpy(&published, count, sizeof(unsigned), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(&total, out, sizeof(unsigned), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(published == blocks);
    CHECK(total == 17 * blocks * (blocks - 1) / 2 + 3 * blocks);
    CHECK(hipFree(count) == hipSuccess);
    CHECK(hipFree(out) == hipSuccess);
    CHECK(hipFree(stage) == hipSuccess);
    std::puts("HIP workgroup peer reads and device publication passed");
}
