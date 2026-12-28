// A 3D block of 120 threads spans several warps and ends in a partial warp.
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void block_vote(unsigned* hits, unsigned* stage, int* result) {
    __shared__ unsigned tile[120];
    unsigned lane = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    unsigned base = blockIdx.x * 120u;
    unsigned peer = (lane + 61u) % 120u;
    tile[lane] = base + lane;
    stage[base + lane] = base + lane + 1u;

    // Both shared and global writes must be visible after the collective.
    // The atomic checks that the compiler evaluates each predicate once.
    int count = __syncthreads_count(atomicAdd(&hits[blockIdx.x], 1u) < 120u);
    int good = 1;
    if (count != 120 || tile[peer] != base + peer || stage[base + peer] != base + peer + 1u)
        good = 0;

    int visits = 0;
    for (int round = 0; round < 5; ++round) {
        int limit = round * 30;
        int predicate = int((lane + blockIdx.x) % 120u) < limit ? -7 : 0;
        int selected = __syncthreads_count(predicate);
        int all = __syncthreads_and(predicate);
        int any = __syncthreads_or(predicate);
        int once = __syncthreads_count(++visits == round + 1);
        if (selected != limit || all != int(limit == 120) || any != int(limit != 0) || once != 120)
            good = 0;
    }
    result[base + lane] = visits == 5 ? good : 0;
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned blocks = 5;
    int flags[blocks * 120], *result;
    unsigned counters[blocks], *hits, *stage;
    CHECK(hipMalloc(&hits, sizeof(counters)) == hipSuccess);
    CHECK(hipMalloc(&stage, sizeof(flags)) == hipSuccess);
    CHECK(hipMalloc(&result, sizeof(flags)) == hipSuccess);
    CHECK(hipMemset(hits, 0, sizeof(counters)) == hipSuccess);
    CHECK(hipMemset(stage, 0, sizeof(flags)) == hipSuccess);
    CHECK(hipMemset(result, 0, sizeof(flags)) == hipSuccess);
    block_vote<<<blocks, dim3(8, 5, 3)>>>(hits, stage, result);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(flags, result, sizeof(flags), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(counters, hits, sizeof(counters), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(result) == hipSuccess);
    CHECK(hipFree(stage) == hipSuccess);
    CHECK(hipFree(hits) == hipSuccess);
    for (unsigned hits_per_block : counters)
        CHECK(hits_per_block == 120);
    for (int ok : flags)
        CHECK(ok == 1);
    std::puts("Block count, AND, OR, memory visibility and repeated votes passed");
}
