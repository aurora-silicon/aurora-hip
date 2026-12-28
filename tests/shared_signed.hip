// Observe signed return values, then contend across lanes on the same
// dynamic shared words and check the final bits via the unsigned alias.
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdio>

__global__ void signed_alias(int* out) {
    extern __shared__ unsigned raw[];
    extern __shared__ int values[];
    unsigned lane = threadIdx.x;
    if (lane == 0u) {
        raw[0] = 5u;
        raw[1] = 0x7fffffffu;
        raw[2] = 0x80000000u;
        raw[3] = 0u;
    }
    __syncthreads();
    if (lane == 0u) {
        out[0] = atomicMin(values, -9);
        out[1] = atomicMin(values, 17);
        out[2] = atomicMax(values, 4);
        out[3] = atomicMax(values, -11);
        out[4] = atomicAdd(values, -8);
        out[5] = atomicSub(values, -1);
        out[6] = atomicAnd(values, 15);
        out[7] = atomicOr(values, 32);
        out[8] = atomicXor(values, 15);
        out[9] = atomicExch(values, -12);
        out[10] = atomicCAS(values, 12, 0);
        out[11] = atomicCAS(values, -12, 0);
        out[12] = atomicSub(values, -2147483647 - 1);
        out[13] = atomicMax(values, 2147483647);
    }
    int candidate = int(lane) - 31;
    atomicMin(&values[1], candidate);
    atomicMax(&values[2], candidate);
    atomicAdd(&values[3], candidate);
    __syncthreads();
    if (lane < 4u) out[14u + lane] = int(raw[lane]);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
int main() {
    constexpr unsigned threads = 64;
    int host[18], *out{};
    CHECK(hipMalloc(&out, sizeof(host)) == hipSuccess);
    signed_alias<<<1, threads, 4 * sizeof(unsigned)>>>(out);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host, out, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
    int expected[] = {5, -9, -9, 4, 4, -4, -3, 13, 45, 34, -12, -12, 0, INT_MIN,
                      INT_MAX, INT_MAX, INT_MIN, 0};
    for (unsigned lane = 0; lane < threads; ++lane) {
        int candidate = int(lane) - 31;
        if (candidate < expected[15]) expected[15] = candidate;
        if (candidate > expected[16]) expected[16] = candidate;
        expected[17] += candidate;
    }
    for (unsigned i = 0; i < 18; ++i) {
        if (host[i] != expected[i]) {
            std::fprintf(stderr, "word %u got %d expected %d\n", i, host[i], expected[i]);
            return 1;
        }
    }
    CHECK(hipFree(out) == hipSuccess);
    std::puts("HIP signed atomic operations on mixed dynamic shared aliases passed");
}
