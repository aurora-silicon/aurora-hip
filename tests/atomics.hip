// Capture every previous value, including unsuccessful and successful CAS.
// Using a separate subview for the log also exercises descriptor offsets.
#include <algorithm>
#include <climits>
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void signed_ops(int* state, int* log) {
    log[0] = atomicExch(state, -5);
    log[1] = atomicMin(&state[0], -9);
    log[2] = atomicMax(state, -3);
    log[3] = atomicAnd(state, 15);
    log[4] = atomicOr(state, 32);
    log[5] = atomicXor(state, 15);
    log[6] = atomicSub(state, 36);
    log[7] = atomicCAS(state, 7, 100);
    log[8] = atomicCAS(state, -2, 0);
    log[9] = atomicSub(state, -2147483647 - 1);
}

__global__ void unsigned_ops(unsigned* state, unsigned* log) {
    log[0] = atomicMin(state, 9u);
    log[1] = atomicMax(state, 0xf0000000u);
    log[2] = atomicAnd(state, 0x80000000u);
    log[3] = atomicOr(state, 3u);
    log[4] = atomicXor(state, 0x80000000u);
    log[5] = atomicSub(state, 5u);
    log[6] = atomicCAS(state, 99u, 11u);
    log[7] = atomicCAS(state, 0xfffffffeu, 21u);
    log[8] = atomicExch(&state[0], 12u);
}

__global__ void tickets(unsigned* counter, unsigned* previous, unsigned* results) {
    __shared__ unsigned shared_words[1][2];
    unsigned lane = threadIdx.x;
    if (lane == 0u) {
        shared_words[0][0] = 0u;
        shared_words[0][1] = 0u;
    }
    __syncthreads();
    unsigned i = blockIdx.x * blockDim.x + lane;
    previous[i] = atomicSub(&counter[0], 1u);
    atomicOr(&shared_words[0][0], 1u << lane);
    atomicMax(&shared_words[0][1], lane);
    __syncthreads();
    if (lane == 0u) {
        results[blockIdx.x * 2u] = shared_words[0][0];
        results[blockIdx.x * 2u + 1u] = shared_words[0][1];
    }
}

__global__ void counter_limits(unsigned* state, unsigned* log) {
    unsigned index = 0u;
    unsigned limit = 3u;
    log[0] = atomicInc(&state[index++], limit++);
    log[1] = atomicDec(state, 3u);
    log[2] = atomicInc(state, 3u);
    log[3] = atomicDec(state, 0xffffffffu);
    log[4] = atomicDec(state, 2u);
    log[5] = atomicDec(state, 2u);
    log[6] = atomicInc(state, 0xffffffffu);
    log[7] = atomicInc(state, 0u);
    log[8] = atomicDec(state, 0u);
    log[9] = atomicInc(state, 0xffffffffu);
    log[10] = index;
    log[11] = limit;
}

__global__ void counter_tickets(unsigned* counter, unsigned* previous, unsigned n) {
    __shared__ unsigned local[1][2];
    unsigned lane = threadIdx.x;
    if (lane == 0u) {
        local[0][0] = 0u;
        local[0][1] = 0u;
    }
    __syncthreads();
    unsigned i = blockIdx.x * blockDim.x + lane;
    previous[i] = atomicInc(counter, n - 1u);
    previous[n + i] = atomicInc(&local[0][0], 15u);
    previous[2u * n + i] = atomicDec(&local[0][1], 7u);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    int s[13] = {77, 11, 88};
    int* ds = nullptr;
    CHECK(hipMalloc(&ds, sizeof(s)) == hipSuccess);
    CHECK(hipMemcpy(ds, s, sizeof(s), hipMemcpyHostToDevice) == hipSuccess);
    signed_ops<<<1, 1>>>(ds + 1, ds + 3);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(s, ds, sizeof(s), hipMemcpyDeviceToHost) == hipSuccess);
    const int signed_expected[] = {77, INT_MIN, 88, 11, -5, -9, -3, 13, 45, 34, -2, -2, 0};
    CHECK(std::equal(s, s + 13, signed_expected));
    CHECK(hipFree(ds) == hipSuccess);

    unsigned u[12] = {77, 0x80000000u, 88};
    unsigned* du = nullptr;
    CHECK(hipMalloc(&du, sizeof(u)) == hipSuccess);
    CHECK(hipMemcpy(du, u, sizeof(u), hipMemcpyHostToDevice) == hipSuccess);
    unsigned_ops<<<1, 1>>>(du + 1, du + 3);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(u, du, sizeof(u), hipMemcpyDeviceToHost) == hipSuccess);
    const unsigned unsigned_expected[] = {77, 12,          88,          0x80000000u,
                                          9,  0xf0000000u, 0x80000000u, 0x80000003u,
                                          3,  0xfffffffeu, 0xfffffffeu, 21};
    CHECK(std::equal(u, u + 12, unsigned_expected));
    CHECK(hipFree(du) == hipSuccess);

    constexpr unsigned groups = 7, n = groups * 32;
    unsigned host[1 + n + 2 * groups] = {n};
    CHECK(hipMalloc(&du, sizeof(host)) == hipSuccess);
    CHECK(hipMemcpy(du, host, sizeof(host), hipMemcpyHostToDevice) == hipSuccess);
    tickets<<<groups, 32>>>(du, du + 1, du + 1 + n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(host, du, sizeof(host), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(host[0] == 0);
    std::sort(host + 1, host + n + 1);
    for (unsigned i = 1; i <= n; ++i)
        CHECK(host[i] == i);
    for (unsigned i = 0; i < groups; ++i) {
        CHECK(host[1 + n + 2 * i] == 0xffffffffu);
        CHECK(host[2 + n + 2 * i] == 31);
    }
    CHECK(hipFree(du) == hipSuccess);
    unsigned wrapped[15] = {77, 5, 88};
    CHECK(hipMalloc(&du, sizeof(wrapped)) == hipSuccess);
    CHECK(hipMemcpy(du, wrapped, sizeof(wrapped), hipMemcpyHostToDevice) == hipSuccess);
    counter_limits<<<1, 1>>>(du + 1, du + 3);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(wrapped, du, sizeof(wrapped), hipMemcpyDeviceToHost) == hipSuccess);
    const unsigned wrap_expected[] = {77, 1, 88, 5, 0, 3, 0, UINT_MAX, 2, 1, 2, 0, 0, 1, 4};
    CHECK(std::equal(wrapped, wrapped + 15, wrap_expected));
    CHECK(hipFree(du) == hipSuccess);

    unsigned counts[2 + 3 * n] = {99, 0};
    CHECK(hipMalloc(&du, sizeof(counts)) == hipSuccess);
    CHECK(hipMemcpy(du, counts, sizeof(counts), hipMemcpyHostToDevice) == hipSuccess);
    counter_tickets<<<groups, 32>>>(du + 1, du + 2, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(counts, du, sizeof(counts), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(counts[0] == 99 && counts[1] == 0);
    unsigned* global = counts + 2;
    std::sort(global, global + n);
    for (unsigned i = 0; i < n; ++i)
        CHECK(global[i] == i);
    for (unsigned block = 0; block < groups; ++block) {
        unsigned* inc = global + n + 32 * block;
        unsigned* dec = inc + n;
        std::sort(inc, inc + 32);
        std::sort(dec, dec + 32);
        for (unsigned i = 0; i < 32; ++i) {
            CHECK(inc[i] == i / 2);
            CHECK(dec[i] == i / 4);
        }
    }
    CHECK(hipFree(du) == hipSuccess);
    std::puts("Signed and unsigned atomics, wraparound, old values and contention passed");
}
