// Exact quarter increments make the previous values a permutation of a
// known sequence, independent of the order in which workgroups execute.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <limits>

__global__ void tickets(float* counter, const float* delta, float* previous, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        previous[i] = atomicAdd(counter, delta[i]);
}

__global__ void mixed(float* state, const float* initial, const unsigned* indices, float* log) {
    unsigned i = threadIdx.x;
    unsigned index = i;
    float step = 0.5f;
    state[i] = initial[i];
    log[i] = atomicAdd(&state[indices[index++]], step++);
    log[i + 4u] = state[i];
    state[i + 4u] = float(index) + step;
    log[i + 8u] = -1.0f;
    log[i + 12u] = atomicAdd(&log[i + 8u], state[i + 4u]);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 1027;
    float *counter, *delta, *previous;
    unsigned* indices;
    CHECK(hipMallocManaged(&counter, 10 * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&delta, (n + 1) * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&previous, (n + 4) * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&indices, 4 * sizeof(unsigned)) == hipSuccess);
    std::fill(counter, counter + 10, -99.0f);
    std::fill(delta, delta + n + 1, 0.25f);
    std::fill(previous, previous + n + 4, -99.0f);
    counter[1] = -5.5f;
    delta[0] = 10.0f;
    tickets<<<17, 64>>>(counter + 1, delta + 1, previous + 3, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(counter[0] == -99.0f && counter[2] == -99.0f);
    CHECK(counter[1] == -5.5f + n * 0.25f);
    CHECK(previous[2] == -99.0f && previous[n + 3] == -99.0f);
    std::sort(previous + 3, previous + 3 + n);
    for (unsigned i = 0; i < n; ++i)
        CHECK(previous[i + 3] == -5.5f + i * 0.25f);

    delta[1] = -0.0f;
    delta[2] = std::numeric_limits<float>::quiet_NaN();
    delta[3] = -3.5f;
    delta[4] = 8.0f;
    for (unsigned i = 0; i < 4; ++i)
        indices[i] = i;
    mixed<<<1, 4>>>(counter + 1, delta + 1, indices, previous + 1);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(std::signbit(previous[1]) && previous[1] == 0.0f);
    for (unsigned i = 0; i < 4; ++i) {
        if (i == 1) {
            CHECK(std::isnan(previous[i + 1]) && std::isnan(previous[i + 5]));
        } else {
            CHECK(previous[i + 1] == delta[i + 1]);
            CHECK(previous[i + 5] == delta[i + 1] + 0.5f);
        }
        CHECK(counter[i + 5] == float(i) + 2.5f);
        CHECK(previous[i + 9] == float(i) + 1.5f);
        CHECK(previous[i + 13] == -1.0f);
    }
    CHECK(hipFree(indices) == hipSuccess);
    CHECK(hipFree(previous) == hipSuccess);
    CHECK(hipFree(delta) == hipSuccess);
    CHECK(hipFree(counter) == hipSuccess);
    std::puts("FP32 atomic tickets, previous values, subviews and ordinary accesses passed");
}
