// Each prior value and the final word together must contain every ticket once.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void exchange(float* state, float* log) {
    __shared__ float box[1];
    extern __shared__ float bins[];
    extern __shared__ unsigned bits[];
    unsigned lane = threadIdx.x;
    unsigned group = blockIdx.x;
    unsigned i = group * blockDim.x + lane;
    if (lane == 0u) {
        box[0] = -1.0f;
        bits[2] = 0xbf800000u;
    }
    __syncthreads();
    log[3u*i] = atomicExch(state, float(i));
    log[3u*i+1u] = atomicExch(box, float(lane));
    log[3u*i+2u] = atomicExch(&bins[2], float(lane));
    __syncthreads();
    if (lane == 0u) {
        unsigned tail = 3u * gridDim.x * blockDim.x + 2u * group;
        log[tail] = box[0];
        log[tail+1u] = bins[2];
    }
}

__global__ void special(float* state, float* log) {
    unsigned i = 0u;
    log[0] = atomicExch(&state[i++], -0.0f);
    log[1] = atomicAdd(state, 1.0f);
    log[2] = state[0];
    log[3] = float(i);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)

bool permutation(std::vector<float>& values) {
    std::sort(values.begin(), values.end());
    for (size_t i = 0; i < values.size(); ++i)
        if (values[i] != float(i) - 1) return false;
    return true;
}

int main() {
    constexpr unsigned blocks = 17, lanes = 64, n = blocks * lanes;
    float *state{}, *log{};
    CHECK(hipMallocManaged(&state, 3 * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&log, (3*n + 2*blocks) * sizeof(float)) == hipSuccess);
    state[0] = state[2] = -7;
    state[1] = -1;
    exchange<<<blocks, lanes, 12>>>(state + 1, log);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> global{state[1]};
    for (unsigned b = 0; b < blocks; ++b) {
        std::vector<float> fixed{log[3*n + 2*b]}, dynamic{log[3*n + 2*b + 1]};
        for (unsigned t = 0; t < lanes; ++t) {
            unsigned pos = 3 * (b*lanes + t);
            global.push_back(log[pos]);
            fixed.push_back(log[pos + 1]);
            dynamic.push_back(log[pos + 2]);
        }
        CHECK(permutation(fixed) && permutation(dynamic));
    }
    CHECK(permutation(global));
    const unsigned payload = 0x7fc01234, negativeZero = 0x80000000;
    std::memcpy(state + 1, &payload, sizeof(float));
    special<<<1, 1>>>(state + 1, log);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    CHECK(!std::memcmp(log, &payload, sizeof(float)));
    CHECK(!std::memcmp(log + 1, &negativeZero, sizeof(float)));
    CHECK(log[2] == 1 && log[3] == 1 && state[0] == -7 && state[1] == 1 && state[2] == -7);
    CHECK(hipFree(log) == hipSuccess);
    CHECK(hipFree(state) == hipSuccess);
    std::puts("FP32 exchange preserved tickets, signed zero and NaN payload");
}
