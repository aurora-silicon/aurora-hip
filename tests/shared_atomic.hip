// A contended FP32 add returns a distinct old value to every lane.
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void shared_tickets(float* out) {
    __shared__ float total[1];
    extern __shared__ unsigned raw[];
    extern __shared__ float bins[];
    extern __shared__ float view[];
    unsigned lane = threadIdx.x;
    unsigned group = blockIdx.x;
    unsigned bin = lane % 4u;
    if (lane == 0u) total[0] = float(group);
    if (lane < 4u) raw[lane] = 0u;
    __syncthreads();
    unsigned i = 4u * (group * blockDim.x + lane);
    out[i] = atomicAdd(total, 0.5f);
    out[i + 1u] = atomicAdd(&bins[bin], 0.25f);
    __syncthreads();
    out[i + 2u] = total[0];
    out[i + 3u] = view[bin];
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)
int main() {
    constexpr unsigned blocks = 19, lanes = 128;
    float* out{};
    CHECK(hipMallocManaged(&out, blocks * lanes * 4 * sizeof(float)) == hipSuccess);
    shared_tickets<<<blocks, lanes, 4 * sizeof(float)>>>(out);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned b = 0; b < blocks; ++b) {
        bool seen[lanes]{}, bins[4][lanes / 4]{};
        for (unsigned t = 0; t < lanes; ++t) {
            auto p = out + 4 * (b * lanes + t);
            float x = (p[0] - b) * 2, y = p[1] * 4;
            CHECK(x >= 0 && x < lanes && x == unsigned(x) && !seen[unsigned(x)]);
            CHECK(y >= 0 && y < lanes / 4 && y == unsigned(y) && !bins[t % 4][unsigned(y)]);
            seen[unsigned(x)] = bins[t % 4][unsigned(y)] = true;
            CHECK(p[2] == b + lanes * .5f && p[3] == lanes * .0625f);
        }
    }
    CHECK(hipFree(out) == hipSuccess);
    std::puts("Shared FP32 atomic tickets and aliased bins passed");
}
