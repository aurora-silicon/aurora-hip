// Discover lane order with broadcasts. A workgroup's local invocation IDs
// need not have the same numbering as its Vulkan subgroup lanes.
#include <cstdio>
#include <hip/hip_runtime.h>
#include <vector>

__device__ unsigned lane_number() {
    unsigned lane = unsigned(warpSize);
    for (unsigned j = 0u; j < unsigned(warpSize); ++j) {
        unsigned source = __shfl(threadIdx.x, j);
        if (source == threadIdx.x)
            lane = j;
    }
    return lane;
}

__global__ void report_width(int* data) { data[0] = warpSize; }

__global__ void native_shuffle(int* data) {
    unsigned lane = lane_number();
    unsigned row = threadIdx.x * 5u;
    data[row] = int(lane);
    data[row + 1u] = __shfl(int(lane) - 99, 0);
    data[row + 2u] = int(__shfl_xor(lane, warpSize - 1));
    data[row + 3u] = int(__shfl_up(lane, 1u, warpSize));
    data[row + 4u] = int(2.0f * __shfl_down(float(lane) * 0.5f, 1u));
}

__global__ void partitioned_shuffle(int* data) {
    unsigned lane = lane_number();
    unsigned row = threadIdx.x * 5u;
    data[row] = int(lane);
    data[row + 1u] = int(__shfl(lane, 6, 4));
    data[row + 2u] = int(__shfl_xor(lane, 1u, 4u));
    data[row + 3u] = int(__shfl_up(lane, 2, 4));
    data[row + 4u] = int(__shfl_down(lane, 2, 4));
}

__global__ void wide_shuffle(int* data) { data[threadIdx.x] = __shfl(int(threadIdx.x), 0, 128); }

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
    if (!props.hasShuffle) {
        std::puts("Skipping subgroup shuffles on this device");
        return 77;
    }
    const int width = props.warpSize;
    CHECK(width > 0 && width <= 128 && (width & (width - 1)) == 0);
    const size_t bytes = width * 5 * sizeof(int);
    int* device = nullptr;
    CHECK(hipMalloc(&device, bytes) == hipSuccess);
    CHECK(hipLaunchKernelGGL(report_width, 1, 1, 0, nullptr, device) == hipSuccess);
    int reported = 0;
    CHECK(hipMemcpy(&reported, device, sizeof(int), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(reported == width);

    if (width < 128) {
        CHECK(hipLaunchKernelGGL(wide_shuffle, 1, width, 0, nullptr, device) ==
              hipErrorNotSupported);
        CHECK(hipGetLastError() == hipErrorNotSupported);
    }

    std::vector<int> results(width * 5);
    for (int partitioned = 0; partitioned <= (width >= 4); ++partitioned) {
        if (partitioned)
            CHECK(hipLaunchKernelGGL(partitioned_shuffle, 1, width, 0, nullptr, device) ==
                  hipSuccess);
        else
            CHECK(hipLaunchKernelGGL(native_shuffle, 1, width, 0, nullptr, device) == hipSuccess);
        CHECK(hipMemcpy(results.data(), device, bytes, hipMemcpyDeviceToHost) == hipSuccess);
        std::vector<bool> seen(width);
        for (int i = 0; i < width; ++i) {
            const int* row = results.data() + i * 5;
            const int lane = row[0];
            CHECK(lane >= 0 && lane < width && !seen[lane]);
            seen[lane] = true;
            if (partitioned) {
                CHECK(row[1] == (lane & ~3) + 2);
                CHECK(row[2] == (lane ^ 1));
                CHECK(row[3] == ((lane & 3) < 2 ? lane : lane - 2));
                CHECK(row[4] == ((lane & 3) < 2 ? lane + 2 : lane));
            } else {
                CHECK(row[1] == -99);
                CHECK(row[2] == (lane ^ (width - 1)));
                CHECK(row[3] == (lane == 0 ? lane : lane - 1));
                CHECK(row[4] == (lane == width - 1 ? lane : lane + 1));
            }
        }
    }
    CHECK(hipFree(device) == hipSuccess);
    std::printf("Native and partitioned subgroup shuffles passed with warpSize %d\n", width);
}
