// Exercise BDA shared-memory spill for >32 KiB static and dynamic allocations
// (e.g. Apple Silicon's 32 KiB threadgroup SRAM running 38-64 KiB CUDA/HIP kernels).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr);                         \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define OK(expr)                                                                                   \
    do {                                                                                           \
        hipError_t err_ = (expr);                                                                  \
        if (err_ != hipSuccess) {                                                                  \
            std::fprintf(stderr, "line %d failed (%d: %s): %s\n", __LINE__, int(err_),             \
                         hipGetErrorString(err_), #expr);                                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

// 40 KiB static shared memory split across three arrays (16 KiB + 20 KiB + 4 KiB).
// Under a 32 KiB Workgroup SRAM budget, small_a + small_c stay on-chip while big_b spills to BDA.
__global__ void static_40k_kernel(uint32_t* out, uint32_t salt) {
    __shared__ uint32_t small_a[4096]; // 16 KiB
    __shared__ uint32_t big_b[5120];   // 20 KiB (spilled under 32 KiB limit)
    __shared__ uint32_t small_c[1024]; // 4 KiB

    const uint32_t wg = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;

    for (uint32_t i = tid; i < 4096; i += nt) small_a[i] = wg * 17u + i + salt;
    for (uint32_t i = tid; i < 5120; i += nt) big_b[i] = wg * 31u + (i ^ 0x55u) + salt;
    for (uint32_t i = tid; i < 1024; i += nt) small_c[i] = wg * 13u + i * 3u;
    __syncthreads();

    // Cross-thread read from all three arrays (reverse lane + far tail of spilled array).
    const uint32_t rev = nt - 1u - tid;
    const uint32_t idx_a = (rev * 37u) & 4095u;
    const uint32_t idx_b = 5119u - rev * 19u;
    const uint32_t idx_c = (rev * 7u) & 1023u;
    out[wg * nt + tid] = small_a[idx_a] + big_b[idx_b] + small_c[idx_c];
}

// Dynamic extern __shared__ kernel exercising both <= 32 KiB (native SRAM) and 48 KiB (BDA spill).
__global__ void dynamic_spill_kernel(uint32_t* out, uint32_t words, uint32_t salt) {
    extern __shared__ uint32_t dyn[];
    const uint32_t wg = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;

    for (uint32_t i = tid; i < words; i += nt)
        dyn[i] = wg * 101u + i * 3u + salt;
    __syncthreads();

    const uint32_t rev = nt - 1u - tid;
    const uint32_t first = dyn[rev];
    const uint32_t last = dyn[words - 1u - rev];
    out[wg * nt + tid] = first ^ (last + 7u);
}

int main() {
    hipDeviceProp_t prop{};
    OK(hipGetDeviceProperties(&prop, 0));
    CHECK(prop.sharedMemPerBlock >= 65536);

    // 1. Occupancy query for 40 KiB static kernel must succeed with blocks > 0.
    int blocks = 0;
    OK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, static_40k_kernel, 128, 0));
    CHECK(blocks > 0);
    // Oversized query must return hipSuccess and blocks == 0.
    int over = -1;
    OK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&over, static_40k_kernel, 128,
                                                    prop.sharedMemPerBlock));
    CHECK(over == 0);

    // 2. Direct launch of 40 KiB static shared kernel across a 3D grid.
    const dim3 grid(3, 2, 2);
    const dim3 block(64, 1, 1);
    const uint32_t total = grid.x * grid.y * grid.z * block.x;
    uint32_t* dev = nullptr;
    OK(hipMalloc(&dev, total * sizeof(uint32_t)));
    std::vector<uint32_t> host(total);

    static_40k_kernel<<<grid, block, 0, nullptr>>>(dev, 11u);
    OK(hipGetLastError());
    OK(hipMemcpy(host.data(), dev, total * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (uint32_t wg = 0; wg < 12; ++wg) {
        for (uint32_t tid = 0; tid < 64; ++tid) {
            const uint32_t rev = 63u - tid;
            const uint32_t idx_a = (rev * 37u) & 4095u;
            const uint32_t idx_b = 5119u - rev * 19u;
            const uint32_t idx_c = (rev * 7u) & 1023u;
            const uint32_t expect = (wg * 17u + idx_a + 11u) +
                                    (wg * 31u + (idx_b ^ 0x55u) + 11u) +
                                    (wg * 13u + idx_c * 3u);
            CHECK(host[wg * 64 + tid] == expect);
        }
    }

    // 3. Dynamic shared: test both small (1 KiB native SRAM) and large (48 KiB BDA spill).
    OK(hipFuncSetAttribute(dynamic_spill_kernel, hipFuncAttributeMaxDynamicSharedMemorySize, 49152));
    for (uint32_t words : {256u, 12288u}) { // 1 KiB and 48 KiB
        dynamic_spill_kernel<<<grid, block, words * sizeof(uint32_t), nullptr>>>(dev, words, 29u);
        OK(hipGetLastError());
        OK(hipMemcpy(host.data(), dev, total * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for (uint32_t wg = 0; wg < 12; ++wg) {
            for (uint32_t tid = 0; tid < 64; ++tid) {
                const uint32_t rev = 63u - tid;
                const uint32_t first = wg * 101u + rev * 3u + 29u;
                const uint32_t last = wg * 101u + (words - 1u - rev) * 3u + 29u;
                CHECK(host[wg * 64 + tid] == (first ^ (last + 7u)));
            }
        }
    }

    // 4. HIP Graph capture & replay of both 40 KiB static spill and 48 KiB dynamic spill.
    hipStream_t stream = nullptr;
    OK(hipStreamCreate(&stream));
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    static_40k_kernel<<<grid, block, 0, stream>>>(dev, 43u);
    dynamic_spill_kernel<<<grid, block, 49152, stream>>>(dev, 12288u, 53u);
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipMemset(dev, 0, total * sizeof(uint32_t)));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(host.data(), dev, total * sizeof(uint32_t), hipMemcpyDeviceToHost));
    for (uint32_t wg = 0; wg < 12; ++wg) {
        for (uint32_t tid = 0; tid < 64; ++tid) {
            const uint32_t rev = 63u - tid;
            const uint32_t first = wg * 101u + rev * 3u + 53u;
            const uint32_t last = wg * 101u + (12287u - rev) * 3u + 53u;
            CHECK(host[wg * 64 + tid] == (first ^ (last + 7u)));
        }
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipStreamDestroy(stream));
    OK(hipFree(dev));
    std::puts("Shared-memory BDA spill (40 KiB static, 1/48 KiB dynamic, graphs, occupancy) passed");
    return 0;
}
