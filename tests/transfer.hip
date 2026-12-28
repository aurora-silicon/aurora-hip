// Interleave fills, copies and compute without host waits. Each event captures
// a queue position that can outlive the Vulkan fence for that submission.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

__global__ void addIndex(unsigned int* data, unsigned int count) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        data[i] += i;
}

#define CHECK(call) do {                                                    \
    hipError_t err = (call);                                                \
    if (err != hipSuccess) {                                                \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err));      \
        return 1;                                                           \
    }                                                                       \
} while (0)

int main() {
    constexpr unsigned count = 65539;
    constexpr size_t bytes = count * sizeof(unsigned);
    constexpr unsigned grid = (count + 63) / 64;
    unsigned *a = nullptr, *b = nullptr;
    hipStream_t producer{}, consumer{};
    hipEvent_t ready{};
    CHECK(hipStreamCreate(&producer));
    CHECK(hipStreamCreate(&consumer));
    CHECK(hipEventCreate(&ready));
    CHECK(hipMalloc(&a, bytes));
    CHECK(hipMalloc(&b, bytes));

    CHECK(hipMemsetAsync(a, 0x12, bytes, producer));
    CHECK(hipLaunchKernelGGL(addIndex, grid, 64, 0, producer, a, count));
    CHECK(hipEventRecord(ready, producer));
    CHECK(hipStreamWaitEvent(consumer, ready, 0));
    CHECK(hipMemsetAsync(b, 0xab, bytes, consumer));
    CHECK(hipMemcpyAsync(b + 2, a + 1, bytes - 3 * sizeof(unsigned),
                         hipMemcpyDeviceToDevice, consumer));
    CHECK(hipMemsetAsync(a, 0, bytes, consumer));
    CHECK(hipLaunchKernelGGL(addIndex, grid, 64, 0, consumer, b, count));

    // Retire the producer's marker while the consumer may still be active.
    CHECK(hipEventSynchronize(ready));
    CHECK(hipEventQuery(ready));
    CHECK(hipStreamQuery(producer));
    CHECK(hipEventRecord(ready, consumer));
    CHECK(hipStreamWaitEvent(producer, ready, 0));
    for (unsigned i = 0; i < 20; ++i) {
        CHECK(hipMemcpyAsync(a, b, bytes, hipMemcpyDeviceToDevice, producer));
        CHECK(hipMemsetAsync(b, 0, bytes, producer));
        CHECK(hipMemcpyAsync(b, a, bytes, hipMemcpyDeviceToDevice, producer));
    }
    CHECK(hipStreamSynchronize(producer));
    CHECK(hipEventQuery(ready));
    std::vector<unsigned> output(count);
    CHECK(hipMemcpy(output.data(), b, bytes, hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < count; ++i) {
        const unsigned base = (i < 2 || i == count - 1) ? 0xababababu : 0x12121212u + i - 1;
        if (output[i] != base + i) {
            std::fprintf(stderr, "element %u: got %x, expected %x\n", i, output[i], base + i);
            return 1;
        }
    }
    CHECK(hipEventDestroy(ready));
    CHECK(hipStreamDestroy(consumer));
    CHECK(hipStreamDestroy(producer));
    CHECK(hipFree(a));
    CHECK(hipFree(b));
    std::puts("asynchronous transfer and event dependencies passed");
}
