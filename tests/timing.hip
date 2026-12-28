// Check event timing independently of the device clock speed. No throughput
// threshold is implied by these tests.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>

__global__ void addOne(float* data, unsigned int count) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        data[i] += 1.0f;
}

#define CHECK(call)                                                                                \
    do {                                                                                           \
        hipError_t err = (call);                                                                   \
        if (err != hipSuccess) {                                                                   \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err));                       \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned count = 262144;
    constexpr size_t bytes = count * sizeof(float);
    float* data = nullptr;
    hipStream_t stream{};
    hipEvent_t start{}, stop{}, scratch{}, disabled{};
    CHECK(hipStreamCreate(&stream));
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));
    CHECK(hipEventCreate(&scratch));
    CHECK(hipEventCreateWithFlags(&disabled, hipEventDisableTiming));
    CHECK(hipMalloc(&data, bytes));
    CHECK(hipMemsetAsync(data, 0, bytes, stream));

    // Re-record an event without waiting on the previous samples, then
    // release its handle while the queue may still reference those samples.
    for (int i = 0; i < 48; ++i)
        CHECK(hipEventRecord(scratch, stream));
    CHECK(hipEventDestroy(scratch));
    CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < 8; ++i)
        CHECK(hipLaunchKernelGGL(addOne, count / 64, 64, 0, stream, data, count));
    CHECK(hipEventRecord(stop, stream));
    CHECK(hipEventRecord(disabled, stream));

    float ms = 0;
    const auto early = hipEventElapsedTime(&ms, start, stop);
    if (early != hipSuccess && early != hipErrorNotReady && early != hipErrorNotSupported) {
        std::fprintf(stderr, "early elapsed: %s\n", hipGetErrorString(early));
        return 1;
    }
    CHECK(hipEventSynchronize(stop));
    const auto status = hipEventElapsedTime(&ms, start, stop);
    if (status == hipErrorNotSupported) {
        std::puts("Queue lacks GPU timestamps. Event synchronization passed.");
    } else {
        CHECK(status);
        float repeat{}, reverse{}, same{};
        CHECK(hipEventElapsedTime(&repeat, start, stop));
        CHECK(hipEventElapsedTime(&reverse, stop, start));
        CHECK(hipEventElapsedTime(&same, stop, stop));
        if (!std::isfinite(ms) || ms <= 0 || repeat != ms || reverse != -ms || same != 0) {
            std::fprintf(stderr, "unexpected timestamps: %g %g %g %g ms\n", ms, repeat, reverse,
                         same);
            return 1;
        }
        if (hipEventElapsedTime(&ms, start, disabled) != hipErrorInvalidResourceHandle) {
            std::fprintf(stderr, "timing-disabled event accepted\n");
            return 1;
        }
        CHECK(hipEventRecord(start, stream));
        CHECK(hipEventSynchronize(start));
        CHECK(hipEventElapsedTime(&ms, stop, start));
        if (!std::isfinite(ms) || ms < 0)
            return 1;
        std::puts("GPU timestamp and event lifetime checks passed");
    }

    float first{};
    CHECK(hipMemcpy(&first, data, sizeof(first), hipMemcpyDeviceToHost));
    if (first != 8.0f)
        return 1;
    CHECK(hipFree(data));
    CHECK(hipEventDestroy(disabled));
    CHECK(hipEventDestroy(stop));
    CHECK(hipEventDestroy(start));
    CHECK(hipStreamDestroy(stream));
}
