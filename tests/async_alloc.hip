// A producer and consumer exchange work through events, with no host wait
// between the kernel launches, device copies and stream-ordered frees.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::fprintf(stderr, "line %d %s failed: %s\n", __LINE__, #x, hipGetErrorString(e)); return 1; } } while (false)

__global__ void add_scaled_index(unsigned* data, unsigned n, unsigned scale) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += scale * (i + 1u);
}

int main() {
    constexpr unsigned n = 65539;
    constexpr size_t bytes = n * sizeof(unsigned);
    constexpr size_t second_bytes = bytes + 4096;
    constexpr unsigned grid = (n + 63) / 64;
    int device = -1;
    hipMemPool_t pool{}, current{};
    OK(hipGetDevice(&device));
    int supported = 0;
    OK(hipDeviceGetAttribute(&supported, hipDeviceAttributeMemoryPoolsSupported, device));
    CHECK(supported);
    OK(hipDeviceGetDefaultMemPool(&pool, device));
    OK(hipDeviceGetMemPool(&current, device));
    CHECK(pool && current == pool);
    OK(hipDeviceSetMemPool(device, pool));
    std::uint64_t original{}, threshold = 64ull << 20, actual{};
    OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrReleaseThreshold, &original));
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &threshold));
    OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrReleaseThreshold, &actual));
    CHECK(actual == threshold);

    std::uint64_t used{}, reserved{}, used_high{}, reserved_high{};
    auto stats = [&]() {
        OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrUsedMemCurrent, &used));
        OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrReservedMemCurrent, &reserved));
        OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrUsedMemHigh, &used_high));
        OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrReservedMemHigh, &reserved_high));
        return 0;
    };
    CHECK(stats() == 0);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(!used && !reserved && !used_high && !reserved_high);
#endif

    hipStream_t producer{}, consumer{};
    hipEvent_t ready{}, copied{};
    OK(hipStreamCreateWithFlags(&producer, hipStreamNonBlocking));
    OK(hipStreamCreateWithFlags(&consumer, hipStreamNonBlocking));
    OK(hipEventCreate(&ready));
    OK(hipEventCreate(&copied));
    unsigned *src{}, *dst{}, *result{};
    OK(hipMalloc(&result, bytes));
    OK(hipMallocAsync(reinterpret_cast<void**>(&src), bytes, producer));
    OK(hipMallocFromPoolAsync(reinterpret_cast<void**>(&dst), second_bytes, pool, consumer));
    CHECK(src && dst && src != dst);
#ifndef __HIP_PLATFORM_AMD__
    unsigned first_id{};
    OK(hipPointerGetAttribute(&first_id, HIP_POINTER_ATTRIBUTE_BUFFER_ID, src));
    CHECK(stats() == 0);
    CHECK(used == bytes + second_bytes && reserved >= used);
    CHECK(used_high >= used && reserved_high >= reserved);
#endif

    OK(hipMemsetAsync(src, 0x12, bytes, producer));
    add_scaled_index<<<grid, 64, 0, producer>>>(src, n, 3u);
    OK(hipGetLastError());
    OK(hipEventRecord(ready, producer));
    OK(hipStreamWaitEvent(consumer, ready, 0));
    OK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, consumer));
    OK(hipEventRecord(copied, consumer));
    OK(hipStreamWaitEvent(producer, copied, 0));
    OK(hipFreeAsync(src, producer));
    add_scaled_index<<<grid, 64, 0, consumer>>>(dst, n, 7u);
    OK(hipGetLastError());
    OK(hipMemcpyAsync(result, dst, bytes, hipMemcpyDeviceToDevice, consumer));
    OK(hipFreeAsync(dst, consumer));
    OK(hipStreamSynchronize(producer));
    OK(hipStreamSynchronize(consumer));
    std::vector<unsigned> host(n);
    OK(hipMemcpy(host.data(), result, bytes, hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < n; ++i) CHECK(host[i] == 0x12121212u + 10u * (i + 1u));

    CHECK(stats() == 0);
    CHECK(used == 0 && used_high >= bytes + second_bytes);
    CHECK(reserved_high >= reserved);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(reserved >= bytes + second_bytes);
    unsigned* reused{};
    OK(hipMallocFromPoolAsync(reinterpret_cast<void**>(&reused), bytes, pool, consumer));
    CHECK(reused == src);
    unsigned next_id{};
    OK(hipPointerGetAttribute(&next_id, HIP_POINTER_ATTRIBUTE_BUFFER_ID, reused));
    CHECK(next_id != first_id);
    // Capture a use of the first generation. A later allocation can
    // have the same address but must never receive the old graph's writes.
    hipGraph_t saved{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(consumer, hipStreamCaptureModeGlobal));
    OK(hipMemsetAsync(reused, 73, bytes, consumer));
    OK(hipStreamEndCapture(consumer, &saved));
    OK(hipGraphInstantiate(&exec, saved, nullptr, nullptr, 0));
    OK(hipGraphDestroy(saved));
    CHECK(hipFreeAsync(reused + 1, consumer) == hipErrorInvalidValue);
    OK(hipFreeAsync(reused, consumer));
    CHECK(hipFreeAsync(reused, consumer) == hipErrorInvalidValue);
    OK(hipStreamSynchronize(consumer));

    unsigned* replacement{};
    OK(hipMallocAsync(&replacement, bytes, pool, consumer));
    CHECK(replacement == reused);
    CHECK(hipGraphLaunch(exec, consumer) == hipErrorInvalidDevicePointer);
    OK(hipGraphExecDestroy(exec));
    OK(hipFreeAsync(replacement, consumer));
    OK(hipStreamSynchronize(consumer));

    void* invalid{};
    hipStream_t stale{};
    OK(hipStreamCreate(&stale));
    OK(hipStreamDestroy(stale));
    CHECK(hipMallocAsync(&invalid, bytes, stale) == hipErrorInvalidResourceHandle);
    OK(hipStreamBeginCapture(producer, hipStreamCaptureModeGlobal));
    CHECK(hipMallocAsync(&invalid, bytes, producer) == hipErrorStreamCaptureUnsupported);
    hipGraph_t graph{};
    CHECK(hipStreamEndCapture(producer, &graph) == hipErrorStreamCaptureInvalidated);
    CHECK(!graph);
#endif

    OK(hipMemPoolTrimTo(pool, 0));
    CHECK(stats() == 0);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(used == 0 && reserved == 0);
    CHECK(used_high >= bytes + second_bytes && reserved_high >= used_high);
    std::uint64_t zero{};
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrUsedMemHigh, &zero));
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReservedMemHigh, &zero));
    CHECK(stats() == 0 && !used_high && !reserved_high);
    CHECK(hipMemPoolSetAttribute(pool, hipMemPoolAttrUsedMemHigh, &threshold) == hipErrorInvalidValue);
    CHECK(hipGetLastError() == hipErrorInvalidValue);

    // A default stream free inherits the first blocking stream's tail.
    // Synchronizing a second blocking stream must complete that free.
    hipStream_t first{}, second{};
    OK(hipStreamCreate(&first));
    OK(hipStreamCreate(&second));
    OK(hipMallocAsync(&replacement, bytes, first));
    OK(hipMemsetAsync(replacement, 81, bytes, first));
    OK(hipFreeAsync(replacement, nullptr));
    OK(hipStreamSynchronize(second));
    CHECK(stats() == 0 && !used && reserved >= bytes);
    OK(hipMemPoolTrimTo(pool, bytes));
    CHECK(stats() == 0 && reserved >= bytes);
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &zero));
    OK(hipEventSynchronize(copied));
    CHECK(stats() == 0 && !reserved);
    OK(hipStreamDestroy(first));
    OK(hipStreamDestroy(second));
#endif
    // Cycle through more operations than the Vulkan submission window.
    // Each temporary survives its final copy without a per-iteration wait.
    constexpr unsigned rounds = 137, width = 257;
    for (unsigned i = 0; i < rounds; ++i) {
        hipStream_t stream = (i & 1u) ? consumer : producer;
        unsigned* tmp{};
        OK(hipMallocAsync(&tmp, width * sizeof(unsigned), stream));
        OK(hipMemsetAsync(tmp, 0, width * sizeof(unsigned), stream));
        add_scaled_index<<<5, 64, 0, stream>>>(tmp, width, i + 1);
        OK(hipGetLastError());
        OK(hipMemcpyAsync(result + i * width, tmp, width * sizeof(unsigned),
                          hipMemcpyDeviceToDevice, stream));
        OK(hipFreeAsync(tmp, stream));
    }
    OK(hipDeviceSynchronize());
    OK(hipMemcpy(host.data(), result, rounds * width * sizeof(unsigned), hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < rounds; ++i)
        for (unsigned j = 0; j < width; ++j)
            CHECK(host[i * width + j] == (i + 1) * (j + 1));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(stats() == 0 && !used && !reserved);
#endif
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &original));
    OK(hipFree(result));
    OK(hipEventDestroy(copied));
    OK(hipEventDestroy(ready));
    OK(hipStreamDestroy(consumer));
    OK(hipStreamDestroy(producer));
    std::puts("HIP stream-ordered allocation, event dependencies and pool accounting passed");
}
