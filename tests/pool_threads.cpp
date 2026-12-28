// Concurrent streams alternate shared and private pools. Preserve a distinct copy of every fill
// so that reusing a block before its last reader retires becomes visible.
#include <hip/hip_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define OK(call) do { auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "line %d %s failed: %s\n", __LINE__, #call, hipGetErrorName(rc)); \
    std::abort(); } } while (false)

constexpr unsigned workers = 4, rounds = 96, width = 4096;

static unsigned char pattern(unsigned thread, unsigned step) {
    return static_cast<unsigned char>(thread * 53 + step * 7 + 1);
}

int main() {
    hipMemPool_t pool{};
    OK(hipDeviceGetDefaultMemPool(&pool, 0));
    uint64_t original{}, threshold = 16u << 20;
    OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrReleaseThreshold, &original));
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &threshold));
    unsigned char* history{};
    constexpr size_t bytes = workers * rounds * width;
    OK(hipMalloc(&history, bytes));
    std::array<std::thread, workers> threads;
    for (unsigned t = 0; t < workers; ++t) {
        threads[t] = std::thread([=] {
            OK(hipSetDevice(0));
            hipStream_t stream{};
            OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            hipMemPoolProps props{};
            props.allocType = hipMemAllocationTypePinned;
            props.location = {hipMemLocationTypeDevice, 0};
            hipMemPool_t local{};
            OK(hipMemPoolCreate(&local, &props));
            uint64_t keep = 4u << 20;
            OK(hipMemPoolSetAttribute(local, hipMemPoolAttrReleaseThreshold, &keep));
            for (unsigned i = 0; i < rounds; ++i) {
                auto selected = (i & 1u) ? local : pool;
                unsigned char* block{};
                OK(hipMallocFromPoolAsync(&block, width, selected, stream));
                OK(hipMemsetAsync(block, pattern(t, i), width, stream));
                auto dst = history + (t * rounds + i) * width;
                OK(hipMemcpyAsync(dst, block, width, hipMemcpyDeviceToDevice, stream));
                OK(hipFreeAsync(block, stream));
                if (i % 17 == 0) OK(hipMemPoolTrimTo(selected, 0));
            }
            // Exercise teardown with outstanding work on Aurora. The native
            // AMD runtime on gfx1151 crashed when workers did this together.
#ifndef __HIP_PLATFORM_AMD__
            OK(hipMemPoolDestroy(local));
#endif
            OK(hipStreamSynchronize(stream));
#ifdef __HIP_PLATFORM_AMD__
            OK(hipMemPoolDestroy(local));
#endif
            OK(hipStreamDestroy(stream));
        });
    }
    for (auto& thread : threads) thread.join();
    std::vector<unsigned char> out(bytes);
    OK(hipMemcpy(out.data(), history, bytes, hipMemcpyDeviceToHost));
    OK(hipFree(history));
    OK(hipMemPoolTrimTo(pool, 0));
    OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &original));
    uint64_t used{};
    OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrUsedMemCurrent, &used));
    if (used) return 1;
    for (unsigned t = 0; t < workers; ++t) {
        for (unsigned i = 0; i < rounds; ++i) {
            for (unsigned j = 0; j < width; ++j) {
                if (out[(t * rounds + i) * width + j] != pattern(t, i)) {
                    std::fprintf(stderr, "thread %u iteration %u byte %u mismatch\n", t, i, j);
                    return 1;
                }
            }
        }
    }
    std::puts("Shared pool and four private pools passed concurrent allocation and trimming");
}
