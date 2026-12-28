// Exercise page-granular hints across host and device access to one buffer.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void scale(unsigned* words, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) words[i] = 3u * words[i] + 7u;
}

int main() {
    const size_t page = getpagesize();
    const size_t bytes = page * 16;
    unsigned* words{};
    OK(hipMallocManaged(&words, bytes));
    auto raw = reinterpret_cast<unsigned char*>(words);
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    auto read = [&](hipMemRangeAttribute attr, const void* p, size_t n) {
        int value = 123;
        if (hipMemRangeGetAttribute(&value, sizeof(value), attr, p, n)) return 999;
        return value;
    };
    constexpr auto mostly = hipMemRangeAttributeReadMostly;
    constexpr auto preferred = hipMemRangeAttributePreferredLocation;
    constexpr auto fetched = hipMemRangeAttributeLastPrefetchLocation;
    CHECK(read(mostly, words, bytes) == 0);
    CHECK(read(preferred, words, bytes) == hipInvalidDeviceId);
    CHECK(read(fetched, words, bytes) == hipInvalidDeviceId);
    for (size_t i = 0; i < bytes / 4; ++i) words[i] = i;
    hipMemLocation gpu{hipMemLocationTypeDevice, 0}, cpu{hipMemLocationTypeHost, 0};
    OK(hipMemAdvise_v2(words, bytes, hipMemAdviseSetPreferredLocation, gpu));
    OK(hipMemAdvise(words, bytes, hipMemAdviseSetAccessedBy, 0));
    OK(hipMemAdvise(words, bytes, hipMemAdviseSetReadMostly, 0));
    OK(hipMemPrefetchAsync(words, bytes, 0, stream));
    OK(hipStreamSynchronize(stream));
    int rm{}, dest{}, last{}, access[3]{}, mode = -1;
    void* out[] = {&rm, &dest, &last, access, &mode};
    size_t sizes[] = {sizeof(rm), sizeof(dest), sizeof(last), sizeof(access), sizeof(mode)};
    hipMemRangeAttribute attrs[] = {mostly, preferred, fetched, hipMemRangeAttributeAccessedBy,
                                     hipMemRangeAttributeCoherencyMode};
    OK(hipMemRangeGetAttributes(out, sizes, attrs, 5, words, bytes));
    CHECK(rm == 1 && dest == 0 && last == 0 && mode == hipMemRangeCoherencyModeFineGrain);
    CHECK(access[0] == 0 && access[1] == hipInvalidDeviceId && access[2] == hipInvalidDeviceId);
    OK(hipMemAdvise(words, bytes, hipMemAdviseUnsetReadMostly, 0));
    scale<<<unsigned((bytes / 4 + 127) / 128), 128, 0, stream>>>(words, unsigned(bytes / 4));
    OK(hipGetLastError());
    OK(hipMemPrefetchAsync_v2(words, bytes, cpu, 0, stream));
    OK(hipStreamSynchronize(stream));
    CHECK(read(fetched, words, bytes) == hipCpuDeviceId);
    for (size_t i = 0; i < bytes / 4; ++i) CHECK(words[i] == 3 * i + 7);

#ifndef __HIP_PLATFORM_AMD__
    // Align relative to the actual mapping, including a possible partial first page.
    auto base = raw + page - reinterpret_cast<uintptr_t>(raw) % page;
    OK(hipMemAdvise(base + page - 1, 2, hipMemAdviseSetReadMostly, 0));
    CHECK(read(mostly, base, 2 * page) == 1);
    CHECK(read(mostly, base, 2 * page + 1) == 0);
    OK(hipMemAdvise(base + page, 1, hipMemAdviseSetPreferredLocation, hipCpuDeviceId));
    CHECK(read(preferred, base, page) == 0);
    CHECK(read(preferred, base, page + 1) == hipInvalidDeviceId);
    CHECK(read(preferred, base + page, page) == hipCpuDeviceId);
    OK(hipMemAdvise(base + page, 1, hipMemAdviseSetAccessedBy, hipCpuDeviceId));
    OK(hipMemRangeGetAttribute(access, sizeof(access), attrs[3], base + page, page));
    CHECK(access[0] == 0 && access[1] == hipCpuDeviceId && access[2] == hipInvalidDeviceId);
    OK(hipMemAdvise(base, 1, hipMemAdviseUnsetAccessedBy, 0));
    OK(hipMemRangeGetAttribute(access, sizeof(access), attrs[3], base, 2 * page));
    CHECK(access[0] == hipInvalidDeviceId && access[1] == hipInvalidDeviceId);
#else
    auto base = raw;
#endif
    void* ranges[] = {base, base + page, base + page * 2};
    size_t lengths[] = {page, page, page}, indices[] = {0, 2};
    hipMemLocation destinations[] = {gpu, cpu};
    OK(hipMemPrefetchBatchAsync(ranges, lengths, 3, destinations, indices, 2, 0, stream));
    OK(hipStreamSynchronize(stream));
    CHECK(read(fetched, base, 2 * page) == 0);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(read(fetched, base, 3 * page) == hipInvalidDeviceId);
#endif
    CHECK(read(fetched, base + 2 * page, page) == hipCpuDeviceId);
#ifndef __HIP_PLATFORM_AMD__
    lengths[2] = SIZE_MAX;
    destinations[0] = cpu;
    CHECK(hipMemPrefetchBatchAsync(ranges, lengths, 3, destinations, indices, 2, 0, stream)
          == hipErrorInvalidValue);
    CHECK(read(fetched, base, 2 * page) == 0);
    rm = 91;
    sizes[4] = 1;
    CHECK(hipMemRangeGetAttributes(out, sizes, attrs, 5, words, bytes) == hipErrorInvalidValue);
    CHECK(rm == 91);
    CHECK(hipMemPrefetchAsync_v2(base, 1, gpu, 1, stream) == hipErrorInvalidValue);
    CHECK(hipMemPrefetchAsync(raw + bytes - 1, 2, 0) == hipErrorInvalidValue);
    CHECK(hipMemAdvise(base, 0, hipMemAdviseSetReadMostly, 0) == hipErrorInvalidValue);
    CHECK(hipMemAdvise(base, page, hipMemAdviseSetCoarseGrain, 0) == hipErrorNotSupported);
    CHECK(hipMemPrefetchAsync(words, bytes, 1) == hipErrorInvalidDevice);
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(hipMemPrefetchAsync(words, bytes, 0, stream) == hipErrorStreamCaptureUnsupported);
    hipGraph_t graph{};
    CHECK(hipStreamEndCapture(stream, &graph) == hipErrorStreamCaptureInvalidated);
    CHECK(!graph);
#endif
    OK(hipStreamDestroy(stream));
    OK(hipFree(words));
    std::puts("Managed memory advice, range attributes and prefetch passed");
}
