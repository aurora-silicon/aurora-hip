// Explicit allocations and implicit current-pool selection must stay separate.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) do { auto rc = (x); if (rc) { std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, hipGetErrorName(rc)); return 1; } } while (false)

int main() {
    hipMemPoolProps props{};
    props.allocType = hipMemAllocationTypePinned;
    props.handleTypes = hipMemHandleTypeNone;
    props.location = {hipMemLocationTypeDevice, 0};
    hipMemPool_t first{}, second{}, original{}, active{};
    OK(hipDeviceGetDefaultMemPool(&original, 0));
    OK(hipMemPoolCreate(&first, &props));
    OK(hipMemPoolCreate(&second, &props));
    CHECK(first && second && first != second && first != original);
    hipMemAccessFlags access{};
    OK(hipMemPoolGetAccess(&access, first, &props.location));
    CHECK(access == hipMemAccessFlagsProtReadWrite);
    hipMemAccessDesc desc{props.location, access};
    OK(hipMemPoolSetAccess(first, &desc, 1));
    OK(hipDeviceSetMemPool(0, first));
    OK(hipDeviceGetMemPool(&active, 0));
    CHECK(active == first);
    OK(hipDeviceGetDefaultMemPool(&active, 0));
    CHECK(active == original);

    uint64_t threshold = 16u << 20;
    OK(hipMemPoolSetAttribute(first, hipMemPoolAttrReleaseThreshold, &threshold));
    OK(hipMemPoolSetAttribute(second, hipMemPoolAttrReleaseThreshold, &threshold));
    hipStream_t stream{};
    OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    constexpr size_t bytes = 1u << 18;
    unsigned char *a{}, *b{}, *output{};
    OK(hipMalloc(&output, bytes));
    OK(hipMallocAsync(&a, bytes, stream));
    OK(hipMallocFromPoolAsync(&b, 2 * bytes, second, stream));
    OK(hipMemsetAsync(a, 59, bytes, stream));
    OK(hipMemcpyAsync(b, a, bytes, hipMemcpyDeviceToDevice, stream));
    OK(hipStreamSynchronize(stream));
    uint64_t used{}, other{};
    OK(hipMemPoolGetAttribute(first, hipMemPoolAttrUsedMemCurrent, &used));
    OK(hipMemPoolGetAttribute(second, hipMemPoolAttrUsedMemCurrent, &other));
    CHECK(used >= bytes && other >= 2 * bytes);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(used == bytes && other == 2 * bytes);
    hipMemPool_t owner{};
    OK(hipPointerGetAttribute(&owner, HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, a + 7));
    CHECK(owner == first);
    OK(hipPointerGetAttribute(&owner, HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, b));
    CHECK(owner == second);
    OK(hipPointerGetAttribute(&owner, HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE, output));
    CHECK(!owner);
#endif
    OK(hipFreeAsync(a, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemPoolTrimTo(first, 0));
    OK(hipMemPoolGetAttribute(first, hipMemPoolAttrUsedMemCurrent, &used));
    CHECK(!used);
    OK(hipMemPoolGetAttribute(second, hipMemPoolAttrUsedMemCurrent, &used));
    CHECK(used == other);
    OK(hipMemPoolDestroy(first));
    OK(hipDeviceGetMemPool(&active, 0));
    CHECK(active == original);
    OK(hipMemcpyAsync(output, b, bytes, hipMemcpyDeviceToDevice, stream));
    OK(hipFreeAsync(b, stream));
    OK(hipMemPoolDestroy(second));
    OK(hipStreamSynchronize(stream));
    std::vector<unsigned char> host(bytes);
    OK(hipMemcpy(host.data(), output, bytes, hipMemcpyDeviceToHost));
    for (auto value : host) CHECK(value == 59);

#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipMemPoolDestroy(original) == hipErrorInvalidValue);
    CHECK(hipDeviceSetMemPool(0, first) == hipErrorInvalidValue);
    CHECK(hipMemPoolTrimTo(second, 0) == hipErrorInvalidValue);
    CHECK(hipMallocFromPoolAsync(&a, bytes, first, stream) == hipErrorInvalidValue && !a);
    props.maxSize = 2 * bytes;
    OK(hipMemPoolCreate(&active, &props));
    CHECK(active != first && active != second);
    OK(hipMemPoolSetAttribute(active, hipMemPoolAttrReleaseThreshold, &threshold));
    OK(hipMallocFromPoolAsync(&a, bytes, active, stream));
    CHECK(hipMallocFromPoolAsync(&b, bytes + 1, active, stream) == hipErrorOutOfMemory && !b);
    OK(hipFreeAsync(a, stream));
    OK(hipStreamSynchronize(stream));
    // Evict the smaller idle block to satisfy the larger request.
    OK(hipMallocFromPoolAsync(&b, 2 * bytes, active, stream));
    OK(hipMemPoolDestroy(active));
    OK(hipMemsetAsync(b, 31, bytes, stream));
    OK(hipMemcpyAsync(output, b, bytes, hipMemcpyDeviceToDevice, stream));
    OK(hipFreeAsync(b, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(host.data(), output, bytes, hipMemcpyDeviceToHost));
    for (auto value : host) CHECK(value == 31);
    props.handleTypes = hipMemHandleTypePosixFileDescriptor;
    CHECK(hipMemPoolCreate(&active, &props) == hipErrorNotSupported);
    props.handleTypes = hipMemHandleTypeNone;
    props.reserved[0] = 1;
    CHECK(hipMemPoolCreate(&active, &props) == hipErrorInvalidValue);
#endif
    OK(hipFree(output));
    OK(hipStreamDestroy(stream));
    std::puts("Independent memory pools, selection and asynchronous destruction passed");
}
