// Inspect suballocations through the public driver and runtime APIs.
#include <hip/hip_runtime.h>
#include <hip/driver_types.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) do { auto rc = (x); if (rc) { std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, hipGetErrorName(rc)); return 1; } } while (false)

int main() {
    hipUUID uuid{};
    hipDeviceProp_t props{};
    OK(hipDeviceGetUuid(&uuid, 0));
    OK(hipGetDeviceProperties(&props, 0));
    CHECK(!std::memcmp(uuid.bytes, props.uuid.bytes, sizeof(uuid.bytes)));
    char luid[8] = {17};
    unsigned mask = 91;
    CHECK(hipDeviceGetLuid(luid, &mask, 0) == hipErrorNotSupported);
    CHECK(luid[0] == 17 && mask == 91);
    constexpr size_t bytes = 1024 * 1024 + 19;
    size_t initial{}, total{}, available{}, capacity{};
    OK(hipMemGetInfo(&initial, &total));
    CHECK(initial <= total && total > 0);
    unsigned char *p[3]{};
    OK(hipMalloc(&p[0], bytes));
    OK(hipMallocManaged(&p[1], bytes));
    OK(hipHostMalloc(&p[2], bytes));
    OK(hipMemGetInfo(&available, &capacity));
    CHECK(available <= capacity && total == capacity);
    unsigned ids[3]{};
    for (int k = 0; k < 3; ++k) {
        auto ptr = p[k] + 11;
        unsigned size = 0, id = 0;
        int device = -1;
        void *base{}, *alias{};
        bool managed = false, mapped = false;
        hipMemoryType kind{};
        hipPointer_attribute attrs[] = {
            HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR, HIP_POINTER_ATTRIBUTE_RANGE_SIZE,
            HIP_POINTER_ATTRIBUTE_DEVICE_POINTER, HIP_POINTER_ATTRIBUTE_BUFFER_ID,
            HIP_POINTER_ATTRIBUTE_MEMORY_TYPE, HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
            HIP_POINTER_ATTRIBUTE_IS_MANAGED, HIP_POINTER_ATTRIBUTE_MAPPED};
        void* results[] = {&base, &size, &alias, &id, &kind, &device, &managed, &mapped};
        OK(hipDrvPointerGetAttributes(8, attrs, results, ptr));
        CHECK(base == p[k] && size == bytes && alias == ptr);
        CHECK(kind == (k ? hipMemoryTypeHost : hipMemoryTypeDevice));
        CHECK(managed == (k == 1) && mapped && device == 0);
        OK(hipPointerGetAttribute(&ids[k], HIP_POINTER_ATTRIBUTE_BUFFER_ID, p[k] + bytes - 1));
        CHECK(ids[k] == id);
        if (k) {
            void* host{};
            OK(hipPointerGetAttribute(&host, HIP_POINTER_ATTRIBUTE_HOST_POINTER, ptr));
            CHECK(host == ptr);
        }
    }
    CHECK(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2]);
#ifndef __HIP_PLATFORM_AMD__
    size_t deviceBytes{};
    OK(hipDeviceTotalMem(&deviceBytes, 0));
    CHECK(total == deviceBytes && total - available >= 3 * bytes);
    if (std::getenv("AURORA_HIP_DISABLE_MEMORY_BUDGET"))
        CHECK(initial >= available + 3 * bytes);
    unsigned value = 99;
    void* data[] = {&value, nullptr};
    hipPointer_attribute attrs[] = {HIP_POINTER_ATTRIBUTE_RANGE_SIZE, HIP_POINTER_ATTRIBUTE_MAPPED};
    CHECK(hipDrvPointerGetAttributes(2, attrs, data, p[0]) == hipErrorInvalidValue);
    CHECK(value == 99);
    CHECK(hipPointerGetAttribute(&value, HIP_POINTER_ATTRIBUTE_CONTEXT, p[0]) == hipErrorNotSupported);
    CHECK(hipPointerGetAttribute(&value, HIP_POINTER_ATTRIBUTE_RANGE_SIZE, p[0] + bytes) == hipErrorInvalidValue);
    CHECK(hipMemGetInfo(nullptr, &capacity) == hipErrorInvalidValue);
#endif
    OK(hipFree(p[0]));
    OK(hipFree(p[1]));
    OK(hipHostFree(p[2]));
    OK(hipMemGetInfo(&available, &capacity));
#ifndef __HIP_PLATFORM_AMD__
    if (std::getenv("AURORA_HIP_DISABLE_MEMORY_BUDGET")) {
        CHECK(available == initial);
        // Count each Vulkan reservation exactly once as ownership moves
        // from the live pointer table to pending frees and the idle cache.
        hipMemPool_t pool{};
        OK(hipDeviceGetDefaultMemPool(&pool, 0));
        uint64_t threshold = 8u << 20, reserved{};
        OK(hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold, &threshold));
        OK(hipMallocAsync(&p[0], bytes, nullptr));
        OK(hipMemPoolGetAttribute(pool, hipMemPoolAttrReservedMemCurrent, &reserved));
        CHECK(reserved >= bytes);
        OK(hipMemGetInfo(&available, &capacity));
        CHECK(initial - available == reserved);
        OK(hipMemsetAsync(p[0], 11, bytes - 3, nullptr));
        OK(hipFreeAsync(p[0], nullptr));
        OK(hipMemGetInfo(&available, &capacity));
        CHECK(initial - available == reserved);
        OK(hipDeviceSynchronize());
        OK(hipMemGetInfo(&available, &capacity));
        CHECK(initial - available == reserved);
        OK(hipMemPoolTrimTo(pool, 0));
        OK(hipMemGetInfo(&available, &capacity));
        CHECK(available == initial);
    }
#endif
    std::puts("Memory budget and driver pointer attributes passed");
}
