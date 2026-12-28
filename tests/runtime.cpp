#include <cstdio>
#include <hip/hip_runtime.h>
#include <thread>
#define REQUIRE(x)                                                                                 \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
static int checkLegacyProperties(const hipDeviceProp_t& props);
int main() {
    int count = 0;
    REQUIRE(hipGetDeviceCount(&count) == hipSuccess && count == 1);
    hipDevice_t device = -1;
    REQUIRE(hipDeviceGet(&device, 0) == hipSuccess && device == 0);
    hipDeviceProp_t props{};
    REQUIRE(!hipGetDeviceProperties(&props, device));
    REQUIRE(!checkLegacyProperties(props));
    hipUUID uuid{};
    REQUIRE(hipDeviceGetUuid(nullptr, 0) == hipErrorInvalidValue);
    REQUIRE(hipDeviceGetUuid(&uuid, 1) == hipErrorInvalidDevice);
    REQUIRE(!hipDeviceGetUuid(&uuid, device));
    REQUIRE(!std::memcmp(&uuid, &props.uuid, sizeof(uuid)));
    int value;
    REQUIRE(!hipDeviceGetAttribute(&value, hipDeviceAttributeWarpSize, device));
    REQUIRE(value == props.warpSize && value > 0);
    REQUIRE(!hipDeviceGetAttribute(&value, hipDeviceAttributeMaxGridDimY, device));
    REQUIRE(value == props.maxGridSize[1] && value > 0);
    REQUIRE(!hipDeviceGetAttribute(&value, hipDeviceAttributeMaxBlockDimZ, device));
    REQUIRE(value == props.maxThreadsDim[2] && value > 0);
    REQUIRE(hipDeviceGetAttribute(&value, hipDeviceAttributeIntegrated, 1) ==
            hipErrorInvalidDevice);
    char name[3] = {};
    REQUIRE(!hipDeviceGetName(name, 3, device) && !name[2] && name[0] == props.name[0]);
    size_t total;
    REQUIRE(!hipDeviceTotalMem(&total, device) && total == props.totalGlobalMem && total > 0);
    std::printf("%s: subgroup %d, coherent heap %zu MiB, FP16 %d\n", props.name, props.warpSize,
                total >> 20, props.hasHalf);
    REQUIRE(hipSetDevice(1) == hipErrorInvalidDevice);
    REQUIRE(hipPeekAtLastError() == hipErrorInvalidDevice);
    hipError_t other = hipErrorUnknown;
    std::thread worker([&] { other = hipGetLastError(); });
    worker.join();
    REQUIRE(other == hipSuccess && hipGetLastError() == hipErrorInvalidDevice);
    REQUIRE(hipGetLastError() == hipSuccess);
    char* p;
    REQUIRE(hipMalloc(&p, 0) == hipSuccess && !p);
    REQUIRE(hipMalloc(&p, 17) == hipSuccess);
    void* base;
    size_t size;
    REQUIRE(hipMemGetAddressRange(&base, &size, p + 16) == hipSuccess && base == p && size == 17);
    REQUIRE(hipMemset(p + 16, 42, 2) == hipErrorInvalidValue);
    REQUIRE(hipMemsetAsync(p + 1, 42, 16) == hipSuccess);
    char host[16];
    REQUIRE(hipMemcpy(host, p + 1, 16, hipMemcpyDefault) == hipSuccess);
    for (auto ch : host)
        REQUIRE(ch == 42);
    REQUIRE(hipMemcpy(host, p + 2, 16, hipMemcpyDeviceToHost) == hipErrorInvalidValue);
    REQUIRE(hipMemcpy(host, p, 1, hipMemcpyHostToDevice) == hipErrorInvalidMemcpyDirection);
    REQUIRE(hipFree(p + 1) == hipErrorInvalidDevicePointer);
    REQUIRE(hipFree(p) == hipSuccess && hipFree(nullptr) == hipSuccess);
    REQUIRE(hipFree(p) == hipErrorInvalidDevicePointer);
    hipEvent_t event;
    REQUIRE(hipEventCreate(&event) == hipSuccess);
    REQUIRE(hipEventQuery(event) == hipSuccess);
    REQUIRE(hipEventDestroy(event) == hipSuccess);
    hipEvent_t nextEvent;
    REQUIRE(!hipEventCreate(&nextEvent));
    REQUIRE(hipEventQuery(event) == hipErrorInvalidResourceHandle);
    REQUIRE(!hipEventDestroy(nextEvent));
    hipStream_t stream;
    REQUIRE(hipStreamCreate(&stream) == hipSuccess);
    REQUIRE(hipStreamDestroy(stream) == hipSuccess);
    hipStream_t nextStream;
    REQUIRE(hipStreamCreateWithFlags(&nextStream, 2) == hipErrorInvalidValue);
    REQUIRE(!hipStreamCreateWithFlags(&nextStream, hipStreamNonBlocking));
    unsigned flags = 0;
    REQUIRE(!hipStreamGetFlags(nextStream, &flags) && flags == hipStreamNonBlocking);
    REQUIRE(!hipStreamGetFlags(nullptr, &flags) && flags == hipStreamDefault);
    unsigned* result;
    REQUIRE(!hipMallocManaged(&result, sizeof(*result)));
    *result = 0;
    REQUIRE(!hipMemsetAsync(result, 0x5a, sizeof(*result), nextStream));
    REQUIRE(!hipDeviceSynchronize() && *result == 0x5a5a5a5au);
    REQUIRE(!hipFree(result));
    REQUIRE(hipStreamSynchronize(stream) == hipErrorInvalidResourceHandle);
    REQUIRE(!hipStreamDestroy(nextStream));
    std::puts("allocation bounds, errors and handles passed");
}

#undef hipGetDeviceProperties
extern "C" hipError_t hipGetDeviceProperties(void*, int);
static int checkLegacyProperties(const hipDeviceProp_t& props) {
    hipDeviceProp_t legacy{};
    std::memset(legacy.uuid.bytes, 91, sizeof(legacy.uuid.bytes));
    REQUIRE(!hipGetDeviceProperties(&legacy, 0));
    REQUIRE(!std::strcmp(legacy.name, props.name));
    REQUIRE(legacy.sharedMemPerBlock == props.sharedMemPerBlock);
    for (char value : legacy.uuid.bytes) REQUIRE(value == 91);
    return 0;
}
