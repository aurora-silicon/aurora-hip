#include <cstdio>
#include <hip/hip_runtime.h>
#include <thread>
#include <vulkan/vulkan.h>
#include <vector>
#define REQUIRE(x)                                                                                 \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
// Compare against a second Vulkan instance. Comparing two Aurora queries
// alone would also accept an uninitialized UUID or a double-counted heap.
static int checkPhysicalDevice(const hipDeviceProp_t& device) {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create.pApplicationInfo = &app;
    VkInstance instance{};
    REQUIRE(!vkCreateInstance(&create, nullptr, &instance));
    uint32_t count{};
    REQUIRE(!vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> devices(count);
    REQUIRE(!vkEnumeratePhysicalDevices(instance, &count, devices.data()));
    bool matched = false;
    for (auto gpu : devices) {
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &id;
        vkGetPhysicalDeviceProperties2(gpu, &props);
        if (std::memcmp(id.deviceUUID, device.uuid.bytes, VK_UUID_SIZE)) continue;
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
        size_t bytes = 0;
        constexpr auto flags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
            for (uint32_t j = 0; j < memory.memoryTypeCount; ++j) {
                const auto& type = memory.memoryTypes[j];
                if (type.heapIndex == i && (type.propertyFlags & flags) == flags) {
                    bytes += memory.memoryHeaps[i].size;
                    break;
                }
            }
        }
        matched |= bytes == device.totalGlobalMem;
    }
    vkDestroyInstance(instance, nullptr);
    REQUIRE(matched);
    return 0;
}

static int checkLegacyProperties(const hipDeviceProp_t& props);
int main() {
    int count = 0;
    REQUIRE(hipGetDeviceCount(&count) == hipSuccess && count == 1);
    hipDevice_t device = -1;
    REQUIRE(hipDeviceGet(&device, 0) == hipSuccess && device == 0);
    hipDeviceProp_t props{};
    REQUIRE(!hipGetDeviceProperties(&props, device));
    REQUIRE(!checkLegacyProperties(props));
    REQUIRE(!checkPhysicalDevice(props));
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

static_assert(hipDeviceAttributeMaxSharedMemoryPerBlock == 74);
static_assert(hipDeviceAttributeUnifiedAddressing == 85);
static_assert(hipDeviceAttributeWarpSize == 87);
static_assert(hipDeviceAttributeMemoryPoolsSupported == 88);
extern "C" hipError_t legacyAttribute(int*, int, int) asm("hipDeviceGetAttribute");
#undef hipGetDeviceProperties
extern "C" hipError_t hipGetDeviceProperties(void*, int);
extern "C" hipError_t auroraHipGetDevicePropertiesV2(void*, int);
static int checkLegacyProperties(const hipDeviceProp_t& props) {
    hipDeviceProp_t legacy{};
    std::memset(legacy.uuid.bytes, 91, sizeof(legacy.uuid.bytes));
    REQUIRE(!hipGetDeviceProperties(&legacy, 0));
    REQUIRE(!std::strcmp(legacy.name, props.name));
    REQUIRE(legacy.sharedMemPerBlock == props.sharedMemPerBlock);
    for (char value : legacy.uuid.bytes) REQUIRE(value == 91);
    legacy.memoryPoolsSupported = 79;
    REQUIRE(!auroraHipGetDevicePropertiesV2(&legacy, 0));
    REQUIRE(!std::memcmp(legacy.uuid.bytes, props.uuid.bytes, sizeof(legacy.uuid.bytes)));
    REQUIRE(legacy.memoryPoolsSupported == 79);
    int pools{};
    REQUIRE(!hipDeviceGetAttribute(&pools, hipDeviceAttributeMemoryPoolsSupported, 0));
    REQUIRE(pools == 1 && props.memoryPoolsSupported == pools);
    int width{};
    REQUIRE(!legacyAttribute(&width, 88, 0) && width == props.warpSize);
    return 0;
}
