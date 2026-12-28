#include <atomic>
#include <cstdio>
#include <cstring>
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
// Shadows only identify a global. Their host bytes are never read or written.
static int shadow, zeroShadow[3];
static const int symbolInit = 41, otherInit = 7;
static aurora::SymbolRegistration symbolA(&shadow, "shadow", sizeof(shadow), &symbolInit);
static aurora::SymbolRegistration symbolB(&shadow, "shadow", sizeof(shadow), &symbolInit);
static aurora::SymbolRegistration symbolZero(zeroShadow, "zero", sizeof(zeroShadow), nullptr);
static int checkSymbols() {
    void *a{}, *zero{};
    size_t bytes{};
    REQUIRE(!hipGetSymbolAddress(&a, shadow) && a && a == aurora::symbolAddress(&shadow));
    REQUIRE(!hipGetSymbolSize(&bytes, zeroShadow) && bytes == sizeof(zeroShadow));
    REQUIRE(!hipGetSymbolAddress(&zero, &zeroShadow[0]) || hipGetLastError() == hipErrorInvalidSymbol);
    int value = 0, row[3] = {1, 2, 3};
    REQUIRE(!hipMemcpyFromSymbol(&value, shadow, sizeof(value)) && value == 41);
    REQUIRE(!hipMemcpyFromSymbol(row, zeroShadow, sizeof(row)) && !row[0] && !row[1] && !row[2]);
    value = 9;
    REQUIRE(!hipMemcpyToSymbol(zeroShadow, &value, sizeof(value), 4));
    REQUIRE(!hipMemcpyFromSymbolAsync(row, zeroShadow, sizeof(row), 0, hipMemcpyDeviceToHost));
    REQUIRE(!hipDeviceSynchronize() && !row[0] && row[1] == 9 && !row[2]);
    REQUIRE(hipMemcpyToSymbol(zeroShadow, &value, sizeof(value), 12) == hipErrorInvalidValue);
    REQUIRE(hipMemcpyToSymbol(shadow, nullptr, sizeof(value)) == hipErrorInvalidValue);
    REQUIRE(hipMemcpyToSymbol(value, &value, sizeof(value)) == hipErrorInvalidSymbol);
    REQUIRE(!aurora::symbolAddress(&value) && hipGetLastError() == hipErrorInvalidSymbol);
    REQUIRE(hipFree(a) == hipErrorInvalidDevicePointer);

    // A captured symbol copy resolves the shared allocation.
    hipGraph_t graph;
    hipGraphNode_t node;
    hipGraphExec_t exec;
    int* out;
    REQUIRE(!hipMalloc(&out, sizeof(int)) && !hipGraphCreate(&graph, 0));
    REQUIRE(!hipGraphAddMemcpyNodeFromSymbol(&node, graph, nullptr, 0, out, &shadow, sizeof(int), 0,
                                            hipMemcpyDeviceToDevice));
    REQUIRE(!hipGraphInstantiate(&exec, graph) && !hipGraphLaunch(exec, nullptr));
    REQUIRE(!hipMemcpy(&value, out, sizeof(value), hipMemcpyDeviceToHost) && value == 41);
    REQUIRE(!hipGraphExecDestroy(exec) && !hipGraphDestroy(graph) && !hipFree(out));

    // Unloading the last registration retires the storage with its key.
    {
        aurora::SymbolRegistration temporary(&value, "temporary", sizeof(value), &symbolInit);
        REQUIRE(!hipMemcpyFromSymbol(row, value, sizeof(int)) && row[0] == 41);
    }
    aurora::SymbolRegistration temporary(&value, "temporary", sizeof(value), &otherInit);
    REQUIRE(!hipMemcpyFromSymbol(row, value, sizeof(int)) && row[0] == 7);

    auto managed = static_cast<int*>(aurora::managedSymbol("managed", sizeof(int), &symbolInit));
    REQUIRE(managed && *managed == 41 && managed == aurora::managedSymbol("managed", sizeof(int), nullptr));
    void* managedAddress{};
    REQUIRE(!hipGetSymbolAddress(&managedAddress, *managed) && managedAddress == managed);
    REQUIRE(!hipGetSymbolSize(&bytes, *managed) && bytes == sizeof(int));
    REQUIRE(hipFree(managed) == hipErrorInvalidDevicePointer);
    *managed = 5;
    REQUIRE(!hipDeviceReset() && *managed == 5);
    REQUIRE(managed == aurora::managedSymbol("managed", sizeof(int), nullptr));
    REQUIRE(!hipMemcpyFromSymbol(row, zeroShadow, sizeof(row)) && !row[1]);
    return 0;
}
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
// Graph nodes accept what the direct calls accept: single planes without a
// slice height, arrays, and fills that do not cover whole words.
static int checkGraphCopies() {
    unsigned char *a, *b, host[64];
    REQUIRE(!hipMalloc(&a, 64) && !hipMalloc(&b, 64));
    for (unsigned i = 0; i < 64; ++i) host[i] = static_cast<unsigned char>(i);
    REQUIRE(!hipMemcpy(a, host, 64, hipMemcpyHostToDevice));
    hipGraph_t graph;
    hipGraphExec_t exec;
    hipGraphNode_t fill, copy, node;
    REQUIRE(!hipGraphCreate(&graph, 0));
    hipMemsetParams set{a + 1, 1, 2, 9, 0xab, 5};
    REQUIRE(!hipGraphAddMemsetNode(&fill, graph, nullptr, 0, &set));
    hipMemcpy3DParms p{};
    p.srcPtr = make_hipPitchedPtr(a, 64, 64, 0);
    p.dstPtr = make_hipPitchedPtr(b, 64, 64, 0);
    p.extent = make_hipExtent(64, 1, 1);
    p.kind = hipMemcpyDeviceToDevice;
    REQUIRE(!hipGraphAddMemcpyNode(&copy, graph, &fill, 1, &p));
    p.srcPtr.pitch = 63;
    REQUIRE(hipGraphAddMemcpyNode(&node, graph, nullptr, 0, &p) == hipErrorInvalidPitchValue);

    auto desc = hipCreateChannelDesc<int>();
    hipArray_t array;
    int out[4]{};
    REQUIRE(!hipMallocArray(&array, &desc, 4, 2, 0));
    hipMemcpy3DParms in{}, back{}, stored{};
    in.srcPtr = make_hipPitchedPtr(b, 16, 4, 2);
    in.dstArray = array;
    in.extent = make_hipExtent(4, 2, 1);
    in.kind = hipMemcpyDeviceToDevice;
    REQUIRE(!hipGraphAddMemcpyNode(&node, graph, &copy, 1, &in));
    REQUIRE(!hipGraphMemcpyNodeGetParams(node, &stored));
    REQUIRE(stored.dstArray == array && stored.extent.width == 4 && !stored.dstPtr.ptr);
    back.srcArray = array;
    back.srcPos = make_hipPos(0, 1, 0);
    back.dstPtr = make_hipPitchedPtr(out, 16, 4, 1);
    back.extent = make_hipExtent(4, 1, 1);
    back.kind = hipMemcpyDeviceToHost;
    REQUIRE(!hipGraphAddMemcpyNode(&copy, graph, &node, 1, &back));

    REQUIRE(!hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    set.width = 6;
    REQUIRE(hipGraphExecMemsetNodeSetParams(exec, fill, &set) == hipErrorInvalidValue);
    REQUIRE(!hipGraphLaunch(exec, nullptr) && !hipDeviceSynchronize());
    for (unsigned i = 1; i < 6; ++i) host[i] = host[i + 9] = 0xab;
    REQUIRE(!hipMemcpy(a, b, 64, hipMemcpyDeviceToDevice) && !hipDeviceSynchronize());
    unsigned char result[64];
    REQUIRE(!hipMemcpy(result, a, 64, hipMemcpyDeviceToHost));
    REQUIRE(!std::memcmp(result, host, 64) && !std::memcmp(out, host + 16, 16));
    REQUIRE(!hipGraphExecDestroy(exec) && !hipGraphDestroy(graph));
    REQUIRE(!hipFreeArray(array) && !hipFree(a) && !hipFree(b));
    return 0;
}

// A poll of busy work is an answer, not an error.
static int checkPending() {
    static_cast<void>(hipGetLastError());
    std::atomic<bool> release{};
    REQUIRE(!hipLaunchHostFunc(nullptr, [](void* p) {
        while (!*static_cast<std::atomic<bool>*>(p)) std::this_thread::yield();
    }, &release));
    const auto query = hipStreamQuery(nullptr);
    const auto last = hipGetLastError();
    release = true;
    REQUIRE(query == hipErrorNotReady && last == hipSuccess && !hipDeviceSynchronize());
    return 0;
}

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
    REQUIRE(hipStreamGetFlags(nullptr, &flags) == hipErrorInvalidValue);
    REQUIRE(!hipStreamGetFlags(hipStreamLegacy, &flags) && flags == hipStreamDefault);
    unsigned* result;
    REQUIRE(!hipMallocManaged(&result, sizeof(*result)));
    *result = 0;
    REQUIRE(!hipMemsetAsync(result, 0x5a, sizeof(*result), nextStream));
    REQUIRE(!hipDeviceSynchronize() && *result == 0x5a5a5a5au);
    REQUIRE(!hipFree(result));
    REQUIRE(hipStreamSynchronize(stream) == hipErrorInvalidResourceHandle);
    REQUIRE(!hipStreamDestroy(nextStream));
    REQUIRE(!checkGraphCopies());
    REQUIRE(!checkPending());
    // Last, because it resets the device.
    REQUIRE(!checkSymbols());
    std::puts("allocation bounds, errors, handles and symbols passed");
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
