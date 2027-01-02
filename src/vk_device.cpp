// Vulkan device discovery, hardware topology probing, memory-type selection,
// and hipDeviceProp_t snapshot population.
#include "vk_device.hpp"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <new>
#include <string>
#include <sys/stat.h>
#include <vector>

// Prefer a CPU-cached local mapping when the same heap serves both processors.
// On discrete GPUs preserve the VRAM (device) and cached GTT (host) preferences.
uint32_t aurora::bufferMemoryType(const VkPhysicalDeviceMemoryProperties& memory, uint32_t allowed,
                                  hipMemoryType type, unsigned allocationFlags) {
    constexpr VkMemoryPropertyFlags coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const auto preferred = type == hipMemoryTypeDevice ? local : cached;
    const char* legacy = std::getenv("AURORA_HIP_UMA_UNCACHED");
    const bool preferBoth = !(allocationFlags & (hipHostMallocWriteCombined | hipHostMallocUncached)) &&
                            !(legacy && !std::strcmp(legacy, "1"));
    for (auto extra : {local | cached, preferred, 0u}) {
        if (!preferBoth && extra == (local | cached)) continue;
        const auto wanted = coherent | extra;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((allowed & (1u << i)) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted)
                return i;
    }
    return UINT32_MAX;
}

namespace {
// Linux DT cells are big endian. A mask can span several cells on Ultra.
// Probe once at device initialization, never on the property-query hot path.
bool dtNodeEnabled(const std::string& path) {
    const std::string statusPath = path + "/status";
    struct stat st{};
    if (::stat(statusPath.c_str(), &st) != 0) return errno == ENOENT;
    std::ifstream file(statusPath, std::ios::binary);
    if (!file) return false;
    char buf[33];
    file.read(buf, sizeof(buf));
    auto n = file.gcount();
    if (!file.eof() || file.bad()) return false;
    while (n > 0 && buf[n - 1] == '\0') --n;
    const std::string status(buf, static_cast<size_t>(n));
    return status == "okay" || status == "ok";
}

bool validDtAliasPath(const std::string& alias) {
    if (alias.size() < 2 || alias[0] != '/' || alias.back() == '/' ||
        alias.find('\0') != std::string::npos)
        return false;
    size_t pos = 1;
    while (pos < alias.size()) {
        size_t slash = alias.find('/', pos);
        size_t end = (slash == std::string::npos) ? alias.size() : slash;
        size_t len = end - pos;
        if (len == 0) return false;
        if ((len == 1 && alias[pos] == '.') ||
            (len == 2 && alias[pos] == '.' && alias[pos + 1] == '.'))
            return false;
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return true;
}

std::string escapeGlobPrefix(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\' || c == '*' || c == '?' || c == '[' || c == ']') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

std::string dtAliasGpuPath(const std::string& prefix) {
    std::ifstream file(prefix + "/aliases/gpu", std::ios::binary);
    if (!file) return {};
    char buf[257];
    file.read(buf, sizeof(buf));
    auto n = file.gcount();
    if (!file.eof() || file.bad() || n <= 0) return {};
    while (n > 0 && buf[n - 1] == '\0') --n;
    std::string alias(buf, static_cast<size_t>(n));
    if (!validDtAliasPath(alias)) return {};
    return prefix + alias;
}

unsigned probeGpuNode(const std::string& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return 0;
    if (!dtNodeEnabled(path)) return 0;
    // Prefer core-mask properties over num-cores so binned GPUs report active cores.
    for (auto name : {"/apple,core-mask", "/core-mask", "/apple,num-cores", "/num-cores"}) {
        std::ifstream file(path + name, std::ios::binary);
        if (!file) continue;
        unsigned char data[33];
        file.read(reinterpret_cast<char*>(data), sizeof(data));
        auto n = file.gcount();
        if (!file.eof() || file.bad() || !n || n % 4) continue;
        if (std::strstr(name, "mask")) {
            unsigned value = 0;
            for (std::streamsize j = 0; j < n; ++j) value += __builtin_popcount(data[j]);
            if (value) return value;
        } else if (n == 4) {
            uint32_t value = 0;
            for (std::streamsize j = 0; j < n; ++j) value = (value << 8) | data[j];
            if (value && value <= INT32_MAX) return value;
        }
    }
    return 0;
}

unsigned probeDtRoot(const char* root) {
    if (!root || !root[0]) return 0;
    std::string base(root);
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    const std::string prefix = (base == "/") ? "" : base;

    if (auto alias = dtAliasGpuPath(prefix); !alias.empty()) {
        if (unsigned count = probeGpuNode(alias)) return count;
    }

    // T6040/T6041 place gpu@* directly at DT root; other Apple SoCs use soc*/gpu@*.
    const std::string globPrefix = escapeGlobPrefix(prefix);
    for (auto suffix : {"/gpu@*", "/soc*/gpu@*"}) {
        glob_t nodes{};
        unsigned count = 0;
        const std::string pattern = globPrefix + suffix;
        if (!glob(pattern.c_str(), 0, nullptr, &nodes)) {
            for (size_t i = 0; i < nodes.gl_pathc && !count; ++i)
                count = probeGpuNode(nodes.gl_pathv[i]);
        }
        globfree(&nodes);
        if (count) return count;
    }
    return 0;
}

// On AMD Linux, KFD publishes the ISA version and memory clock outside
// Vulkan. Match by PCI address, never by the order of the two enumerations.
void readTopology(aurora::VulkanDevice& dev) {
    if (dev.props.vendorID != 0x1002) return;
    for (unsigned i = 0; ; ++i) {
        auto node = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(i);
        std::ifstream input(node + "/properties");
        if (!input) break;
        unsigned domain = UINT32_MAX, location = UINT32_MAX, target = 0, mhz = 0;
        std::string key;
        uint64_t value;
        while (input >> key >> value) {
            if (key == "domain") domain = value;
            if (key == "location_id") location = value;
            if (key == "gfx_target_version") target = value;
            if (key == "max_engine_clk_fcompute") mhz = value;
        }
        if (!target || domain != dev.pci.pciDomain ||
            location != ((dev.pci.pciBus << 8) | (dev.pci.pciDevice << 3) | dev.pci.pciFunction))
            continue;
        dev.gfx = target;
        dev.coreMHz = mhz;
        std::ifstream bank(node + "/mem_banks/0/properties");
        while (bank >> key >> value) {
            if (key == "width") dev.busWidth = value;
            if (key == "mem_clk_max") dev.memoryMHz = value;
        }
        break;
    }
}
} // namespace

unsigned aurora::appleTreeCores(const char* root) {
    if (root) return probeDtRoot(root);
    for (auto base : {"/sys/firmware/devicetree/base", "/proc/device-tree"}) {
        if (unsigned count = probeDtRoot(base)) return count;
    }
    return 0;
}

unsigned aurora::resolveComputeUnits(uint32_t vendorId, unsigned amdCores, unsigned nvSMs,
                                     const char* deviceName, const char* dtRoot) {
    if (amdCores) return amdCores;
    if (nvSMs) return nvSMs;
    if (vendorId == 0x106b) {
        if (unsigned tree = appleTreeCores(dtRoot)) return tree;
        return appleGpuCores(deviceName);
    }
    return 0;
}

// Borealis reports the GPU family (e.g. "Apple G17C (B1)", "Apple M4 Max (G16C B0)",
// or "Apple A18 Pro (G17P B0)"). These are full-die fallback estimates used only
// when Vulkan core/SM properties and Linux DT core masks are unavailable.
unsigned aurora::appleGpuCores(const char* name) {
    if (!name) return 0;
    static constexpr unsigned cores[][5] = {
        // P, G, S, C, D
        {4, 8, 16, 32, 64},  // G13
        {5, 10, 19, 38, 76}, // G14
        {5, 10, 18, 40, 80}, // G15
        {6, 10, 20, 40, 64}, // G16
        {6, 10, 20, 40, 80}, // G17
        {0, 12, 0, 0, 0},    // G18
    };
    constexpr char variants[] = "PGSCD";
    for (const char* family = name; (family = std::strstr(family, "G1")); ++family) {
        if (family != name && family[-1] != ' ' && family[-1] != '(') continue;
        if (family[2] < '3' || family[2] > '8' || !family[3]) continue;
        const char* variant = std::strchr(variants, family[3]);
        if (!variant) continue;
        if (family[4] && family[4] != ' ' && family[4] != '(' && family[4] != ')') continue;
        if (unsigned count = cores[family[2] - '3'][variant - variants]) return count;
    }
    return 0;
}

namespace aurora {

unsigned VulkanDevice::computeUnits() const {
    if (const char* env = std::getenv("AURORA_HIP_CU_COUNT")) {
        const char* end = env + std::strlen(env);
        int units{};
        auto parsed = std::from_chars(env, end, units);
        if (parsed.ec == std::errc{} && parsed.ptr == end && units > 0) return units;
    }
    return std::max(1u, detectedUnits);
}

void VulkanDevice::destroy() {
    if (device) {
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
    if (instance) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
}

hipError_t VulkanDevice::init() {
    *this = VulkanDevice{};
    bool ok = false;
    struct Cleanup {
        VulkanDevice& dev;
        bool& ok;
        ~Cleanup() {
            if (!ok) dev.destroy();
        }
    } cleanup{*this, ok};
    try {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Aurora HIP";
        uint32_t version = VK_API_VERSION_1_1;
        if (vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_1)
            return hipErrorInitializationError;
        app.apiVersion = std::min(version, VK_API_VERSION_1_3);
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        if (vkCreateInstance(&ci, nullptr, &instance))
            return hipErrorInitializationError;
        uint32_t n = 0;
        if (vkEnumeratePhysicalDevices(instance, &n, nullptr) || !n)
            return hipErrorNoDevice;
        std::vector<VkPhysicalDevice> devices(n);
        if (vkEnumeratePhysicalDevices(instance, &n, devices.data()))
            return hipErrorInitializationError;
        for (auto gpu : devices) {
            vkGetPhysicalDeviceProperties(gpu, &props);
            if (props.apiVersion < VK_API_VERSION_1_1)
                continue;
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
            std::vector<VkQueueFamilyProperties> families(n);
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families.data());
            for (family = 0; family < n; ++family) {
                if (!(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
                    continue;
                float priority = 1;
                VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
                qc.queueFamilyIndex = family;
                qc.queueCount = 1;
                qc.pQueuePriorities = &priority;
                VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
                dc.queueCreateInfoCount = 1;
                dc.pQueueCreateInfos = &qc;
                // Storage is core in Vulkan 1.1. FP16 arithmetic is core
                // in 1.2 and can be advertised as a 1.1 extension.
                constexpr const char* extension = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
                const bool core =
                    app.apiVersion >= VK_API_VERSION_1_2 && props.apiVersion >= VK_API_VERSION_1_2;
                bool advertised = core, hasPci = false, hasCores = false, hasSMs = false;
                const bool core13 = std::min(app.apiVersion, props.apiVersion) >= VK_API_VERSION_1_3;
                bool bdaAvailable = core, storage8Available = core, scalarAvailable = core;
                bool maintenance4Available = core13;
                bool sizeControl = core13;
                bool hasCoopExt = false;
                bool hasCoop2Ext = false;
                bool hasBfloatExt = false, hasFloat8Ext = false;
                constexpr const char* float8Name = "VK_EXT_shader_float8";
                bool hasVmmExt = core, hasAtomic64 = core;
                bool hasExtMemFd = false, hasExtMemDmaBuf = false, hasQueueFamilyForeign = false;
                bool hasExtSemFd = false, hasExtMemHost = false;
                bool hasPageableExt = false, hasMemoryPriorityExt = false;
                uint32_t extensions = 0;
                if (!vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensions, nullptr)) {
                    std::vector<VkExtensionProperties> list(extensions);
                    if (!vkEnumerateDeviceExtensionProperties(gpu, nullptr, &extensions,
                                                              list.data()))
                        for (const auto& ext : list) {
                            bdaAvailable |= !std::strcmp(ext.extensionName, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
                            storage8Available |= !std::strcmp(ext.extensionName, VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
                            scalarAvailable |= !std::strcmp(ext.extensionName, VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
                            sizeControl |= !std::strcmp(ext.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
                            maintenance4Available |= !std::strcmp(ext.extensionName, VK_KHR_MAINTENANCE_4_EXTENSION_NAME);
                            hasPci |= std::strcmp(ext.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0;
                            hasCores |= std::strcmp(ext.extensionName, VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME) == 0;
                            hasSMs |= std::strcmp(ext.extensionName, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME) == 0;
                            advertised |= std::strcmp(ext.extensionName, extension) == 0;
                            hasBudget |= std::strcmp(ext.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
                            hasCoopExt |= std::strcmp(ext.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
                            hasCoop2Ext |= std::strcmp(ext.extensionName, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME) == 0;
                            hasFloat8Ext |= !std::strcmp(ext.extensionName, float8Name);
                            hasBfloatExt |= std::strcmp(ext.extensionName, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME) == 0;
                            hasAtomic64 |= std::strcmp(ext.extensionName, VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME) == 0;
                            hasVmmExt |= std::strcmp(ext.extensionName, VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME) == 0;
                            hasExtMemFd |= std::strcmp(ext.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0;
                            hasExtMemDmaBuf |= std::strcmp(ext.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0;
                            hasQueueFamilyForeign |= std::strcmp(ext.extensionName, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0;
                            hasExtSemFd |= std::strcmp(ext.extensionName, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) == 0;
                            hasExtMemHost |= std::strcmp(ext.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0;
                            hasPageableExt |= std::strcmp(ext.extensionName, VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME) == 0;
                            hasMemoryPriorityExt |= std::strcmp(ext.extensionName, VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME) == 0;
                        }
                }
                const char* enabled[24]{};
                dc.ppEnabledExtensionNames = enabled;
                auto addExtension = [&](const char* name) {
                    if (dc.enabledExtensionCount < 24)
                        enabled[dc.enabledExtensionCount++] = name;
                };
                hasBudget &= !std::getenv("AURORA_HIP_DISABLE_MEMORY_BUDGET");
                if (hasBudget) addExtension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
                VkBaseOutStructure* nextTail = nullptr;
                auto appendFeature = [&](void* feat) {
                    auto* node = static_cast<VkBaseOutStructure*>(feat);
                    node->pNext = nullptr;
                    if (!nextTail) dc.pNext = node;
                    else nextTail->pNext = node;
                    nextTail = node;
                };
                // Int64 arithmetic is a prerequisite for both atomic address
                // spaces. Neither it nor FP64 is required for device creation.
                VkPhysicalDeviceShaderAtomicInt64Features atomics{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
                VkPhysicalDeviceFeatures2 supported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                VkPhysicalDeviceBufferDeviceAddressFeatures bda{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
                VkPhysicalDeviceScalarBlockLayoutFeatures scalar{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES};
                VkPhysicalDevice8BitStorageFeatures storage8{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
                if (hasAtomic64) supported.pNext = &atomics;
                if (bdaAvailable) {
                    bda.pNext = supported.pNext;
                    supported.pNext = &bda;
                }
                if (scalarAvailable) {
                    scalar.pNext = supported.pNext;
                    supported.pNext = &scalar;
                }
                if (storage8Available) {
                    storage8.pNext = supported.pNext;
                    supported.pNext = &storage8;
                }
                nativeHip = aurora::hasClangBundles();
                VkPhysicalDeviceSubgroupSizeControlFeatures sizes{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
                if (nativeHip && sizeControl) {
                    sizes.pNext = supported.pNext;
                    supported.pNext = &sizes;
                }
                vkGetPhysicalDeviceFeatures2(gpu, &supported);
                if (nativeHip) {
                    VkPhysicalDeviceSubgroupSizeControlProperties limits{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
                    VkPhysicalDeviceSubgroupProperties group{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                    props2.pNext = &group;
                    if (sizeControl) group.pNext = &limits;
                    vkGetPhysicalDeviceProperties2(gpu, &props2);
                    if (group.subgroupSize != 32) {
                        if (!sizes.subgroupSizeControl || limits.minSubgroupSize > 32 ||
                            limits.maxSubgroupSize < 32 ||
                            !(limits.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
                            return hipErrorNotSupported;
                        wave32 = true;
                        sizes.computeFullSubgroups = VK_FALSE;
                        appendFeature(&sizes);
                        if (!core13) enabled[dc.enabledExtensionCount++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
                    }
                }
                VkPhysicalDeviceFeatures base{};
                base.shaderFloat64 = supported.features.shaderFloat64;
                base.shaderInt64 = supported.features.shaderInt64;
                base.shaderInt16 = supported.features.shaderInt16;
                dc.pEnabledFeatures = &base;
                hasDouble = base.shaderFloat64;
                const bool enableBda = !std::getenv("AURORA_HIP_DISABLE_BDA");
                hasBda = enableBda && bda.bufferDeviceAddress;
                hasScalarLayout = enableBda && scalar.scalarBlockLayout;
                if (hasBda) {
                    bda.bufferDeviceAddressCaptureReplay = bda.bufferDeviceAddressMultiDevice = VK_FALSE;
                    appendFeature(&bda);
                    if (!core) enabled[dc.enabledExtensionCount++] = VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME;
                }
                if (hasScalarLayout) {
                    appendFeature(&scalar);
                    if (!core) enabled[dc.enabledExtensionCount++] = VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME;
                }
                bufferAtomics64 = base.shaderInt64 && atomics.shaderBufferInt64Atomics;
                sharedAtomics64 = base.shaderInt64 && atomics.shaderSharedInt64Atomics;
                if (bufferAtomics64 || sharedAtomics64) {
                    appendFeature(&atomics);
                    if (!core) enabled[dc.enabledExtensionCount++] = VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME;
                }
                VkPhysicalDeviceShaderFloat16Int8Features arithmetic{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
                VkPhysicalDevice16BitStorageFeatures storage{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
                bool int8Arithmetic = false;
                if (advertised || hasBda) {
                    VkPhysicalDeviceFeatures2 features{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    features.pNext = &storage;
                    if (advertised) storage.pNext = &arithmetic;
                    vkGetPhysicalDeviceFeatures2(gpu, &features);
                    int8Arithmetic = arithmetic.shaderInt8;
                    hasHalf = storage.storageBuffer16BitAccess && arithmetic.shaderFloat16 &&
                              !std::getenv("AURORA_HIP_DISABLE_FP16");
                    if (hasHalf || (hasBda && storage.storageBuffer16BitAccess)) {
                        storage.uniformAndStorageBuffer16BitAccess = storage.storageInputOutput16 =
                            storage.storagePushConstant16 = VK_FALSE;
                        appendFeature(&storage);
                    }
                }
                // Query optional VK_KHR_cooperative_matrix shapes for hipBLAS GEMM.
                VkPhysicalDeviceVulkanMemoryModelFeatures vmm{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
                VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopFeat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
                VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
                VkPhysicalDeviceCooperativeMatrix2FeaturesNV tensor{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
#ifdef VK_EXT_shader_float8
                VkPhysicalDeviceShaderFloat8FeaturesEXT float8{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
#else
                // Match the EXT ABI even on SDKs with only the NV component aliases.
                struct {
                    VkStructureType sType;
                    void* pNext;
                    VkBool32 shaderFloat8, shaderFloat8CooperativeMatrix;
                } float8{static_cast<VkStructureType>(1000567000)};
#endif
                uint32_t detectedCoopMask = 0;
                bool enableVmm = false;
                if (hasVmmExt) {
                    VkPhysicalDeviceFeatures2 vmmFeat{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    vmmFeat.pNext = &vmm;
                    vkGetPhysicalDeviceFeatures2(gpu, &vmmFeat);
                }
                if (hasCoopExt && hasVmmExt && !std::getenv("AURORA_HIP_DISABLE_COOPMAT")) {
                    auto getCoopProps =
                        reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                            vkGetInstanceProcAddr(instance,
                                                  "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
                    VkPhysicalDeviceFeatures2 features{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    features.pNext = &coopFeat;
                    // Tensor shaders use SPIR-V 1.6 and the fixed subgroup shapes
                    // below. Flexible dimensions and workgroup scope are independent.
                    if (hasCoop2Ext && app.apiVersion >= VK_API_VERSION_1_3 &&
                        props.apiVersion >= VK_API_VERSION_1_3 &&
                        !std::getenv("AURORA_HIP_DISABLE_COOPMAT2"))
                        coopFeat.pNext = &tensor;
                    if (hasHalf && hasBfloatExt) {
                        bfloat.pNext = coopFeat.pNext;
                        coopFeat.pNext = &bfloat;
                    }
                    if (hasFloat8Ext && !std::getenv("AURORA_HIP_DISABLE_FP8_COOPMAT")) {
                        float8.pNext = coopFeat.pNext;
                        coopFeat.pNext = &float8;
                    }
                    vkGetPhysicalDeviceFeatures2(gpu, &features);
                    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coopProps{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
                    VkPhysicalDeviceSubgroupProperties sgProps{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                    VkPhysicalDeviceProperties2 prop2{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                    prop2.pNext = &coopProps;
                    coopProps.pNext = &sgProps;
                    vkGetPhysicalDeviceProperties2(gpu, &prop2);
                    const bool sgOk = (sgProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                                      sgProps.subgroupSize >= 16 && sgProps.subgroupSize <= 64;
                    if (getCoopProps && vmm.vulkanMemoryModel && coopFeat.cooperativeMatrix &&
                        (coopProps.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                        sgOk) {
                        uint32_t count = 0;
                        if (!getCoopProps(gpu, &count, nullptr) && count) {
                            std::vector<VkCooperativeMatrixPropertiesKHR> shapes(count);
                            for (auto& s : shapes)
                                s.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                            if (!getCoopProps(gpu, &count, shapes.data())) {
                                for (const auto& s : shapes) {
                                    if (s.scope != VK_SCOPE_SUBGROUP_KHR) continue;
                                    if (s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.CType == s.ResultType) {
                                        if (hasHalf && !s.saturatingAccumulation &&
                                            s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && s.AType == s.BType) {
                                            if (s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) wmmaShapes |= 1u << 16;
                                            if (s.CType == VK_COMPONENT_TYPE_FLOAT16_KHR) wmmaShapes |= 1u << 17;
                                        }
                                        if (core && hasBda && base.shaderInt64 && float8.shaderFloat8 &&
                                            float8.shaderFloat8CooperativeMatrix &&
                                            storage8.storageBuffer8BitAccess && !s.saturatingAccumulation &&
                                            s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                                            constexpr uint32_t e4m3 = 1000491002;
                                            const uint32_t a = uint32_t(s.AType) - e4m3;
                                            const uint32_t b = uint32_t(s.BType) - e4m3;
                                            if (a < 2 && b < 2)
                                                detectedCoopMask |= aurora::coopMatFp8[a][b];
                                        }
                                        auto byte = [](VkComponentTypeKHR t) {
                                            return t == VK_COMPONENT_TYPE_UINT8_KHR || t == VK_COMPONENT_TYPE_SINT8_KHR;
                                        };
                                        if (int8Arithmetic && storage8.storageBuffer8BitAccess &&
                                            byte(s.AType) && byte(s.BType) && s.CType == VK_COMPONENT_TYPE_SINT32_KHR)
                                            wmmaShapes |= 1u << (19 + (s.AType == VK_COMPONENT_TYPE_SINT8_KHR) +
                                                2 * (s.BType == VK_COMPONENT_TYPE_SINT8_KHR) + 4 * !!s.saturatingAccumulation);
                                    }
                                    if (hasHalf && s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatFP16_16x16x16_F32;
                                    if (hasHalf && s.MSize == 8 && s.NSize == 8 && s.KSize == 8 &&
                                        s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatFP16_8x8x8_F32;
                                    if (bfloat.shaderBFloat16Type && bfloat.shaderBFloat16CooperativeMatrix &&
                                        !s.saturatingAccumulation && s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR && s.CType == s.ResultType) {
                                        if (s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                            detectedCoopMask |= aurora::CoopMatBF16_16x16x16_F32;
                                        if (s.CType == VK_COMPONENT_TYPE_BFLOAT16_KHR)
                                            detectedCoopMask |= aurora::CoopMatBF16_16x16x16_BF16;
                                    }
                                    if (bfloat.shaderBFloat16Type && bfloat.shaderBFloat16CooperativeMatrix &&
                                        !s.saturatingAccumulation && s.MSize == 8 && s.NSize == 8 && s.KSize == 8 &&
                                        s.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatBF16_8x8x8_F32;
                                    if (core && int8Arithmetic && storage8.storageBuffer8BitAccess &&
                                        !s.saturatingAccumulation &&
                                        s.MSize == 16 && s.NSize == 16 && s.KSize == 16 &&
                                        s.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatINT8_16x16x16_I32;
                                    if (s.MSize == 8 && s.NSize == 8 && s.KSize == 8 &&
                                        s.AType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.BType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                        s.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                                        detectedCoopMask |= aurora::CoopMatFP32_8x8x8_F32;
                                }
                            }
                        }
                    }
                    // Direct stores require both the FP32 accumulation shape and
                    // the matching BF16 result shape. Only advertise the pair.
                    if (!(detectedCoopMask & aurora::CoopMatBF16_16x16x16_F32))
                        detectedCoopMask &= ~aurora::CoopMatBF16_16x16x16_BF16;
                    if (detectedCoopMask) {
                        enableVmm = true;
                        coopFeat.cooperativeMatrixRobustBufferAccess = VK_FALSE;
                        appendFeature(&coopFeat);
                        if (tensor.cooperativeMatrixTensorAddressing) {
                            tensor = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV};
                            tensor.cooperativeMatrixTensorAddressing = VK_TRUE;
                            appendFeature(&tensor);
                            enabled[dc.enabledExtensionCount++] = VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME;
                            detectedCoopMask |= aurora::CoopMat2;
                        }
                        if (detectedCoopMask & aurora::coopMatFp8Mask) {
                            appendFeature(&float8);
                            enabled[dc.enabledExtensionCount++] = float8Name;
                        }
                        if (detectedCoopMask & (aurora::CoopMatBF16_16x16x16_F32 | aurora::CoopMatBF16_8x8x8_F32)) {
                            bfloat.shaderBFloat16DotProduct = VK_FALSE;
                            appendFeature(&bfloat);
                            addExtension(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
                        }
                        addExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
                    }
                }
                if (hasBda && vmm.vulkanMemoryModel) enableVmm = true;
                if (enableVmm && vmm.vulkanMemoryModel) {
                    vmm.pNext = nullptr;
                    vmm.vulkanMemoryModelDeviceScope = VK_FALSE;
                    vmm.vulkanMemoryModelAvailabilityVisibilityChains = VK_FALSE;
                    appendFeature(&vmm);
                    hasVmm = true;
                    if (!core)
                        addExtension(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);
                }
                // Byte cooperative matrices also use this feature without BDA.
                hasStorage8 = storage8.storageBuffer8BitAccess &&
                              (enableBda || (detectedCoopMask & (aurora::CoopMatINT8_16x16x16_I32 |
                                                                   aurora::coopMatFp8Mask)));
                arithmetic.shaderFloat16 = hasHalf;
                arithmetic.shaderInt8 = hasStorage8 && int8Arithmetic;
                if (hasHalf || arithmetic.shaderInt8) {
                    appendFeature(&arithmetic);
                    if (!core) enabled[dc.enabledExtensionCount++] = extension;
                }
                if (hasStorage8) {
                    storage8.uniformAndStorageBuffer8BitAccess = storage8.storagePushConstant8 = VK_FALSE;
                    appendFeature(&storage8);
                    if (!core) addExtension(VK_KHR_8BIT_STORAGE_EXTENSION_NAME);
                }
                const bool enableDmaBuf = hasExtMemFd && hasExtMemDmaBuf;
                if (enableDmaBuf) {
                    addExtension(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
                    addExtension(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
                }
                if (hasQueueFamilyForeign)
                    addExtension(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
                if (hasExtSemFd)
                    addExtension(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
                if (hasExtMemHost)
                    addExtension(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
                VkPhysicalDeviceMemoryPriorityFeaturesEXT priorityFeat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT};
                VkPhysicalDevicePageableDeviceLocalMemoryFeaturesEXT pageableFeat{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT};
                bool pageableEnabled = false;
                if (hasPageableExt && hasMemoryPriorityExt) {
                    VkPhysicalDeviceFeatures2 memFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    memFeat.pNext = &priorityFeat;
                    priorityFeat.pNext = &pageableFeat;
                    vkGetPhysicalDeviceFeatures2(gpu, &memFeat);
                    if (priorityFeat.memoryPriority && pageableFeat.pageableDeviceLocalMemory) {
                        pageableEnabled = true;
                        appendFeature(&priorityFeat);
                        appendFeature(&pageableFeat);
                        addExtension(VK_EXT_MEMORY_PRIORITY_EXTENSION_NAME);
                        addExtension(VK_EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_EXTENSION_NAME);
                    }
                }
                if (vkCreateDevice(gpu, &dc, nullptr, &device))
                    return hipErrorInitializationError;
                if (hasBda) {
                    getAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(vkGetDeviceProcAddr(
                        device, core ? "vkGetBufferDeviceAddress" : "vkGetBufferDeviceAddressKHR"));
                    if (!getAddress) return hipErrorInitializationError;
                }
                coopMatrixMask = detectedCoopMask;
                externalCaps = {};
                dmaBufImportable = dmaBufExportable = dmaBufDedicatedOnly = false;
                if (enableDmaBuf) {
                    VkPhysicalDeviceExternalBufferInfo extBufInfo{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
                    extBufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                       VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (hasBda) extBufInfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    extBufInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
                    VkExternalBufferProperties extBufProps{
                        VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
                    vkGetPhysicalDeviceExternalBufferProperties(gpu, &extBufInfo, &extBufProps);
                    const auto feats = extBufProps.externalMemoryProperties.externalMemoryFeatures;
                    dmaBufImportable = !!(feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
                    dmaBufExportable = !!(feats & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT);
                    dmaBufDedicatedOnly = !!(feats & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT);
                    externalCaps.hasDmaBuf = (dmaBufImportable || dmaBufExportable) ? 1 : 0;
                }
                externalCaps.hasQueueFamilyForeign = hasQueueFamilyForeign ? 1 : 0;
                if (hasExtSemFd) {
                    VkPhysicalDeviceExternalSemaphoreInfo extSemInfo{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
                    extSemInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
                    VkExternalSemaphoreProperties extSemProps{
                        VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
                    vkGetPhysicalDeviceExternalSemaphoreProperties(gpu, &extSemInfo, &extSemProps);
                    externalCaps.hasExternalSemaphoreFd = 1;
                    externalCaps.hasSyncFileImport =
                        !!(extSemProps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT);
                    externalCaps.hasSyncFileExport =
                        !!(extSemProps.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT);
                }
                if (hasExtMemHost) {
                    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostProps{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
                    VkPhysicalDeviceProperties2 hostProp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                    hostProp2.pNext = &hostProps;
                    vkGetPhysicalDeviceProperties2(gpu, &hostProp2);
                    externalCaps.hasExternalMemoryHost = 1;
                    externalCaps.minImportedHostPointerAlignment =
                        hostProps.minImportedHostPointerAlignment ? size_t(hostProps.minImportedHostPointerAlignment) : 1;
                }
                externalCaps.hasPageableDeviceLocalMemory = pageableEnabled ? 1 : 0;
                externalCaps.hasCoopMatBf16_8x8x8 = !!(detectedCoopMask & aurora::CoopMatBF16_8x8x8_F32);
                externalCaps.hasCoopMatFp16_8x8x8 = !!(detectedCoopMask & aurora::CoopMatFP16_8x8x8_F32);
                externalCaps.hasCoopMatInt8_16x16x16 = !!(detectedCoopMask & aurora::CoopMatINT8_16x16x16_I32);
                externalCaps.hasCoopMat16x16x16 =
                    !!(detectedCoopMask & (aurora::CoopMatFP16_16x16x16_F32 | aurora::CoopMatBF16_16x16x16_F32));
                if (detectedCoopMask & aurora::CoopMatBF16_16x16x16_F32) wmmaShapes |= 1u << 18;
                if (!arithmetic.shaderInt8) wmmaShapes &= (1u << 19) - 1;
                const char* opt = std::getenv("AURORA_HIP_WMMA");
                wmma = nativeHip && opt && !std::strcmp(opt, "1") && (wmmaShapes & (1u << 16));
                timestampBits = families[family].timestampValidBits;
                vkGetDeviceQueue(device, family, 0, &queue);
                VkPhysicalDeviceSubgroupProperties subgroups{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
                VkPhysicalDeviceProperties2 properties{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
                if (hasPci) ids.pNext = &pci;
                if (hasCores) {
                    cores.pNext = ids.pNext;
                    ids.pNext = &cores;
                }
                VkPhysicalDeviceShaderSMBuiltinsPropertiesNV sms{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
                if (hasSMs) {
                    sms.pNext = ids.pNext;
                    ids.pNext = &sms;
                }
                subgroups.pNext = &ids;
                VkPhysicalDeviceMaintenance3Properties maintenance3{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
                VkPhysicalDeviceMaintenance4Properties maintenance4{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES};
                properties.pNext = &maintenance3;
                maintenance3.pNext = &subgroups;
                if (maintenance4Available) {
                    maintenance4.pNext = properties.pNext;
                    properties.pNext = &maintenance4;
                }
                vkGetPhysicalDeviceProperties2(gpu, &properties);
                detectedUnits = aurora::resolveComputeUnits(
                    props.vendorID, cores.activeComputeUnitCount, sms.shaderSMCount,
                    props.deviceName);
                maxBufferSize = maintenance3.maxMemoryAllocationSize;
                if (maintenance4.maxBufferSize)
                    maxBufferSize = std::min(maxBufferSize, maintenance4.maxBufferSize);
                hwSharedLimit = props.limits.maxComputeSharedMemorySize;
                if (const char* env = std::getenv("AURORA_HIP_WG_SHARED_LIMIT")) {
                    unsigned long limit = std::strtoul(env, nullptr, 0);
                    if (limit && limit < hwSharedLimit) hwSharedLimit = limit;
                }
                if (hasPci) readTopology(*this);
                static_assert(sizeof(uuid.bytes) == VK_UUID_SIZE);
                std::memcpy(uuid.bytes, ids.deviceUUID, VK_UUID_SIZE);
                subgroupSize = wave32 ? 32 : subgroups.subgroupSize;
                if (subgroups.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
                    subgroupOps = subgroups.supportedOperations;
                if (std::getenv("AURORA_HIP_DISABLE_SHUFFLE"))
                    subgroupOps &= ~VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
                if (std::getenv("AURORA_HIP_DISABLE_VOTE"))
                    subgroupOps &= ~VK_SUBGROUP_FEATURE_VOTE_BIT;
                if (subgroupSize > 64 || std::getenv("AURORA_HIP_DISABLE_BALLOT"))
                    subgroupOps &= ~VK_SUBGROUP_FEATURE_BALLOT_BIT;
                vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
                // totalGlobalMem also counts system RAM on discrete GPUs.
                VkDeviceSize localBytes = 0;
                for (uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
                    const auto& heap = memory.memoryHeaps[i];
                    if (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                        localBytes = std::max(localBytes, heap.size);
                }
                defaultSlab = aurora::defaultStackSlab(localBytes);
                if (const char* env = std::getenv("AURORA_HIP_STACK_SLAB_CAP")) {
                    size_t bytes{};
                    const char* end = env + std::strlen(env);
                    const auto parsed = std::from_chars(env, end, bytes);
                    if (parsed.ec == std::errc{} && parsed.ptr == end && bytes) defaultSlab = bytes;
                }
                // Several types often reference the same physical heap.
                // Count only heaps that can back our coherent allocations.
                physical = gpu;
                constexpr auto host =
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
                    const auto type = memory.memoryTypes[i];
                    const uint32_t bit = 1u << type.heapIndex;
                    if ((type.propertyFlags & host) == host && !(coherentHeaps & bit)) {
                        coherentHeaps |= bit;
                        totalGlobalMem += memory.memoryHeaps[type.heapIndex].size;
                    }
                }
                ok = true;
                return hipSuccess;
            }
        }
        return hipErrorNoDevice;
    } catch (const std::bad_alloc&) {
        return hipErrorOutOfMemory;
    }
}

void VulkanDevice::populateProperties(hipDeviceProp_t& out) const {
    out = {};
    std::memcpy(out.name, props.deviceName, sizeof(out.name));
    out.integrated = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    out.warpSize = subgroupSize;
    out.hasShuffle = (subgroupOps & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    out.hasVote = (subgroupOps & VK_SUBGROUP_FEATURE_VOTE_BIT) != 0;
    out.hasBallot = (subgroupOps & VK_SUBGROUP_FEATURE_BALLOT_BIT) != 0;
    out.totalGlobalMem = totalGlobalMem;
    out.uuid = uuid;
    out.memoryPoolsSupported = 1;
    out.hasHalf = hasHalf;
    out.canMapHostMemory = out.managedMemory = out.unifiedAddressing = 1;
    out.maxThreadsPerBlock = props.limits.maxComputeWorkGroupInvocations;
    out.sharedMemPerBlock = sharedLimit();
    out.sharedMemPerBlockOptin = out.sharedMemPerMultiprocessor =
        out.maxSharedMemoryPerMultiProcessor = out.sharedMemPerBlock;
    out.coopMatMask = coopMatrixMask;
    out.arch.hasWarpShuffle = out.hasShuffle;
    out.arch.hasWarpVote = out.hasVote;
    out.arch.hasWarpBallot = out.hasBallot;
    out.arch.hasGlobalInt32Atomics = out.arch.hasSharedInt32Atomics = out.arch.has3dGrid = 1;
    // Float exchange and add use the same 32-bit bitwise exchange/CAS
    // primitives as integers. Coherent mappings support system fences.
    out.arch.hasGlobalFloatAtomicExch = out.arch.hasSharedFloatAtomicExch = 1;
    out.arch.hasFloatAtomicAdd = out.arch.hasThreadFenceSystem = 1;
    out.arch.hasGlobalInt64Atomics = bufferAtomics64;
    out.arch.hasSharedInt64Atomics = sharedAtomics64;
    out.arch.hasDoubles = hasDouble;
    out.pciDomainID = pci.pciDomain;
    out.pciBusID = pci.pciBus;
    out.pciDeviceID = pci.pciDevice;
    out.pciFunction = pci.pciFunction;
    // Vulkan has no portable compute-unit count, residency or clock query.
    // Report one workgroup per known unit and leave unknown rates at zero.
    out.multiProcessorCount = computeUnits();
    out.maxThreadsPerMultiProcessor = out.maxThreadsPerBlock;
    out.maxBlocksPerMultiProcessor = 1;
    out.totalConstMem = props.limits.maxUniformBufferRange;
    out.memPitch = std::min<uint32_t>(INT32_MAX, props.limits.maxStorageBufferRange);
    out.textureAlignment = props.limits.minTexelBufferOffsetAlignment;
    out.texturePitchAlignment = props.limits.optimalBufferCopyRowPitchAlignment;
    out.hostRegisterSupported = out.canUseHostPointerForRegisteredMem = 1;
    out.directManagedMemAccessFromHost = 1;
    const auto& l = props.limits;
    out.maxTexture1D = out.maxSurface1D = out.maxTexture1DMipmap = l.maxImageDimension1D;
    out.maxTexture1DLinear = std::min<uint32_t>(INT32_MAX, l.maxTexelBufferElements);
    out.maxTextureCubemap = out.maxSurfaceCubemap = l.maxImageDimensionCube;
    for (int i = 0; i < 2; ++i) {
        out.maxTexture2D[i] = out.maxSurface2D[i] = out.maxTexture2DGather[i] =
            out.maxTexture2DMipmap[i] = out.maxTexture2DLinear[i] = l.maxImageDimension2D;
        out.maxTexture1DLayered[i] = out.maxSurface1DLayered[i] =
            i ? l.maxImageArrayLayers : l.maxImageDimension1D;
        out.maxTextureCubemapLayered[i] = out.maxSurfaceCubemapLayered[i] =
            i ? l.maxImageArrayLayers : l.maxImageDimensionCube;
    }
    out.maxTexture2DLinear[2] = out.memPitch;
    out.surfaceAlignment = l.minStorageBufferOffsetAlignment;
    out.major = VK_API_VERSION_MAJOR(props.apiVersion);
    out.minor = VK_API_VERSION_MINOR(props.apiVersion);
    std::snprintf(out.gcnArchName, sizeof(out.gcnArchName), "vulkan-%04x:%04x",
                  props.vendorID, props.deviceID);
    if (gfx) {
        out.major = gfx / 10000;
        out.minor = (gfx / 100) % 100;
        out.asicRevision = gfx % 100;
        std::snprintf(out.gcnArchName, sizeof(out.gcnArchName), "gfx%d%d%x",
                      out.major, out.minor, out.asicRevision);
        out.clockRate = coreMHz * 1000;
        out.memoryClockRate = memoryMHz * 1000;
        out.memoryBusWidth = busWidth;
    }
    // Report the compiler target for code selection. The device name and
    // PCI IDs continue to identify the physical Vulkan device.
    if (nativeHip) {
        std::strcpy(out.gcnArchName, wmma ? "gfx1100" : "gfx1030");
        out.major = wmma ? 11 : 10;
        out.minor = wmma ? 0 : 3;
        out.asicRevision = 0;
    }
    for (int i = 0; i < 3; ++i) {
        out.maxTexture3D[i] = out.maxSurface3D[i] = out.maxTexture3DAlt[i] = l.maxImageDimension3D;
        out.maxTexture2DLayered[i] = out.maxSurface2DLayered[i] =
            i == 2 ? l.maxImageArrayLayers : l.maxImageDimension2D;
        out.maxThreadsDim[i] = props.limits.maxComputeWorkGroupSize[i];
        out.maxGridSize[i] = std::min(props.limits.maxComputeWorkGroupCount[i], uint32_t(INT32_MAX));
    }
}

} // namespace aurora
