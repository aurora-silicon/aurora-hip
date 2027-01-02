#pragma once
#include "internal.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace aurora {
// Discovered Vulkan device handles and immutable hardware capabilities owned by
// Runtime. Keep discovery, topology probing, memory-type selection and property
// formatting in vk_device.cpp without adding exported symbols to libaurora_hip.
struct __attribute__((visibility("hidden"))) VulkanDevice {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    bool nativeHip{}, wave32{}, wmma{};
    uint32_t wmmaShapes{}; // Native bundle subgroup bits 16..26, see hip_spv_wmma.py.
    uint32_t family{}, timestampBits{}, subgroupSize{}, subgroupOps{}, coopMatrixMask{};
    size_t totalGlobalMem{}, defaultSlab{};
    hipUUID uuid{};
    uint32_t coherentHeaps{};
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceShaderCoreProperties2AMD cores{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD};
    unsigned gfx{}, coreMHz{}, memoryMHz{}, busWidth{};
    unsigned detectedUnits{};
    bool hasBudget{}, hasBda{}, hasVmm{}, hasStorage8{}, hasScalarLayout{};
    AuroraExternalInteropCaps externalCaps{};
    bool dmaBufImportable{}, dmaBufExportable{}, dmaBufDedicatedOnly{};
    VkDeviceSize maxBufferSize{};
    PFN_vkGetBufferDeviceAddress getAddress{};
    bool hasHalf{}, hasDouble{}, bufferAtomics64{}, sharedAtomics64{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    size_t hwSharedLimit{};

    hipError_t init();
    void destroy();
    unsigned computeUnits() const;
    size_t sharedLimit(bool kernelSpills = false) const {
        constexpr size_t kMinBdaSharedMem = 65536;
        return (hasBda && (nativeHip || kernelSpills))
            ? std::max<size_t>(hwSharedLimit, kMinBdaSharedMem) : hwSharedLimit;
    }
    void populateProperties(hipDeviceProp_t& out) const;
};
} // namespace aurora
