#pragma once
#include <hip/hip_runtime.h>
#include <vulkan/vulkan.h>
#include <vector>

namespace aurora {
// The runtime holds its device mutex around all queue operations. Synchronize
// before touching or freeing any mapped buffer that a dispatch might use.
hipError_t synchronize(VkDevice device);
hipError_t query(VkDevice device);
void clearPipelines(VkDevice device);
hipError_t dispatch(VkDevice device, VkQueue queue, uint32_t family,
                    const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                    const uint32_t* code, size_t bytes,
                    const std::vector<VkDescriptorBufferInfo>& buffers,
                    const std::vector<uint32_t>& scalars);
}
