#pragma once
#include <hip/hip_runtime.h>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace aurora {
hipError_t recordError(hipError_t error);
hipError_t decodeArguments(const char* layout, void** args, void** extra,
                           std::vector<const void*>& pointers, std::vector<uint32_t>& scalars);
hipError_t launchSymbol(hipFunction_t handle, dim3 grid, dim3 block, size_t shared,
                        hipStream_t stream, void** args, void** extra, hipEvent_t start, hipEvent_t stop);
hipError_t symbolAttributes(hipFuncAttributes* attr, hipFunction_t handle);
hipFunction_t libraryFunction(hipKernel_t kernel);
const char* symbolName(hipFunction_t handle);
hipError_t fillAttributes(hipFuncAttributes* out, unsigned bound, size_t bytes, bool dynamic);
// The runtime holds its device mutex around all queue operations. Synchronize
// before touching or freeing any mapped buffer that a dispatch might use.
// Stream and event markers snapshot the last successful queue submission.
// A marker remains valid after its fence has been retired.
extern thread_local bool inHostCallback;
hipError_t enqueueHost(VkDevice device, VkQueue queue, hipHostNodeParams params,
                       hipStreamCallback_t callback = nullptr, hipStream_t stream = nullptr,
                       std::shared_ptr<void> lifetime = {});
uint64_t submitted();
uint64_t completed();
hipError_t synchronizeThrough(VkDevice device, uint64_t serial);
hipError_t queryThrough(VkDevice device, uint64_t serial);
hipError_t synchronize(VkDevice device);
hipError_t query(VkDevice device);
void clearPipelines(VkDevice device);
void abandonQueueAfterFork();

// Only record on queue families with timestampValidBits != 0. Release the
// event's shared ownership before destroying the runtime device.
struct Timestamp;
uint64_t timestampSerial(const std::shared_ptr<Timestamp>& sample);
hipError_t recordTimestamp(VkDevice device, VkQueue queue, uint32_t family,
                           std::shared_ptr<Timestamp>& out);
hipError_t elapsed(float* ms, const std::shared_ptr<Timestamp>& start,
                   const std::shared_ptr<Timestamp>& stop, float period, uint32_t validBits);

struct CopyRegion {
    VkBuffer dst, src;
    VkDeviceSize dstOffset, srcOffset;
    size_t width, height, depth, dstPitch, srcPitch, dstSlice, srcSlice;
};
hipError_t copyBatch(VkDevice device, VkQueue queue, uint32_t family,
                     const CopyRegion* regions, size_t count);

// The caller checks usage, range and alignment. Null source selects fill.
hipError_t transfer(VkDevice device, VkQueue queue, uint32_t family, VkBuffer dst,
                    VkDeviceSize dstOffset, VkBuffer src, VkDeviceSize srcOffset,
                    VkDeviceSize bytes, uint32_t fillWord, size_t rows, size_t dpitch,
                    size_t spitch, size_t depth = 1, size_t dslice = 0, size_t sslice = 0);
hipError_t validateDispatch(const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                            const uint32_t* code, size_t bytes,
                            const std::vector<VkDescriptorBufferInfo>& buffers,
                            const std::vector<uint32_t>& scalars);
hipError_t dispatch(VkDevice device, VkQueue queue, uint32_t family,
                    const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                    const uint32_t* code, size_t bytes,
                    const std::vector<VkDescriptorBufferInfo>& buffers,
                    const std::vector<uint32_t>& scalars, uint32_t dynamicWords);
} // namespace aurora
