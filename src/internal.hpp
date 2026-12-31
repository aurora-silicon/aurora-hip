#pragma once
#include <aurora/dispatch_hints.h>
#include <aurora/interop.h>
#include <hip/hip_runtime.h>
#include <initializer_list>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace aurora {
// Additional bits in CoopMatrixCaps::mask. Index by the ordered pair of
// format tags so mixed A/B support is never inferred from homogeneous modes.
constexpr uint32_t CoopMatFP8_E4M3_16x16x16_F32 = 1u << 6;
constexpr uint32_t CoopMatFP8_E5M2_16x16x16_F32 = 1u << 7;
constexpr uint32_t CoopMatFP8_E4M3_E5M2_16x16x16_F32 = 1u << 8;
constexpr uint32_t CoopMatFP8_E5M2_E4M3_16x16x16_F32 = 1u << 9;
constexpr uint32_t coopMatFp8[2][2] = {
    {CoopMatFP8_E4M3_16x16x16_F32, CoopMatFP8_E4M3_E5M2_16x16x16_F32},
    {CoopMatFP8_E5M2_E4M3_16x16x16_F32, CoopMatFP8_E5M2_16x16x16_F32}};
constexpr uint32_t coopMatFp8Mask =
    coopMatFp8[0][0] | coopMatFp8[0][1] | coopMatFp8[1][0] | coopMatFp8[1][1];

// Clang HIP bundles are compiled for a fixed wave32 ISA profile.
bool hasClangBundles();
bool requireWave32();
unsigned appleGpuCores(const char* name);
unsigned appleTreeCores(const char* root = nullptr);
unsigned resolveComputeUnits(uint32_t vendorId, unsigned amdCores, unsigned nvSMs,
                             const char* deviceName, const char* dtRoot = nullptr);
hipError_t recordError(hipError_t error);
void* hostMapping(const void* devPtr);
hipError_t allocateVmm(void** ptr, size_t bytes);
hipError_t packedArguments(void** extra, const unsigned char*& buffer, size_t& size);
hipError_t launchModuleBda(const KernelInfo& k, dim3 grid, dim3 block, size_t shared,
                           hipStream_t stream, void** args, void** extra, hipEvent_t start, hipEvent_t stop);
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

// Queue health, accepted serial, and external interop hooks (dispatch.cpp).
uint64_t acceptedSerial();
uint64_t completedAtomic();
void recordDeviceFault(const char* message);
bool isDeviceFaulted();
hipError_t deviceFaultStatus(char* msgBuf, size_t msgCap);
hipError_t waitExternalSemaphore(VkDevice device, VkQueue queue, uint32_t family,
                                 VkSemaphore sem, std::shared_ptr<void> lifetime = {});
hipError_t signalExternalSemaphore(VkDevice device, VkQueue queue, uint32_t family,
                                   VkSemaphore sem, std::shared_ptr<void> lifetime = {});
hipError_t recordForeignBufferBarrier(VkDevice device, VkQueue queue, uint32_t family,
                                      VkBuffer buffer, VkDeviceSize size, bool release);

// External interop runtime accessors (runtime.cpp -> interop.cpp).
struct ExternalRuntimeView {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family{};
    const VkPhysicalDeviceMemoryProperties* memory{};
    bool hasBda{};
    bool dmaBufImportable{};
    bool dmaBufExportable{};
    bool dmaBufDedicatedOnly{};
    PFN_vkGetBufferDeviceAddress getAddress{};
    AuroraExternalInteropCaps caps{};
    void* owner{}; // Opaque Runtime* valid only during withExternalRuntime.
};
struct ExternalBufferInfo {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceAddress deviceAddress{};
    void* data{};
    size_t size{};
    uint32_t heap{};
    VkDeviceSize reserved{};
    bool readOnly{};
    bool unmapOnDestroy{};
    bool hostMemory{};
    bool dmaBuf{};
    bool externalOwned{};
};
hipError_t recordExternalError(hipError_t error);
hipError_t withExternalRuntime(hipError_t (*fn)(ExternalRuntimeView&, void*), void* arg);
template <class F> hipError_t withExternalRuntime(F&& fn) {
    return withExternalRuntime(
        [](ExternalRuntimeView& view, void* ptr) -> hipError_t {
            return (*static_cast<std::decay_t<F>*>(ptr))(view);
        },
        &fn);
}
hipError_t registerExternalBuffer(ExternalRuntimeView& view, const ExternalBufferInfo& info,
                                  void** outDevPtr);
hipError_t lookupExternalBuffer(ExternalRuntimeView& view, const void* devPtr,
                                ExternalBufferInfo& outInfo, bool exactBase = false);
hipError_t freeExternalBufferLocked(ExternalRuntimeView& view, void* devPtr,
                                    bool isHostMemory, bool quarantine);
hipError_t validateExternalStream(ExternalRuntimeView& view, hipStream_t stream);
void markExternalStream(ExternalRuntimeView& view, hipStream_t stream);

// Only record on queue families with timestampValidBits != 0. Release the
// event's shared ownership before destroying the runtime device.
struct Timestamp;
uint64_t timestampSerial(const std::shared_ptr<Timestamp>& sample);
hipError_t recordTimestamp(VkDevice device, VkQueue queue, uint32_t family,
                           std::shared_ptr<Timestamp>& out);
hipError_t elapsed(float* ms, const std::shared_ptr<Timestamp>& start,
                   const std::shared_ptr<Timestamp>& stop, float period, uint32_t validBits);

// A recording is immutable after endCompiledGraph. Each pending submission
// retains it independently, even if the executable is updated or destroyed.
struct CompiledGraph;
hipError_t beginCompiledGraph(VkDevice device, uint32_t family, size_t argumentBytes,
                              uint32_t descriptorSets, uint32_t descriptorBuffers,
                              std::shared_ptr<CompiledGraph>& out,
                              bool dagBarriers = false);
// Compiled dispatches and transfers leave synchronization to the DAG planner.
void graphAdvanceLevel(CompiledGraph& graph);
void graphBarrier(CompiledGraph& graph);
uint64_t recordedGraphBarriers();
uint64_t elidedGraphBarriers();
uint64_t emittedGraphBarriers();
void resetGraphBarrierStats();
hipError_t endCompiledGraph(CompiledGraph& graph);
hipError_t submitCompiledGraph(VkQueue queue, const std::shared_ptr<CompiledGraph>& graph);

// Eager command-buffer DAG barrier elision: buffer access tracking, BDA hints,
// and telemetry counters.
struct BufferAccess {
    VkBuffer buffer{};
    VkDeviceSize offset{};
    VkDeviceSize size{};
    bool isWrite{};
};

constexpr size_t kMaxTrackedSpans = 64;

struct AccessList {
    BufferAccess spans[kMaxTrackedSpans]{};
    uint32_t count{};
    bool opaqueRead{};
    bool opaqueWrite{};

    static AccessList opaque() {
        AccessList list;
        list.opaqueRead = true;
        list.opaqueWrite = true;
        return list;
    }

    void add(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size, bool isWrite) {
        if (!buffer) {
            if (isWrite) opaqueWrite = true;
            else opaqueRead = true;
            return;
        }
        if (count < kMaxTrackedSpans) {
            spans[count++] = {buffer, offset, size, isWrite};
        } else {
            if (isWrite) opaqueWrite = true;
            else opaqueRead = true;
        }
    }
};

struct AccessHint {
    const void* ptr;
    size_t bytes; // 0 = whole allocation
    bool write;
};

// Optional thread-local hint consumed by the very next BDA launch on this thread.
// Automatically cleared even on launch error. Unhinted BDA launches remain opaque
// (conservative barrier).
class ScopedBdaAccessHint {
public:
    ScopedBdaAccessHint(const AccessHint* hints, size_t count);
    ScopedBdaAccessHint(std::initializer_list<AccessHint> hints);
    ~ScopedBdaAccessHint();
    ScopedBdaAccessHint(const ScopedBdaAccessHint&) = delete;
    ScopedBdaAccessHint& operator=(const ScopedBdaAccessHint&) = delete;

private:
    static constexpr size_t kInlineCapacity = 16;
    AuroraAccessHint prevInline_[kInlineCapacity]{};
    std::vector<AccessHint> overflow_;
    const AccessHint* prevExternal_{};
    size_t prevCount_{};
    bool prevActive_{};
};

void clearBdaAccessHint();

uint64_t elidedEagerBarriers();
uint64_t emittedEagerBarriers();
void resetEagerBarrierStats();

struct CopyRegion {
    VkBuffer dst, src;
    VkDeviceSize dstOffset, srcOffset;
    size_t width, height, depth, dstPitch, srcPitch, dstSlice, srcSlice;
    bool dstExternal{}, srcExternal{};
};
hipError_t copyBatch(VkDevice device, VkQueue queue, uint32_t family,
                     const CopyRegion* regions, size_t count,
                     CompiledGraph* graph = nullptr);

// The caller checks usage, range and alignment. Null source selects fill.
hipError_t transfer(VkDevice device, VkQueue queue, uint32_t family, VkBuffer dst,
                    VkDeviceSize dstOffset, VkBuffer src, VkDeviceSize srcOffset,
                    VkDeviceSize bytes, uint32_t fillWord, size_t rows, size_t dpitch,
                    size_t spitch, size_t depth = 1, size_t dslice = 0, size_t sslice = 0,
                    CompiledGraph* graph = nullptr, bool dstExternal = false,
                    bool srcExternal = false);
// Graph sizing and batch packing must agree on the BDA argument alignment.
constexpr size_t argumentStride(size_t bytes) { return (bytes + 15) & ~size_t(15); }

// A batch owns the mapped argument storage until its fence retires.
struct ArgumentRing {
    std::shared_ptr<void> mapping;
    VkDeviceAddress address{};
    size_t capacity{}, used{};
};
hipError_t allocateArgumentRing(ArgumentRing& ring, size_t bytes);
hipError_t validateBda(const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                       const uint32_t* code, size_t bytes, size_t argBytes, bool indirect);
// Bit 31 of the kernel requirements word selects an extended scratch tail.
// Both the native and v9 bundle formats already preserve that word.
constexpr uint32_t needsStack = 1u << 31;
// The slab is addressed in 64 bits, but each workgroup stride is 32 bits.
constexpr size_t maxStackSlab = 4ull << 30;
constexpr size_t defaultStackSlab(VkDeviceSize localBytes) {
    return localBytes >= (32ull << 30) ? maxStackSlab : 1536ull << 20;
}
uint32_t bufferMemoryType(const VkPhysicalDeviceMemoryProperties& memory, uint32_t allowed,
                          hipMemoryType type, unsigned allocationFlags);
struct StackDispatch {
    dim3 tile;
    uint32_t stride{};
    size_t count{1};
};
struct StackArguments {
    VkDeviceAddress base;
    uint32_t groupStride, stackStride;
    dim3 grid, origin;
};
static_assert(sizeof(StackArguments) == 40);
hipError_t planStack(dim3 grid, dim3 block, size_t limit, size_t cap,
                     StackDispatch& plan, size_t& groupStride, size_t& bytes);
hipError_t dispatchBda(VkDevice device, VkQueue queue, uint32_t family,
                       const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                       const uint32_t* code, size_t bytes, const void* argData, size_t argBytes,
                       bool indirect, uint32_t dynamicWords, CompiledGraph* graph = nullptr,
                       const StackDispatch* stack = nullptr, const AccessList* access = nullptr);
hipError_t validateDispatch(const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                            const uint32_t* code, size_t bytes,
                            const std::vector<VkDescriptorBufferInfo>& buffers,
                            const std::vector<uint32_t>& scalars);
hipError_t dispatch(VkDevice device, VkQueue queue, uint32_t family,
                    const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                    const uint32_t* code, size_t bytes,
                    const std::vector<VkDescriptorBufferInfo>& buffers,
                    const std::vector<uint32_t>& scalars, uint32_t dynamicWords,
                    CompiledGraph* graph = nullptr, uint64_t externalMask = 0,
                    bool anyHighExternal = false, const AccessList* access = nullptr);
} // namespace aurora

extern "C" {
uint64_t auroraElidedEagerBarriers();
uint64_t auroraEmittedEagerBarriers();
void auroraResetEagerBarrierStats();
uint64_t auroraElidedGraphBarriers();
uint64_t auroraEmittedGraphBarriers();
void auroraResetGraphBarrierStats();
}
