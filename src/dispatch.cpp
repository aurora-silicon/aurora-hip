// Batched Vulkan command recording and pooled submission resources. The runtime
// holds its device mutex around all queue operations and keeps mapped buffers alive.
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace aurora {

namespace {
std::atomic<bool> gFaulted{false};
std::atomic<uint64_t> gAcceptedSerial{0};
std::atomic<uint64_t> gCompletedSerial{0};
std::atomic<uint64_t> gEagerBarriersEmitted{0};
std::atomic<uint64_t> gEagerBarriersElided{0};
std::atomic<uint64_t> gGraphBarriersEmitted{0};
std::atomic<uint64_t> gGraphBarriersElided{0};
VkBuffer gNullStorageBuffer = VK_NULL_HANDLE;
std::mutex gFaultMutex;
std::string gFaultMessage;

void bumpAccepted(uint64_t serial) {
    if (!serial) return;
    uint64_t cur = gAcceptedSerial.load(std::memory_order_relaxed);
    while (serial > cur &&
           !gAcceptedSerial.compare_exchange_weak(cur, serial, std::memory_order_release,
                                                  std::memory_order_relaxed)) {
    }
}

void bumpCompleted(uint64_t serial) {
    if (!serial) return;
    uint64_t cur = gCompletedSerial.load(std::memory_order_relaxed);
    while (serial > cur &&
           !gCompletedSerial.compare_exchange_weak(cur, serial, std::memory_order_release,
                                                  std::memory_order_relaxed)) {
    }
}
} // namespace

void recordDeviceFault(const char* message) {
    {
        std::lock_guard lock(gFaultMutex);
        if (gFaultMessage.empty())
            gFaultMessage = message && message[0] ? message : "Vulkan queue failure";
    }
    gFaulted.store(true, std::memory_order_release);
}

bool isDeviceFaulted() { return gFaulted.load(std::memory_order_acquire); }

hipError_t deviceFaultStatus(char* msgBuf, size_t msgCap) {
    if (!isDeviceFaulted()) {
        if (msgBuf && msgCap) msgBuf[0] = '\0';
        return hipSuccess;
    }
    if (msgBuf && msgCap) {
        std::lock_guard lock(gFaultMutex);
        const size_t n = std::min(msgCap - 1, gFaultMessage.size());
        std::memcpy(msgBuf, gFaultMessage.data(), n);
        msgBuf[n] = '\0';
    }
    return hipErrorLaunchFailure;
}

uint64_t acceptedSerial() { return gAcceptedSerial.load(std::memory_order_acquire); }

// Each recording has its own query slot. Re-recording or destroying the event
// cannot invalidate a previous recording still owned by an in-flight batch.
struct Timestamp {
    explicit Timestamp(VkDevice device) : device(device) {}
    Timestamp(const Timestamp&) = delete;
    Timestamp& operator=(const Timestamp&) = delete;
    VkDevice device;
    VkQueryPool pool{};
    uint64_t serial{};
    ~Timestamp() {
        if (!isDeviceFaulted())
            vkDestroyQueryPool(device, pool, nullptr);
    }
};

namespace {

// Subtraction wraps modulo the queue's counter width. Intervals must be
// shorter than one full counter period. The 64-bit case shifts by zero.
constexpr uint64_t ticks(uint64_t first, uint64_t last, uint32_t validBits) {
    return (last - first) & (UINT64_MAX >> (64 - validBits));
}
static_assert(ticks(0xfffffffe, 1, 32) == 3);
static_assert(ticks(UINT64_MAX - 1, 1, 64) == 3);

// Shader pointers can be temporary or reused by a module. Sample the
// bytecode for a bounded lookup cost, then verify every word on a hit.
// Keys in the index point into the corresponding LRU entry's owned code.
struct PipelineKey {
    VkDevice device;
    const uint32_t* code;
    size_t bytes;
    dim3 block;
    uint32_t count, pushSize, dynamicWords;

    bool operator==(const PipelineKey& other) const {
        return device == other.device && bytes == other.bytes && count == other.count &&
               pushSize == other.pushSize && dynamicWords == other.dynamicWords &&
               block.x == other.block.x && block.y == other.block.y && block.z == other.block.z &&
               std::memcmp(code, other.code, bytes) == 0;
    }
};

struct PipelineHash {
    size_t operator()(const PipelineKey& key) const noexcept {
        size_t hash = std::hash<VkDevice>{}(key.device) ^ key.bytes;
        auto mix = [&](uint32_t value) { hash = (hash ^ value) * 1099511628211ull; };
        mix(key.block.x);
        mix(key.block.y);
        mix(key.block.z);
        mix(key.count);
        mix(key.pushSize);
        mix(key.dynamicWords);
        const size_t words = key.bytes / sizeof(uint32_t);
        for (size_t i = 0; i < 8; ++i) mix(key.code[words * i / 8]);
        return hash;
    }
};

struct SpirvAccessInfo {
    uint32_t readOnlyBindingMask{}; // Bit i = 1 iff set 0 binding i is proven NonWritable SSBO.
    bool usesBda{};                 // True if shader uses PhysicalStorageBuffer / BDA.
    bool valid{};                   // False if SPIR-V is malformed or uses decoration groups.
};

// Reflect read-only storage buffer bindings once at pipeline creation.
// Conservatively defaults any unrecognized, aliased-writable, or non-SSBO
// binding to writable (bit = 0).
SpirvAccessInfo inspectSpirvAccess(const uint32_t* code, size_t bytes) {
    if (!code || bytes < 5 * sizeof(uint32_t) || (bytes % sizeof(uint32_t)) != 0)
        return {};
    const size_t words = bytes / sizeof(uint32_t);
    if (code[0] != 0x07230203u)
        return {};

    std::unordered_map<uint32_t, uint32_t> bindingOf;
    std::unordered_map<uint32_t, uint32_t> setOf;
    std::unordered_set<uint32_t> nonWritableVars;
    std::unordered_set<uint32_t> blockStructs;
    std::unordered_set<uint32_t> bufferBlockStructs;
    std::unordered_map<uint32_t, std::unordered_set<uint32_t>> nonWritableMembers;
    std::unordered_map<uint32_t, uint32_t> structMemberCount;
    struct PtrType {
        uint32_t storageClass;
        uint32_t pointee;
    };
    std::unordered_map<uint32_t, PtrType> ptrTypes;
    struct GlobalVar {
        uint32_t id;
        uint32_t ptrTypeId;
        uint32_t storageClass;
    };
    std::vector<GlobalVar> vars;
    bool usesBda = false;

    for (size_t i = 5; i < words;) {
        const uint32_t word = code[i];
        const uint32_t len = word >> 16;
        const uint32_t op = word & 0xffffu;
        if (len == 0 || i + len > words)
            return {};
        switch (op) {
        case 14u: // OpMemoryModel
            if (len >= 3 && code[i + 1] == 5348u) // PhysicalStorageBuffer64
                usesBda = true;
            break;
        case 17u: // OpCapability
            if (len >= 2 && code[i + 1] == 5347u) // PhysicalStorageBufferAddresses
                usesBda = true;
            break;
        case 30u: // OpTypeStruct
            if (len >= 2)
                structMemberCount[code[i + 1]] = len - 2;
            break;
        case 32u: // OpTypePointer
            if (len == 4) {
                if (code[i + 2] == 5349u) // PhysicalStorageBuffer
                    usesBda = true;
                ptrTypes[code[i + 1]] = {code[i + 2], code[i + 3]};
            }
            break;
        case 54u: // OpFunction: all capabilities, decorations, types, and global vars precede this.
            i = words;
            continue;
        case 59u: // OpVariable
            if (len >= 4)
                vars.push_back({code[i + 2], code[i + 1], code[i + 3]});
            break;
        case 71u: // OpDecorate
            if (len >= 3) {
                const uint32_t target = code[i + 1];
                const uint32_t dec = code[i + 2];
                if (dec == 2u) blockStructs.insert(target);          // Block
                else if (dec == 3u) bufferBlockStructs.insert(target); // BufferBlock
                else if (dec == 24u) nonWritableVars.insert(target); // NonWritable
                else if (dec == 33u && len >= 4) bindingOf[target] = code[i + 3]; // Binding
                else if (dec == 34u && len >= 4) setOf[target] = code[i + 3];     // DescriptorSet
            }
            break;
        case 72u: // OpMemberDecorate
            if (len >= 4 && code[i + 3] == 24u) // NonWritable
                nonWritableMembers[code[i + 1]].insert(code[i + 2]);
            break;
        case 75u: // OpGroupDecorate
        case 76u: // OpGroupMemberDecorate
            return {0u, usesBda, false};
        default:
            break;
        }
        i += len;
    }

    uint32_t seenMask = 0;
    uint32_t writableMask = 0;
    for (const auto& v : vars) {
        auto bindIt = bindingOf.find(v.id);
        if (bindIt == bindingOf.end())
            continue;
        auto setIt = setOf.find(v.id);
        if (setIt != setOf.end() && setIt->second != 0u)
            continue;
        const uint32_t binding = bindIt->second;
        if (binding >= 32u)
            continue;
        seenMask |= (1u << binding);

        auto ptrIt = ptrTypes.find(v.ptrTypeId);
        if (ptrIt == ptrTypes.end() || ptrIt->second.storageClass != v.storageClass) {
            writableMask |= (1u << binding);
            continue;
        }
        const uint32_t pointee = ptrIt->second.pointee;
        // StorageBuffer (12) + Block, or Vulkan 1.0 Uniform (2) + BufferBlock.
        const bool isSsbo =
            (v.storageClass == 12u && blockStructs.count(pointee)) ||
            (v.storageClass == 2u && bufferBlockStructs.count(pointee));
        if (!isSsbo) {
            writableMask |= (1u << binding);
            continue;
        }

        bool provenReadOnly = nonWritableVars.count(v.id) != 0;
        if (!provenReadOnly) {
            auto mcIt = structMemberCount.find(pointee);
            auto nwIt = nonWritableMembers.find(pointee);
            if (mcIt != structMemberCount.end() && mcIt->second > 0 &&
                nwIt != nonWritableMembers.end()) {
                const uint32_t memberCount = mcIt->second;
                bool allNonWritable = true;
                for (uint32_t m = 0; m < memberCount; ++m) {
                    if (!nwIt->second.count(m)) {
                        allNonWritable = false;
                        break;
                    }
                }
                provenReadOnly = allNonWritable;
            }
        }
        if (!provenReadOnly)
            writableMask |= (1u << binding);
    }
    return {seenMask & ~writableMask, usesBda, true};
}

struct Pipeline {
    explicit Pipeline(PipelineKey input)
        : device(input.device), code(input.code, input.code + input.bytes / sizeof(uint32_t)),
          key(input) { key.code = code.data(); }
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    VkDevice device;
    std::vector<uint32_t> code;
    PipelineKey key;
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    SpirvAccessInfo access{};

    ~Pipeline() {
        if (isDeviceFaulted()) return;
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
    }
};

struct TrackedSpan {
    VkBuffer buffer{};
    VkDeviceSize offset{};
    VkDeviceSize size{};
    bool isWrite{};
    VkPipelineStageFlags stage{};
};

bool spansOverlap(const TrackedSpan& a, const BufferAccess& b) {
    if (a.buffer != b.buffer)
        return false;
    if (a.size == VK_WHOLE_SIZE || b.size == VK_WHOLE_SIZE)
        return true;
    if (a.size == 0 || b.size == 0)
        return false;
    if (a.offset < b.offset)
        return (b.offset - a.offset) < a.size;
    return (a.offset - b.offset) < b.size;
}

// Zero-allocation buffer hazard tracker shared by eager Batches and CompiledGraphs.
struct HazardTracker {
    TrackedSpan spans[kMaxTrackedSpans]{};
    uint32_t spanCount{};
    bool hasTrackedRead{};
    bool hasTrackedWrite{};
    bool hasOpaqueRead{};
    bool hasOpaqueWrite{};

    bool empty() const {
        return spanCount == 0 && !hasOpaqueRead && !hasOpaqueWrite;
    }

    void reset() {
        spanCount = 0;
        hasTrackedRead = false;
        hasTrackedWrite = false;
        hasOpaqueRead = false;
        hasOpaqueWrite = false;
    }

    bool hasHazard(const AccessList& incoming, bool lastWasTimestamp = false) const {
        if (lastWasTimestamp)
            return true;
        if (incoming.count == 0 && !incoming.opaqueRead && !incoming.opaqueWrite)
            return true;

        bool inHasRead = incoming.opaqueRead;
        bool inHasWrite = incoming.opaqueWrite;
        for (uint32_t i = 0; i < incoming.count; ++i) {
            if (incoming.spans[i].isWrite)
                inHasWrite = true;
            else
                inHasRead = true;
        }

        const bool trackedHasRead = hasOpaqueRead || hasTrackedRead;
        const bool trackedHasWrite = hasOpaqueWrite || hasTrackedWrite;

        // Conservative opaque hazard checks (RAW, WAR, WAW).
        if (hasOpaqueWrite && (inHasRead || inHasWrite))
            return true;
        if (hasOpaqueRead && inHasWrite)
            return true;
        if (incoming.opaqueRead && trackedHasWrite)
            return true;
        if (incoming.opaqueWrite && (trackedHasRead || trackedHasWrite))
            return true;

        // Exact span-vs-span RAW, WAR, WAW checks (RAR is permitted without barrier).
        for (uint32_t i = 0; i < incoming.count; ++i) {
            const auto& inSpan = incoming.spans[i];
            for (uint32_t j = 0; j < spanCount; ++j) {
                const auto& prev = spans[j];
                if (!inSpan.isWrite && !prev.isWrite)
                    continue; // RAR: no hazard.
                if (spansOverlap(prev, inSpan))
                    return true;
            }
        }
        return false;
    }

    void record(const AccessList& incoming, VkPipelineStageFlags stage) {
        if (incoming.opaqueRead)
            hasOpaqueRead = true;
        if (incoming.opaqueWrite)
            hasOpaqueWrite = true;
        for (uint32_t i = 0; i < incoming.count; ++i) {
            const auto& s = incoming.spans[i];
            bool duplicate = false;
            for (uint32_t j = 0; j < spanCount; ++j) {
                auto& existing = spans[j];
                if (existing.buffer == s.buffer && existing.offset == s.offset &&
                    existing.size == s.size && existing.isWrite == s.isWrite) {
                    existing.stage |= stage;
                    duplicate = true;
                    break;
                }
            }
            if (duplicate)
                continue;
            if (spanCount < kMaxTrackedSpans) {
                spans[spanCount++] = {s.buffer, s.offset, s.size, s.isWrite, stage};
                if (s.isWrite)
                    hasTrackedWrite = true;
                else
                    hasTrackedRead = true;
            } else {
                if (s.isWrite)
                    hasOpaqueWrite = true;
                else
                    hasOpaqueRead = true;
            }
        }
    }

    void mergeFrom(const HazardTracker& other) {
        if (other.hasOpaqueRead)
            hasOpaqueRead = true;
        if (other.hasOpaqueWrite)
            hasOpaqueWrite = true;
        for (uint32_t i = 0; i < other.spanCount; ++i) {
            const auto& s = other.spans[i];
            bool duplicate = false;
            for (uint32_t j = 0; j < spanCount; ++j) {
                auto& existing = spans[j];
                if (existing.buffer == s.buffer && existing.offset == s.offset &&
                    existing.size == s.size && existing.isWrite == s.isWrite) {
                    existing.stage |= s.stage;
                    duplicate = true;
                    break;
                }
            }
            if (duplicate)
                continue;
            if (spanCount < kMaxTrackedSpans) {
                spans[spanCount++] = s;
                if (s.isWrite)
                    hasTrackedWrite = true;
                else
                    hasTrackedRead = true;
            } else {
                if (s.isWrite)
                    hasOpaqueWrite = true;
                else
                    hasOpaqueRead = true;
            }
        }
    }
};

constexpr size_t max_pipelines = 1024;
constexpr size_t max_outstanding = 32;
constexpr size_t max_idle_batches = 8;
constexpr uint32_t max_batch_ops = 512;
constexpr uint32_t default_pool_sets = 64;
constexpr uint32_t default_pool_buffers = 512;

// One Vulkan submission (or host callback barrier). Completed GPU batches are
// recycled so steady-state launches reuse their command pool, primary command
// buffer, descriptor pool and fence without per-launch Vulkan object churn.
struct Batch {
    explicit Batch(VkDevice device) : device(device) {}
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    VkDevice device;
    uint32_t family{};
    VkCommandPool commands{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    ArgumentRing args;
    // Fence-only submissions keep a reusable recording alive through retirement.
    std::shared_ptr<CompiledGraph> graph;
    VkDescriptorPool descriptors{};
    uint32_t descriptorSetsCap{};
    uint32_t descriptorBuffersCap{};
    uint32_t descriptorSetsUsed{};
    uint32_t descriptorBuffersUsed{};

    uint64_t firstSerial{};
    uint64_t lastSerial{};
    uint32_t ops{};
    VkPipeline boundPipeline{};
    bool needsHostBarrier{};
    VkAccessFlags pendingWrites{};
    bool lastWasTimestamp{};
    // Live hazard tracking since the last intra-batch barrier.
    HazardTracker tracker;
    // A cache eviction must leave pipelines alive until the batch fence signals.
    std::vector<std::shared_ptr<Pipeline>> pipelines;
    std::vector<std::shared_ptr<Timestamp>> timestamps;
    // External semaphores referenced by this submission stay alive until fence retirement.
    std::vector<VkSemaphore> waitSemaphores;
    std::vector<VkPipelineStageFlags> waitStages;
    std::vector<VkSemaphore> signalSemaphores;
    std::vector<std::shared_ptr<void>> semLifetimes;
    // Valid for a host operation or a submission queued behind one.
    std::future<VkResult> deferred;

    void clearHazardTracking() {
        tracker.reset();
    }

    void resetMetadata() {
        args.used = 0;
        firstSerial = 0;
        lastSerial = 0;
        ops = 0;
        boundPipeline = VK_NULL_HANDLE;
        needsHostBarrier = false;
        pendingWrites = 0;
        lastWasTimestamp = false;
        clearHazardTracking();
        descriptorSetsUsed = 0;
        descriptorBuffersUsed = 0;
        pipelines.clear();
        timestamps.clear();
        waitSemaphores.clear();
        waitStages.clear();
        signalSemaphores.clear();
        semLifetimes.clear();
        deferred = {};
    }

    ~Batch() {
        if (isDeviceFaulted()) return;
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, commands, nullptr);
        vkDestroyDescriptorPool(device, descriptors, nullptr);
    }
};

// A callback is a boundary on Aurora's single physical queue. While one
// is pending the worker owns queue submission, so later kernels can be
// recorded immediately without racing host writes or blocking the caller.
class HostQueue {
    using Task = std::packaged_task<VkResult()>;
    std::mutex mutex;
    std::condition_variable ready;
    std::list<Task> tasks;
    bool stopping{};
    std::thread worker;

    void run() {
        for (;;) {
            Task task;
            {
                std::unique_lock lock(mutex);
                ready.wait(lock, [&] { return stopping || !tasks.empty(); });
                if (tasks.empty()) return;
                task = std::move(tasks.front());
                tasks.pop_front();
            }
            task();
        }
    }
public:
    void stop() {
        if (!worker.joinable()) return;
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        ready.notify_one();
        worker.join();
    }
    ~HostQueue() { stop(); }
    template<class F> hipError_t push(Batch& batch, F fn) {
        if (!worker.joinable()) {
            try {
                worker = std::thread(&HostQueue::run, this);
            } catch (const std::system_error&) {
                return hipErrorOperatingSystem;
            }
        }
        Task task(fn);
        batch.deferred = task.get_future();
        {
            std::lock_guard lock(mutex);
            tasks.push_back(std::move(task));
        }
        ready.notify_one();
        return hipSuccess;
    }
};

struct QueueState {
    VkQueue queue{};
    uint32_t lastFamily{};
    uint64_t submitted{};
    uint64_t graphBarriers{};
    uint64_t flushed{};
    uint64_t completed{};
    std::list<std::shared_ptr<Pipeline>> cache;
    std::unordered_map<PipelineKey, decltype(cache)::iterator, PipelineHash> index;
    std::list<Batch> idleGraphs;
    std::list<Batch> open;
    std::list<Batch> outstanding;
    std::list<Batch> idle;
    std::vector<VkSemaphore> pendingWaitSemaphores;
    std::vector<VkPipelineStageFlags> pendingWaitStages;
    std::vector<std::shared_ptr<void>> pendingWaitLifetimes;
    uint64_t pendingWaitFirstSerial{};
    uint64_t pendingWaitSerial{};
    HostQueue host;
    bool deferring() const {
        return !outstanding.empty() && outstanding.back().deferred.valid() &&
               outstanding.back().deferred.wait_for(std::chrono::seconds(0)) !=
                   std::future_status::ready;
    }
    uint64_t attachPendingWaits(Batch& batch) {
        if (pendingWaitSemaphores.empty()) return 0;
        batch.waitSemaphores.insert(batch.waitSemaphores.end(),
                                    pendingWaitSemaphores.begin(), pendingWaitSemaphores.end());
        batch.waitStages.insert(batch.waitStages.end(),
                                pendingWaitStages.begin(), pendingWaitStages.end());
        batch.semLifetimes.insert(batch.semLifetimes.end(),
                                  pendingWaitLifetimes.begin(), pendingWaitLifetimes.end());
        const uint64_t firstWait = pendingWaitFirstSerial;
        if (firstWait)
            batch.firstSerial = batch.firstSerial ? std::min(batch.firstSerial, firstWait) : firstWait;
        pendingWaitSemaphores.clear();
        pendingWaitStages.clear();
        pendingWaitLifetimes.clear();
        pendingWaitFirstSerial = 0;
        pendingWaitSerial = 0;
        return firstWait;
    }
};
QueueState* state = nullptr;

hipError_t result(VkResult status) {
    switch (status) {
    case VK_SUCCESS:
        return hipSuccess;
    case VK_NOT_READY:
        return hipErrorNotReady;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    case VK_ERROR_OUT_OF_POOL_MEMORY:
        return hipErrorOutOfMemory;
    default:
        return hipErrorLaunchFailure;
    }
}

bool fits(const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block) {
    const uint32_t counts[] = {grid.x, grid.y, grid.z};
    const uint32_t sizes[] = {block.x, block.y, block.z};
    uint32_t remaining = limits.maxComputeWorkGroupInvocations;
    for (unsigned i = 0; i < 3; ++i) {
        if (!counts[i] || counts[i] > limits.maxComputeWorkGroupCount[i] || !sizes[i] ||
            sizes[i] > limits.maxComputeWorkGroupSize[i] || sizes[i] > remaining)
            return false;
        remaining /= sizes[i];
    }
    return true;
}

// Specialization and layout affect pipeline creation. The grid, argument
// values and descriptors remain dynamic, so a hit can reuse the pipeline.
hipError_t preparePipeline(VkDevice device, dim3 block, uint32_t count, VkPushConstantRange push,
                           const uint32_t* code, size_t bytes, uint32_t dynamicWords) {
    auto& cache = state->cache;
    const PipelineKey key{device, code, bytes, block, count, push.size, dynamicWords};
    auto& index = state->index;
    if (auto found = index.find(key); found != index.end()) {
        cache.splice(cache.begin(), cache, found->second);
        return hipSuccess;
    }

    // Publish only fully initialized objects. A failed build leaves the
    // previous entries intact and the local owner releases partial state.
    auto pending = std::make_shared<Pipeline>(key);
    auto& entry = *pending;
    if (count) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(count);
        for (uint32_t i = 0; i < count; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                           nullptr};
        VkDescriptorSetLayoutCreateInfo set_info{};
        set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        set_info.bindingCount = count;
        set_info.pBindings = bindings.data();
        auto status = vkCreateDescriptorSetLayout(device, &set_info, nullptr, &entry.set_layout);
        if (status != VK_SUCCESS) {
            entry.set_layout = VK_NULL_HANDLE;
            return result(status);
        }
    }

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = count ? 1 : 0;
    layout_info.pSetLayouts = &entry.set_layout;
    layout_info.pushConstantRangeCount = push.size ? 1 : 0;
    layout_info.pPushConstantRanges = &push;
    auto status = vkCreatePipelineLayout(device, &layout_info, nullptr, &entry.layout);
    if (status != VK_SUCCESS) {
        entry.layout = VK_NULL_HANDLE;
        return result(status);
    }

    VkShaderModule shader{};
    VkShaderModuleCreateInfo shader_info{};
    shader_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader_info.codeSize = bytes;
    shader_info.pCode = code;
    status = vkCreateShaderModule(device, &shader_info, nullptr, &shader);
    if (status != VK_SUCCESS)
        return result(status);

    // IDs 0–2 set local dimensions. Only kernels declaring dynamic shared
    // memory receive ID 3, the number of 32-bit words in their shared array.
    const uint32_t sizes[] = {block.x, block.y, block.z, dynamicWords};
    const VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
    const uint32_t sizeCount = dynamicWords ? 4 : 3;
    const VkSpecializationInfo spec{sizeCount, entries, sizeCount * sizeof(uint32_t), sizes};
    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    if (requireWave32()) pipeline_info.stage.pNext = &wave;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = shader;
    pipeline_info.stage.pName = "main";
    pipeline_info.stage.pSpecializationInfo = &spec;
    pipeline_info.layout = entry.layout;
    status = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                      &entry.pipeline);
    vkDestroyShaderModule(device, shader, nullptr);
    if (status != VK_SUCCESS)
        return result(status);

    entry.access = inspectSpirvAccess(code, bytes);

    // Allocate both nodes before publishing either. Splice preserves iterators.
    decltype(state->cache) ready;
    ready.push_front(std::move(pending));
    index.emplace(entry.key, ready.begin());
    cache.splice(cache.begin(), ready);
    if (cache.size() > max_pipelines) {
        index.erase(cache.back()->key);
        cache.pop_back();
    }
    return hipSuccess;
}

hipError_t flushOpen(VkDevice device);

// Retire in submission order, releasing descriptors and pipelines only
// after Vulkan has finished using every object owned by that batch.
hipError_t retire(VkDevice device, size_t allowed_pending, uint64_t through) {
    if (!state)
        return hipSuccess;
    if (isDeviceFaulted())
        return hipErrorLaunchFailure;
    if (through > state->flushed && !state->open.empty()) {
        if (auto rc = flushOpen(device))
            return rc;
    }
    while (!state->outstanding.empty() && state->outstanding.front().firstSerial <= through) {
        auto& front = state->outstanding.front();
        if (front.deferred.valid()) {
            if (state->outstanding.size() <= allowed_pending &&
                front.deferred.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                return hipErrorNotReady;
            const auto rc = front.deferred.get();
            if (rc != VK_SUCCESS || !front.fence) {
                if (rc == VK_SUCCESS) {
                    state->completed = front.lastSerial;
                    bumpCompleted(front.lastSerial);
                } else {
                    recordDeviceFault(rc == VK_ERROR_DEVICE_LOST
                                          ? "deferred queue operation reported VK_ERROR_DEVICE_LOST"
                                          : "deferred queue operation failed");
                }
                state->outstanding.pop_front();
                if (rc != VK_SUCCESS)
                    return result(rc);
                continue;
            }
        }
        const auto fence = front.fence;
        const auto status = state->outstanding.size() > allowed_pending
                                ? vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX)
                                : vkGetFenceStatus(device, fence);
        if (status != VK_SUCCESS) {
            if (status != VK_NOT_READY) {
                recordDeviceFault(status == VK_ERROR_DEVICE_LOST
                                      ? "fence wait reported VK_ERROR_DEVICE_LOST"
                                      : "fence wait failed");
            }
            return result(status);
        }
        state->completed = front.lastSerial;
        bumpCompleted(front.lastSerial);
        if (front.graph && state->idleGraphs.size() < max_idle_batches) {
            front.graph.reset();
            front.waitSemaphores.clear();
            front.waitStages.clear();
            front.signalSemaphores.clear();
            front.semLifetimes.clear();
            state->idleGraphs.splice(state->idleGraphs.end(), state->outstanding, state->outstanding.begin());
        } else if (front.commands && front.fence && state->idle.size() < max_idle_batches) {
            front.resetMetadata();
            state->idle.splice(state->idle.end(), state->outstanding, state->outstanding.begin());
        } else {
            state->outstanding.pop_front();
        }
    }
    return hipSuccess;
}

hipError_t finishRecording(Batch& batch) {
    // Ensure host-visible coherent reads and subsequent submissions see all
    // writes produced inside this batch.
    if (batch.needsHostBarrier) {
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(batch.cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
    if (batch.lastWasTimestamp) {
        vkCmdPipelineBarrier(batch.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 0, nullptr);
    }
    batch.clearHazardTracking();

    return result(vkEndCommandBuffer(batch.cmd));
}

hipError_t submitBatch(Batch& batch, VkCommandBuffer cmd, uint64_t serial) {
    auto submit = [queue = state->queue, cmd, fence = batch.fence, serial,
                   waits = batch.waitSemaphores, stages = batch.waitStages,
                   signals = batch.signalSemaphores] {
        if (isDeviceFaulted())
            return VK_ERROR_DEVICE_LOST;
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd;
        if (!waits.empty()) {
            info.waitSemaphoreCount = static_cast<uint32_t>(waits.size());
            info.pWaitSemaphores = waits.data();
            info.pWaitDstStageMask = stages.data();
        }
        if (!signals.empty()) {
            info.signalSemaphoreCount = static_cast<uint32_t>(signals.size());
            info.pSignalSemaphores = signals.data();
        }
        const auto rc = vkQueueSubmit(queue, 1, &info, fence);
        if (rc == VK_SUCCESS) {
            bumpAccepted(serial);
        } else {
            recordDeviceFault(rc == VK_ERROR_DEVICE_LOST
                                  ? "vkQueueSubmit returned VK_ERROR_DEVICE_LOST"
                                  : "vkQueueSubmit failed");
        }
        return rc;
    };
    if (state->deferring()) return state->host.push(batch, std::move(submit));
    return result(submit());
}

hipError_t flushOpen(VkDevice device) {
    if (!state || state->open.empty()) return hipSuccess;
    if (isDeviceFaulted()) return hipErrorLaunchFailure;
    if (!state->open.front().ops) {
        state->open.clear();
        return hipSuccess;
    }
    // Reap finished batches before submitting another; through == state->flushed
    // never recurses back into flushOpen.
    const auto progress = retire(device, max_outstanding - 1, state->flushed);
    if (progress != hipSuccess && progress != hipErrorNotReady)
        return progress;

    std::list<Batch> pending;
    pending.splice(pending.end(), state->open);
    auto& batch = pending.front();
    state->attachPendingWaits(batch);

    if (auto rc = finishRecording(batch)) return rc;
    if (auto rc = submitBatch(batch, batch.cmd, batch.lastSerial)) return rc;
    state->flushed = batch.lastSerial;
    state->outstanding.splice(state->outstanding.end(), pending);
    return hipSuccess;
}

hipError_t drainDeferred(VkDevice device) {
    while (state && state->deferring()) {
        auto rc = retire(device, 0, state->flushed);
        if (rc != hipSuccess) return rc;
    }
    return hipSuccess;
}

hipError_t ensureDescriptorPool(VkDevice device, Batch& batch, uint32_t needSets,
                                uint32_t needBuffers) {
    if (batch.descriptors && batch.descriptorSetsUsed + needSets <= batch.descriptorSetsCap &&
        batch.descriptorBuffersUsed + needBuffers <= batch.descriptorBuffersCap)
        return hipSuccess;

    // Only create or grow the pool when the batch has not yet handed out sets.
    if (batch.descriptors) {
        vkDestroyDescriptorPool(device, batch.descriptors, nullptr);
        batch.descriptors = VK_NULL_HANDLE;
        batch.descriptorSetsCap = 0;
        batch.descriptorBuffersCap = 0;
    }
    const uint32_t sets = std::max(default_pool_sets, needSets);
    const uint32_t bufs = std::max(default_pool_buffers, needBuffers);
    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bufs};
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = sets;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    auto status = vkCreateDescriptorPool(device, &pool_info, nullptr, &batch.descriptors);
    if (status != VK_SUCCESS) {
        batch.descriptors = VK_NULL_HANDLE;
        return result(status);
    }
    batch.descriptorSetsCap = sets;
    batch.descriptorBuffersCap = bufs;
    batch.descriptorSetsUsed = 0;
    batch.descriptorBuffersUsed = 0;
    return hipSuccess;
}

hipError_t createCommands(Batch& b, uint32_t family, VkCommandPoolCreateFlags flags) {
    const auto device = b.device;
    b.family = family;
    VkCommandPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.flags = flags;
    pool.queueFamilyIndex = family;
    auto status = vkCreateCommandPool(device, &pool, nullptr, &b.commands);
    if (status != VK_SUCCESS) {
        b.commands = VK_NULL_HANDLE;
        return result(status);
    }
    VkCommandBufferAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = b.commands;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    status = vkAllocateCommandBuffers(device, &allocate, &b.cmd);
    if (status != VK_SUCCESS)
        return result(status);
    return hipSuccess;
}

hipError_t createFence(Batch& b) {
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    auto status = vkCreateFence(b.device, &fence_info, nullptr, &b.fence);
    if (status != VK_SUCCESS) {
        b.fence = VK_NULL_HANDLE;
        return result(status);
    }
    return hipSuccess;
}

// Acquire or reuse an open recording batch with capacity for one operation
// needing `needBuffers` storage buffer descriptors (0 if none).
hipError_t acquireOpen(VkDevice device, VkQueue queue, uint32_t family, uint32_t needBuffers,
                        size_t argumentBytes = 0) try {
    if (isDeviceFaulted())
        return hipErrorLaunchFailure;
    if (!state)
        state = new QueueState;
    state->queue = queue;
    state->lastFamily = family;

    const uint32_t needSets = needBuffers ? 1u : 0u;
    if (!state->open.empty()) {
        auto& cur = state->open.front();
        const bool poolFull =
            needSets && cur.descriptors &&
            (cur.descriptorSetsUsed + needSets > cur.descriptorSetsCap ||
             cur.descriptorBuffersUsed + needBuffers > cur.descriptorBuffersCap);
        const bool needsNewPool = needSets && !cur.descriptors;
        const bool ringFull = cur.args.used && argumentBytes > cur.args.capacity - cur.args.used;
        if (cur.family != family || cur.ops >= max_batch_ops || poolFull || ringFull) {
            if (auto rc = flushOpen(device))
                return rc;
        } else if (needsNewPool) {
            if (auto rc = ensureDescriptorPool(device, cur, needSets, needBuffers))
                return rc;
        }
    }

    if (!state->open.empty())
        return hipSuccess;

    std::list<Batch> pending;
    for (auto it = state->idle.begin(); it != state->idle.end(); ++it) {
        if (it->family == family) {
            pending.splice(pending.end(), state->idle, it);
            break;
        }
    }
    if (pending.empty()) {
        auto& b = pending.emplace_back(device);
        if (auto rc = createCommands(b, family, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT)) return rc;
        if (auto rc = createFence(b)) return rc;
    } else {
        auto& b = pending.front();
        auto status = vkResetCommandPool(device, b.commands, 0);
        if (status != VK_SUCCESS)
            return result(status);
        status = vkResetFences(device, 1, &b.fence);
        if (status != VK_SUCCESS)
            return result(status);
        if (b.descriptors) {
            status = vkResetDescriptorPool(device, b.descriptors, 0);
            if (status != VK_SUCCESS)
                return result(status);
            b.descriptorSetsUsed = 0;
            b.descriptorBuffersUsed = 0;
        }
    }

    auto& batch = pending.front();
    if (needSets) {
        if (auto rc = ensureDescriptorPool(device, batch, needSets, needBuffers))
            return rc;
    }

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    auto status = vkBeginCommandBuffer(batch.cmd, &begin);
    if (status != VK_SUCCESS)
        return result(status);

    state->open.splice(state->open.end(), pending);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

// Emit an intra-batch device dependency barrier before appending a new command
// after an earlier command in the same command buffer.
bool emitIntraBarrier(Batch& batch) {
    if (!batch.ops || (!batch.lastWasTimestamp && !batch.pendingWrites))
        return false;
    // Keep subsequent kernels and copies from starting before a preceding
    // timestamp, and never skip flushing pending shader/transfer writes when
    // a timestamp also intervened.
    VkPipelineStageFlags srcStage =
        batch.lastWasTimestamp ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : 0;
    if (batch.pendingWrites & VK_ACCESS_SHADER_WRITE_BIT)
        srcStage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (batch.pendingWrites & VK_ACCESS_TRANSFER_WRITE_BIT)
        srcStage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = batch.pendingWrites;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const uint32_t count = batch.pendingWrites ? 1u : 0u;
    batch.pendingWrites = 0;
    batch.clearHazardTracking();
    vkCmdPipelineBarrier(batch.cmd, srcStage,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, count, count ? &barrier : nullptr, 0, nullptr, 0, nullptr);
    return true;
}

bool eagerDagBarriersEnabled() {
    const char* env = std::getenv("AURORA_HIP_EAGER_DAG_BARRIERS");
    return !env || std::strcmp(env, "0") != 0;
}

void prepareEagerBarrier(Batch& batch, const AccessList& incoming, VkPipelineStageFlags stage) {
    const bool wouldHaveBarried =
        batch.ops > 0 && (batch.lastWasTimestamp || batch.pendingWrites != 0);
    if (wouldHaveBarried) {
        const bool needBarrier =
            !eagerDagBarriersEnabled() || batch.tracker.hasHazard(incoming, batch.lastWasTimestamp);
        if (needBarrier) {
            if (emitIntraBarrier(batch))
                gEagerBarriersEmitted.fetch_add(1, std::memory_order_relaxed);
        } else {
            gEagerBarriersElided.fetch_add(1, std::memory_order_relaxed);
        }
    }
    batch.tracker.record(incoming, stage);
}

bool spanMatchesDescriptor(const BufferAccess& h, const VkDescriptorBufferInfo& d) {
    if (h.buffer != d.buffer || h.size == 0)
        return false;
    // Case 1: h is a narrowed sub-span contained inside d (sub-slab precision).
    if (h.offset >= d.offset) {
        if (d.range == VK_WHOLE_SIZE)
            return true;
        if (h.size != VK_WHOLE_SIZE) {
            const VkDeviceSize rel = h.offset - d.offset;
            if (rel <= d.range && h.size <= d.range - rel)
                return true;
        }
    }
    // Case 2: h contains d (caller hinted the full allocation for a subview).
    if (h.offset <= d.offset) {
        if (h.size == VK_WHOLE_SIZE)
            return true;
        if (d.range != VK_WHOLE_SIZE) {
            const VkDeviceSize rel = d.offset - h.offset;
            if (rel <= h.size && d.range <= h.size - rel)
                return true;
        }
    }
    return false;
}

AccessList buildDescriptorAccess(const SpirvAccessInfo& spirv,
                                 const std::vector<VkDescriptorBufferInfo>& buffers,
                                 uint64_t externalMask, bool anyHighExternal,
                                 const AccessList* explicitAccess) {
    if (buffers.empty())
        return explicitAccess ? *explicitAccess : AccessList::opaque();
    if (!spirv.valid || spirv.usesBda)
        return AccessList::opaque();

    auto isNullStorage = [](VkBuffer buf) {
        return gNullStorageBuffer != VK_NULL_HANDLE && buf == gNullStorageBuffer;
    };

    auto fullDescriptorAccess = [&]() {
        AccessList full{};
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            if (isNullStorage(buffers[i].buffer))
                continue;
            const bool readOnly = (i < 32u) && (((spirv.readOnlyBindingMask >> i) & 1u) != 0u);
            const bool isWrite = !readOnly;
            const bool isExternal =
                (i < 64u) ? (((externalMask >> i) & 1ull) != 0ull) : anyHighExternal;
            if (isExternal) {
                if (isWrite) full.opaqueWrite = true;
                else full.opaqueRead = true;
            } else {
                full.add(buffers[i].buffer, buffers[i].offset, buffers[i].range, isWrite);
            }
        }
        return full;
    };

    if (!explicitAccess)
        return fullDescriptorAccess();
    if (explicitAccess->opaqueRead && explicitAccess->opaqueWrite)
        return *explicitAccess;

    AccessList validated = *explicitAccess;
    const uint32_t spanCount = validated.count;

    // Match non-external, non-nullStorage descriptor bindings against hint spans
    // without replacement so one span on a shared slab cannot satisfy multiple
    // distinct or writable bindings:
    // - Every writable binding requires its own distinct isWrite span (never deduplicated).
    // - A read-only binding with identical (buffer, offset, range) to an earlier
    //   non-external, non-nullStorage binding shares that earlier binding's coverage
    //   (preserving syrkTiles {a, a, c}, fused !bias {baseA, baseB, baseC, baseC},
    //   and FA2 duplicate/unused RO slots).
    uint32_t reqBindings[kMaxTrackedSpans];
    bool reqIsWrite[kMaxTrackedSpans];
    bool reqAllowRoUpgrade[kMaxTrackedSpans];
    uint32_t reqCount = 0;

    for (uint32_t i = 0; i < buffers.size(); ++i) {
        if (isNullStorage(buffers[i].buffer))
            continue;
        const bool readOnly = (i < 32u) && (((spirv.readOnlyBindingMask >> i) & 1u) != 0u);
        const bool isWrite = !readOnly;
        const bool isExternal =
            (i < 64u) ? (((externalMask >> i) & 1ull) != 0ull) : anyHighExternal;
        if (isExternal) {
            if (isWrite) validated.opaqueWrite = true;
            else validated.opaqueRead = true;
            continue;
        }
        if (!isWrite) {
            bool duplicateOfEarlier = false;
            for (uint32_t k = 0; k < i; ++k) {
                if (isNullStorage(buffers[k].buffer))
                    continue;
                const bool kExternal =
                    (k < 64u) ? (((externalMask >> k) & 1ull) != 0ull) : anyHighExternal;
                if (kExternal)
                    continue;
                if (buffers[k].buffer == buffers[i].buffer &&
                    buffers[k].offset == buffers[i].offset &&
                    buffers[k].range == buffers[i].range) {
                    duplicateOfEarlier = true;
                    break;
                }
            }
            if (duplicateOfEarlier)
                continue;
        }

        if (reqCount >= spanCount)
            return fullDescriptorAccess();

        bool allowRoUpgrade = false;
        if (isWrite) {
            bool hasWriteSpan = false;
            for (uint32_t j = 0; j < spanCount; ++j) {
                if (validated.spans[j].isWrite &&
                    spanMatchesDescriptor(validated.spans[j], buffers[i])) {
                    hasWriteSpan = true;
                    break;
                }
            }
            if (!hasWriteSpan) {
                // On a shared VkBuffer (e.g., 2 MiB slab), a missing write hint
                // could mean this writable binding's sub-span was omitted or marked
                // read-only; fall back conservatively. For a unique VkBuffer binding,
                // upgrade its matching narrowed span(s) to write.
                uint32_t sameBufCount = 0;
                for (uint32_t k = 0; k < buffers.size(); ++k) {
                    if (!isNullStorage(buffers[k].buffer) &&
                        buffers[k].buffer == buffers[i].buffer)
                        ++sameBufCount;
                }
                if (sameBufCount > 1)
                    return fullDescriptorAccess();
                allowRoUpgrade = true;
            }
        }

        reqBindings[reqCount] = i;
        reqIsWrite[reqCount] = isWrite;
        reqAllowRoUpgrade[reqCount] = allowRoUpgrade;
        ++reqCount;
    }

    int8_t spanOwner[kMaxTrackedSpans];
    if (spanCount)
        std::memset(spanOwner, -1, spanCount);

    auto canMatch = [&](uint32_t u, uint32_t j) -> bool {
        if (!spanMatchesDescriptor(validated.spans[j], buffers[reqBindings[u]]))
            return false;
        if (reqIsWrite[u] && !reqAllowRoUpgrade[u] && !validated.spans[j].isWrite)
            return false;
        return true;
    };

    // Exact bipartite matching without replacement (reqCount <= spanCount <= 64, stack-only).
    auto tryAssign = [&](auto&& self, uint32_t u, uint64_t& visited) -> bool {
        for (uint32_t j = 0; j < spanCount; ++j) {
            if ((visited >> j) & 1ull)
                continue;
            if (!canMatch(u, j))
                continue;
            visited |= (1ull << j);
            if (spanOwner[j] < 0 || self(self, static_cast<uint32_t>(spanOwner[j]), visited)) {
                spanOwner[j] = static_cast<int8_t>(u);
                return true;
            }
        }
        return false;
    };

    for (uint32_t u = 0; u < reqCount; ++u) {
        uint64_t visited = 0;
        if (!tryAssign(tryAssign, u, visited))
            return fullDescriptorAccess();
    }

    for (uint32_t u = 0; u < reqCount; ++u) {
        if (reqAllowRoUpgrade[u]) {
            const auto& d = buffers[reqBindings[u]];
            for (uint32_t j = 0; j < spanCount; ++j) {
                if (spanMatchesDescriptor(validated.spans[j], d))
                    validated.spans[j].isWrite = true;
            }
        }
    }
    return validated;
}

VkDeviceSize transferSpanSize(VkDeviceSize bytes, size_t rows, size_t pitch,
                              size_t depth, size_t slice) {
    if (!bytes || !rows || !depth)
        return 0;
    VkDeviceSize span = bytes;
    if (rows > 1) {
        if (pitch > (UINT64_MAX - span) / (rows - 1))
            return VK_WHOLE_SIZE;
        span += static_cast<VkDeviceSize>(rows - 1) * pitch;
    }
    if (depth > 1) {
        if (slice > (UINT64_MAX - span) / (depth - 1))
            return VK_WHOLE_SIZE;
        span += static_cast<VkDeviceSize>(depth - 1) * slice;
    }
    return span;
}

void commitOp(Batch& batch, bool isCompute, bool isTransfer, bool isTimestamp) {
    // A graph recording has no fence. Only its eventual submission
    // consumes a serial, regardless of the number of recorded commands.
    if (batch.fence) {
        const uint64_t serial = ++state->submitted;
        if (!batch.ops) batch.firstSerial = serial;
        batch.lastSerial = serial;
    }
    ++batch.ops;
    batch.needsHostBarrier |= (isCompute || isTransfer);
    if (isCompute) batch.pendingWrites |= VK_ACCESS_SHADER_WRITE_BIT;
    if (isTransfer) batch.pendingWrites |= VK_ACCESS_TRANSFER_WRITE_BIT;
    batch.lastWasTimestamp = isTimestamp;
}

} // namespace

struct CompiledGraph {
    explicit CompiledGraph(VkDevice device, bool dagBarriers = false)
        : recording(device), dagBarriers(dagBarriers) {}
    Batch recording;
    HazardTracker priorTracker;
    bool dagBarriers{};
    bool levelBoundaryPending{};
};

namespace {
void prepareGraphBarrier(CompiledGraph& graph, const AccessList& incoming,
                         VkPipelineStageFlags stage) {
    auto& batch = graph.recording;
    if (!graph.dagBarriers) {
        batch.tracker.record(incoming, stage);
        return;
    }
    const bool hasPrior =
        batch.ops > 0 && batch.pendingWrites != 0 && !graph.priorTracker.empty();
    if (hasPrior) {
        if (graph.priorTracker.hasHazard(incoming, batch.lastWasTimestamp)) {
            if (emitIntraBarrier(batch)) {
                ++state->graphBarriers;
                gGraphBarriersEmitted.fetch_add(1, std::memory_order_relaxed);
                graph.levelBoundaryPending = false;
            }
            graph.priorTracker.reset();
        }
    }
    batch.tracker.record(incoming, stage);
}
} // namespace

void setNullStorageBuffer(VkBuffer buffer) { gNullStorageBuffer = buffer; }

hipError_t beginCompiledGraph(VkDevice device, uint32_t family, size_t argumentBytes,
                              uint32_t descriptorSets, uint32_t descriptorBuffers,
                              std::shared_ptr<CompiledGraph>& out, bool dagBarriers) {
    if (!state) state = new QueueState;
    auto graph = std::make_shared<CompiledGraph>(device, dagBarriers);
    auto& batch = graph->recording;
    if (auto rc = createCommands(batch, family, 0)) return rc;
    if (argumentBytes) {
        if (auto rc = allocateArgumentRing(batch.args, argumentBytes)) return rc;
    }
    if (descriptorSets) {
        if (auto rc = ensureDescriptorPool(device, batch, descriptorSets, descriptorBuffers))
            return rc;
    }
    // HIP permits back-to-back asynchronous launches. All per-launch mutable
    // state (including the fence) lives outside the immutable recording.
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    if (auto rc = result(vkBeginCommandBuffer(batch.cmd, &begin))) return rc;
    out = std::move(graph);
    return hipSuccess;
}

void graphAdvanceLevel(CompiledGraph& graph) {
    if (graph.levelBoundaryPending) {
        gGraphBarriersElided.fetch_add(1, std::memory_order_relaxed);
        graph.levelBoundaryPending = false;
    }
    graph.priorTracker.mergeFrom(graph.recording.tracker);
    graph.recording.tracker.reset();
    if (graph.recording.ops > 0 && graph.recording.pendingWrites != 0 &&
        !graph.priorTracker.empty()) {
        graph.levelBoundaryPending = true;
    }
}

void graphBarrier(CompiledGraph& graph) {
    const bool emitted = emitIntraBarrier(graph.recording);
    graph.priorTracker.reset();
    if (emitted) {
        graph.levelBoundaryPending = false;
        ++state->graphBarriers;
        gGraphBarriersEmitted.fetch_add(1, std::memory_order_relaxed);
    }
}

uint64_t recordedGraphBarriers() { return state ? state->graphBarriers : 0; }

uint64_t elidedGraphBarriers() { return gGraphBarriersElided.load(std::memory_order_relaxed); }

uint64_t emittedGraphBarriers() { return gGraphBarriersEmitted.load(std::memory_order_relaxed); }

void resetGraphBarrierStats() {
    gGraphBarriersElided.store(0, std::memory_order_relaxed);
    gGraphBarriersEmitted.store(0, std::memory_order_relaxed);
}

uint64_t elidedEagerBarriers() { return gEagerBarriersElided.load(std::memory_order_relaxed); }

uint64_t emittedEagerBarriers() { return gEagerBarriersEmitted.load(std::memory_order_relaxed); }

void resetEagerBarrierStats() {
    gEagerBarriersElided.store(0, std::memory_order_relaxed);
    gEagerBarriersEmitted.store(0, std::memory_order_relaxed);
}

hipError_t endCompiledGraph(CompiledGraph& graph) {
    if (graph.levelBoundaryPending) {
        gGraphBarriersElided.fetch_add(1, std::memory_order_relaxed);
        graph.levelBoundaryPending = false;
    }
    return finishRecording(graph.recording);
}

hipError_t submitCompiledGraph(VkQueue queue, const std::shared_ptr<CompiledGraph>& graph) {
    if (isDeviceFaulted()) return hipErrorLaunchFailure;
    const auto device = graph->recording.device;
    state->queue = queue;
    state->lastFamily = graph->recording.family;
    if (auto rc = flushOpen(device)) return rc;
    auto rc = retire(device, max_outstanding - 1, state->flushed);
    if (rc != hipSuccess && rc != hipErrorNotReady) return rc;

    std::list<Batch> pending;
    auto& idle = state->idleGraphs;
    if (idle.empty()) {
        if (auto error = createFence(pending.emplace_back(device))) return error;
    } else {
        pending.splice(pending.end(), idle, idle.begin());
        if (auto error = result(vkResetFences(device, 1, &pending.front().fence))) return error;
    }
    auto& batch = pending.front();
    batch.graph = graph;
    const uint64_t firstWait = state->attachPendingWaits(batch);
    const uint64_t serial = state->submitted + 1;
    if (auto error = submitBatch(batch, graph->recording.cmd, serial)) return error;
    state->submitted = serial;
    batch.firstSerial = firstWait ? std::min(firstWait, serial) : serial;
    batch.lastSerial = state->flushed = serial;
    state->outstanding.splice(state->outstanding.end(), pending);
    return hipSuccess;
}

hipError_t waitExternalSemaphore(VkDevice device, VkQueue queue, uint32_t family,
                                 VkSemaphore sem, std::shared_ptr<void> lifetime) try {
    if (!sem) return hipErrorInvalidHandle;
    if (isDeviceFaulted()) return hipErrorLaunchFailure;
    if (!state) state = new QueueState;
    state->queue = queue;
    state->lastFamily = family;
    if (auto rc = flushOpen(device)) return rc;
    state->pendingWaitSemaphores.reserve(state->pendingWaitSemaphores.size() + 1);
    state->pendingWaitStages.reserve(state->pendingWaitStages.size() + 1);
    state->pendingWaitLifetimes.reserve(state->pendingWaitLifetimes.size() + 1);
    state->pendingWaitSemaphores.push_back(sem);
    state->pendingWaitStages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
    state->pendingWaitLifetimes.push_back(std::move(lifetime));
    const uint64_t serial = ++state->submitted;
    if (!state->pendingWaitFirstSerial)
        state->pendingWaitFirstSerial = serial;
    state->pendingWaitSerial = serial;
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

static hipError_t flushPendingWaits(VkDevice device, VkQueue queue, uint32_t family) {
    if (isDeviceFaulted())
        return hipErrorLaunchFailure;
    if (!state || state->pendingWaitSemaphores.empty())
        return hipSuccess;
    state->queue = queue;
    state->lastFamily = family;
    if (!state->open.empty() && state->open.front().ops)
        return flushOpen(device);
    if (auto rc = acquireOpen(device, queue, family, 0))
        return rc;
    commitOp(state->open.front(), false, false, false);
    return flushOpen(device);
}

hipError_t signalExternalSemaphore(VkDevice device, VkQueue queue, uint32_t family,
                                   VkSemaphore sem, std::shared_ptr<void> lifetime) try {
    if (!sem) return hipErrorInvalidHandle;
    if (isDeviceFaulted()) return hipErrorLaunchFailure;
    if (!state) state = new QueueState;
    state->queue = queue;
    state->lastFamily = family;
    // vkGetSemaphoreFdKHR requires the signaling vkQueueSubmit to have already
    // returned VK_SUCCESS on the host; drain any active deferred host callback first.
    if (auto rc = drainDeferred(device)) return rc;
    if (state->open.empty() || !state->open.front().ops) {
        if (auto rc = acquireOpen(device, queue, family, 0)) return rc;
        commitOp(state->open.front(), false, false, false);
    }
    const auto progress = retire(device, max_outstanding - 1, state->flushed);
    if (progress != hipSuccess && progress != hipErrorNotReady)
        return progress;

    std::list<Batch> pending;
    pending.splice(pending.end(), state->open);
    auto& batch = pending.front();
    state->attachPendingWaits(batch);
    batch.signalSemaphores.push_back(sem);
    batch.semLifetimes.push_back(std::move(lifetime));

    if (auto rc = finishRecording(batch)) return rc;
    if (auto rc = submitBatch(batch, batch.cmd, batch.lastSerial)) return rc;
    state->flushed = batch.lastSerial;
    state->outstanding.splice(state->outstanding.end(), pending);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

hipError_t recordForeignBufferBarrier(VkDevice device, VkQueue queue, uint32_t family,
                                      VkBuffer buffer, VkDeviceSize size, bool release) try {
    if (!buffer) return hipErrorInvalidValue;
    if (isDeviceFaulted()) return hipErrorLaunchFailure;
    if (!state) state = new QueueState;
    state->queue = queue;
    state->lastFamily = family;
    // Split cleanly so release has no trailing host barrier and acquire picks up
    // any pending external semaphore wait immediately before becoming visible.
    if (auto rc = flushOpen(device)) return rc;
    if (auto rc = acquireOpen(device, queue, family, 0)) return rc;
    auto& batch = state->open.front();
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.buffer = buffer;
    barrier.offset = 0;
    barrier.size = size ? size : VK_WHOLE_SIZE;
    VkPipelineStageFlags srcStage{};
    VkPipelineStageFlags dstStage{};
    if (release) {
        barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = 0;
        barrier.srcQueueFamilyIndex = family;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    } else {
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        barrier.dstQueueFamilyIndex = family;
        srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    vkCmdPipelineBarrier(batch.cmd, srcStage, dstStage, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    batch.clearHazardTracking();
    commitOp(batch, false, false, false);
    return flushOpen(device);
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

thread_local bool inHostCallback = false;

hipError_t enqueueHost(VkDevice device, VkQueue queue, hipHostNodeParams params,
                       hipStreamCallback_t callback, hipStream_t stream, std::shared_ptr<void> lifetime) try {
    if (isDeviceFaulted())
        return hipErrorLaunchFailure;
    if (!state)
        state = new QueueState;
    state->queue = queue;
    if (auto rc = flushPendingWaits(device, queue, state->lastFamily))
        return rc;
    if (auto rc = flushOpen(device))
        return rc;
    auto rc = retire(device, max_outstanding - 1, state->flushed);
    if (rc != hipSuccess && rc != hipErrorNotReady)
        return rc;
    std::list<Batch> pending;
    auto& batch = pending.emplace_back(device);
    rc = state->host.push(batch, [queue, params, callback, stream, lifetime = std::move(lifetime)] {
        // No later submission can enter the queue until the callback returns.
        auto status = isDeviceFaulted() ? VK_ERROR_DEVICE_LOST : vkQueueWaitIdle(queue);
        inHostCallback = true;
        try {
            if (callback) callback(stream, result(status), params.userData);
            else if (status == VK_SUCCESS) params.fn(params.userData);
        } catch (...) {
            status = VK_ERROR_UNKNOWN;
        }
        inHostCallback = false;
        return status;
    });
    if (rc) return rc;
    const uint64_t serial = ++state->submitted;
    batch.firstSerial = serial;
    batch.lastSerial = serial;
    state->flushed = serial;
    bumpAccepted(serial);
    state->outstanding.splice(state->outstanding.end(), pending);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

uint64_t completed() { return state ? state->completed : gCompletedSerial.load(std::memory_order_acquire); }

uint64_t completedAtomic() { return gCompletedSerial.load(std::memory_order_acquire); }

uint64_t submitted() { return state ? state->submitted : 0; }

hipError_t synchronizeThrough(VkDevice device, uint64_t serial) {
    if (isDeviceFaulted())
        return hipErrorLaunchFailure;
    if (!state)
        return hipSuccess;
    if (!state->pendingWaitSemaphores.empty() && serial >= state->pendingWaitFirstSerial) {
        if (auto rc = flushPendingWaits(device, state->queue, state->lastFamily))
            return rc;
    }
    if (serial <= state->completed)
        return hipSuccess;
    return retire(device, 0, serial);
}

hipError_t queryThrough(VkDevice device, uint64_t serial) {
    if (isDeviceFaulted())
        return hipErrorLaunchFailure;
    if (!state)
        return hipSuccess;
    if (!state->pendingWaitSemaphores.empty() && serial >= state->pendingWaitFirstSerial) {
        if (auto rc = flushPendingWaits(device, state->queue, state->lastFamily))
            return rc;
    }
    if (serial <= state->completed)
        return hipSuccess;
    return retire(device, max_outstanding, serial);
}

hipError_t synchronize(VkDevice device) { return synchronizeThrough(device, submitted()); }

hipError_t query(VkDevice device) { return queryThrough(device, submitted()); }

void abandonQueueAfterFork() {
    state = nullptr;
    gNullStorageBuffer = VK_NULL_HANDLE;
    gFaulted.store(false, std::memory_order_release);
    gAcceptedSerial.store(0, std::memory_order_release);
    gCompletedSerial.store(0, std::memory_order_release);
    std::lock_guard lock(gFaultMutex);
    gFaultMessage.clear();
}

void clearPipelines(VkDevice device) {
    gNullStorageBuffer = VK_NULL_HANDLE;
    if (isDeviceFaulted()) {
        // Quarantine queue resources on a faulted device to avoid hanging on lost fences.
        if (state) state->host.stop();
        state = nullptr;
        return;
    }
    if (state) state->host.stop();
    if (synchronize(device) != hipSuccess)
        vkDeviceWaitIdle(device);
    delete state;
    state = nullptr;
    gAcceptedSerial.store(0, std::memory_order_release);
    gCompletedSerial.store(0, std::memory_order_release);
}

hipError_t recordTimestamp(VkDevice device, VkQueue queue, uint32_t family,
                           std::shared_ptr<Timestamp>& out) try {
    // Once the previous batch has retired, the event can reset its own slot.
    // A re-record while in flight still needs an independent query.
    auto sample = out && out.use_count() == 1 && out->serial <= completed()
                    ? out : std::make_shared<Timestamp>(device);
    if (!sample->pool) {
        VkQueryPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 1;
        const auto status = vkCreateQueryPool(device, &info, nullptr, &sample->pool);
        if (status != VK_SUCCESS) {
            sample->pool = VK_NULL_HANDLE;
            return result(status);
        }
    }

    if (auto rc = acquireOpen(device, queue, family, 0))
        return rc;
    auto& batch = state->open.front();
    batch.timestamps.push_back(sample);
    if (emitIntraBarrier(batch))
        gEagerBarriersEmitted.fetch_add(1, std::memory_order_relaxed);
    vkCmdResetQueryPool(batch.cmd, sample->pool, 0, 1);
    vkCmdWriteTimestamp(batch.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, sample->pool, 0);
    commitOp(batch, false, false, true);
    sample->serial = batch.lastSerial;
    out = std::move(sample);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

uint64_t timestampSerial(const std::shared_ptr<Timestamp>& sample) { return sample->serial; }

hipError_t elapsed(float* ms, const std::shared_ptr<Timestamp>& start,
                   const std::shared_ptr<Timestamp>& stop, float period, uint32_t validBits) {
    if (!ms)
        return hipErrorInvalidValue;
    if (!validBits || validBits > 64)
        return hipErrorNotSupported;
    if (!start || !stop)
        return hipErrorInvalidResourceHandle;

    // Submission order disambiguates reversed arguments from counter wrap.
    const bool reversed = start->serial > stop->serial;
    const auto& first = reversed ? stop : start;
    const auto& last = reversed ? start : stop;
    const auto ready = queryThrough(last->device, last->serial);
    if (ready != hipSuccess)
        return ready;

    uint64_t a{}, b{};
    const auto read = [](const Timestamp& sample, uint64_t& value) {
        return vkGetQueryPoolResults(sample.device, sample.pool, 0, 1, sizeof(value), &value,
                                     sizeof(value), VK_QUERY_RESULT_64_BIT);
    };
    auto status = read(*first, a);
    if (status != VK_SUCCESS)
        return result(status);
    status = read(*last, b);
    if (status != VK_SUCCESS)
        return result(status);
    const double ns = static_cast<double>(ticks(a, b, validBits)) * period;
    *ms = static_cast<float>(ns * (reversed ? -1e-6 : 1e-6));
    return hipSuccess;
}

// Consecutive regions with the same endpoints share vkCmdCopyBuffer.
// A fixed staging array bounds CPU scratch even for deep pitched volumes.
static hipError_t recordCopies(Batch& batch, const CopyRegion* regions, size_t count) {
    VkBufferCopy group[64];
    VkBuffer src{}, dst{};
    uint32_t used = 0;
    auto flushCopies = [&] {
        if (used) vkCmdCopyBuffer(batch.cmd, src, dst, used, group);
        used = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        auto p = regions[i];
        if (src != p.src || dst != p.dst) {
            flushCopies();
            src = p.src;
            dst = p.dst;
        }
        if (p.depth > 1 && p.srcSlice == p.height * p.srcPitch &&
            p.dstSlice == p.height * p.dstPitch) {
            p.height *= p.depth;
            p.depth = 1;
        }
        if (p.srcPitch == p.width && p.dstPitch == p.width) {
            p.width *= p.height;
            p.height = 1;
        }
        for (size_t z = 0; z < p.depth; ++z) {
            for (size_t y = 0; y < p.height; ++y) {
                group[used++] = {p.srcOffset + z * p.srcSlice + y * p.srcPitch,
                                 p.dstOffset + z * p.dstSlice + y * p.dstPitch, p.width};
                if (used == 64) flushCopies();
            }
        }
    }
    flushCopies();
    commitOp(batch, false, true, false);
    return hipSuccess;
}

hipError_t copyBatch(VkDevice device, VkQueue queue, uint32_t family,
                     const CopyRegion* regions, size_t count, CompiledGraph* graph) {
    if (!count) return hipSuccess;
    if (!graph) {
        if (auto rc = acquireOpen(device, queue, family, 0)) return rc;
    }
    auto& batch = graph ? graph->recording : state->open.front();
    AccessList access{};
    for (size_t i = 0; i < count; ++i) {
        const auto& r = regions[i];
        const VkDeviceSize dstSpan = transferSpanSize(r.width, r.height, r.dstPitch, r.depth, r.dstSlice);
        const VkDeviceSize srcSpan = transferSpanSize(r.width, r.height, r.srcPitch, r.depth, r.srcSlice);
        if (r.dstExternal || !dstSpan)
            access.opaqueWrite = true;
        else
            access.add(r.dst, r.dstOffset, dstSpan, true);
        if (r.srcExternal || !srcSpan)
            access.opaqueRead = true;
        else
            access.add(r.src, r.srcOffset, srcSpan, false);
    }
    if (graph)
        prepareGraphBarrier(*graph, access, VK_PIPELINE_STAGE_TRANSFER_BIT);
    else
        prepareEagerBarrier(batch, access, VK_PIPELINE_STAGE_TRANSFER_BIT);
    return recordCopies(batch, regions, count);
}

hipError_t transfer(VkDevice device, VkQueue queue, uint32_t family, VkBuffer dst,
                    VkDeviceSize dstOffset, VkBuffer src, VkDeviceSize srcOffset,
                    VkDeviceSize bytes, uint32_t fillWord, size_t rows, size_t dpitch,
                    size_t spitch, size_t depth, size_t dslice, size_t sslice, CompiledGraph* graph,
                    bool dstExternal, bool srcExternal) {
    if (!graph) {
        if (auto rc = acquireOpen(device, queue, family, 0)) return rc;
    }
    auto& batch = graph ? graph->recording : state->open.front();
    {
        AccessList access{};
        const VkDeviceSize dstSpan = transferSpanSize(bytes, rows, dpitch, depth, dslice);
        if (dstExternal || !dstSpan)
            access.opaqueWrite = true;
        else
            access.add(dst, dstOffset, dstSpan, true);
        if (src) {
            const VkDeviceSize srcSpan = transferSpanSize(bytes, rows, spitch, depth, sslice);
            if (srcExternal || !srcSpan)
                access.opaqueRead = true;
            else
                access.add(src, srcOffset, srcSpan, false);
        }
        if (graph)
            prepareGraphBarrier(*graph, access, VK_PIPELINE_STAGE_TRANSFER_BIT);
        else
            prepareEagerBarrier(batch, access, VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    if (src) {
        const CopyRegion region{dst, src, dstOffset, srcOffset, bytes, rows, depth,
                                dpitch, spitch, dslice, sslice, dstExternal, srcExternal};
        return recordCopies(batch, &region, 1);
    }
    if (depth > 1 && dslice == rows * dpitch) {
        rows *= depth;
        depth = 1;
    }
    if (rows > 1 && dpitch == bytes) {
        bytes *= rows;
        rows = 1;
    }
    for (size_t z = 0; z < depth; ++z)
        for (size_t row = 0; row < rows; ++row)
            vkCmdFillBuffer(batch.cmd, dst, dstOffset + z * dslice + row * dpitch, bytes, fillWord);
    commitOp(batch, false, true, false);
    return hipSuccess;
}

hipError_t validateDispatch(const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                            const uint32_t* code, size_t bytes,
                            const std::vector<VkDescriptorBufferInfo>& buffers,
                            const std::vector<uint32_t>& scalars) {
    if (!fits(limits, grid, block))
        return hipErrorInvalidConfiguration;
    if (!code || !bytes || bytes % sizeof(uint32_t) ||
        buffers.size() > limits.maxPerStageDescriptorStorageBuffers ||
        buffers.size() > limits.maxDescriptorSetStorageBuffers ||
        buffers.size() > limits.maxPerStageResources ||
        scalars.size() > limits.maxPushConstantsSize / sizeof(uint32_t))
        return hipErrorInvalidValue;
    for (const auto& buffer : buffers) {
        if (!buffer.buffer || !buffer.range || buffer.range > limits.maxStorageBufferRange ||
            buffer.offset % limits.minStorageBufferOffsetAlignment)
            return hipErrorInvalidValue;
    }

    return hipSuccess;
}

static hipError_t recordDispatch(VkDevice device, VkQueue queue, uint32_t family, dim3 grid, dim3 block,
                                  const uint32_t* code, size_t bytes,
                                  const std::vector<VkDescriptorBufferInfo>& buffers,
                                  const void* data, size_t size, bool indirect, uint32_t dynamicWords,
                                  CompiledGraph* graph = nullptr,
                                  const AccessList* explicitAccess = nullptr,
                                  uint64_t externalMask = 0,
                                  bool anyHighExternal = false) try {
    if (!state)
        state = new QueueState;
    state->queue = queue;

    const auto count = static_cast<uint32_t>(buffers.size());
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   indirect ? 8u : static_cast<uint32_t>(size)};
    if (auto rc = preparePipeline(device, block, count, push, code, bytes, dynamicWords))
        return rc;
    auto pipeline = state->cache.front();
    const auto& entry = *pipeline;

    const size_t stride = indirect ? argumentStride(size) : 0;
    if (!graph) {
        if (auto rc = acquireOpen(device, queue, family, count, stride)) return rc;
    }
    auto& batch = graph ? graph->recording : state->open.front();
    VkDeviceAddress address{};
    if (indirect) {
        auto& ring = batch.args;
        if (stride > ring.capacity - ring.used) {
            if (graph) return hipErrorOutOfMemory;
            if (auto rc = allocateArgumentRing(ring, std::max<size_t>(256 * 1024, stride))) return rc;
        }
        std::memcpy(static_cast<char*>(ring.mapping.get()) + ring.used, data, size);
        address = ring.address + ring.used;
        ring.used += stride;
        data = &address;
    }

    VkDescriptorSet set{};
    if (count) {
        VkDescriptorSetAllocateInfo allocate{};
        allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocate.descriptorPool = batch.descriptors;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &entry.set_layout;
        auto status = vkAllocateDescriptorSets(device, &allocate, &set);
        if (status != VK_SUCCESS)
            return result(status);
        ++batch.descriptorSetsUsed;
        batch.descriptorBuffersUsed += count;

        VkWriteDescriptorSet stackWrites[32];
        std::vector<VkWriteDescriptorSet> heapWrites;
        VkWriteDescriptorSet* writes = stackWrites;
        if (count > 32) {
            heapWrites.resize(count);
            writes = heapWrites.data();
        }
        for (uint32_t i = 0; i < count; ++i) {
            auto& write = writes[i];
            write = {};
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(device, count, writes, 0, nullptr);
    }

    if (batch.boundPipeline != entry.pipeline)
        batch.pipelines.reserve(batch.pipelines.size() + 1);

    {
        const AccessList access =
            buildDescriptorAccess(entry.access, buffers, externalMask, anyHighExternal, explicitAccess);
        if (graph)
            prepareGraphBarrier(*graph, access, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        else
            prepareEagerBarrier(batch, access, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    if (batch.boundPipeline != entry.pipeline) {
        batch.pipelines.push_back(std::move(pipeline));
        vkCmdBindPipeline(batch.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
        batch.boundPipeline = entry.pipeline;
    }
    if (count)
        vkCmdBindDescriptorSets(batch.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.layout, 0, 1, &set,
                                0, nullptr);
    if (push.size)
        vkCmdPushConstants(batch.cmd, entry.layout, push.stageFlags, 0, push.size, data);
    vkCmdDispatch(batch.cmd, grid.x, grid.y, grid.z);
    commitOp(batch, true, false, false);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

hipError_t dispatch(VkDevice device, VkQueue queue, uint32_t family,
                    const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                    const uint32_t* code, size_t bytes,
                    const std::vector<VkDescriptorBufferInfo>& buffers,
                    const std::vector<uint32_t>& scalars, uint32_t dynamicWords,
                    CompiledGraph* graph, uint64_t externalMask, bool anyHighExternal,
                    const AccessList* access) {
    if (auto e = validateDispatch(limits, grid, block, code, bytes, buffers, scalars))
        return e;
    return recordDispatch(device, queue, family, grid, block, code, bytes, buffers, scalars.data(),
                          scalars.size() * sizeof(uint32_t), false, dynamicWords, graph, access,
                          externalMask, anyHighExternal);
}

hipError_t validateBda(const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                       const uint32_t* code, size_t bytes, size_t argBytes, bool indirect) {
    if (!fits(limits, grid, block)) return hipErrorInvalidConfiguration;
    if (!code || bytes < 5 * sizeof(uint32_t) || bytes % 4 || code[0] != 0x07230203 ||
        argBytes > UINT32_MAX - 15 || (indirect ? !argBytes : argBytes > limits.maxPushConstantsSize))
        return hipErrorInvalidValue;
    return hipSuccess;
}

// Tile whole workgroups, so every lane always has a distinct stack and
// progress never depends on a different wave releasing an atomic slot.
hipError_t planStack(dim3 grid, dim3 block, size_t limit, size_t cap,
                     StackDispatch& plan, size_t& groupStride, size_t& bytes) {
    cap = std::min(cap, maxStackSlab);
    groupStride = (groupStride + 255) & ~size_t(255);
    // Individual lane stacks stay under 2 GiB (matching hip_clang_spv's
    // i32 stack-offset checks) while the aggregate slab may span up to 4 GiB.
    constexpr size_t maxLaneStack = (size_t(1) << 31) - 256u;
    if (!limit || groupStride > cap || limit > cap || limit > maxLaneStack)
        return hipErrorOutOfMemory;
    plan.stride = (limit + 255) & ~size_t(255);
    const size_t threads = size_t(block.x) * block.y * block.z;
    if (threads > (cap - groupStride) / plan.stride) return hipErrorOutOfMemory;
    groupStride += threads * plan.stride;
    if (groupStride > UINT32_MAX) return hipErrorOutOfMemory;
    size_t groups = cap / groupStride;
    auto tile = [&](uint32_t n) {
        const auto width = std::min<size_t>(n, groups);
        groups /= width;
        return static_cast<uint32_t>(width);
    };
    plan.tile.x = tile(grid.x);
    plan.tile.y = tile(grid.y);
    plan.tile.z = tile(grid.z);
    bytes = groupStride * plan.tile.x * plan.tile.y * plan.tile.z;
    for (auto n : {1 + (grid.x - 1) / plan.tile.x, 1 + (grid.y - 1) / plan.tile.y,
                   1 + (grid.z - 1) / plan.tile.z}) {
        if (plan.count > SIZE_MAX / n) return hipErrorOutOfMemory;
        plan.count *= n;
    }
    return hipSuccess;
}

hipError_t dispatchBda(VkDevice device, VkQueue queue, uint32_t family,
                       const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                       const uint32_t* code, size_t bytes, const void* argData, size_t argBytes,
                       bool indirect, uint32_t dynamicWords, CompiledGraph* graph,
                       const StackDispatch* stack, const AccessList* access) {
    if (auto rc = validateBda(limits, grid, block, code, bytes, argBytes, indirect)) return rc;
    if (stack && stack->count > 1) {
        auto data = static_cast<const unsigned char*>(argData);
        std::vector<unsigned char> args(data, data + argBytes);
        const auto tile = stack->tile;
        for (uint64_t z = 0; z < grid.z; z += tile.z)
            for (uint64_t y = 0; y < grid.y; y += tile.y)
                for (uint64_t x = 0; x < grid.x; x += tile.x) {
                    dim3 origin(x, y, z);
                    dim3 extent(std::min(tile.x, grid.x - origin.x), std::min(tile.y, grid.y - origin.y),
                                std::min(tile.z, grid.z - origin.z));
                    std::memcpy(args.data() + argBytes - sizeof(StackArguments) +
                                offsetof(StackArguments, origin), &origin, sizeof(origin));
                    if (graph && (x || y || z)) graphBarrier(*graph);
                    // Multi-tile stack dispatches share the scratch slab across tiles;
                    // force conservative opaque barriers between tiles.
                    if (auto rc = recordDispatch(device, queue, family, extent, block, code, bytes, {},
                                                 args.data(), argBytes, indirect, dynamicWords, graph,
                                                 nullptr)) return rc;
                }
        return hipSuccess;
    }
    // Only a partial final word needs a padded copy. Never read past argData.
    std::vector<uint32_t> padded;
    if (!indirect && argBytes % 4) {
        const auto size = static_cast<uint32_t>(argBytes);
        padded.resize((size + 3) / 4);
        std::memcpy(padded.data(), argData, size);
        argData = padded.data();
        argBytes = padded.size() * 4;
    }
    return recordDispatch(device, queue, family, grid, block, code, bytes, {}, argData,
                          argBytes, indirect, dynamicWords, graph, access);
}

} // namespace aurora

extern "C" {
uint64_t auroraElidedEagerBarriers() { return aurora::elidedEagerBarriers(); }
uint64_t auroraEmittedEagerBarriers() { return aurora::emittedEagerBarriers(); }
void auroraResetEagerBarrierStats() { aurora::resetEagerBarrierStats(); }
uint64_t auroraElidedGraphBarriers() { return aurora::elidedGraphBarriers(); }
uint64_t auroraEmittedGraphBarriers() { return aurora::emittedGraphBarriers(); }
void auroraResetGraphBarrierStats() { aurora::resetGraphBarrierStats(); }
}
