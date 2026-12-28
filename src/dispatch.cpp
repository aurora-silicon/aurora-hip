// Batched Vulkan command recording and pooled submission resources. The runtime
// holds its device mutex around all queue operations and keeps mapped buffers alive.
#include "internal.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>

namespace aurora {

// Each recording has its own query slot. Re-recording or destroying the event
// cannot invalidate a previous recording still owned by an in-flight batch.
struct Timestamp {
    explicit Timestamp(VkDevice device) : device(device) {}
    Timestamp(const Timestamp&) = delete;
    Timestamp& operator=(const Timestamp&) = delete;
    VkDevice device;
    VkQueryPool pool{};
    uint64_t serial{};
    ~Timestamp() { vkDestroyQueryPool(device, pool, nullptr); }
};

namespace {

// Subtraction wraps modulo the queue's counter width. Intervals must be
// shorter than one full counter period. The 64-bit case shifts by zero.
constexpr uint64_t ticks(uint64_t first, uint64_t last, uint32_t validBits) {
    return (last - first) & (UINT64_MAX >> (64 - validBits));
}
static_assert(ticks(0xfffffffe, 1, 32) == 3);
static_assert(ticks(UINT64_MAX - 1, 1, 64) == 3);

struct Pipeline {
    Pipeline(VkDevice device, dim3 block, uint32_t count, VkPushConstantRange push,
             const uint32_t* words, size_t bytes, uint32_t dynamicWords)
        : device(device), block(block), count(count), dynamicWords(dynamicWords), push(push),
          code(words, words + bytes / sizeof(uint32_t)) {}
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    VkDevice device;
    dim3 block;
    uint32_t count;
    uint32_t dynamicWords;
    VkPushConstantRange push;
    std::vector<uint32_t> code;
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};

    ~Pipeline() {
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
    }
};

constexpr size_t max_pipelines = 64;
constexpr size_t max_outstanding = 32;
constexpr size_t max_idle_batches = 8;
constexpr uint32_t max_batch_ops = 64;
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
    bool lastWasCompute{};
    bool lastWasTransfer{};
    bool lastWasTimestamp{};
    // A cache eviction must leave pipelines alive until the batch fence signals.
    std::vector<std::shared_ptr<Pipeline>> pipelines;
    std::vector<std::shared_ptr<Timestamp>> timestamps;
    // Valid for a host operation or a submission queued behind one.
    std::future<VkResult> deferred;

    void resetMetadata() {
        args.used = 0;
        firstSerial = 0;
        lastSerial = 0;
        ops = 0;
        boundPipeline = VK_NULL_HANDLE;
        needsHostBarrier = false;
        lastWasCompute = false;
        lastWasTransfer = false;
        lastWasTimestamp = false;
        descriptorSetsUsed = 0;
        descriptorBuffersUsed = 0;
        pipelines.clear();
        timestamps.clear();
        deferred = {};
    }

    ~Batch() {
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
    uint64_t submitted{};
    uint64_t flushed{};
    uint64_t completed{};
    std::list<std::shared_ptr<Pipeline>> cache;
    std::list<Batch> open;
    std::list<Batch> outstanding;
    std::list<Batch> idle;
    HostQueue host;
    bool deferring() const {
        return !outstanding.empty() && outstanding.back().deferred.valid() &&
               outstanding.back().deferred.wait_for(std::chrono::seconds(0)) !=
                   std::future_status::ready;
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
    for (auto it = cache.begin(); it != cache.end(); ++it) {
        const auto& candidate = **it;
        if (candidate.device == device && candidate.count == count &&
            candidate.dynamicWords == dynamicWords && candidate.push.size == push.size &&
            candidate.block.x == block.x && candidate.block.y == block.y &&
            candidate.block.z == block.z && candidate.code.size() == bytes / sizeof(uint32_t) &&
            std::memcmp(candidate.code.data(), code, bytes) == 0) {
            cache.splice(cache.begin(), cache, it);
            return hipSuccess;
        }
    }

    // Publish only fully initialized objects. A failed build leaves the
    // previous entries intact and the local owner releases partial state.
    auto pending =
        std::make_shared<Pipeline>(device, block, count, push, code, bytes, dynamicWords);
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

    cache.push_front(std::move(pending));
    if (cache.size() > max_pipelines)
        cache.pop_back();
    return hipSuccess;
}

hipError_t flushOpen(VkDevice device);

// Retire in submission order, releasing descriptors and pipelines only
// after Vulkan has finished using every object owned by that batch.
hipError_t retire(VkDevice device, size_t allowed_pending, uint64_t through) {
    if (!state)
        return hipSuccess;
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
                if (rc == VK_SUCCESS)
                    state->completed = front.lastSerial;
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
        if (status != VK_SUCCESS)
            return result(status);
        state->completed = front.lastSerial;
        if (front.commands && front.fence && state->idle.size() < max_idle_batches) {
            front.resetMetadata();
            state->idle.splice(state->idle.end(), state->outstanding, state->outstanding.begin());
        } else {
            state->outstanding.pop_front();
        }
    }
    return hipSuccess;
}

hipError_t flushOpen(VkDevice device) {
    if (!state || state->open.empty())
        return hipSuccess;
    // Reap finished batches before submitting another; through == state->flushed
    // never recurses back into flushOpen.
    const auto progress = retire(device, max_outstanding - 1, state->flushed);
    if (progress != hipSuccess && progress != hipErrorNotReady)
        return progress;

    std::list<Batch> pending;
    pending.splice(pending.end(), state->open);
    auto& batch = pending.front();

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

    auto status = vkEndCommandBuffer(batch.cmd);
    if (status != VK_SUCCESS) {
        state->flushed = batch.lastSerial;
        return result(status);
    }

    auto submit = [queue = state->queue, cmd = batch.cmd, fence = batch.fence] {
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd;
        return vkQueueSubmit(queue, 1, &info, fence);
    };
    if (state->deferring()) {
        if (auto rc = state->host.push(batch, submit)) {
            state->flushed = batch.lastSerial;
            return rc;
        }
    } else if (auto rc = result(submit())) {
        state->flushed = batch.lastSerial;
        return rc;
    }

    state->flushed = batch.lastSerial;
    state->outstanding.splice(state->outstanding.end(), pending);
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

// Acquire or reuse an open recording batch with capacity for one operation
// needing `needBuffers` storage buffer descriptors (0 if none).
hipError_t acquireOpen(VkDevice device, VkQueue queue, uint32_t family, uint32_t needBuffers,
                        size_t argumentBytes = 0) try {
    if (!state)
        state = new QueueState;
    state->queue = queue;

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
        b.family = family;
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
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
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        status = vkCreateFence(device, &fence_info, nullptr, &b.fence);
        if (status != VK_SUCCESS) {
            b.fence = VK_NULL_HANDLE;
            return result(status);
        }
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
void emitIntraBarrier(Batch& batch) {
    if (!batch.ops)
        return;
    if (batch.lastWasTimestamp) {
        // Keep subsequent kernels and copies from starting before the timestamp.
        vkCmdPipelineBarrier(batch.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 0, nullptr);
    } else if (batch.lastWasCompute || batch.lastWasTransfer) {
        const VkPipelineStageFlags srcStage =
            batch.lastWasCompute ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                 : VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask =
            batch.lastWasCompute ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(batch.cmd, srcStage,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
}

void commitOp(Batch& batch, bool isCompute, bool isTransfer, bool isTimestamp) {
    const uint64_t serial = ++state->submitted;
    if (!batch.ops)
        batch.firstSerial = serial;
    batch.lastSerial = serial;
    ++batch.ops;
    batch.needsHostBarrier |= (isCompute || isTransfer);
    batch.lastWasCompute = isCompute;
    batch.lastWasTransfer = isTransfer;
    batch.lastWasTimestamp = isTimestamp;
}

} // namespace

thread_local bool inHostCallback = false;

hipError_t enqueueHost(VkDevice device, VkQueue queue, hipHostNodeParams params,
                       hipStreamCallback_t callback, hipStream_t stream, std::shared_ptr<void> lifetime) try {
    if (!state)
        state = new QueueState;
    state->queue = queue;
    if (auto rc = flushOpen(device))
        return rc;
    auto rc = retire(device, max_outstanding - 1, state->flushed);
    if (rc != hipSuccess && rc != hipErrorNotReady)
        return rc;
    std::list<Batch> pending;
    auto& batch = pending.emplace_back(device);
    rc = state->host.push(batch, [queue, params, callback, stream, lifetime = std::move(lifetime)] {
        // No later submission can enter the queue until the callback returns.
        auto status = vkQueueWaitIdle(queue);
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
    state->outstanding.splice(state->outstanding.end(), pending);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

uint64_t completed() { return state ? state->completed : 0; }

uint64_t submitted() { return state ? state->submitted : 0; }

hipError_t synchronizeThrough(VkDevice device, uint64_t serial) {
    if (!state || serial <= state->completed)
        return hipSuccess;
    return retire(device, 0, serial);
}

hipError_t queryThrough(VkDevice device, uint64_t serial) {
    if (!state || serial <= state->completed)
        return hipSuccess;
    return retire(device, max_outstanding, serial);
}

hipError_t synchronize(VkDevice device) { return synchronizeThrough(device, submitted()); }

hipError_t query(VkDevice device) { return queryThrough(device, submitted()); }

void abandonQueueAfterFork() { state = nullptr; }

void clearPipelines(VkDevice device) {
    if (state) state->host.stop();
    if (synchronize(device) != hipSuccess)
        vkDeviceWaitIdle(device);
    delete state;
    state = nullptr;
}

hipError_t recordTimestamp(VkDevice device, VkQueue queue, uint32_t family,
                           std::shared_ptr<Timestamp>& out) try {
    auto sample = std::make_shared<Timestamp>(device);
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = 1;
    const auto status = vkCreateQueryPool(device, &info, nullptr, &sample->pool);
    if (status != VK_SUCCESS) {
        sample->pool = VK_NULL_HANDLE;
        return result(status);
    }

    if (auto rc = acquireOpen(device, queue, family, 0))
        return rc;
    auto& batch = state->open.front();
    batch.timestamps.push_back(sample);
    emitIntraBarrier(batch);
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
hipError_t copyBatch(VkDevice device, VkQueue queue, uint32_t family,
                     const CopyRegion* regions, size_t count) {
    if (auto rc = acquireOpen(device, queue, family, 0))
        return rc;
    auto& batch = state->open.front();
    emitIntraBarrier(batch);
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

hipError_t transfer(VkDevice device, VkQueue queue, uint32_t family, VkBuffer dst,
                    VkDeviceSize dstOffset, VkBuffer src, VkDeviceSize srcOffset,
                    VkDeviceSize bytes, uint32_t fillWord, size_t rows, size_t dpitch,
                    size_t spitch, size_t depth, size_t dslice, size_t sslice) {
    if (src) {
        const CopyRegion region{dst, src, dstOffset, srcOffset, bytes, rows, depth,
                                dpitch, spitch, dslice, sslice};
        return copyBatch(device, queue, family, &region, 1);
    }
    if (depth > 1 && dslice == rows * dpitch) {
        rows *= depth;
        depth = 1;
    }
    if (rows > 1 && dpitch == bytes) {
        bytes *= rows;
        rows = 1;
    }
    if (auto rc = acquireOpen(device, queue, family, 0))
        return rc;
    auto& batch = state->open.front();
    emitIntraBarrier(batch);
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
                                  const void* data, size_t size, bool indirect, uint32_t dynamicWords) try {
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

    if (auto rc = acquireOpen(device, queue, family, count, indirect ? size : 0))
        return rc;
    auto& batch = state->open.front();
    VkDeviceAddress address{};
    if (indirect) {
        auto& ring = batch.args;
        const size_t stride = (size + 15) & ~size_t(15);
        if (stride > ring.capacity) {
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

    emitIntraBarrier(batch);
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
                    const std::vector<uint32_t>& scalars, uint32_t dynamicWords) {
    if (auto e = validateDispatch(limits, grid, block, code, bytes, buffers, scalars))
        return e;
    return recordDispatch(device, queue, family, grid, block, code, bytes, buffers, scalars.data(),
                          scalars.size() * sizeof(uint32_t), false, dynamicWords);
}

hipError_t validateBda(const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                       const uint32_t* code, size_t bytes, size_t argBytes, bool indirect) {
    if (!fits(limits, grid, block)) return hipErrorInvalidConfiguration;
    if (!code || bytes < 5 * sizeof(uint32_t) || bytes % 4 || code[0] != 0x07230203 ||
        argBytes > UINT32_MAX - 15 || (indirect ? !argBytes : argBytes > limits.maxPushConstantsSize))
        return hipErrorInvalidValue;
    return hipSuccess;
}

hipError_t dispatchBda(VkDevice device, VkQueue queue, uint32_t family,
                       const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                       const uint32_t* code, size_t bytes, const void* argData, size_t argBytes,
                       bool indirect, uint32_t dynamicWords) {
    if (auto rc = validateBda(limits, grid, block, code, bytes, argBytes, indirect)) return rc;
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
                          argBytes, indirect, dynamicWords);
}

} // namespace aurora
