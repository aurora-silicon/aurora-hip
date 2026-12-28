// A launch owns its Vulkan objects until the queue finishes. The runtime
// serializes access to the queue and keeps the mapped allocations alive.
#include "internal.hpp"

#include <condition_variable>
#include <cstring>
#include <future>
#include <mutex>
#include <thread>
#include <list>
#include <memory>
#include <new>
#include <utility>

namespace aurora {

// Each recording has its own query slot. Re-recording or destroying the event
// cannot invalidate a previous recording still owned by an in-flight launch.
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

struct Launch {
    explicit Launch(VkDevice device) : device(device) {}
    Launch(const Launch&) = delete;
    Launch& operator=(const Launch&) = delete;

    VkDevice device;
    // A cache eviction must leave the pipeline alive until the fence signals.
    std::shared_ptr<Pipeline> pipeline;
    std::shared_ptr<Timestamp> timestamp;
    uint64_t serial{};
    // Valid for a host operation or a submission queued behind one.
    std::future<VkResult> deferred;
    VkFence fence{};
    VkDescriptorPool descriptors{};
    VkCommandPool commands{};

    ~Launch() {
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, commands, nullptr);
        vkDestroyDescriptorPool(device, descriptors, nullptr);
    }
};

// Tie lifetime to the runtime device rather than static destructor ordering.
constexpr size_t max_pipelines = 16;
constexpr size_t max_outstanding = 32;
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
    template<class F> hipError_t push(Launch& launch, F fn) {
        if (!worker.joinable()) {
            try {
                worker = std::thread(&HostQueue::run, this);
            } catch (const std::system_error&) {
                return hipErrorOperatingSystem;
            }
        }
        Task task(fn);
        launch.deferred = task.get_future();
        {
            std::lock_guard lock(mutex);
            tasks.push_back(std::move(task));
        }
        ready.notify_one();
        return hipSuccess;
    }
};

struct QueueState {
    uint64_t submitted{};
    std::list<std::shared_ptr<Pipeline>> cache;
    std::list<Launch> outstanding;
    HostQueue host;
    bool deferring() const {
        return !outstanding.empty() && outstanding.back().deferred.valid() &&
               outstanding.back().deferred.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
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

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &entry.set_layout;
    layout_info.pushConstantRangeCount = push.size ? 1 : 0;
    layout_info.pPushConstantRanges = &push;
    status = vkCreatePipelineLayout(device, &layout_info, nullptr, &entry.layout);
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

// Retire in submission order, releasing descriptors and pipelines only
// after Vulkan has finished using every object owned by that launch.
hipError_t retire(VkDevice device, size_t allowed_pending, uint64_t through) {
    while (state && !state->outstanding.empty() && state->outstanding.front().serial <= through) {
        auto& front = state->outstanding.front();
        if (front.deferred.valid()) {
            if (state->outstanding.size() <= allowed_pending &&
                front.deferred.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                return hipErrorNotReady;
            const auto rc = front.deferred.get();
            if (rc != VK_SUCCESS || !front.fence) {
                state->outstanding.pop_front();
                if (rc != VK_SUCCESS) return result(rc);
                continue;
            }
        }
        const auto fence = front.fence;
        const auto status = state->outstanding.size() > allowed_pending
                                ? vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX)
                                : vkGetFenceStatus(device, fence);
        if (status != VK_SUCCESS)
            return result(status);
        state->outstanding.pop_front();
    }
    return hipSuccess;
}

// Both copies and kernels enter the same queue. Keep command recording,
// submission, fence ownership and marker assignment on one common path.
template <class Record>
hipError_t enqueue(VkDevice device, VkQueue queue, uint32_t family, Record record) try {
    if (!state)
        state = new QueueState;
    // Reap finished launches without stalling. At capacity only the oldest
    // fence must complete before there is room to submit another command.
    const auto progress = retire(device, max_outstanding - 1, state->submitted);
    if (progress != hipSuccess && progress != hipErrorNotReady)
        return progress;

    // Allocate the list node before submitting. Once submitted, ownership
    // moves to the queue by splice, which cannot throw or allocate.
    std::list<Launch> pending;
    auto& launch = pending.emplace_back(device);
    VkResult status;
    VkCommandPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool.queueFamilyIndex = family;
    status = vkCreateCommandPool(device, &pool, nullptr, &launch.commands);
    if (status != VK_SUCCESS) {
        launch.commands = VK_NULL_HANDLE;
        return result(status);
    }

    VkCommandBufferAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = launch.commands;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer cmd{};
    status = vkAllocateCommandBuffers(device, &allocate, &cmd);
    if (status != VK_SUCCESS)
        return result(status);

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    status = vkBeginCommandBuffer(cmd, &begin);
    if (status != VK_SUCCESS)
        return result(status);

    const auto error = record(launch, cmd);
    if (error != hipSuccess)
        return error;

    if (launch.timestamp) {
        // The bottom-of-pipe timestamp includes all earlier work. Keep
        // subsequent kernels and copies from starting before that sample.
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 0, nullptr);
    } else {
        // The next operation may be a kernel, transfer or mapped host read.
        // Include the producing stage in the execution dependency even for
        // read-only inputs that the next operation might overwrite.
        const auto producer =
            launch.pipeline ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask =
            launch.pipeline ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, producer,
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
    status = vkEndCommandBuffer(cmd);
    if (status != VK_SUCCESS)
        return result(status);

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    status = vkCreateFence(device, &fence_info, nullptr, &launch.fence);
    if (status != VK_SUCCESS) {
        launch.fence = VK_NULL_HANDLE;
        return result(status);
    }
    auto submit = [queue, cmd, fence = launch.fence] {
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd;
        return vkQueueSubmit(queue, 1, &info, fence);
    };
    if (state->deferring()) {
        if (auto rc = state->host.push(launch, submit)) return rc;
    } else if (auto rc = result(submit())) {
        return rc;
    }
    launch.serial = ++state->submitted;
    state->outstanding.splice(state->outstanding.end(), pending);
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return hipErrorOutOfMemory;
}

} // namespace

thread_local bool inHostCallback = false;

hipError_t enqueueHost(VkDevice device, VkQueue queue, hipHostNodeParams params,
                       hipStreamCallback_t callback, hipStream_t stream) {
    if (!state) state = new QueueState;
    auto rc = retire(device, max_outstanding - 1, state->submitted);
    if (rc != hipSuccess && rc != hipErrorNotReady) return rc;
    std::list<Launch> pending;
    auto& launch = pending.emplace_back(device);
    rc = state->host.push(launch, [queue, params, callback, stream] {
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
    launch.serial = ++state->submitted;
    state->outstanding.splice(state->outstanding.end(), pending);
    return hipSuccess;
}

uint64_t completed() {
    // Outstanding work is always a contiguous suffix of submitted work.
    return state ? state->submitted - state->outstanding.size() : 0;
}

uint64_t submitted() { return state ? state->submitted : 0; }

hipError_t synchronizeThrough(VkDevice device, uint64_t serial) {
    return retire(device, 0, serial);
}

hipError_t queryThrough(VkDevice device, uint64_t serial) {
    return retire(device, max_outstanding, serial);
}

hipError_t synchronize(VkDevice device) { return synchronizeThrough(device, submitted()); }

hipError_t query(VkDevice device) { return queryThrough(device, submitted()); }

void clearPipelines(VkDevice device) {
    if (state) state->host.stop();
    if (synchronize(device) != hipSuccess)
        vkDeviceWaitIdle(device);
    delete state;
    state = nullptr;
}

hipError_t recordTimestamp(VkDevice device, VkQueue queue, uint32_t family,
                           std::shared_ptr<Timestamp>& out) {
    std::shared_ptr<Timestamp> sample;
    const auto error = enqueue(device, queue, family, [&](Launch& launch, VkCommandBuffer cmd) {
        sample = std::make_shared<Timestamp>(device);
        VkQueryPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 1;
        const auto status = vkCreateQueryPool(device, &info, nullptr, &sample->pool);
        if (status != VK_SUCCESS) {
            sample->pool = VK_NULL_HANDLE;
            return result(status);
        }
        launch.timestamp = sample;
        vkCmdResetQueryPool(cmd, sample->pool, 0, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, sample->pool, 0);
        return hipSuccess;
    });
    if (error == hipSuccess) {
        sample->serial = submitted();
        out = std::move(sample);
    }
    return error;
}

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
    return enqueue(device, queue, family, [&](Launch&, VkCommandBuffer cmd) {
        VkBufferCopy group[64];
        VkBuffer src{}, dst{};
        uint32_t used = 0;
        auto flush = [&] {
            if (used) vkCmdCopyBuffer(cmd, src, dst, used, group);
            used = 0;
        };
        for (size_t i = 0; i < count; ++i) {
            auto p = regions[i];
            if (src != p.src || dst != p.dst) {
                flush();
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
                    if (used == 64) flush();
                }
            }
        }
        flush();
        return hipSuccess;
    });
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
    return enqueue(device, queue, family, [&](Launch&, VkCommandBuffer cmd) {
        for (size_t z = 0; z < depth; ++z)
            for (size_t row = 0; row < rows; ++row)
                vkCmdFillBuffer(cmd, dst, dstOffset + z * dslice + row * dpitch, bytes, fillWord);
        return hipSuccess;
    });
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

hipError_t dispatch(VkDevice device, VkQueue queue, uint32_t family,
                    const VkPhysicalDeviceLimits& limits, dim3 grid, dim3 block,
                    const uint32_t* code, size_t bytes,
                    const std::vector<VkDescriptorBufferInfo>& buffers,
                    const std::vector<uint32_t>& scalars, uint32_t dynamicWords) {
    if (auto e = validateDispatch(limits, grid, block, code, bytes, buffers, scalars))
        return e;
    return enqueue(device, queue, family, [&](Launch& launch, VkCommandBuffer cmd) {
        const auto count = static_cast<uint32_t>(buffers.size());
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                       static_cast<uint32_t>(scalars.size() * sizeof(uint32_t))};
        const auto error = preparePipeline(device, block, count, push, code, bytes, dynamicWords);
        if (error != hipSuccess)
            return error;

        launch.pipeline = state->cache.front();
        const auto& entry = *launch.pipeline;
        VkResult status;
        VkDescriptorSet set{};
        if (count) {
            const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count};
            VkDescriptorPoolCreateInfo pool_info{};
            pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            pool_info.maxSets = 1;
            pool_info.poolSizeCount = 1;
            pool_info.pPoolSizes = &pool_size;
            status = vkCreateDescriptorPool(device, &pool_info, nullptr, &launch.descriptors);
            if (status != VK_SUCCESS) {
                launch.descriptors = VK_NULL_HANDLE;
                return result(status);
            }

            VkDescriptorSetAllocateInfo allocate{};
            allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocate.descriptorPool = launch.descriptors;
            allocate.descriptorSetCount = 1;
            allocate.pSetLayouts = &entry.set_layout;
            status = vkAllocateDescriptorSets(device, &allocate, &set);
            if (status != VK_SUCCESS)
                return result(status);

            std::vector<VkWriteDescriptorSet> writes(count);
            for (uint32_t i = 0; i < count; ++i) {
                auto& write = writes[i];
                write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write.dstSet = set;
                write.dstBinding = i;
                write.descriptorCount = 1;
                write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                write.pBufferInfo = &buffers[i];
            }
            vkUpdateDescriptorSets(device, count, writes.data(), 0, nullptr);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.pipeline);
        if (count)
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, entry.layout, 0, 1, &set,
                                    0, nullptr);
        if (push.size)
            vkCmdPushConstants(cmd, entry.layout, push.stageFlags, 0, push.size, scalars.data());
        vkCmdDispatch(cmd, grid.x, grid.y, grid.z);
        return hipSuccess;
    });
}

} // namespace aurora
