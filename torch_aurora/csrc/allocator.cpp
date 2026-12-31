// Same-stream reuse follows HIP submission order. Graphs own an extra
// reference to every captured allocation, including transient workspaces.
#include <ATen/ATen.h>
#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <hip/hip_runtime.h>
#include <bit>
#include <unordered_map>

namespace ta {
hipStream_t stream();
void check(hipError_t);
struct Slab {
    void *base;
    size_t bytes, offset = 0, live = 0;
};
struct CapturePool;
struct Block {
    Slab *slab;
    void *ptr;
    size_t capacity, requested;
    hipStream_t owner;
    unsigned refs = 0;
    CapturePool *active_capture = nullptr;
    std::vector<hipStream_t> users;
};
struct CapturePool {
    std::vector<Block *> pinned;
    std::unordered_map<size_t, std::vector<Block *>> free_bins;
};
// Accelerate routes cache management through torch.accelerator, which
// requires this interface even for backends registered via PrivateUse1.
struct AuroraCachingAllocator final : c10::DeviceAllocator {
    std::mutex mutex;
    std::unordered_map<hipStream_t, std::unordered_map<size_t, std::vector<Block *>>> bins;
    std::unordered_map<hipStream_t, CapturePool *> captures;
    std::unordered_map<hipStream_t, std::vector<std::unique_ptr<Slab>>> slabs;
    c10::CachingDeviceAllocator::DeviceStats counters;
    size_t calls = 0, mallocs = 0;

    bool initialized() override { return true; }
    void emptyCache(c10::MempoolId_t id) override {
        TORCH_CHECK(id == c10::MempoolId_t{}, "Unknown Aurora memory pool");
        std::lock_guard lock(mutex);
        purge();
    }
    void recordStream(const c10::DataPtr &p, c10::Stream s) override {
        c10::impl::getDeviceGuardImpl(at::kPrivateUse1)->recordDataPtrOnStream(p, s);
    }
    c10::CachingDeviceAllocator::DeviceStats getDeviceStats(c10::DeviceIndex) override {
        std::lock_guard lock(mutex);
        auto stats = counters;
        stats.requested_bytes = stats.allocated_bytes;
        stats.active_bytes = stats.allocated_bytes;
        stats.active = stats.allocation;
        return stats;
    }
    void resetAccumulatedStats(c10::DeviceIndex) override {
        std::lock_guard lock(mutex);
        counters.allocation[0].reset_accumulated();
        counters.segment[0].reset_accumulated();
        counters.allocated_bytes[0].reset_accumulated();
        counters.reserved_bytes[0].reset_accumulated();
        counters.num_device_alloc = counters.num_device_free = 0;
        counters.num_alloc_retries = counters.num_ooms = 0;
    }
    void resetPeakStats(c10::DeviceIndex) override {
        std::lock_guard lock(mutex);
        counters.allocation[0].reset_peak();
        counters.segment[0].reset_peak();
        counters.allocated_bytes[0].reset_peak();
        counters.reserved_bytes[0].reset_peak();
    }
    std::pair<size_t, size_t> getMemoryInfo(c10::DeviceIndex) override {
        size_t free, total;
        check(hipMemGetInfo(&free, &total));
        return {free, total};
    }

    static size_t round(size_t n) {
        TORCH_CHECK(n <= SIZE_MAX / 2, "Allocation too large");
        // Don't round a valid large buffer past the Vulkan device limit.
        if (n >= 128ull * 1024 * 1024)
            return n;
        size_t unit = std::max<size_t>(512, std::bit_floor(n) / 8);
        return (n + unit - 1) & ~(unit - 1);
    }
    void purge() {
        TORCH_CHECK(captures.empty(), "Cannot empty cache during graph capture");
        check(hipDeviceSynchronize());
        for (auto &[s, classes] : bins)
            for (auto &[size, list] : classes) {
                std::erase_if(list, [](Block *b) {
                    if (b->slab->live)
                        return false;
                    delete b;
                    return true;
                });
            }
        for (auto &[s, chunks] : slabs) {
            std::erase_if(chunks, [&](auto &slab) {
                if (slab->live)
                    return false;
                check(hipFree(slab->base));
                counters.reserved_bytes[0].decrease(slab->bytes);
                counters.segment[0].decrease(1);
                ++counters.num_device_free;
                return true;
            });
        }
    }
    // Small activation and optimizer tensors share aligned slices of a
    // 2 MiB allocation. Larger tensors get a dedicated allocation.
    Block *carve(hipStream_t s, size_t cap) {
        constexpr size_t small = 1 << 20;
        auto &chunks = slabs[s];
        Slab *slab = nullptr;
        if (cap <= small) {
            for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) {
                if ((*it)->bytes - (*it)->offset >= cap) {
                    slab = it->get();
                    break;
                }
            }
        }
        if (!slab) {
            size_t bytes = cap <= small ? 2 * small : cap;
            void *base = nullptr;
            ++mallocs;
            auto rc = hipMalloc(&base, bytes);
            if (rc == hipErrorOutOfMemory && captures.empty()) {
                ++counters.num_alloc_retries;
                hipGetLastError();
                purge();
                ++mallocs;
                rc = hipMalloc(&base, bytes);
            }
            if (rc == hipErrorOutOfMemory) {
                ++counters.num_ooms;
                hipGetLastError();
            }
            check(rc);
            counters.reserved_bytes[0].increase(bytes);
            counters.segment[0].increase(1);
            ++counters.num_device_alloc;
            chunks.emplace_back(new Slab{base, bytes});
            slab = chunks.back().get();
        }
        auto ptr = static_cast<char *>(slab->base) + slab->offset;
        slab->offset += cap;
        return new Block{slab, ptr, cap, 0, s};
    }
    static void release(void *);
    void unref(Block *b) {
        if (--b->refs) {
            if (b->refs == 1 && b->active_capture && b->users.empty())
                b->active_capture->free_bins[b->capacity].push_back(b);
            return;
        }
        // A tensor explicitly recorded on a second stream must finish there
        // before its original stream can reuse the block.
        for (auto s : b->users) {
            hipEvent_t event;
            check(hipEventCreateWithFlags(&event, hipEventDisableTiming));
            check(hipEventRecord(event, s));
            check(hipStreamWaitEvent(b->owner, event, 0));
            check(hipEventDestroy(event));
        }
        b->users.clear();
        --b->slab->live;
        bins[b->owner][b->capacity].push_back(b);
    }
    c10::DataPtr allocate(size_t n) override {
        const c10::Device device(at::kPrivateUse1, 0);
        if (!n)
            return {nullptr, device};
        auto s = stream();
        auto cap = round(n);
        std::lock_guard lock(mutex);
        Block *b = nullptr;
        if (auto it = captures.find(s); it != captures.end()) {
            auto &cfree = it->second->free_bins[cap];
            if (!cfree.empty()) {
                b = cfree.back();
                cfree.pop_back();
                b->requested = n;
                ++b->refs;
                ++calls;
                counters.allocated_bytes[0].increase(n);
                counters.allocation[0].increase(1);
                return {b->ptr, b, release, device};
            }
            auto &list = bins[s][cap];
            if (!list.empty()) {
                b = list.back();
                list.pop_back();
            } else {
                b = carve(s, cap);
            }
            ++b->slab->live;
            b->requested = n;
            b->refs = 1;
            it->second->pinned.push_back(b);
            ++b->refs;
            b->active_capture = it->second;
        } else {
            auto &list = bins[s][cap];
            if (!list.empty()) {
                b = list.back();
                list.pop_back();
            } else {
                b = carve(s, cap);
            }
            ++b->slab->live;
            b->requested = n;
            b->refs = 1;
            b->active_capture = nullptr;
        }
        ++calls;
        counters.allocated_bytes[0].increase(n);
        counters.allocation[0].increase(1);
        return {b->ptr, b, release, device};
    }
    void copy_data(void *d, const void *p, size_t bytes) const override {
        check(hipMemcpyAsync(d, p, bytes, hipMemcpyDeviceToDevice, stream()));
    }
};
// Storage destructors can outlive Python module teardown.
static auto &pool = *new AuroraCachingAllocator;
void AuroraCachingAllocator::release(void *context) {
    auto b = static_cast<Block *>(context);
    std::lock_guard lock(pool.mutex);
    pool.counters.allocated_bytes[0].decrease(b->requested);
    pool.counters.allocation[0].decrease(1);
    pool.unref(b);
}
void record_stream(const c10::DataPtr &ptr, hipStream_t s) {
    auto b = ptr.cast_context<Block>(AuroraCachingAllocator::release);
    if (!b || b->owner == s)
        return;
    std::lock_guard lock(pool.mutex);
    if (std::find(b->users.begin(), b->users.end(), s) == b->users.end())
        b->users.push_back(s);
}
void *begin_pool(hipStream_t s) {
    std::lock_guard lock(pool.mutex);
    TORCH_CHECK(!pool.captures.count(s), "Nested graph capture");
    return pool.captures[s] = new CapturePool;
}
void end_pool(hipStream_t s) {
    std::lock_guard lock(pool.mutex);
    if (auto it = pool.captures.find(s); it != pool.captures.end()) {
        for (auto b : it->second->pinned)
            b->active_capture = nullptr;
        it->second->free_bins.clear();
        pool.captures.erase(it);
    }
}
void drop_pool(void *p) {
    auto cp = static_cast<CapturePool *>(p);
    std::lock_guard lock(pool.mutex);
    for (auto b : cp->pinned) {
        b->active_capture = nullptr;
        pool.unref(b);
    }
    delete cp;
}
std::map<std::string, size_t> stats() {
    std::lock_guard lock(pool.mutex);
    const auto &active = pool.counters.allocated_bytes[0];
    const auto &reserved = pool.counters.reserved_bytes[0];
    const auto &allocations = pool.counters.allocation[0];
    return {{"allocated_bytes", size_t(active.current)},
            {"active_bytes", size_t(active.current)},
            {"peak_active_bytes", size_t(active.peak)},
            {"max_allocated_bytes", size_t(active.peak)},
            {"reserved_bytes", size_t(reserved.current)},
            {"peak_reserved_bytes", size_t(reserved.peak)},
            {"num_allocs", size_t(allocations.allocated)},
            {"num_frees", size_t(allocations.freed)},
            {"alloc_calls", pool.calls},
            {"hip_malloc_calls", pool.mallocs}};
}
void empty_cache() { pool.emptyCache({}); }
void reset_peak() { pool.resetPeakStats(0); }
void register_allocator() { c10::SetAllocator(at::kPrivateUse1, &pool); }
void resize_storage(const c10::Storage &storage, size_t n) {
    TORCH_CHECK(storage.resizable(), "Storage is not resizable");
    auto next = pool.allocate(n);
    size_t bytes = std::min(n, storage.nbytes());
    if (bytes)
        pool.copy_data(next.get(), storage.data(), bytes);
    storage.set_data_ptr(std::move(next));
    storage.set_nbytes(n);
}
} // namespace ta
