// Same-stream reuse follows HIP submission order. Graphs own an extra
// reference to every captured allocation, including transient workspaces.
#include <ATen/ATen.h>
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
struct Block {
    Slab *slab;
    void *ptr;
    size_t capacity, requested;
    hipStream_t owner;
    unsigned refs = 0;
    std::vector<hipStream_t> users;
};
using Pins = std::vector<Block *>;
struct AuroraCachingAllocator final : c10::Allocator {
    std::mutex mutex;
    std::unordered_map<hipStream_t, std::unordered_map<size_t, Pins>> bins;
    std::unordered_map<hipStream_t, Pins *> captures;
    std::unordered_map<hipStream_t, std::vector<std::unique_ptr<Slab>>> slabs;
    size_t allocated = 0, reserved = 0, peak = 0, calls = 0, mallocs = 0;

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
                reserved -= slab->bytes;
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
                hipGetLastError();
                purge();
                ++mallocs;
                rc = hipMalloc(&base, bytes);
            }
            check(rc);
            reserved += bytes;
            chunks.emplace_back(new Slab{base, bytes});
            slab = chunks.back().get();
        }
        auto ptr = static_cast<char *>(slab->base) + slab->offset;
        slab->offset += cap;
        return new Block{slab, ptr, cap, 0, s};
    }
    static void release(void *);
    void unref(Block *b) {
        if (--b->refs)
            return;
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
        auto &list = bins[s][cap];
        Block *b;
        if (!list.empty()) {
            b = list.back();
            list.pop_back();
        } else {
            b = carve(s, cap);
        }
        ++b->slab->live;
        b->requested = n;
        b->refs = 1;
        if (auto it = captures.find(s); it != captures.end()) {
            it->second->push_back(b);
            ++b->refs;
        }
        ++calls;
        allocated += n;
        peak = std::max(peak, allocated);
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
    pool.allocated -= b->requested;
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
    return pool.captures[s] = new Pins;
}
void end_pool(hipStream_t s) {
    std::lock_guard lock(pool.mutex);
    pool.captures.erase(s);
}
void drop_pool(void *p) {
    auto pins = static_cast<Pins *>(p);
    std::lock_guard lock(pool.mutex);
    for (auto b : *pins)
        pool.unref(b);
    delete pins;
}
std::map<std::string, size_t> stats() {
    std::lock_guard lock(pool.mutex);
    return {{"allocated_bytes", pool.allocated},
            {"reserved_bytes", pool.reserved},
            {"max_allocated_bytes", pool.peak},
            {"alloc_calls", pool.calls},
            {"hip_malloc_calls", pool.mallocs}};
}
void empty_cache() {
    std::lock_guard lock(pool.mutex);
    pool.purge();
}
void reset_peak() {
    std::lock_guard lock(pool.mutex);
    pool.peak = pool.allocated;
}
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
