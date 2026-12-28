#include "handles.hpp"
#include <algorithm>
#include <hip/hip_vmm_arrays.h>
#include <map>
#include <memory>
#include <mutex>
#include <unistd.h>

namespace {
using aurora::recordError;
using Handle = hipMemGenericAllocationHandle_t;
const size_t page = getpagesize();

// A reservation is one coherent Vulkan buffer so a kernel can index across
// adjacent mappings. The first VA of a handle is its live storage. Additional
// aliases resolve to that VA. Preserve the bytes between unmap and remap only
// while a caller still owns a reference to the physical allocation.
struct Allocation {
    hipMemAllocationProp prop;
    size_t size;
    std::unique_ptr<char[]> saved;
    size_t savedSize = 0;
    size_t refs = 1;
    uintptr_t primary = 0;
    size_t mapped = 0;
};
struct Reservation {
    void* buffer;
    size_t size;
};
struct Access {
    hipMemAccessFlags device{}, host{};
    hipMemAccessFlags& at(hipMemLocationType type) {
        return type == hipMemLocationTypeHost ? host : device;
    }
};
struct Mapping {
    Handle handle;
    size_t size;
    std::vector<Access> access;
};

std::mutex mutex;
std::map<Handle, Allocation> allocations;
std::map<uintptr_t, Reservation> reservations;
std::map<uintptr_t, Mapping> mappings;
std::atomic<bool> active{false};

// Runtime operations may call resolveVmm under the queue lock. Never call
// into the queue or wait for a GPU fence while holding the registry lock.
template <class Map> auto containing(Map& ranges, uintptr_t addr) {
    auto it = ranges.upper_bound(addr);
    if (it != ranges.begin()) {
        --it;
        if (addr - it->first < it->second.size)
            return it;
    }
    return ranges.end();
}

bool validRange(uintptr_t addr, size_t size) {
    if (!addr || addr % page || !size || size % page)
        return false;
    auto r = containing(reservations, addr);
    return r != reservations.end() && size <= r->second.size - (addr - r->first);
}

bool validLocation(hipMemLocation loc) {
    return loc.id == 0 &&
           (loc.type == hipMemLocationTypeDevice || loc.type == hipMemLocationTypeHost);
}

bool validProp(const hipMemAllocationProp* p) {
    return p &&
           (p->type == hipMemAllocationTypePinned || p->type == hipMemAllocationTypeUncached) &&
           validLocation(p->location) &&
           (p->requestedHandleType == hipMemHandleTypeNone ||
            p->requestedHandleType == hipMemHandleTypePosixFileDescriptor) &&
           !p->win32HandleMetaData && !p->allocFlags.compressionType &&
           !p->allocFlags.gpuDirectRDMACapable && !p->allocFlags.usage;
}
} // namespace

hipError_t hipMemGetAllocationGranularity(size_t* out, const hipMemAllocationProp* prop,
                                          hipMemAllocationGranularity_flags option) {
    if (!out || !validProp(prop) ||
        (option != hipMemAllocationGranularityMinimum &&
         option != hipMemAllocationGranularityRecommended))
        return recordError(hipErrorInvalidValue);
    *out = page;
    return hipSuccess;
}

hipError_t hipMemCreate(Handle* out, size_t size, const hipMemAllocationProp* prop,
                        unsigned long long flags) {
    if (!out || !prop || !size || size % page || flags)
        return recordError(hipErrorInvalidValue);
    if (prop->location.type == hipMemLocationTypeDevice && prop->location.id)
        return recordError(hipErrorInvalidDevice);
    if (!validProp(prop))
        return recordError(hipErrorInvalidValue);
    try {
        auto id = aurora::newHandle<Handle>();
        Allocation a{*prop, size, std::unique_ptr<char[]>(new char[size])};
        std::lock_guard lock(mutex);
        allocations.emplace(id, std::move(a));
        *out = id;
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
}

hipError_t hipMemRelease(Handle h) {
    std::lock_guard lock(mutex);
    auto it = allocations.find(h);
    if (it == allocations.end() || !it->second.refs)
        return recordError(hipErrorInvalidValue);
    if (!--it->second.refs && !it->second.primary)
        allocations.erase(it);
    return hipSuccess;
}

hipError_t hipMemGetAllocationPropertiesFromHandle(hipMemAllocationProp* out, Handle h) {
    std::lock_guard lock(mutex);
    auto it = allocations.find(h);
    if (!out || it == allocations.end() || !it->second.refs)
        return recordError(hipErrorInvalidValue);
    *out = it->second.prop;
    return hipSuccess;
}

hipError_t hipMemRetainAllocationHandle(Handle* out, void* ptr) {
    std::lock_guard lock(mutex);
    auto it = containing(mappings, uintptr_t(ptr));
    if (!out || it == mappings.end())
        return recordError(hipErrorInvalidValue);
    auto h = it->second.handle;
    auto& a = allocations.at(h);
    if (a.refs == SIZE_MAX)
        return recordError(hipErrorInvalidValue);
    ++a.refs;
    *out = h;
    return hipSuccess;
}

hipError_t hipMemAddressReserve(void** out, size_t size, size_t alignment, void* hint,
                                unsigned long long flags) {
    if (!out || !size || size % page || flags || (alignment & (alignment - 1)) ||
        uintptr_t(hint) % page)
        return recordError(hipErrorInvalidValue);
    alignment = std::max(page, alignment);
    if (size > SIZE_MAX - (alignment - 1))
        return recordError(hipErrorInvalidValue);
    // Vulkan chooses the address. Prefer an exact-size allocation for normal
    // page alignment so hipMemGetAddressRange reports the reservation size.
    void* buffer = nullptr;
    if (auto rc = hipMalloc(&buffer, size))
        return rc;
    if (uintptr_t(buffer) % alignment) {
        if (auto rc = hipFree(buffer))
            return rc;
        if (auto rc = hipMalloc(&buffer, size + alignment - 1))
            return rc;
    }
    uintptr_t addr = (uintptr_t(buffer) + alignment - 1) & ~(alignment - 1);
    try {
        std::lock_guard lock(mutex);
        reservations.emplace(addr, Reservation{buffer, size});
        active.store(true, std::memory_order_release);
        *out = reinterpret_cast<void*>(addr);
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        hipFree(buffer);
        return recordError(hipErrorOutOfMemory);
    }
}

hipError_t hipMemAddressFree(void* ptr, size_t size) {
    auto addr = uintptr_t(ptr);
    decltype(reservations)::node_type reservation;
    {
        std::lock_guard lock(mutex);
        auto r = reservations.find(addr);
        auto m = mappings.lower_bound(addr);
        if (r == reservations.end() || size != r->second.size ||
            (m != mappings.end() && m->first - addr < size))
            return recordError(hipErrorInvalidValue);
        reservation = reservations.extract(r);
        active.store(!reservations.empty(), std::memory_order_release);
    }
    if (auto rc = hipFree(reservation.mapped().buffer)) {
        std::lock_guard lock(mutex);
        reservations.insert(std::move(reservation));
        active.store(true, std::memory_order_release);
        return rc;
    }
    return hipSuccess;
}

hipError_t hipMemMap(void* ptr, size_t size, size_t offset, Handle h, unsigned long long flags) {
    auto addr = uintptr_t(ptr);
    std::lock_guard lock(mutex);
    auto it = allocations.find(h);
    if (offset || flags || !validRange(addr, size) || it == allocations.end() || !it->second.refs ||
        size > it->second.size)
        return recordError(hipErrorInvalidValue);
    auto next = mappings.lower_bound(addr);
    if ((next != mappings.end() && next->first - addr < size) ||
        containing(mappings, addr) != mappings.end())
        return recordError(hipErrorInvalidValue);
    auto& a = it->second;
    if (a.primary && mappings.at(a.primary).size != size)
        return recordError(hipErrorNotSupported);
    try {
        mappings.emplace(addr, Mapping{h, size, std::vector<Access>(size / page)});
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
    ++a.mapped;
    if (!a.primary) {
        a.primary = addr;
        if (a.savedSize)
            std::memcpy(ptr, a.saved.get(), std::min(a.savedSize, size));
    }
    return hipSuccess;
}

hipError_t hipMemUnmap(void* ptr, size_t size) {
    auto addr = uintptr_t(ptr);
    if (!ptr || !size || addr % page || size % page)
        return recordError(hipErrorInvalidValue);
    // Queued kernels may still be writing into the range being retired.
    if (auto rc = hipDeviceSynchronize())
        return rc;
    std::lock_guard lock(mutex);
    if (!validRange(addr, size))
        return recordError(hipErrorInvalidValue);
    auto first = mappings.lower_bound(addr), last = first;
    for (size_t done = 0; done < size; ++last) {
        if (last == mappings.end() || last->first != addr + done || last->second.size > size - done)
            return recordError(hipErrorInvalidValue);
        done += last->second.size;
    }
    while (first != last) {
        auto h = first->second.handle;
        auto& a = allocations.at(h);
        --a.mapped;
        if (a.primary == first->first) {
            auto alias =
                !a.mapped ? mappings.end()
                          : std::find_if(mappings.begin(), mappings.end(), [&](const auto& entry) {
                                return entry.second.handle == h &&
                                       (entry.first < addr || entry.first >= addr + size);
                            });
            auto* data = reinterpret_cast<void*>(a.primary);
            if (alias != mappings.end()) {
                a.primary = alias->first;
                std::memcpy(reinterpret_cast<void*>(a.primary), data, first->second.size);
            } else {
                a.primary = 0;
                if (a.refs) {
                    std::memcpy(a.saved.get(), data, first->second.size);
                    a.savedSize = std::max(a.savedSize, first->second.size);
                }
            }
        }
        if (!a.mapped && !a.refs)
            allocations.erase(h);
        first = mappings.erase(first);
    }
    return hipSuccess;
}

hipError_t hipMemSetAccess(void* ptr, size_t size, const hipMemAccessDesc* desc, size_t count) {
    auto addr = uintptr_t(ptr);
    std::lock_guard lock(mutex);
    if (!desc || !count || count > 2 || !validRange(addr, size))
        return recordError(hipErrorInvalidValue);
    for (size_t i = 0; i < count; ++i) {
        auto& d = desc[i];
        if (!validLocation(d.location) || (i && desc[0].location.type == d.location.type) ||
            (d.flags != hipMemAccessFlagsProtRead && d.flags != hipMemAccessFlagsProtReadWrite &&
             d.flags != hipMemAccessFlagsProtNone))
            return recordError(hipErrorInvalidValue);
    }
    // Validate the complete interval first so a gap cannot leave a partial update.
    auto first = containing(mappings, addr);
    auto last = first;
    for (uintptr_t pos = addr; pos < addr + size; ++last) {
        if (last == mappings.end() || last->first > pos)
            return recordError(hipErrorInvalidValue);
        pos = last->first + last->second.size;
    }
    for (auto it = first; it != last; ++it) {
        size_t begin = (std::max(addr, it->first) - it->first) / page;
        size_t end = std::min(addr + size - it->first, it->second.size) / page;
        for (size_t j = begin; j < end; ++j)
            for (size_t i = 0; i < count; ++i)
                it->second.access[j].at(desc[i].location.type) = desc[i].flags;
    }
    return hipSuccess;
}

hipError_t hipMemGetAccess(unsigned long long* flags, const hipMemLocation* loc, void* ptr) {
    std::lock_guard lock(mutex);
    auto it = containing(mappings, uintptr_t(ptr));
    if (!flags || !loc || !validLocation(*loc) || it == mappings.end())
        return recordError(hipErrorInvalidValue);
    *flags = it->second.access[(uintptr_t(ptr) - it->first) / page].at(loc->type);
    return hipSuccess;
}

hipError_t aurora::resolveVmm(const void*& ptr, size_t bytes, bool write) {
    if (!active.load(std::memory_order_acquire) || !bytes)
        return hipSuccess;
    std::lock_guard lock(mutex);
    auto addr = uintptr_t(ptr);
    auto r = containing(reservations, addr);
    if (r == reservations.end())
        return hipSuccess;
    if (bytes > r->second.size - (addr - r->first))
        return hipErrorInvalidValue;
    auto it = containing(mappings, addr);
    uintptr_t resolved = 0;
    for (uintptr_t pos = addr; pos < addr + bytes; ++it) {
        if (it == mappings.end() || it->first > pos)
            return hipErrorInvalidValue;
        auto& m = it->second;
        auto base = allocations.at(m.handle).primary + (pos - it->first);
        if (pos == addr)
            resolved = base;
        if (base != resolved + (pos - addr))
            return hipErrorNotSupported;
        uintptr_t end = std::min(addr + bytes, it->first + m.size);
        for (size_t i = (pos - it->first) / page; i <= (end - 1 - it->first) / page; ++i) {
            auto flags = m.access[i].device;
            if (flags == hipMemAccessFlagsProtNone ||
                (write && flags != hipMemAccessFlagsProtReadWrite))
                return hipErrorInvalidValue;
        }
        pos = end;
    }
    ptr = reinterpret_cast<const void*>(resolved);
    return hipSuccess;
}
