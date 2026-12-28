#include "handles.hpp"
#include "internal.hpp"
#include <algorithm>
#include <climits>
#include <fcntl.h>
#include <hip/hip_vmm_arrays.h>
#include <map>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using aurora::recordError;
using Handle = hipMemGenericAllocationHandle_t;
const size_t page = getpagesize();

// Only explicitly exportable allocations use registered shared storage. Vulkan
// stages registered kernel arguments, so copies and dispatches observe the
// same bytes in every process. Keep file metadata outside the payload.
struct SharedHeader {
    uint64_t magic;
    uint32_t type, location;
};
constexpr uint64_t sharedMagic = 0x41484950564d4d01;
constexpr int sizeSeals = F_SEAL_SHRINK | F_SEAL_GROW;
struct SharedMemory {
    int fd = -1;
    void* data = MAP_FAILED;
    size_t size = 0;
    ~SharedMemory() {
        if (data != MAP_FAILED)
            munmap(data, size);
        if (fd >= 0)
            close(fd);
    }
};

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
    uintptr_t deferred = 0;
    std::unique_ptr<SharedMemory> shared;
};
struct Reservation {
    void* buffer;
    char* mapping;
    size_t size;
    Handle deferred = nullptr;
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

char* hostAddress(uintptr_t addr) {
    auto it = containing(reservations, addr);
    return it->second.mapping + (addr - it->first);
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

// On a full unmap, the reservation itself can hold the saved bytes. Materialize
// them only when either side is reused. Unmap followed by release then costs
// no copy, even for allocations larger than the dedicated GPU heap.
void saveDeferred(Reservation& r) {
    if (!r.deferred)
        return;
    auto& a = allocations.at(r.deferred);
    std::memcpy(a.saved.get(), r.mapping, r.size);
    a.savedSize = std::max(a.savedSize, r.size);
    a.deferred = 0;
    r.deferred = nullptr;
}

// Prepare the registry node before calling into the runtime. Registration
// takes the queue lock, which must never nest inside the VMM mutex.
hipError_t createShared(Handle* out, size_t size, hipMemAllocationProp prop, int source) {
    try {
        auto shared = std::make_unique<SharedMemory>();
        if (source < 0) {
            if (size > INT64_MAX - page)
                return recordError(hipErrorInvalidValue);
            shared->fd = memfd_create("aurora-hip-vmm", MFD_CLOEXEC | MFD_ALLOW_SEALING);
            SharedHeader header{sharedMagic, unsigned(prop.type), unsigned(prop.location.type)};
            if (shared->fd < 0 || ftruncate(shared->fd, size + page) ||
                pwrite(shared->fd, &header, sizeof(header), 0) != sizeof(header) ||
                fcntl(shared->fd, F_ADD_SEALS, sizeSeals | F_SEAL_SEAL))
                return recordError(hipErrorOutOfMemory);
        } else {
            shared->fd = fcntl(source, F_DUPFD_CLOEXEC, 3);
            int seals = fcntl(shared->fd, F_GET_SEALS);
            SharedHeader header{};
            struct stat info{};
            if (seals < 0 || (seals & sizeSeals) != sizeSeals || fstat(shared->fd, &info) ||
                info.st_size <= off_t(page) || info.st_size % page ||
                pread(shared->fd, &header, sizeof(header), 0) != sizeof(header) ||
                header.magic != sharedMagic ||
                (header.type != hipMemAllocationTypePinned &&
                 header.type != hipMemAllocationTypeUncached) ||
                (header.location != hipMemLocationTypeDevice &&
                 header.location != hipMemLocationTypeHost))
                return recordError(hipErrorInvalidValue);
            size = info.st_size - page;
            prop.type = hipMemAllocationType(header.type);
            prop.location.type = hipMemLocationType(header.location);
            prop.requestedHandleType = hipMemHandleTypePosixFileDescriptor;
        }
        shared->size = size;
        shared->data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, shared->fd, page);
        if (shared->data == MAP_FAILED)
            return recordError(hipErrorOutOfMemory);
        auto id = aurora::newHandle<Handle>();
        decltype(allocations) prepared;
        auto& a = prepared[id];
        a.prop = prop;
        a.size = size;
        a.shared = std::move(shared);
        if (auto rc = hipHostRegister(a.shared->data, size, hipHostRegisterMapped))
            return rc;
        std::lock_guard lock(mutex);
        allocations.merge(prepared);
        *out = id;
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
}
} // namespace

hipError_t hipMemExportToShareableHandle(void* out, Handle h, hipMemAllocationHandleType type,
                                         unsigned long long flags) {
    if (!out || flags || type != hipMemHandleTypePosixFileDescriptor)
        return recordError(hipErrorInvalidValue);
    std::lock_guard lock(mutex);
    auto it = allocations.find(h);
    if (it == allocations.end() || !it->second.refs || !it->second.shared)
        return recordError(hipErrorInvalidValue);
    int fd = fcntl(it->second.shared->fd, F_DUPFD_CLOEXEC, 3);
    if (fd < 0)
        return recordError(hipErrorOutOfMemory);
    std::memcpy(out, &fd, sizeof(fd));
    return hipSuccess;
}

hipError_t hipMemImportFromShareableHandle(Handle* out, void* osHandle,
                                           hipMemAllocationHandleType type) {
    if (!out || !osHandle || uintptr_t(osHandle) > INT_MAX ||
        type != hipMemHandleTypePosixFileDescriptor)
        return recordError(hipErrorInvalidValue);
    return createShared(out, 0, {}, int(uintptr_t(osHandle)));
}

hipError_t hipMemGetHandleForAddressRange(void* out, hipDeviceptr_t ptr, size_t size,
                                          hipMemRangeHandleType type, unsigned long long flags) {
    if (!out || !ptr || !size || type != hipMemRangeHandleTypeDmaBufFd || flags)
        return recordError(hipErrorInvalidValue);
    void* base{};
    size_t bytes{};
    if (hipMemGetAddressRange(&base, &bytes, ptr) ||
        size > bytes - (uintptr_t(ptr) - uintptr_t(base)))
        return recordError(hipErrorInvalidValue);
    std::lock_guard lock(mutex);
    auto addr = uintptr_t(ptr);
    if (auto r = containing(reservations, addr); r != reservations.end()) {
        if (size > r->second.size - (addr - r->first))
            return recordError(hipErrorInvalidValue);
        auto it = containing(mappings, addr);
        for (uintptr_t pos = addr; pos < addr + size; ++it) {
            if (it == mappings.end() || it->first > pos)
                return recordError(hipErrorInvalidValue);
            pos = it->first + it->second.size;
        }
    }
    // A POSIX shared-memory descriptor is not a DMA-BUF. The Vulkan backend
    // does not enable external DMA-BUF export (hipDeviceAttributeDmaBufSupported).
    return recordError(hipErrorNotSupported);
}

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
    if (prop->requestedHandleType == hipMemHandleTypePosixFileDescriptor)
        return createShared(out, size, *prop, -1);
    try {
        auto id = aurora::newHandle<Handle>();
        Allocation a{};
        a.prop = *prop;
        a.size = size;
        a.saved.reset(new char[size]);
        std::lock_guard lock(mutex);
        allocations.emplace(id, std::move(a));
        *out = id;
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
}

hipError_t hipMemRelease(Handle h) {
    std::unique_lock lock(mutex);
    auto it = allocations.find(h);
    if (it == allocations.end() || !it->second.refs)
        return recordError(hipErrorInvalidValue);
    if (!--it->second.refs && !it->second.mapped) {
        if (it->second.deferred)
            reservations.at(it->second.deferred).deferred = nullptr;
        auto retired = allocations.extract(it);
        lock.unlock();
        if (auto& shared = retired.mapped().shared)
            return aurora::unregisterVmm(shared->data);
    }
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
    if (size > SIZE_MAX - (alignment - 1) || size > UINTPTR_MAX - uintptr_t(hint))
        return recordError(hipErrorInvalidValue);
    // A hint is advisory. Vulkan chooses the address. Prefer an exact-size allocation for normal
    // page alignment so hipMemGetAddressRange reports the reservation size.
    void* buffer = nullptr;
    if (auto rc = aurora::allocateVmm(&buffer, size))
        return rc;
    if (uintptr_t(buffer) % alignment) {
        if (auto rc = aurora::freeVmm(buffer))
            return rc;
        if (auto rc = aurora::allocateVmm(&buffer, size + alignment - 1))
            return rc;
    }
    uintptr_t addr = (uintptr_t(buffer) + alignment - 1) & ~(alignment - 1);
    // Cache the CPU mapping before taking the registry lock. The runtime
    // calls resolveVmm under its device lock, so the reverse order deadlocks.
    auto* mapping = static_cast<char*>(aurora::hostMapping(reinterpret_cast<void*>(addr)));
    try {
        std::lock_guard lock(mutex);
        reservations.emplace(addr, Reservation{buffer, mapping, size});
        active.store(true, std::memory_order_release);
        *out = reinterpret_cast<void*>(addr);
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        aurora::freeVmm(buffer);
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
        saveDeferred(r->second);
        reservation = reservations.extract(r);
        active.store(!reservations.empty(), std::memory_order_release);
    }
    if (auto rc = aurora::freeVmm(reservation.mapped().buffer)) {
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
    if (!a.shared && a.primary && mappings.at(a.primary).size != size)
        return recordError(hipErrorNotSupported);
    try {
        mappings.emplace(addr, Mapping{h, size, std::vector<Access>(size / page)});
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
    ++a.mapped;
    auto& reservation = containing(reservations, addr)->second;
    if (a.deferred == addr && size == reservation.size) {
        a.deferred = 0;
        reservation.deferred = nullptr;
        a.primary = addr;
        return hipSuccess;
    }
    saveDeferred(reservation);
    if (a.deferred)
        saveDeferred(reservations.at(a.deferred));
    if (!a.primary) {
        a.primary = addr;
        if (a.savedSize)
            std::memcpy(hostAddress(addr), a.saved.get(), std::min(a.savedSize, size));
    }
    return hipSuccess;
}

hipError_t hipMemUnmap(void* ptr, size_t size) {
    auto addr = uintptr_t(ptr);
    if (!ptr || !size || addr % page || size % page)
        return recordError(hipErrorInvalidValue);
    // Queued kernels may still be writing into the range being retired.
    if (auto rc = aurora::synchronizeVmm())
        return rc;
    decltype(allocations) retired;
    std::unique_lock lock(mutex);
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
            auto* data = hostAddress(a.primary);
            if (alias != mappings.end()) {
                a.primary = alias->first;
                if (!a.shared)
                    std::memcpy(hostAddress(a.primary), data, first->second.size);
            } else {
                a.primary = 0;
                auto r = reservations.find(first->first);
                if (a.refs && !a.shared && r != reservations.end() &&
                    r->second.size == first->second.size) {
                    a.deferred = first->first;
                    r->second.deferred = h;
                } else if (a.refs && !a.shared) {
                    std::memcpy(a.saved.get(), data, first->second.size);
                    a.savedSize = std::max(a.savedSize, first->second.size);
                }
            }
        }
        if (!a.mapped && !a.refs)
            retired.insert(allocations.extract(h));
        first = mappings.erase(first);
    }
    lock.unlock();
    hipError_t result = hipSuccess;
    for (auto& [h, a] : retired)
        if (a.shared)
            if (auto rc = aurora::unregisterVmm(a.shared->data))
                result = rc;
    return result;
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
    // The registered backing for an IPC mapping is accessible through HIP,
    // but the reserved Vulkan pointer cannot alias that file for CPU loads.
    bool hostAccess = std::any_of(desc, desc + count, [](const auto& d) {
        return d.location.type == hipMemLocationTypeHost && d.flags != hipMemAccessFlagsProtNone;
    });
    // Validate the complete interval first so a gap cannot leave a partial update.
    auto first = containing(mappings, addr);
    auto last = first;
    for (uintptr_t pos = addr; pos < addr + size; ++last) {
        if (last == mappings.end() || last->first > pos)
            return recordError(hipErrorInvalidValue);
        if (hostAccess && allocations.at(last->second.handle).shared)
            return recordError(hipErrorNotSupported);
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
        const auto& a = allocations.at(m.handle);
        auto base = (a.shared ? uintptr_t(a.shared->data) : a.primary) + (pos - it->first);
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
