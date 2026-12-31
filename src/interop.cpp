// SPDX-License-Identifier: MIT
// Vulkan external memory (DMA-BUF & host pointer import), SYNC_FILE external
// semaphores, foreign queue ownership transfers, and fault introspection.
#include "internal.hpp"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sys/types.h>
#include <unistd.h>

namespace {

hipError_t vkResultToHip(VkResult status) {
    switch (status) {
    case VK_SUCCESS:
        return hipSuccess;
    case VK_NOT_READY:
        return hipErrorNotReady;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    case VK_ERROR_OUT_OF_POOL_MEMORY:
        return hipErrorOutOfMemory;
    case VK_ERROR_INVALID_EXTERNAL_HANDLE:
        return hipErrorInvalidHandle;
    case VK_ERROR_DEVICE_LOST:
        aurora::recordDeviceFault("Vulkan operation reported VK_ERROR_DEVICE_LOST");
        return hipErrorLaunchFailure;
    default:
        return hipErrorOperatingSystem;
    }
}

size_t osPageSize() {
    const long page = ::sysconf(_SC_PAGESIZE);
    return page > 4096 ? static_cast<size_t>(page) : 4096u;
}

bool roundUp(size_t value, size_t align, size_t& out) {
    if (align <= 1) {
        out = value;
        return true;
    }
    const size_t rem = value % align;
    if (!rem) {
        out = value;
        return true;
    }
    const size_t add = align - rem;
    if (value > SIZE_MAX - add)
        return false;
    out = value + add;
    return true;
}

uint32_t chooseMemoryType(const VkPhysicalDeviceMemoryProperties& memory, uint32_t allowed,
                          hipMemoryType preferredType, bool requireCoherent) {
    if (!allowed)
        return UINT32_MAX;
    const uint32_t preferred = aurora::bufferMemoryType(memory, allowed, preferredType, 0);
    if (preferred != UINT32_MAX)
        return preferred;
    if (requireCoherent)
        return UINT32_MAX;
    return static_cast<uint32_t>(__builtin_ctz(allowed));
}

struct ExternalSemaphoreHandle {
    VkDevice device{};
    VkSemaphore semaphore{};
    PFN_vkImportSemaphoreFdKHR importFd{};
    PFN_vkGetSemaphoreFdKHR getFd{};

    ExternalSemaphoreHandle(VkDevice d, VkSemaphore s, PFN_vkImportSemaphoreFdKHR imp,
                            PFN_vkGetSemaphoreFdKHR get)
        : device(d), semaphore(s), importFd(imp), getFd(get) {}

    ~ExternalSemaphoreHandle() {
        if (semaphore && !aurora::isDeviceFaulted())
            vkDestroySemaphore(device, semaphore, nullptr);
    }

    ExternalSemaphoreHandle(const ExternalSemaphoreHandle&) = delete;
    ExternalSemaphoreHandle& operator=(const ExternalSemaphoreHandle&) = delete;
};

} // namespace

struct AuroraExternalSemaphore {
    std::shared_ptr<ExternalSemaphoreHandle> handle;
    std::mutex mutex;
    bool waitReady{};
    bool exportableSignal{};
};

extern "C" {

hipError_t auroraGetExternalInteropCaps(AuroraExternalInteropCaps* out) {
    if (!out)
        return aurora::recordExternalError(hipErrorInvalidValue);
    *out = {};
    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        *out = view.caps;
        return hipSuccess;
    });
}

hipError_t auroraImportDmaBuf(int dmabufFd, size_t bytes, int readOnly, void** outDevPtr) {
    if (!outDevPtr || dmabufFd < 0 || !bytes)
        return aurora::recordExternalError(hipErrorInvalidValue);
    *outDevPtr = nullptr;
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (aurora::isDeviceFaulted())
            return hipErrorLaunchFailure;
        if (!view.caps.hasDmaBuf || !view.dmaBufImportable)
            return hipErrorNotSupported;

        auto getFdProps = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
            vkGetDeviceProcAddr(view.device, "vkGetMemoryFdPropertiesKHR"));
        if (!getFdProps)
            return hipErrorNotSupported;

        const off_t fdLen = ::lseek(dmabufFd, 0, SEEK_END);
        size_t allocSize = 0;
        if (fdLen >= 0) {
            const auto s = static_cast<size_t>(fdLen);
            if (s < bytes)
                return hipErrorInvalidValue;
            allocSize = s;
            (void)::lseek(dmabufFd, 0, SEEK_SET);
        } else {
            if (!roundUp(bytes, osPageSize(), allocSize))
                return hipErrorInvalidValue;
        }

        constexpr VkExternalMemoryHandleTypeFlagBits kHandleType =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkMemoryFdPropertiesKHR fdProps{VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        const VkResult propRc = getFdProps(view.device, kHandleType, dmabufFd, &fdProps);
        if (propRc != VK_SUCCESS)
            return vkResultToHip(propRc);

        VkExternalMemoryBufferCreateInfo extBuf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extBuf.handleTypes = kHandleType;
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.pNext = &extBuf;
        bc.size = allocSize;
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (!readOnly)
            bc.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (view.hasBda)
            bc.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buffer = VK_NULL_HANDLE;
        if (const VkResult rc = vkCreateBuffer(view.device, &bc, nullptr, &buffer); rc != VK_SUCCESS)
            return vkResultToHip(rc);

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(view.device, buffer, &req);
        const uint32_t allowed = fdProps.memoryTypeBits & req.memoryTypeBits;
        const uint32_t memType = chooseMemoryType(*view.memory, allowed, hipMemoryTypeDevice, false);
        if (memType == UINT32_MAX || req.size > allocSize) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            return hipErrorInvalidValue;
        }

        // Duplicate so the caller retains ownership of dmabufFd on any failure
        // after vkAllocateMemory consumes the duplicated descriptor.
        const int dupFd = ::fcntl(dmabufFd, F_DUPFD_CLOEXEC, 0);
        if (dupFd < 0) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            return hipErrorOperatingSystem;
        }

        VkImportMemoryFdInfoKHR importInfo{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
        importInfo.handleType = kHandleType;
        importInfo.fd = dupFd;
        VkMemoryAllocateFlagsInfo addrFlags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        addrFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.buffer = buffer;

        VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocInfo.allocationSize = allocSize;
        allocInfo.memoryTypeIndex = memType;
        allocInfo.pNext = &importInfo;
        if (view.hasBda) {
            addrFlags.pNext = allocInfo.pNext;
            allocInfo.pNext = &addrFlags;
        }
        if (view.dmaBufDedicatedOnly) {
            dedicated.pNext = allocInfo.pNext;
            allocInfo.pNext = &dedicated;
        }

        VkDeviceMemory memory = VK_NULL_HANDLE;
        const VkResult allocRc = vkAllocateMemory(view.device, &allocInfo, nullptr, &memory);
        if (allocRc != VK_SUCCESS) {
            ::close(dupFd);
            vkDestroyBuffer(view.device, buffer, nullptr);
            return vkResultToHip(allocRc);
        }

        const VkResult bindRc = vkBindBufferMemory(view.device, buffer, memory, 0);
        if (bindRc != VK_SUCCESS) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return vkResultToHip(bindRc);
        }

        void* mapping = nullptr;
        bool unmapOnDestroy = false;
        constexpr VkMemoryPropertyFlags kCoherentVisible =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags memFlags = view.memory->memoryTypes[memType].propertyFlags;
        if (!readOnly && (memFlags & kCoherentVisible) == kCoherentVisible) {
            if (vkMapMemory(view.device, memory, 0, VK_WHOLE_SIZE, 0, &mapping) == VK_SUCCESS && mapping) {
                unmapOnDestroy = true;
            } else {
                mapping = nullptr;
            }
        }

        VkDeviceAddress address = 0;
        if (view.hasBda) {
            VkBufferDeviceAddressInfo addrInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            addrInfo.buffer = buffer;
            address = view.getAddress(view.device, &addrInfo);
            if (!address) {
                if (unmapOnDestroy) vkUnmapMemory(view.device, memory);
                vkDestroyBuffer(view.device, buffer, nullptr);
                vkFreeMemory(view.device, memory, nullptr);
                return hipErrorOutOfMemory;
            }
        }

        aurora::ExternalBufferInfo info{};
        info.buffer = buffer;
        info.memory = memory;
        info.deviceAddress = address;
        info.data = mapping;
        info.size = bytes;
        info.heap = view.memory->memoryTypes[memType].heapIndex;
        info.reserved = allocSize;
        info.readOnly = (readOnly != 0);
        info.unmapOnDestroy = unmapOnDestroy;
        info.hostMemory = false;
        info.dmaBuf = true;
        info.externalOwned = true;

        const hipError_t regRc = aurora::registerExternalBuffer(view, info, outDevPtr);
        if (regRc != hipSuccess) {
            if (unmapOnDestroy) vkUnmapMemory(view.device, memory);
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return regRc;
        }

        // Ownership of dmabufFd transfers only on hipSuccess.
        ::close(dmabufFd);
        return hipSuccess;
    });
}

hipError_t auroraExportDmaBuf(size_t bytes, void** outDevPtr, int* outDmabufFd) {
    if (!outDevPtr || !outDmabufFd || !bytes)
        return aurora::recordExternalError(hipErrorInvalidValue);
    *outDevPtr = nullptr;
    *outDmabufFd = -1;
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (aurora::isDeviceFaulted())
            return hipErrorLaunchFailure;
        if (!view.caps.hasDmaBuf || !view.dmaBufExportable)
            return hipErrorNotSupported;

        auto getMemoryFd = reinterpret_cast<PFN_vkGetMemoryFdKHR>(
            vkGetDeviceProcAddr(view.device, "vkGetMemoryFdKHR"));
        if (!getMemoryFd)
            return hipErrorNotSupported;

        size_t size = 0;
        if (!roundUp(bytes, osPageSize(), size))
            return hipErrorInvalidValue;

        constexpr VkExternalMemoryHandleTypeFlagBits kHandleType =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        VkExternalMemoryBufferCreateInfo extBuf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extBuf.handleTypes = kHandleType;
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.pNext = &extBuf;
        bc.size = size;
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (view.hasBda)
            bc.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buffer = VK_NULL_HANDLE;
        if (const VkResult rc = vkCreateBuffer(view.device, &bc, nullptr, &buffer); rc != VK_SUCCESS)
            return vkResultToHip(rc);

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(view.device, buffer, &req);
        const uint32_t memType = chooseMemoryType(*view.memory, req.memoryTypeBits, hipMemoryTypeDevice, true);
        if (memType == UINT32_MAX) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            return hipErrorOutOfMemory;
        }

        VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        exportInfo.handleTypes = kHandleType;
        VkMemoryAllocateFlagsInfo addrFlags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        addrFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.buffer = buffer;

        VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocInfo.allocationSize = req.size;
        allocInfo.memoryTypeIndex = memType;
        allocInfo.pNext = &exportInfo;
        if (view.hasBda) {
            addrFlags.pNext = allocInfo.pNext;
            allocInfo.pNext = &addrFlags;
        }
        if (view.dmaBufDedicatedOnly) {
            dedicated.pNext = allocInfo.pNext;
            allocInfo.pNext = &dedicated;
        }

        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (const VkResult rc = vkAllocateMemory(view.device, &allocInfo, nullptr, &memory); rc != VK_SUCCESS) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            return vkResultToHip(rc);
        }

        void* mapping = nullptr;
        if (const VkResult rc = vkBindBufferMemory(view.device, buffer, memory, 0); rc != VK_SUCCESS) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return vkResultToHip(rc);
        }
        if (const VkResult rc = vkMapMemory(view.device, memory, 0, VK_WHOLE_SIZE, 0, &mapping);
            rc != VK_SUCCESS || !mapping) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return rc != VK_SUCCESS ? vkResultToHip(rc) : hipErrorOutOfMemory;
        }
        std::memset(mapping, 0, req.size);

        VkMemoryGetFdInfoKHR fdInfo{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        fdInfo.memory = memory;
        fdInfo.handleType = kHandleType;
        int fd = -1;
        if (const VkResult rc = getMemoryFd(view.device, &fdInfo, &fd); rc != VK_SUCCESS || fd < 0) {
            vkUnmapMemory(view.device, memory);
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return rc != VK_SUCCESS ? vkResultToHip(rc) : hipErrorOperatingSystem;
        }

        VkDeviceAddress address = 0;
        if (view.hasBda) {
            VkBufferDeviceAddressInfo addrInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            addrInfo.buffer = buffer;
            address = view.getAddress(view.device, &addrInfo);
            if (!address) {
                ::close(fd);
                vkUnmapMemory(view.device, memory);
                vkDestroyBuffer(view.device, buffer, nullptr);
                vkFreeMemory(view.device, memory, nullptr);
                return hipErrorOutOfMemory;
            }
        }

        aurora::ExternalBufferInfo info{};
        info.buffer = buffer;
        info.memory = memory;
        info.deviceAddress = address;
        info.data = mapping;
        info.size = bytes;
        info.heap = view.memory->memoryTypes[memType].heapIndex;
        info.reserved = req.size;
        info.readOnly = false;
        info.unmapOnDestroy = true;
        info.hostMemory = false;
        info.dmaBuf = true;
        info.externalOwned = true;

        const hipError_t regRc = aurora::registerExternalBuffer(view, info, outDevPtr);
        if (regRc != hipSuccess) {
            ::close(fd);
            vkUnmapMemory(view.device, memory);
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return regRc;
        }

        *outDmabufFd = fd;
        return hipSuccess;
    });
}

hipError_t auroraFreeExternalBuffer(void* devPtr) {
    if (!devPtr)
        return hipSuccess;
    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        return aurora::freeExternalBufferLocked(view, devPtr, false, aurora::isDeviceFaulted());
    });
}

hipError_t auroraImportHostMemory(void* hostPtr, size_t bytes, int readOnly, void** outDevPtr) {
    if (!hostPtr || !bytes || !outDevPtr)
        return aurora::recordExternalError(hipErrorInvalidValue);
    *outDevPtr = nullptr;
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (aurora::isDeviceFaulted())
            return hipErrorLaunchFailure;
        if (!view.caps.hasExternalMemoryHost)
            return hipErrorNotSupported;

        const size_t align = std::max<size_t>(1, view.caps.minImportedHostPointerAlignment);
        if ((reinterpret_cast<uintptr_t>(hostPtr) % align) != 0)
            return hipErrorInvalidValue;

        size_t size = 0;
        if (!roundUp(bytes, align, size))
            return hipErrorInvalidValue;

        auto getHostProps = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            vkGetDeviceProcAddr(view.device, "vkGetMemoryHostPointerPropertiesEXT"));
        if (!getHostProps)
            return hipErrorNotSupported;

        constexpr VkExternalMemoryHandleTypeFlagBits kHandleType =
            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkMemoryHostPointerPropertiesEXT hostProps{
            VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        const VkResult propRc = getHostProps(view.device, kHandleType, hostPtr, &hostProps);
        if (propRc != VK_SUCCESS)
            return vkResultToHip(propRc);

        VkExternalMemoryBufferCreateInfo extBuf{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        extBuf.handleTypes = kHandleType;
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.pNext = &extBuf;
        bc.size = size;
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (!readOnly)
            bc.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (view.hasBda)
            bc.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer buffer = VK_NULL_HANDLE;
        if (const VkResult rc = vkCreateBuffer(view.device, &bc, nullptr, &buffer); rc != VK_SUCCESS)
            return vkResultToHip(rc);

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(view.device, buffer, &req);
        const uint32_t allowed = hostProps.memoryTypeBits & req.memoryTypeBits;
        const uint32_t memType = chooseMemoryType(*view.memory, allowed, hipMemoryTypeHost, true);
        if (memType == UINT32_MAX || req.size > size) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            return hipErrorInvalidValue;
        }

        VkImportMemoryHostPointerInfoEXT importInfo{
            VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        importInfo.handleType = kHandleType;
        importInfo.pHostPointer = hostPtr;
        VkMemoryAllocateFlagsInfo addrFlags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        addrFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

        VkMemoryAllocateInfo allocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocInfo.allocationSize = size;
        allocInfo.memoryTypeIndex = memType;
        allocInfo.pNext = &importInfo;
        if (view.hasBda) {
            addrFlags.pNext = allocInfo.pNext;
            allocInfo.pNext = &addrFlags;
        }

        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (const VkResult rc = vkAllocateMemory(view.device, &allocInfo, nullptr, &memory); rc != VK_SUCCESS) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            return vkResultToHip(rc);
        }

        if (const VkResult rc = vkBindBufferMemory(view.device, buffer, memory, 0); rc != VK_SUCCESS) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return vkResultToHip(rc);
        }

        VkDeviceAddress address = 0;
        if (view.hasBda) {
            VkBufferDeviceAddressInfo addrInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            addrInfo.buffer = buffer;
            address = view.getAddress(view.device, &addrInfo);
            if (!address) {
                vkDestroyBuffer(view.device, buffer, nullptr);
                vkFreeMemory(view.device, memory, nullptr);
                return hipErrorOutOfMemory;
            }
        }

        aurora::ExternalBufferInfo info{};
        info.buffer = buffer;
        info.memory = memory;
        info.deviceAddress = address;
        info.data = hostPtr;
        info.size = bytes;
        info.heap = view.memory->memoryTypes[memType].heapIndex;
        info.reserved = size;
        info.readOnly = (readOnly != 0);
        info.unmapOnDestroy = false;
        info.hostMemory = true;
        info.dmaBuf = false;
        info.externalOwned = true;

        const hipError_t regRc = aurora::registerExternalBuffer(view, info, outDevPtr);
        if (regRc != hipSuccess) {
            vkDestroyBuffer(view.device, buffer, nullptr);
            vkFreeMemory(view.device, memory, nullptr);
            return regRc;
        }

        return hipSuccess;
    });
}

hipError_t auroraFreeHostMemory(void* devPtr) {
    if (!devPtr)
        return hipSuccess;
    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        return aurora::freeExternalBufferLocked(view, devPtr, true, aurora::isDeviceFaulted());
    });
}

hipError_t auroraExternalSemaphoreCreateSyncFd(auroraExternalSemaphore_t* outSem) {
    if (!outSem)
        return aurora::recordExternalError(hipErrorInvalidValue);
    *outSem = nullptr;
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (aurora::isDeviceFaulted())
            return hipErrorLaunchFailure;
        if (!view.caps.hasExternalSemaphoreFd ||
            (!view.caps.hasSyncFileImport && !view.caps.hasSyncFileExport))
            return hipErrorNotSupported;

        auto importFd = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
            vkGetDeviceProcAddr(view.device, "vkImportSemaphoreFdKHR"));
        auto getFd = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
            vkGetDeviceProcAddr(view.device, "vkGetSemaphoreFdKHR"));
        if (!importFd || !getFd)
            return hipErrorNotSupported;

        VkExportSemaphoreCreateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
        exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        VkSemaphoreCreateInfo createInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (view.caps.hasSyncFileExport)
            createInfo.pNext = &exportInfo;

        VkSemaphore sem = VK_NULL_HANDLE;
        if (const VkResult rc = vkCreateSemaphore(view.device, &createInfo, nullptr, &sem);
            rc != VK_SUCCESS)
            return vkResultToHip(rc);

        auto wrapper = new (std::nothrow) AuroraExternalSemaphore;
        if (!wrapper) {
            vkDestroySemaphore(view.device, sem, nullptr);
            return hipErrorOutOfMemory;
        }
        wrapper->handle = std::make_shared<ExternalSemaphoreHandle>(view.device, sem, importFd, getFd);
        *outSem = wrapper;
        return hipSuccess;
    });
}

hipError_t auroraExternalSemaphoreDestroy(auroraExternalSemaphore_t sem) {
    if (!sem)
        return hipSuccess;
    // Reap completed batches so idle semaphore handles release immediately;
    // if still in flight, the Batch retains its shared_ptr until fence retirement.
    if (!aurora::isDeviceFaulted()) {
        (void)aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
            (void)aurora::query(view.device);
            return hipSuccess;
        });
    }
    delete sem;
    return hipSuccess;
}

hipError_t auroraExternalSemaphoreImportSyncFd(auroraExternalSemaphore_t sem, int syncFd) {
    if (!sem || !sem->handle || syncFd < -1)
        return aurora::recordExternalError(hipErrorInvalidValue);
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (aurora::isDeviceFaulted())
            return hipErrorLaunchFailure;
        if (!view.caps.hasSyncFileImport)
            return hipErrorNotSupported;

        // Reap finished batches before checking in-flight ownership.
        const auto qrc = aurora::query(view.device);
        if (qrc != hipSuccess && qrc != hipErrorNotReady)
            return qrc;

        std::lock_guard lock(sem->mutex);
        if (sem->handle.use_count() > 1)
            return hipErrorNotReady;
        if (sem->exportableSignal)
            return hipErrorIllegalState;

        int dupFd = -1;
        if (syncFd >= 0) {
            dupFd = ::fcntl(syncFd, F_DUPFD_CLOEXEC, 0);
            if (dupFd < 0)
                return hipErrorOperatingSystem;
        }

        VkImportSemaphoreFdInfoKHR info{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
        info.semaphore = sem->handle->semaphore;
        info.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
        info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
        info.fd = dupFd;

        const VkResult rc = sem->handle->importFd(view.device, &info);
        if (rc != VK_SUCCESS) {
            if (dupFd >= 0)
                ::close(dupFd);
            return vkResultToHip(rc);
        }

        if (syncFd >= 0)
            ::close(syncFd);
        sem->waitReady = true;
        sem->exportableSignal = false;
        return hipSuccess;
    });
}

hipError_t auroraExternalSemaphoreExportSyncFd(auroraExternalSemaphore_t sem, int* outSyncFd) {
    if (!sem || !sem->handle || !outSyncFd)
        return aurora::recordExternalError(hipErrorInvalidValue);
    *outSyncFd = -1;
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (aurora::isDeviceFaulted())
            return hipErrorLaunchFailure;
        if (!view.caps.hasSyncFileExport)
            return hipErrorNotSupported;

        std::lock_guard lock(sem->mutex);
        if (!sem->exportableSignal)
            return hipErrorIllegalState;

        VkSemaphoreGetFdInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
        info.semaphore = sem->handle->semaphore;
        info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;

        int rawFd = -1;
        const VkResult rc = sem->handle->getFd(view.device, &info, &rawFd);
        if (rc != VK_SUCCESS)
            return vkResultToHip(rc);

        // SYNC_FD export has transference semantics: payload is consumed.
        sem->exportableSignal = false;
        sem->waitReady = false;
        *outSyncFd = rawFd < 0 ? -1 : rawFd;
        return hipSuccess;
    });
}

hipError_t auroraStreamWaitExternalSemaphore(hipStream_t stream, auroraExternalSemaphore_t sem) {
    if (!sem || !sem->handle)
        return aurora::recordExternalError(hipErrorInvalidHandle);
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (auto rc = aurora::validateExternalStream(view, stream))
            return rc;
        std::lock_guard lock(sem->mutex);
        if (!sem->waitReady)
            return hipErrorIllegalState;
        const auto rc = aurora::waitExternalSemaphore(
            view.device, view.queue, view.family, sem->handle->semaphore, sem->handle);
        if (rc == hipSuccess) {
            sem->waitReady = false;
            aurora::markExternalStream(view, stream);
        }
        return rc;
    });
}

hipError_t auroraStreamSignalExternalSemaphore(hipStream_t stream, auroraExternalSemaphore_t sem) {
    if (!sem || !sem->handle)
        return aurora::recordExternalError(hipErrorInvalidHandle);
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (auto rc = aurora::validateExternalStream(view, stream))
            return rc;
        std::lock_guard lock(sem->mutex);
        if (sem->exportableSignal || sem->waitReady)
            return hipErrorIllegalState;
        const auto rc = aurora::signalExternalSemaphore(
            view.device, view.queue, view.family, sem->handle->semaphore, sem->handle);
        if (rc == hipSuccess) {
            sem->exportableSignal = true;
            sem->waitReady = false;
            aurora::markExternalStream(view, stream);
        }
        return rc;
    });
}

static hipError_t foreignTransfer(hipStream_t stream, void* devPtr, bool release) {
    if (!devPtr)
        return aurora::recordExternalError(hipErrorInvalidDevicePointer);
    if (aurora::isDeviceFaulted())
        return aurora::recordExternalError(hipErrorLaunchFailure);

    return aurora::withExternalRuntime([&](aurora::ExternalRuntimeView& view) -> hipError_t {
        if (aurora::isDeviceFaulted())
            return hipErrorLaunchFailure;
        if (!view.caps.hasQueueFamilyForeign)
            return hipErrorNotSupported;
        if (auto rc = aurora::validateExternalStream(view, stream))
            return rc;
        aurora::ExternalBufferInfo info{};
        if (auto rc = aurora::lookupExternalBuffer(view, devPtr, info, false))
            return rc;
        if (!info.dmaBuf)
            return hipErrorInvalidDevicePointer;
        const auto rc = aurora::recordForeignBufferBarrier(
            view.device, view.queue, view.family, info.buffer, VK_WHOLE_SIZE, release);
        if (rc == hipSuccess)
            aurora::markExternalStream(view, stream);
        return rc;
    });
}

hipError_t auroraStreamReleaseExternalBuffer(hipStream_t stream, void* devPtr) {
    return foreignTransfer(stream, devPtr, true);
}

hipError_t auroraStreamAcquireExternalBuffer(hipStream_t stream, void* devPtr) {
    return foreignTransfer(stream, devPtr, false);
}

hipError_t auroraDeviceFaultStatus(char* msgBuf, size_t msgCap) {
    return aurora::deviceFaultStatus(msgBuf, msgCap);
}

uint64_t auroraAcceptedQueueSerial(void) { return aurora::acceptedSerial(); }

uint64_t auroraCompletedQueueSerial(void) { return aurora::completedAtomic(); }

} // extern "C"
