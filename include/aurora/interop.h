// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <hip/hip_runtime.h>
extern "C" {
#else
typedef int hipError_t;
typedef struct ihipStream_t* hipStream_t;
#endif

// Zero-copy Vulkan external memory (DMA-BUF & host-pointer import), SYNC_FILE
// cross-device semaphores, foreign queue ownership transfers, and runtime
// fault/capability introspection for Aurora HIP.

typedef struct AuroraExternalInteropCaps {
    int hasDmaBuf;
    int hasQueueFamilyForeign;
    int hasExternalSemaphoreFd;
    int hasSyncFileImport;
    int hasSyncFileExport;
    int hasExternalMemoryHost;
    size_t minImportedHostPointerAlignment;
    int hasPageableDeviceLocalMemory;
    int hasCoopMatBf16_8x8x8;
    int hasCoopMatFp16_8x8x8;
    int hasCoopMatInt8_16x16x16;
    int hasCoopMat16x16x16;
} AuroraExternalInteropCaps;

typedef struct AuroraExternalSemaphore* auroraExternalSemaphore_t;

hipError_t auroraGetExternalInteropCaps(AuroraExternalInteropCaps* out);

// Imports a Linux dma-buf fd as a first-class Aurora HIP device pointer usable
// by any BDA kernel, hipBLAS, or library call.
// Ownership of `dmabufFd` transfers to the runtime ONLY on hipSuccess; on
// failure the caller still owns and must close `dmabufFd`.
// Pass `readOnly != 0` for device-only / non-host-writable dma-bufs (such as
// ANE output surfaces) to skip writable vkMapMemory.
hipError_t auroraImportDmaBuf(int dmabufFd, size_t bytes, int readOnly, void** outDevPtr);

// Allocates a zero-initialized GPU buffer backed by exportable DMA-BUF memory
// and returns both the Aurora HIP device pointer and an owned Linux dma-buf fd.
hipError_t auroraExportDmaBuf(size_t bytes, void** outDevPtr, int* outDmabufFd);

// Releases an external buffer created by auroraImportDmaBuf or auroraExportDmaBuf.
// Safe to pass NULL. Synchronizes prior GPU work referencing the buffer before
// destroying Vulkan handles unless the device is faulted (quarantined).
hipError_t auroraFreeExternalBuffer(void* devPtr);

// Zero-copy import of an existing page-aligned host mapping (e.g. mmap'd
// read-only .safetensors / .gguf weights) via VK_EXT_external_memory_host.
// Caller must keep `hostPtr` mapped and valid until auroraFreeHostMemory().
hipError_t auroraImportHostMemory(void* hostPtr, size_t bytes, int readOnly, void** outDevPtr);
hipError_t auroraFreeHostMemory(void* devPtr);

// Creates a binary Vulkan semaphore supporting Linux SYNC_FILE fd import/export.
hipError_t auroraExternalSemaphoreCreateSyncFd(auroraExternalSemaphore_t* outSem);
hipError_t auroraExternalSemaphoreDestroy(auroraExternalSemaphore_t sem);

// Temporarily imports a Linux sync_file fd (or -1 for already-signaled) into
// `sem` so the next auroraStreamWaitExternalSemaphore stalls in-kernel on that
// fence. Ownership of `syncFd` (>= 0) transfers on hipSuccess.
hipError_t auroraExternalSemaphoreImportSyncFd(auroraExternalSemaphore_t sem, int syncFd);

// Exports a newly owned Linux sync_file fd (or -1 if already signaled) from a
// semaphore previously signaled by auroraStreamSignalExternalSemaphore.
hipError_t auroraExternalSemaphoreExportSyncFd(auroraExternalSemaphore_t sem, int* outSyncFd);

// In-kernel GPU <-> foreign-engine (e.g. ANE) synchronization and queue-family
// ownership transfers. All four flush/split the current Vulkan batch cleanly
// without stalling the CPU.
hipError_t auroraStreamWaitExternalSemaphore(hipStream_t stream, auroraExternalSemaphore_t sem);
hipError_t auroraStreamSignalExternalSemaphore(hipStream_t stream, auroraExternalSemaphore_t sem);
hipError_t auroraStreamReleaseExternalBuffer(hipStream_t stream, void* devPtr);
hipError_t auroraStreamAcquireExternalBuffer(hipStream_t stream, void* devPtr);

// Runtime queue health & accepted-serial introspection. If a prior Vulkan
// submission failed or reported device loss, auroraDeviceFaultStatus returns
// hipErrorLaunchFailure and writes a short NUL-terminated diagnostic if buf!=NULL.
hipError_t auroraDeviceFaultStatus(char* msgBuf, size_t msgCap);
uint64_t auroraAcceptedQueueSerial(void);
uint64_t auroraCompletedQueueSerial(void);

#ifdef __cplusplus
}
#endif
