// SPDX-License-Identifier: MIT
#include <aurora/interop.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        const hipError_t err_ = (expr);                                                            \
        if (err_ != hipSuccess) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s returned %d (%s)\n", __FILE__, __LINE__, #expr,   \
                         static_cast<int>(err_), hipGetErrorString(err_));                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define EXPECT(cond)                                                                               \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

int main() {
    AuroraExternalInteropCaps caps{};
    CHECK(auroraGetExternalInteropCaps(&caps));
    std::printf("Aurora external interop caps:\n"
                "  hasDmaBuf=%d hasQueueFamilyForeign=%d\n"
                "  hasExternalSemaphoreFd=%d syncFileImport=%d syncFileExport=%d\n"
                "  hasExternalMemoryHost=%d minHostAlign=%zu\n"
                "  hasPageableDeviceLocalMemory=%d\n"
                "  coopMat16=%d coopMatInt8_16=%d coopMatBf16_8=%d coopMatFp16_8=%d\n",
                caps.hasDmaBuf, caps.hasQueueFamilyForeign, caps.hasExternalSemaphoreFd,
                caps.hasSyncFileImport, caps.hasSyncFileExport, caps.hasExternalMemoryHost,
                caps.minImportedHostPointerAlignment, caps.hasPageableDeviceLocalMemory,
                caps.hasCoopMat16x16x16, caps.hasCoopMatInt8_16x16x16, caps.hasCoopMatBf16_8x8x8,
                caps.hasCoopMatFp16_8x8x8);

    // Consistency checks on reported capabilities.
    if (caps.hasExternalMemoryHost)
        EXPECT(caps.minImportedHostPointerAlignment >= 1);
    if (caps.hasSyncFileImport || caps.hasSyncFileExport)
        EXPECT(caps.hasExternalSemaphoreFd);

    char faultMsg[128]{};
    CHECK(auroraDeviceFaultStatus(faultMsg, sizeof(faultMsg)));
    EXPECT(faultMsg[0] == '\0');
    EXPECT(auroraDeviceFaultStatus(nullptr, 0) == hipSuccess);

    const uint64_t accepted0 = auroraAcceptedQueueSerial();
    const uint64_t completed0 = auroraCompletedQueueSerial();
    EXPECT(completed0 <= accepted0);

    // 1. DMA-BUF export -> import (RW and read-only), zero-copy visibility, foreign barriers.
    if (caps.hasDmaBuf) {
        constexpr size_t kBytes = 16384;
        void* expPtr = nullptr;
        int dmabufFd = -1;
        CHECK(auroraExportDmaBuf(kBytes, &expPtr, &dmabufFd));
        EXPECT(expPtr != nullptr && dmabufFd >= 0);

        const int dupRoFd = ::fcntl(dmabufFd, F_DUPFD_CLOEXEC, 0);
        EXPECT(dupRoFd >= 0);
        const int dupRoFd2 = ::fcntl(dmabufFd, F_DUPFD_CLOEXEC, 0);
        EXPECT(dupRoFd2 >= 0);

        // Ownership of dmabufFd transfers to the runtime on hipSuccess.
        void* impRwPtr = nullptr;
        CHECK(auroraImportDmaBuf(dmabufFd, kBytes, 0, &impRwPtr));
        EXPECT(impRwPtr != nullptr);

        // Ownership of dupRoFd/dupRoFd2 transfers on hipSuccess; readOnly skips vkMapMemory.
        // Two consecutive unmapped RO imports must receive distinct non-colliding keys even
        // when AURORA_HIP_DISABLE_BDA=1.
        void* impRoPtr = nullptr;
        CHECK(auroraImportDmaBuf(dupRoFd, kBytes, 1, &impRoPtr));
        EXPECT(impRoPtr != nullptr);
        void* impRoPtr2 = nullptr;
        CHECK(auroraImportDmaBuf(dupRoFd2, kBytes, 1, &impRoPtr2));
        EXPECT(impRoPtr2 != nullptr);
        EXPECT(impRoPtr2 != impRoPtr);

        // Reject hipFree on external-owned pointers.
        EXPECT(hipFree(expPtr) == hipErrorInvalidDevicePointer);
        EXPECT(hipFree(impRwPtr) == hipErrorInvalidDevicePointer);
        EXPECT(hipFree(impRoPtr) == hipErrorInvalidDevicePointer);
        EXPECT(hipFree(impRoPtr2) == hipErrorInvalidDevicePointer);

        // Write pattern via exported buffer and verify zero-copy visibility via both imports.
        std::vector<uint32_t> pattern(kBytes / sizeof(uint32_t));
        for (size_t i = 0; i < pattern.size(); ++i)
            pattern[i] = static_cast<uint32_t>(0xA5000000u ^ (i * 2654435761u));
        CHECK(hipMemcpy(expPtr, pattern.data(), kBytes, hipMemcpyHostToDevice));

        if (caps.hasQueueFamilyForeign) {
            CHECK(auroraStreamReleaseExternalBuffer(nullptr, expPtr));
            CHECK(auroraStreamAcquireExternalBuffer(nullptr, impRwPtr));
            CHECK(auroraStreamAcquireExternalBuffer(nullptr, impRoPtr));
            CHECK(auroraStreamAcquireExternalBuffer(nullptr, impRoPtr2));
        }

        std::vector<uint32_t> outRw(pattern.size(), 0);
        std::vector<uint32_t> outRo(pattern.size(), 0);
        std::vector<uint32_t> outRoAsync(pattern.size(), 0);
        std::vector<uint32_t> outRo2(pattern.size(), 0);
        CHECK(hipMemcpy(outRw.data(), impRwPtr, kBytes, hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(outRo.data(), impRoPtr, kBytes, hipMemcpyDeviceToHost));
        CHECK(hipMemcpyAsync(outRoAsync.data(), impRoPtr, kBytes, hipMemcpyDeviceToHost, nullptr));
        CHECK(hipMemcpyAsync(outRo2.data(), impRoPtr2, kBytes, hipMemcpyDeviceToHost, nullptr));
        CHECK(hipDeviceSynchronize());
        EXPECT(std::memcmp(outRw.data(), pattern.data(), kBytes) == 0);
        EXPECT(std::memcmp(outRo.data(), pattern.data(), kBytes) == 0);
        EXPECT(std::memcmp(outRoAsync.data(), pattern.data(), kBytes) == 0);
        EXPECT(std::memcmp(outRo2.data(), pattern.data(), kBytes) == 0);

        // Writing or memsetting into a read-only imported dma-buf must be refused.
        EXPECT(hipMemcpy(impRoPtr, pattern.data(), kBytes, hipMemcpyHostToDevice) ==
               hipErrorNotPermitted);
        EXPECT(hipMemset3D(make_hipPitchedPtr(impRoPtr, kBytes, kBytes, 1), 0x42,
                           make_hipExtent(kBytes, 1, 1)) == hipErrorNotPermitted);

        CHECK(auroraFreeExternalBuffer(impRoPtr2));
        CHECK(auroraFreeExternalBuffer(impRoPtr));
        CHECK(auroraFreeExternalBuffer(impRwPtr));
        CHECK(auroraFreeExternalBuffer(expPtr));
        CHECK(auroraFreeExternalBuffer(nullptr));
        std::printf("  PASS dma-buf export/import (RW + 2x RO, async D2H, memset3D RO) + foreign barriers\n");
    } else {
        std::printf("  SKIP dma-buf (unsupported on this device)\n");
    }

    // 2. SYNC_FILE external semaphores: signal -> export -> import -> wait + -1 case.
    if (caps.hasSyncFileImport && caps.hasSyncFileExport) {
        auroraExternalSemaphore_t semSig = nullptr;
        auroraExternalSemaphore_t semWait = nullptr;
        CHECK(auroraExternalSemaphoreCreateSyncFd(&semSig));
        CHECK(auroraExternalSemaphoreCreateSyncFd(&semWait));
        EXPECT(semSig != nullptr && semWait != nullptr);

        // Exporting without a submitted signal must fail.
        int badFd = 0;
        EXPECT(auroraExternalSemaphoreExportSyncFd(semSig, &badFd) == hipErrorIllegalState);

        const uint64_t accBefore = auroraAcceptedQueueSerial();
        CHECK(auroraStreamSignalExternalSemaphore(nullptr, semSig));
        const uint64_t accAfter = auroraAcceptedQueueSerial();
        EXPECT(accAfter > accBefore);

        // Double-signaling an already-signaled external semaphore must be rejected.
        EXPECT(auroraStreamSignalExternalSemaphore(nullptr, semSig) == hipErrorIllegalState);

        int syncFd = -2;
        CHECK(auroraExternalSemaphoreExportSyncFd(semSig, &syncFd));
        EXPECT(syncFd >= -1);

        // Import exported sync_file fd into semWait (works immediately with zero CPU wait).
        CHECK(auroraExternalSemaphoreImportSyncFd(semWait, syncFd));
        // Signaling a semaphore with a pending imported wait must also be rejected.
        EXPECT(auroraStreamSignalExternalSemaphore(nullptr, semWait) == hipErrorIllegalState);
        CHECK(auroraStreamWaitExternalSemaphore(nullptr, semWait));
        CHECK(hipDeviceSynchronize());

        // Check serial monotonicity after sync.
        const uint64_t compAfter = auroraCompletedQueueSerial();
        EXPECT(compAfter >= completed0);
        EXPECT(compAfter == auroraAcceptedQueueSerial());

        // Test -1 (already-signaled) fd import & wait case + immediate query / host func / cross-stream sync.
        hipStream_t s1 = nullptr;
        hipStream_t s2 = nullptr;
        CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
        CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));

        // 2a. hipStreamQuery immediately after auroraStreamWaitExternalSemaphore flushes & observes wait.
        CHECK(auroraExternalSemaphoreImportSyncFd(semWait, -1));
        CHECK(auroraStreamWaitExternalSemaphore(s1, semWait));
        hipError_t qrc = hipStreamQuery(s1);
        EXPECT(qrc == hipSuccess || qrc == hipErrorNotReady);
        CHECK(hipStreamSynchronize(s1));
        EXPECT(auroraCompletedQueueSerial() == auroraAcceptedQueueSerial());

        // 2b. hipLaunchHostFunc immediately after auroraStreamWaitExternalSemaphore completes after wait.
        bool hostRan = false;
        CHECK(auroraExternalSemaphoreImportSyncFd(semWait, -1));
        CHECK(auroraStreamWaitExternalSemaphore(s1, semWait));
        CHECK(hipLaunchHostFunc(
            s1, [](void* p) { *static_cast<bool*>(p) = true; }, &hostRan));
        CHECK(hipStreamSynchronize(s1));
        EXPECT(hostRan);
        EXPECT(auroraCompletedQueueSerial() == auroraAcceptedQueueSerial());

        // 2c. Multi-stream sync: wait on s1, work on s2, synchronize s2 (must flush pending wait!).
        void* tmpDev = nullptr;
        CHECK(hipMalloc(&tmpDev, 64));
        CHECK(auroraExternalSemaphoreImportSyncFd(semWait, -1));
        CHECK(auroraStreamWaitExternalSemaphore(s1, semWait));
        CHECK(hipMemsetAsync(tmpDev, 0x5A, 64, s2));
        CHECK(hipStreamSynchronize(s2));
        CHECK(hipStreamSynchronize(s1));
        EXPECT(auroraCompletedQueueSerial() == auroraAcceptedQueueSerial());
        CHECK(hipFree(tmpDev));

        CHECK(hipStreamDestroy(s2));
        CHECK(hipStreamDestroy(s1));

        // Reuse semSig after sync: signal -> export -> close or import -1.
        CHECK(auroraExternalSemaphoreImportSyncFd(semSig, -1));
        CHECK(auroraStreamWaitExternalSemaphore(nullptr, semSig));
        CHECK(hipDeviceSynchronize());

        CHECK(auroraExternalSemaphoreDestroy(semWait));
        CHECK(auroraExternalSemaphoreDestroy(semSig));
        CHECK(auroraExternalSemaphoreDestroy(nullptr));
        std::printf("  PASS sync_file signal/export/import/wait (+ double-signal, query, host func, multi-stream)\n");
    } else {
        std::printf("  SKIP sync_file semaphores (unsupported on this device)\n");
    }

    // 3. VK_EXT_external_memory_host: mmap read-only buffer -> DeviceToHost bit match.
    if (caps.hasExternalMemoryHost) {
        const long sysPage = ::sysconf(_SC_PAGESIZE);
        const size_t align = std::max<size_t>(sysPage > 0 ? static_cast<size_t>(sysPage) : 4096u,
                                              caps.minImportedHostPointerAlignment);
        const size_t bytes = align * 4;
        void* mapped = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        EXPECT(mapped != MAP_FAILED);

        auto* words = static_cast<uint32_t*>(mapped);
        const size_t count = bytes / sizeof(uint32_t);
        for (size_t i = 0; i < count; ++i)
            words[i] = static_cast<uint32_t>(0x5A3C0000u + i * 31u);

        // Unaligned pointer must be rejected cleanly.
        void* badPtr = nullptr;
        EXPECT(auroraImportHostMemory(static_cast<char*>(mapped) + 16, bytes - 16, 1, &badPtr) ==
               hipErrorInvalidValue);

        void* devPtr = nullptr;
        CHECK(auroraImportHostMemory(mapped, bytes, 1, &devPtr));
        EXPECT(devPtr != nullptr);

        // Writing to a read-only host import must be rejected.
        std::vector<uint32_t> tmp(count, 0);
        EXPECT(hipMemcpy(devPtr, tmp.data(), bytes, hipMemcpyHostToDevice) == hipErrorNotPermitted);

        // Read back via hipMemcpy DeviceToHost and verify exact bit match.
        CHECK(hipMemcpy(tmp.data(), devPtr, bytes, hipMemcpyDeviceToHost));
        EXPECT(std::memcmp(tmp.data(), mapped, bytes) == 0);

        CHECK(auroraFreeHostMemory(devPtr));
        CHECK(auroraFreeHostMemory(nullptr));
        ::munmap(mapped, bytes);
        std::printf("  PASS external_memory_host mmap RO import + D2H verify\n");
    } else {
        std::printf("  SKIP external_memory_host (unsupported on this device)\n");
    }

    // 4. Final fault & serial monotonicity check.
    const uint64_t acceptedEnd = auroraAcceptedQueueSerial();
    const uint64_t completedEnd = auroraCompletedQueueSerial();
    EXPECT(acceptedEnd >= accepted0);
    EXPECT(completedEnd >= completed0);
    EXPECT(completedEnd <= acceptedEnd);
    CHECK(auroraDeviceFaultStatus(faultMsg, sizeof(faultMsg)));
    EXPECT(faultMsg[0] == '\0');

    std::printf("PASS tests/interop (accepted=%llu completed=%llu)\n",
                static_cast<unsigned long long>(acceptedEnd),
                static_cast<unsigned long long>(completedEnd));
    return 0;
}
