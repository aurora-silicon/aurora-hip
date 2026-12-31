// SPDX-License-Identifier: MIT
// ANE runtime transport implementation: device probe caching, DMA-BUF +
// SYNC_FILE 12-slot semaphore ring with foreign-queue ownership transfers,
// multi-output FP16 surface support, shared external surface validation, and
// synchronous mmap fallback.
#include "runtime_program.hpp"

#include "calibration.hpp"
#include "split_dispatch.hpp"
#include "weights.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>

namespace aurora::ane {

namespace {

std::atomic<uint64_t> gNextProgramId{1};

bool isSupportedChip(uint32_t chipFamily) {
    return chipFamily == kChipH16 || chipFamily == kChipH17;
}

std::string lowerEnvValue(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw) {
        return {};
    }
    std::string s(raw);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

struct CachedAneProbe {
    std::mutex mu;
    bool probed = false;
    bool found = false;
    DeviceInfoRecord dev{};
};

CachedAneProbe& aneProbeCache() {
    static auto* cache = new CachedAneProbe();
    return *cache;
}

bool collectIoSurfaces(const std::vector<SurfaceDescRecord>& descs,
                       size_t expectedOutputs,
                       SurfaceDescRecord& inDesc,
                       std::vector<SurfaceDescRecord>& outDescs) {
    outDescs.clear();
    bool foundIn = false;
    for (const auto& desc : descs) {
        if (desc.direction == LILY_ANE_SURFACE_DIR_INPUT && !foundIn) {
            inDesc = desc;
            foundIn = true;
        } else if (desc.direction == LILY_ANE_SURFACE_DIR_OUTPUT) {
            outDescs.push_back(desc);
        }
    }
    std::sort(outDescs.begin(), outDescs.end(),
              [](const SurfaceDescRecord& a, const SurfaceDescRecord& b) {
                  return a.index < b.index;
              });

    if (!foundIn && !descs.empty()) {
        inDesc = descs[0];
        foundIn = true;
    }
    if (outDescs.empty() && descs.size() >= 1u + expectedOutputs) {
        for (const auto& desc : descs) {
            if (desc.index == inDesc.index) {
                continue;
            }
            outDescs.push_back(desc);
            if (outDescs.size() == expectedOutputs) {
                break;
            }
        }
        std::sort(outDescs.begin(), outDescs.end(),
                  [](const SurfaceDescRecord& a, const SurfaceDescRecord& b) {
                      return a.index < b.index;
                  });
    }
    return foundIn && outDescs.size() == expectedOutputs;
}

} // namespace

bool envFlagTrue(const char* name) {
    const std::string s = lowerEnvValue(name);
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

bool envFlagDefaultOn(const char* name) {
    const std::string s = lowerEnvValue(name);
    if (s.empty()) {
        return true;
    }
    return !(s == "0" || s == "false" || s == "off" || s == "no");
}

bool getCachedAneDevice(DeviceInfoRecord& out) {
    auto& cache = aneProbeCache();
    std::lock_guard<std::mutex> lock(cache.mu);
    if (!cache.probed) {
        cache.probed = true;
        if constexpr (kCompiledWithLilyAne) {
            std::vector<DeviceInfoRecord> devs;
            if (probeLilyDevices(devs) == hipSuccess) {
                for (const auto& d : devs) {
                    if (d.abi_version == 3u && d.supports_h16_in_place != 0 &&
                        isSupportedChip(d.chip_family)) {
                        cache.dev = d;
                        cache.found = true;
                        break;
                    }
                }
            }
        }
    }
    if (cache.found) {
        out = cache.dev;
    }
    return cache.found;
}

bool queryDmaBufSyncUsable(const DeviceInfoRecord& dev) {
    if (envFlagTrue("AURORA_ANE_NO_DMABUF") || dev.supports_h16_dmabuf_sync == 0) {
        return false;
    }
    AuroraExternalInteropCaps caps{};
    if (auroraGetExternalInteropCaps(&caps) != hipSuccess) {
        return false;
    }
    return caps.hasDmaBuf && caps.hasQueueFamilyForeign &&
           caps.hasSyncFileImport && caps.hasSyncFileExport;
}

hipError_t rejectIfCapturing(hipStream_t stream) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (auto rc = hipStreamIsCapturing(stream, &capture)) {
        return rc;
    }
    if (capture != hipStreamCaptureStatusNone) {
        return hipErrorNotSupported;
    }
    return hipSuccess;
}

hipError_t AneRuntimeProgram::create(const AuroraAneDeviceInfo& info,
                                     const CompiledHwx& hwx,
                                     size_t chunkM,
                                     size_t inChannels,
                                     const std::vector<size_t>& outChannelsVec,
                                     const ExternalSurfaceRef* sharedInput,
                                     const std::vector<ExternalSurfaceRef>& sharedOutputs,
                                     std::unique_ptr<AneRuntimeProgram>& out) {
    size_t hwxLen = 0;
    const uint8_t* hwxData = hwx.data(&hwxLen);
    if (!hwxData || hwxLen == 0 || chunkM == 0 || inChannels == 0 ||
        outChannelsVec.empty() || outChannelsVec.size() > kMaxMultiOutputs) {
        return hipErrorInvalidValue;
    }
    for (size_t c : outChannelsVec) {
        if (c == 0) {
            return hipErrorInvalidValue;
        }
    }
    if (!sharedOutputs.empty() && sharedOutputs.size() != outChannelsVec.size()) {
        return hipErrorInvalidValue;
    }

    bool hasAnyShared = (sharedInput && sharedInput->fd >= 0);
    for (const auto& ref : sharedOutputs) {
        if (ref.fd >= 0) {
            hasAnyShared = true;
            break;
        }
    }

    std::vector<int32_t> extFds;
    if (hasAnyShared) {
        if (info.supportsExternalSurfaces == 0) {
            return hipErrorNotSupported;
        }
        std::vector<SurfaceDescRecord> hwxDescs;
        if (auto rc = hwx.surfaceDescs(hwxDescs)) {
            return rc;
        }
        SurfaceDescRecord hwxInDesc{};
        std::vector<SurfaceDescRecord> hwxOutDescs;
        if (!collectIoSurfaces(hwxDescs, outChannelsVec.size(), hwxInDesc, hwxOutDescs)) {
            return hipErrorInvalidValue;
        }
        extFds.assign(hwxDescs.size(), -1);
        auto assignExtFd = [&](uint32_t idx, int32_t fd, size_t sizeBytes,
                               size_t requiredBytes) -> hipError_t {
            if (idx >= extFds.size() || sizeBytes < requiredBytes || extFds[idx] >= 0) {
                return hipErrorInvalidValue;
            }
            for (int32_t existing : extFds) {
                if (existing == fd) {
                    return hipErrorInvalidValue;
                }
            }
            extFds[idx] = fd;
            return hipSuccess;
        };
        if (sharedInput && sharedInput->fd >= 0) {
            if (auto rc = assignExtFd(hwxInDesc.index, sharedInput->fd,
                                      sharedInput->sizeBytes,
                                      static_cast<size_t>(hwxInDesc.size_bytes))) {
                return rc;
            }
        }
        for (size_t i = 0; i < sharedOutputs.size(); ++i) {
            if (sharedOutputs[i].fd >= 0) {
                if (auto rc = assignExtFd(hwxOutDescs[i].index, sharedOutputs[i].fd,
                                          sharedOutputs[i].sizeBytes,
                                          static_cast<size_t>(hwxOutDescs[i].size_bytes))) {
                    return rc;
                }
            }
        }
    }

    auto rt = std::make_unique<AneRuntimeProgram>();
    rt->id_ = gNextProgramId.fetch_add(1u, std::memory_order_relaxed);
    rt->chunkM_ = chunkM;
    rt->inChannels_ = inChannels;
    rt->outChannels_ = outChannelsVec;
    rt->inStrideBytes_ = hwx.inputStrideBytes();
    const size_t fallbackOutStride = hwx.outputStrideBytes() > 0
                                         ? hwx.outputStrideBytes()
                                         : auroraAneSurfaceRowStrideBytes(chunkM);
    rt->outStrideBytes_.assign(outChannelsVec.size(), fallbackOutStride);
    rt->chipFamily_ = info.chipFamily;
    if (rt->inStrideBytes_ == 0) {
        rt->inStrideBytes_ = auroraAneSurfaceRowStrideBytes(chunkM);
    }
    rt->inForeign_ = (sharedInput && sharedInput->fd >= 0 && sharedInput->foreignState)
                         ? sharedInput->foreignState
                         : std::make_shared<SharedForeignState>();
    rt->outForeign_.resize(outChannelsVec.size());
    for (size_t i = 0; i < outChannelsVec.size(); ++i) {
        if (i < sharedOutputs.size() && sharedOutputs[i].fd >= 0 &&
            sharedOutputs[i].foreignState) {
            rt->outForeign_[i] = sharedOutputs[i].foreignState;
        } else {
            rt->outForeign_[i] = std::make_shared<SharedForeignState>();
        }
    }

    const int32_t* fdsPtr = extFds.empty() ? nullptr : extFds.data();
    if (auto rc = AneProgram::load(info.devicePath, hwxData, hwxLen,
                                   fdsPtr, extFds.size(), rt->prog_)) {
        return rc;
    }

    // Discover input and output surface descriptors from the loaded program.
    const size_t scount = rt->prog_.surfaceCount();
    std::vector<SurfaceDescRecord> progDescs;
    progDescs.reserve(scount);
    for (size_t i = 0; i < scount; ++i) {
        SurfaceDescRecord desc{};
        if (rt->prog_.surfaceDesc(i, desc) == hipSuccess) {
            progDescs.push_back(desc);
        }
    }

    SurfaceDescRecord inDesc{};
    std::vector<SurfaceDescRecord> outDescs;
    if (!collectIoSurfaces(progDescs, outChannelsVec.size(), inDesc, outDescs)) {
        return hipErrorInvalidValue;
    }
    if (inDesc.row_stride_bytes > 0) {
        rt->inStrideBytes_ = inDesc.row_stride_bytes;
    }
    for (size_t i = 0; i < outDescs.size(); ++i) {
        if (outDescs[i].row_stride_bytes > 0) {
            rt->outStrideBytes_[i] = outDescs[i].row_stride_bytes;
        }
    }

    const bool wantDmaBuf = info.supportsDmaBufSync != 0 && !envFlagTrue("AURORA_ANE_NO_DMABUF");
    if (wantDmaBuf) {
        if (rt->initDmaBuf(inDesc, outDescs) == hipSuccess) {
            rt->useDmaBuf_ = true;
            out = std::move(rt);
            return hipSuccess;
        }
        rt->releaseDmaBufResources();
    }

    if (auto rc = rt->initMmap(inDesc, outDescs)) {
        return rc;
    }
    rt->useDmaBuf_ = false;
    out = std::move(rt);
    return hipSuccess;
}

hipError_t AneRuntimeProgram::kick(const void* xDev, hipDataType dtype, size_t m,
                                   hipStream_t stream) {
    if (faulted_) {
        return hipErrorLaunchFailure;
    }
    if (hasPendingKick_) {
        return hipErrorInvalidValue;
    }
    if (!xDev || !isValidDtype(dtype) || m == 0 || m > chunkM_) {
        return hipErrorInvalidValue;
    }
    if (auto rc = rejectIfCapturing(stream)) {
        return rc;
    }
    if (useDmaBuf_) {
        return kickDmaBuf(xDev, dtype, m, stream);
    }
    return kickMmap(xDev, dtype, m, stream);
}

hipError_t AneRuntimeProgram::finish(void* yDev, hipDataType dtype, size_t m, int accumulate,
                                     hipStream_t stream) {
    if (outChannels_.size() != 1u) {
        return hipErrorInvalidValue;
    }
    return finishMulti(&yDev, dtype, m, accumulate, stream);
}

hipError_t AneRuntimeProgram::finishMulti(void* const* yDevs, hipDataType dtype, size_t m,
                                          int accumulate, hipStream_t stream) {
    if (faulted_) {
        hasPendingKick_ = false;
        return hipErrorLaunchFailure;
    }
    if (!hasPendingKick_ || m != activeM_) {
        return hipErrorInvalidValue;
    }
    if (!yDevs || !isValidDtype(dtype)) {
        return hipErrorInvalidValue;
    }
    for (size_t i = 0; i < outChannels_.size(); ++i) {
        if (!yDevs[i]) {
            return hipErrorInvalidValue;
        }
    }
    if (auto rc = rejectIfCapturing(stream)) {
        return rc;
    }
    const hipError_t rc = useDmaBuf_
                              ? finishDmaBuf(yDevs, dtype, m, accumulate, stream)
                              : finishMmap(yDevs, dtype, m, accumulate, stream);
    hasPendingKick_ = false;
    return rc;
}

hipError_t AneRuntimeProgram::abortPending() {
    if (!hasPendingKick_) {
        return hipSuccess;
    }
    hasPendingKick_ = false;
    activeM_ = 0;
    if (!useDmaBuf_) {
        // Mmap kick already executed synchronously via execInPlace().
        return hipSuccess;
    }
    SemSlot& slot = semRing_[activeSlot_];
    if (slot.inFlightFence.valid()) {
        hipError_t waitRc = hipSuccess;
        if (!aneFaulted_) {
            waitRc = syncFileWait(slot.inFlightFence.get(), kSyncWaitTimeoutMs);
        }
        slot.inFlightFence.reset();
        if (waitRc != hipSuccess) {
            aneFaulted_ = true;
            faulted_ = true;
            return waitRc;
        }
    }
    return faulted_ ? hipErrorLaunchFailure : hipSuccess;
}

hipError_t AneRuntimeProgram::initDmaBuf(const SurfaceDescRecord& inDesc,
                                         const std::vector<SurfaceDescRecord>& outDescs) {
    OwnedFd inFd;
    if (auto rc = prog_.exportDmaBuf(inDesc.index,
                                     LILY_ANE_DMABUF_RDWR | LILY_ANE_DMABUF_CLOEXEC, inFd)) {
        return rc;
    }
    void* inPtr = nullptr;
    if (auto rc = auroraImportDmaBuf(inFd.get(), static_cast<size_t>(inDesc.size_bytes),
                                     /*readOnly=*/0, &inPtr)) {
        return rc;
    }
    (void)inFd.release(); // Ownership transferred to aurora-hip runtime.
    inDevPtr_ = inPtr;

    outDevPtrs_.assign(outDescs.size(), nullptr);
    for (size_t i = 0; i < outDescs.size(); ++i) {
        OwnedFd outFd;
        if (auto rc = prog_.exportDmaBuf(outDescs[i].index,
                                         LILY_ANE_DMABUF_RDONLY | LILY_ANE_DMABUF_CLOEXEC,
                                         outFd)) {
            return rc;
        }
        void* outPtr = nullptr;
        if (auto rc = auroraImportDmaBuf(outFd.get(), static_cast<size_t>(outDescs[i].size_bytes),
                                         /*readOnly=*/1, &outPtr)) {
            return rc;
        }
        (void)outFd.release(); // Ownership transferred to aurora-hip runtime.
        outDevPtrs_[i] = outPtr;
    }

    for (auto& slot : semRing_) {
        if (auto rc = auroraExternalSemaphoreCreateSyncFd(&slot.gpuToAne)) {
            return rc;
        }
        if (auto rc = auroraExternalSemaphoreCreateSyncFd(&slot.aneToGpu)) {
            return rc;
        }
        if (auto rc = hipEventCreateWithFlags(&slot.gpuFinishEvent, hipEventDisableTiming)) {
            return rc;
        }
        slot.gpuFinishPending = false;
    }
    return hipSuccess;
}

hipError_t AneRuntimeProgram::initMmap(const SurfaceDescRecord& inDesc,
                                       const std::vector<SurfaceDescRecord>& outDescs) {
    if (auto rc = prog_.mmapSurface(inDesc.index, inMapPtr_, inMapLen_)) {
        return rc;
    }
    const size_t minIn = (inChannels_ - 1u) * inStrideBytes_ + chunkM_ * 2u;
    if (!inMapPtr_ || inMapLen_ < minIn) {
        return hipErrorInvalidValue;
    }

    outMapPtrs_.assign(outDescs.size(), nullptr);
    outMapLens_.assign(outDescs.size(), 0);
    for (size_t i = 0; i < outDescs.size(); ++i) {
        if (auto rc = prog_.mmapSurface(outDescs[i].index, outMapPtrs_[i], outMapLens_[i])) {
            return rc;
        }
        const size_t minOut = (outChannels_[i] - 1u) * outStrideBytes_[i] + chunkM_ * 2u;
        if (!outMapPtrs_[i] || outMapLens_[i] < minOut) {
            return hipErrorInvalidValue;
        }
    }
    return hipSuccess;
}

hipError_t AneRuntimeProgram::kickDmaBuf(const void* xDev, hipDataType dtype, size_t m,
                                         hipStream_t stream) {
    const size_t slotIdx = nextSlot_ % kSemRingSlots;
    nextSlot_ = (nextSlot_ + 1u) % kSemRingSlots;
    SemSlot& slot = semRing_[slotIdx];

    // Wait for the prior GPU batch holding slot.aneToGpu / slot.gpuToAne
    // in Batch::semLifetimes to retire before reusing this ring slot.
    if (slot.gpuFinishPending) {
        const hipError_t evRc = hipEventSynchronize(slot.gpuFinishEvent);
        slot.gpuFinishPending = false;
        if (evRc != hipSuccess) {
            faulted_ = true;
            return evRc;
        }
    }

    // Drain any prior ANE execution occupying this semaphore ring slot.
    if (slot.inFlightFence.valid()) {
        const hipError_t waitRc = syncFileWait(slot.inFlightFence.get(), kSyncWaitTimeoutMs);
        slot.inFlightFence.reset();
        if (waitRc != hipSuccess) {
            aneFaulted_ = true;
            faulted_ = true;
            return waitRc;
        }
    }

    if (inForeign_->inForeign.load(std::memory_order_acquire)) {
        if (auto rc = auroraStreamAcquireExternalBuffer(stream, inDevPtr_)) {
            faulted_ = true;
            return rc;
        }
        inForeign_->inForeign.store(false, std::memory_order_release);
    }
    if (auto rc = auroraAnePackSurface(xDev, inDevPtr_, dtype, m, inChannels_,
                                       inStrideBytes_, stream)) {
        faulted_ = true;
        return rc;
    }
    if (auto rc = auroraStreamReleaseExternalBuffer(stream, inDevPtr_)) {
        faulted_ = true;
        return rc;
    }
    inForeign_->inForeign.store(true, std::memory_order_release);

    for (size_t i = 0; i < outDevPtrs_.size(); ++i) {
        if (!outForeign_[i]->inForeign.load(std::memory_order_acquire)) {
            if (auto rc = auroraStreamReleaseExternalBuffer(stream, outDevPtrs_[i])) {
                faulted_ = true;
                return rc;
            }
            outForeign_[i]->inForeign.store(true, std::memory_order_release);
        }
    }

    if (auto rc = auroraStreamSignalExternalSemaphore(stream, slot.gpuToAne)) {
        faulted_ = true;
        return rc;
    }

    int rawInFd = -1;
    if (auto rc = auroraExternalSemaphoreExportSyncFd(slot.gpuToAne, &rawInFd)) {
        faulted_ = true;
        return rc;
    }
    OwnedFd inFence(rawInFd);

    OwnedFd outFence;
    if (auto rc = prog_.execSync(inFence.get(), /*wantOutFence=*/true, outFence)) {
        aneFaulted_ = true;
        faulted_ = true;
        return rc;
    }
    // Transfer ownership into slot.inFlightFence immediately after execSync
    // succeeds so teardown drains ANE work even if sync-fd import fails.
    slot.inFlightFence = std::move(outFence);

    // outFence may be -1 if the kernel reports the work is already signaled;
    // auroraExternalSemaphoreImportSyncFd accepts -1 for already-signaled.
    if (slot.inFlightFence.valid()) {
        const int dupRaw = ::fcntl(slot.inFlightFence.get(), F_DUPFD_CLOEXEC, 0);
        if (dupRaw < 0) {
            faulted_ = true;
            return hipErrorLaunchFailure;
        }
        OwnedFd importFence(dupRaw);
        if (auto rc = auroraExternalSemaphoreImportSyncFd(slot.aneToGpu, importFence.get())) {
            faulted_ = true;
            return rc;
        }
        (void)importFence.release(); // Ownership transferred to aurora-hip runtime.
    } else {
        if (auto rc = auroraExternalSemaphoreImportSyncFd(slot.aneToGpu, -1)) {
            faulted_ = true;
            return rc;
        }
    }

    activeSlot_ = slotIdx;
    activeM_ = m;
    hasPendingKick_ = true;
    return hipSuccess;
}

hipError_t AneRuntimeProgram::finishDmaBuf(void* const* yDevs, hipDataType dtype, size_t m,
                                           int accumulate, hipStream_t stream) {
    SemSlot& slot = semRing_[activeSlot_];
    if (auto rc = auroraStreamWaitExternalSemaphore(stream, slot.aneToGpu)) {
        faulted_ = true;
        return rc;
    }
    if (inForeign_->inForeign.load(std::memory_order_acquire)) {
        if (auto rc = auroraStreamAcquireExternalBuffer(stream, inDevPtr_)) {
            faulted_ = true;
            return rc;
        }
        inForeign_->inForeign.store(false, std::memory_order_release);
    }
    for (size_t i = 0; i < outDevPtrs_.size(); ++i) {
        if (outForeign_[i]->inForeign.load(std::memory_order_acquire)) {
            if (auto rc = auroraStreamAcquireExternalBuffer(stream, outDevPtrs_[i])) {
                faulted_ = true;
                return rc;
            }
            outForeign_[i]->inForeign.store(false, std::memory_order_release);
        }
    }
    for (size_t i = 0; i < outDevPtrs_.size(); ++i) {
        if (auto rc = auroraAneUnpackSurface(outDevPtrs_[i], yDevs[i], dtype, m, outChannels_[i],
                                             outStrideBytes_[i], accumulate, stream)) {
            faulted_ = true;
            return rc;
        }
    }
    if (auto rc = hipEventRecord(slot.gpuFinishEvent, stream)) {
        faulted_ = true;
        return rc;
    }
    slot.gpuFinishPending = true;
    return hipSuccess;
}

hipError_t AneRuntimeProgram::kickMmap(const void* xDev, hipDataType dtype, size_t m,
                                       hipStream_t stream) {
    if (auto rc = rejectIfCapturing(stream)) {
        return rc;
    }
    const size_t elemCount = m * inChannels_;
    const size_t bytes = elemCount * dtypeBytes(dtype);
    hostRawScratch_.resize(bytes);
    if (auto rc = hipMemcpyAsync(hostRawScratch_.data(), xDev, bytes,
                                 hipMemcpyDeviceToHost, stream)) {
        return rc;
    }
    if (auto rc = hipStreamSynchronize(stream)) {
        return rc;
    }
    hostF16Scratch_ = convertHostToF16(hostRawScratch_.data(), elemCount, dtype);
    packSurfaceFromHostF16(hostF16Scratch_.data(), m, inChannels_, inStrideBytes_,
                           static_cast<uint8_t*>(inMapPtr_));
    if (auto rc = prog_.execInPlace()) {
        aneFaulted_ = true;
        faulted_ = true;
        return rc;
    }
    activeM_ = m;
    hasPendingKick_ = true;
    return hipSuccess;
}

hipError_t AneRuntimeProgram::finishMmap(void* const* yDevs, hipDataType dtype, size_t m,
                                         int accumulate, hipStream_t stream) {
    if (auto rc = rejectIfCapturing(stream)) {
        return rc;
    }
    for (size_t i = 0; i < outMapPtrs_.size(); ++i) {
        const size_t outC = outChannels_[i];
        const size_t elemCount = m * outC;
        const size_t bytes = elemCount * dtypeBytes(dtype);
        hostF16Scratch_.resize(elemCount);
        unpackSurfaceToHostF16(static_cast<const uint8_t*>(outMapPtrs_[i]), m, outC,
                               outStrideBytes_[i], hostF16Scratch_.data());

        hostRawScratch_.resize(bytes);
        if (accumulate != 0) {
            if (auto rc = hipMemcpyAsync(hostRawScratch_.data(), yDevs[i], bytes,
                                         hipMemcpyDeviceToHost, stream)) {
                return rc;
            }
            if (auto rc = hipStreamSynchronize(stream)) {
                return rc;
            }
            const std::vector<float> prev =
                convertHostToFloat(hostRawScratch_.data(), elemCount, dtype);
            if (dtype == HIP_R_32F) {
                auto* dst = reinterpret_cast<float*>(hostRawScratch_.data());
                for (size_t j = 0; j < elemCount; ++j) {
                    dst[j] = prev[j] + f16BitsToFloat(hostF16Scratch_[j]);
                }
            } else if (dtype == HIP_R_16F) {
                auto* dst = reinterpret_cast<uint16_t*>(hostRawScratch_.data());
                for (size_t j = 0; j < elemCount; ++j) {
                    dst[j] = floatToF16Bits(prev[j] + f16BitsToFloat(hostF16Scratch_[j]));
                }
            } else {
                auto* dst = reinterpret_cast<uint16_t*>(hostRawScratch_.data());
                for (size_t j = 0; j < elemCount; ++j) {
                    dst[j] = floatToBf16Bits(prev[j] + f16BitsToFloat(hostF16Scratch_[j]));
                }
            }
        } else {
            if (dtype == HIP_R_16F) {
                std::memcpy(hostRawScratch_.data(), hostF16Scratch_.data(), bytes);
            } else if (dtype == HIP_R_32F) {
                auto* dst = reinterpret_cast<float*>(hostRawScratch_.data());
                for (size_t j = 0; j < elemCount; ++j) {
                    dst[j] = f16BitsToFloat(hostF16Scratch_[j]);
                }
            } else {
                auto* dst = reinterpret_cast<uint16_t*>(hostRawScratch_.data());
                for (size_t j = 0; j < elemCount; ++j) {
                    dst[j] = floatToBf16Bits(f16BitsToFloat(hostF16Scratch_[j]));
                }
            }
        }
        if (auto rc = hipMemcpyAsync(yDevs[i], hostRawScratch_.data(), bytes,
                                     hipMemcpyHostToDevice, stream)) {
            return rc;
        }
        if (auto rc = hipStreamSynchronize(stream)) {
            return rc;
        }
    }
    return hipSuccess;
}

void AneRuntimeProgram::releaseDmaBufResources() {
    if (!aneFaulted_) {
        for (auto& slot : semRing_) {
            if (slot.inFlightFence.valid()) {
                (void)syncFileWait(slot.inFlightFence.get(), kSyncWaitTimeoutMs);
                slot.inFlightFence.reset();
            }
        }
    } else {
        for (auto& slot : semRing_) {
            slot.inFlightFence.reset();
        }
    }
    for (auto& slot : semRing_) {
        if (slot.gpuFinishEvent) {
            (void)hipEventDestroy(slot.gpuFinishEvent);
            slot.gpuFinishEvent = nullptr;
        }
        slot.gpuFinishPending = false;
        if (slot.gpuToAne) {
            (void)auroraExternalSemaphoreDestroy(slot.gpuToAne);
            slot.gpuToAne = nullptr;
        }
        if (slot.aneToGpu) {
            (void)auroraExternalSemaphoreDestroy(slot.aneToGpu);
            slot.aneToGpu = nullptr;
        }
    }
    if (inDevPtr_) {
        (void)auroraFreeExternalBuffer(inDevPtr_);
        inDevPtr_ = nullptr;
    }
    for (void*& outPtr : outDevPtrs_) {
        if (outPtr) {
            (void)auroraFreeExternalBuffer(outPtr);
            outPtr = nullptr;
        }
    }
    outDevPtrs_.clear();
}

void AneRuntimeProgram::destroy() {
    if (id_ != 0) {
        invalidateCalibrationForProgram(id_);
    }
    releaseDmaBufResources();
    // Destroy program after releasing imported GPU dma-buf handles & fences.
    prog_.reset();
}

} // namespace aurora::ane
