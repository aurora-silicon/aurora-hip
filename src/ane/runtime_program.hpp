// SPDX-License-Identifier: MIT
#pragma once

#include "backend_lily.hpp"

#include <array>
#include <atomic>
#include <aurora/ane.h>
#include <aurora/interop.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace aurora::ane {

inline constexpr size_t kSemRingSlots = 12;
inline constexpr int kSyncWaitTimeoutMs = 30000;
inline constexpr size_t kMaxMultiOutputs = 15;

struct SharedForeignState {
    std::atomic<bool> inForeign{false};
};

struct ExternalSurfaceRef {
    int32_t fd = -1;
    size_t sizeBytes = 0;
    std::shared_ptr<SharedForeignState> foreignState;
};

bool envFlagTrue(const char* name);
bool envFlagDefaultOn(const char* name);
bool getCachedAneDevice(DeviceInfoRecord& out);
bool queryDmaBufSyncUsable(const DeviceInfoRecord& dev);
hipError_t rejectIfCapturing(hipStream_t stream);

// Shared ANE runtime transport for linear projections, multi-output FP16
// projections, fused subgraphs, and frozen-base LoRA/QLoRA projections.
// Supports 1 input surface + 1..15 output surfaces over zero-copy DMA-BUF +
// SYNC_FILE (with a 12-slot external semaphore ring) or synchronous mmap.
class AneRuntimeProgram {
public:
    AneRuntimeProgram() = default;
    ~AneRuntimeProgram() { destroy(); }

    AneRuntimeProgram(const AneRuntimeProgram&) = delete;
    AneRuntimeProgram& operator=(const AneRuntimeProgram&) = delete;

    static hipError_t create(const AuroraAneDeviceInfo& info,
                             const CompiledHwx& hwx,
                             size_t chunkM,
                             size_t inChannels,
                             const std::vector<size_t>& outChannelsVec,
                             const ExternalSurfaceRef* sharedInput,
                             const std::vector<ExternalSurfaceRef>& sharedOutputs,
                             std::unique_ptr<AneRuntimeProgram>& out);

    static hipError_t create(const AuroraAneDeviceInfo& info,
                             const CompiledHwx& hwx,
                             size_t chunkM,
                             size_t inChannels,
                             size_t outChannels,
                             std::unique_ptr<AneRuntimeProgram>& out) {
        return create(info, hwx, chunkM, inChannels, std::vector<size_t>{outChannels},
                      nullptr, {}, out);
    }

    uint64_t id() const { return id_; }
    size_t chunkM() const { return chunkM_; }
    size_t inChannels() const { return inChannels_; }
    size_t outChannels() const { return outChannels_.empty() ? 0u : outChannels_[0]; }
    size_t outChannelsAt(size_t i) const { return outChannels_[i]; }
    size_t outputCount() const { return outChannels_.size(); }
    size_t residentBytes() const { return prog_.residentBytes(); }
    bool usesDmaBuf() const { return useDmaBuf_; }
    bool isFaulted() const { return faulted_; }
    uint32_t chipFamily() const { return chipFamily_; }

    hipError_t kick(const void* xDev, hipDataType dtype, size_t m, hipStream_t stream);
    hipError_t finish(void* yDev, hipDataType dtype, size_t m, int accumulate, hipStream_t stream);
    hipError_t finishMulti(void* const* yDevs, hipDataType dtype, size_t m, int accumulate,
                           hipStream_t stream);
    hipError_t abortPending();

private:
    struct SemSlot {
        auroraExternalSemaphore_t gpuToAne = nullptr;
        auroraExternalSemaphore_t aneToGpu = nullptr;
        hipEvent_t gpuFinishEvent = nullptr;
        bool gpuFinishPending = false;
        OwnedFd inFlightFence;
    };

    hipError_t initDmaBuf(const SurfaceDescRecord& inDesc,
                          const std::vector<SurfaceDescRecord>& outDescs);
    hipError_t initMmap(const SurfaceDescRecord& inDesc,
                        const std::vector<SurfaceDescRecord>& outDescs);
    hipError_t kickDmaBuf(const void* xDev, hipDataType dtype, size_t m, hipStream_t stream);
    hipError_t finishDmaBuf(void* const* yDevs, hipDataType dtype, size_t m, int accumulate,
                            hipStream_t stream);
    hipError_t kickMmap(const void* xDev, hipDataType dtype, size_t m, hipStream_t stream);
    hipError_t finishMmap(void* const* yDevs, hipDataType dtype, size_t m, int accumulate,
                          hipStream_t stream);
    void releaseDmaBufResources();
    void destroy();

    uint64_t id_ = 0;
    AneProgram prog_;
    size_t chunkM_ = 0;
    size_t inChannels_ = 0;
    std::vector<size_t> outChannels_;
    size_t inStrideBytes_ = 0;
    std::vector<size_t> outStrideBytes_;
    uint32_t chipFamily_ = 0;

    bool useDmaBuf_ = false;
    bool faulted_ = false;
    bool aneFaulted_ = false;
    bool hasPendingKick_ = false;
    size_t activeM_ = 0;
    size_t activeSlot_ = 0;
    size_t nextSlot_ = 0;
    std::shared_ptr<SharedForeignState> inForeign_;
    std::vector<std::shared_ptr<SharedForeignState>> outForeign_;

    void* inDevPtr_ = nullptr;
    std::vector<void*> outDevPtrs_;
    std::array<SemSlot, kSemRingSlots> semRing_{};

    void* inMapPtr_ = nullptr;
    size_t inMapLen_ = 0;
    std::vector<void*> outMapPtrs_;
    std::vector<size_t> outMapLens_;
    std::vector<uint8_t> hostRawScratch_;
    std::vector<uint16_t> hostF16Scratch_;
};

} // namespace aurora::ane
