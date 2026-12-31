// SPDX-License-Identifier: MIT
#pragma once

#include <aurora/ane.h>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#ifdef AURORA_HAS_LILY_ANE
#include <lily_ane.h>
#endif

namespace aurora::ane {

#ifdef AURORA_HAS_LILY_ANE
inline constexpr bool kCompiledWithLilyAne = true;
using DeviceInfoRecord = lily_ane_device_info_t;
using SurfaceDescRecord = lily_ane_surface_desc_t;
using Fp16ProjectionDesc = lily_ane_fp16_projection_t;
using WeightMatrixDesc = lily_ane_weight_matrix_t;
#else
inline constexpr bool kCompiledWithLilyAne = false;

enum lily_ane_status_t {
    LILY_ANE_OK = 0,
    LILY_ANE_ERR_INVALID_ARG = 1,
    LILY_ANE_ERR_UNSUPPORTED = 2,
    LILY_ANE_ERR_IO = 3,
    LILY_ANE_ERR_RUNTIME = 4,
    LILY_ANE_ERR_OUT_OF_MEMORY = 5,
    LILY_ANE_ERR_BUFFER_TOO_SMALL = 6,
};

enum lily_ane_quant_t {
    LILY_ANE_QUANT_FP16 = 0,
    LILY_ANE_QUANT_INT8 = 1,
    LILY_ANE_QUANT_INT4 = 2,
};

inline constexpr uint32_t LILY_ANE_SURFACE_DIR_INPUT = 1u;
inline constexpr uint32_t LILY_ANE_SURFACE_DIR_OUTPUT = 2u;

inline constexpr uint32_t LILY_ANE_DMABUF_RDONLY = 0u;
inline constexpr uint32_t LILY_ANE_DMABUF_RDWR = 2u;
inline constexpr uint32_t LILY_ANE_DMABUF_CLOEXEC = 0x80000u;

struct DeviceInfoRecord {
    char path[256];
    char driver_name[64];
    int32_t drm_major;
    int32_t drm_minor;
    int32_t drm_patch;
    uint32_t abi_version;
    uint32_t chip_family;
    uint32_t tile_count;
    uint64_t cap_flags;
    uint8_t supports_h16_in_place;
    uint8_t supports_h16_dmabuf_sync;
    uint8_t drops_h16_replay_snapshot;
    uint8_t supports_h16_external_surfaces;
    uint8_t _pad[4];
};

struct SurfaceDescRecord {
    uint32_t index;
    uint32_t direction;
    uint64_t size_bytes;
    uint32_t row_stride_bytes;
    uint32_t channels;
    uint32_t spatial_width;
};

struct Fp16ProjectionDesc {
    size_t input_index;
    size_t channels;
    const uint16_t* weights_f16;
    const uint16_t* bias_f16;
};

struct WeightMatrixDesc {
    lily_ane_quant_t quant;
    size_t rows;
    size_t cols;
    const uint16_t* weights_f16;
    const int8_t* weights_i8;
    const float* scales_f32;
    size_t scale_count;
    const uint16_t* bias_f16;
};

struct lily_ane_compiled_t;
struct lily_ane_shared_surface_t;
struct lily_ane_program_t;
#endif

// Move-only POSIX file descriptor wrapper.
class OwnedFd {
public:
    OwnedFd() = default;
    explicit OwnedFd(int fd) : fd_(fd) {}
    ~OwnedFd() { reset(); }

    OwnedFd(const OwnedFd&) = delete;
    OwnedFd& operator=(const OwnedFd&) = delete;

    OwnedFd(OwnedFd&& other) noexcept : fd_(other.release()) {}
    OwnedFd& operator=(OwnedFd&& other) noexcept {
        if (this != &other) {
            reset(other.release());
        }
        return *this;
    }

    int get() const { return fd_; }
    bool valid() const { return fd_ >= 0; }
    explicit operator bool() const { return valid(); }

    int release() noexcept {
        const int fd = fd_;
        fd_ = -1;
        return fd;
    }

    void reset(int newFd = -1) noexcept;

private:
    int fd_ = -1;
};

const char* lastLilyError();
hipError_t probeLilyDevices(std::vector<DeviceInfoRecord>& out);

hipError_t quantizePerChannelInt8(const float* weightsF32, size_t n, size_t k,
                                  int8_t* outQ, float* outScales);
hipError_t quantizePerChannelInt4(const float* weightsF32, size_t n, size_t k,
                                  int8_t* outQ, float* outScales);

hipError_t packFp16SurfaceHost(const uint16_t* srcRowMajor, size_t m, size_t channels,
                               uint8_t* dstSurface, size_t dstBytes);
hipError_t unpackFp16SurfaceHost(const uint8_t* srcSurface, size_t srcBytes,
                                 size_t m, size_t channels, uint16_t* dstRowMajor);

hipError_t syncFileWait(int fd, int timeoutMs);
int syncFileIsSignaled(int fd);

class CompiledHwx {
public:
    CompiledHwx() = default;
    explicit CompiledHwx(lily_ane_compiled_t* ptr) : ptr_(ptr) {}
    ~CompiledHwx() { reset(); }

    CompiledHwx(const CompiledHwx&) = delete;
    CompiledHwx& operator=(const CompiledHwx&) = delete;
    CompiledHwx(CompiledHwx&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    CompiledHwx& operator=(CompiledHwx&& other) noexcept {
        if (this != &other) {
            reset(std::exchange(other.ptr_, nullptr));
        }
        return *this;
    }

    explicit operator bool() const { return ptr_ != nullptr; }
    lily_ane_compiled_t* get() const { return ptr_; }
    void reset(lily_ane_compiled_t* ptr = nullptr) noexcept;

    static hipError_t compileLinearFp16(uint32_t targetChip, size_t m, size_t k, size_t n,
                                        const uint16_t* weightsF16, const uint16_t* biasF16,
                                        CompiledHwx& out);
    static hipError_t compileFp16Projections(uint32_t targetChip, size_t m, size_t inputCount,
                                             const size_t* inputChannels, size_t outputCount,
                                             const Fp16ProjectionDesc* outputs,
                                             CompiledHwx& out);
    static hipError_t compileLinearInt8(uint32_t targetChip, size_t m, size_t k, size_t n,
                                        const int8_t* weightsI8, const float* scalesF32,
                                        size_t scaleCount, const uint16_t* biasF16,
                                        CompiledHwx& out);
    static hipError_t compileLinearInt4(uint32_t targetChip, size_t m, size_t k, size_t n,
                                        const int8_t* weightsI4, const float* scalesF32,
                                        size_t scaleCount, const uint16_t* biasF16,
                                        CompiledHwx& out);
    static hipError_t compileSwigluFfn(uint32_t targetChip, size_t m, size_t hidden, size_t ff,
                                       const WeightMatrixDesc& gate,
                                       const WeightMatrixDesc& up,
                                       const WeightMatrixDesc& down,
                                       CompiledHwx& out);
    static hipError_t compileGegluFfn(uint32_t targetChip, size_t m, size_t hidden, size_t ff,
                                      const WeightMatrixDesc& gate,
                                      const WeightMatrixDesc& up,
                                      const WeightMatrixDesc& down,
                                      CompiledHwx& out);
    static hipError_t compileGeluMlp(uint32_t targetChip, size_t m, size_t hidden, size_t ff,
                                     const WeightMatrixDesc& up,
                                     const WeightMatrixDesc& down,
                                     CompiledHwx& out);

    const uint8_t* data(size_t* outLen = nullptr) const;
    size_t size() const;
    size_t inputStrideBytes() const;
    size_t outputStrideBytes() const;
    size_t inputAllocBytes() const;
    size_t outputAllocBytes() const;
    hipError_t surfaceDescs(std::vector<SurfaceDescRecord>& out) const;

private:
    lily_ane_compiled_t* ptr_ = nullptr;
};

class SharedSurface {
public:
    SharedSurface() = default;
    explicit SharedSurface(lily_ane_shared_surface_t* ptr) : ptr_(ptr) {}
    ~SharedSurface() { reset(); }

    SharedSurface(const SharedSurface&) = delete;
    SharedSurface& operator=(const SharedSurface&) = delete;
    SharedSurface(SharedSurface&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    SharedSurface& operator=(SharedSurface&& other) noexcept {
        if (this != &other) {
            reset(std::exchange(other.ptr_, nullptr));
        }
        return *this;
    }

    static hipError_t create(const char* devicePath, size_t sizeBytes, SharedSurface& out);

    explicit operator bool() const { return ptr_ != nullptr; }
    int rawFd() const;
    hipError_t dupFd(OwnedFd& out) const;
    size_t byteLen() const;
    void reset(lily_ane_shared_surface_t* ptr = nullptr) noexcept;

private:
    lily_ane_shared_surface_t* ptr_ = nullptr;
};

class AneProgram {
public:
    AneProgram() = default;
    explicit AneProgram(lily_ane_program_t* ptr) : ptr_(ptr) {}
    ~AneProgram() { reset(); }

    AneProgram(const AneProgram&) = delete;
    AneProgram& operator=(const AneProgram&) = delete;
    AneProgram(AneProgram&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    AneProgram& operator=(AneProgram&& other) noexcept {
        if (this != &other) {
            reset(std::exchange(other.ptr_, nullptr));
        }
        return *this;
    }

    static hipError_t load(const char* devicePath, const uint8_t* hwxData, size_t hwxLen,
                           const int32_t* externalSurfaceFds, size_t externalSurfaceCount,
                           AneProgram& out);

    explicit operator bool() const { return ptr_ != nullptr; }
    void reset(lily_ane_program_t* ptr = nullptr) noexcept;

    size_t surfaceCount() const;
    size_t residentBytes() const;
    hipError_t surfaceDesc(size_t surfaceIndex, SurfaceDescRecord& out) const;
    hipError_t exportDmaBuf(size_t surfaceIndex, uint32_t flags, OwnedFd& out) const;
    hipError_t mmapSurface(size_t surfaceIndex, void*& outPtr, size_t& outLen);
    hipError_t execInPlace() const;
    hipError_t execSync(int inFenceFd, bool wantOutFence, OwnedFd& outFence) const;

private:
    lily_ane_program_t* ptr_ = nullptr;
};

} // namespace aurora::ane
