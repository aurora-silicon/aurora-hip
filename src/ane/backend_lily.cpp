// SPDX-License-Identifier: MIT
// RAII C++ wrappers around Aurora Lily's pure-Rust H16/H17 HWX compiler and
// accel/ane ABI v3 runtime (`liblily_ane`). Compiles cleanly as a stub returning
// hipErrorNotSupported when AURORA_HAS_LILY_ANE is not defined.
#include "backend_lily.hpp"

#include <cstring>
#include <unistd.h>

namespace aurora::ane {

void OwnedFd::reset(int newFd) noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
    }
    fd_ = newFd;
}

#ifdef AURORA_HAS_LILY_ANE

namespace {

hipError_t toHipError(lily_ane_status_t st) {
    switch (st) {
    case LILY_ANE_OK:
        return hipSuccess;
    case LILY_ANE_ERR_INVALID_ARG:
    case LILY_ANE_ERR_BUFFER_TOO_SMALL:
        return hipErrorInvalidValue;
    case LILY_ANE_ERR_UNSUPPORTED:
        return hipErrorNotSupported;
    case LILY_ANE_ERR_OUT_OF_MEMORY:
        return hipErrorOutOfMemory;
    case LILY_ANE_ERR_IO:
    case LILY_ANE_ERR_RUNTIME:
    default:
        return hipErrorLaunchFailure;
    }
}

} // namespace

const char* lastLilyError() {
    const char* msg = lily_ane_last_error();
    return msg ? msg : "";
}

hipError_t probeLilyDevices(std::vector<DeviceInfoRecord>& out) {
    out.clear();
    size_t count = 0;
    lily_ane_status_t st = lily_ane_probe_devices(nullptr, 0, &count);
    if (st != LILY_ANE_OK && st != LILY_ANE_ERR_BUFFER_TOO_SMALL) {
        return toHipError(st);
    }
    if (count == 0) {
        return hipSuccess;
    }
    out.resize(count);
    size_t written = 0;
    st = lily_ane_probe_devices(out.data(), out.size(), &written);
    if (st != LILY_ANE_OK) {
        out.clear();
        return toHipError(st);
    }
    out.resize(written);
    return hipSuccess;
}

hipError_t quantizePerChannelInt8(const float* weightsF32, size_t n, size_t k,
                                  int8_t* outQ, float* outScales) {
    return toHipError(lily_ane_quantize_per_channel_int8(weightsF32, n, k, outQ, outScales));
}

hipError_t quantizePerChannelInt4(const float* weightsF32, size_t n, size_t k,
                                  int8_t* outQ, float* outScales) {
    return toHipError(lily_ane_quantize_per_channel_int4(weightsF32, n, k, outQ, outScales));
}

hipError_t packFp16SurfaceHost(const uint16_t* srcRowMajor, size_t m, size_t channels,
                               uint8_t* dstSurface, size_t dstBytes) {
    return toHipError(lily_ane_pack_fp16_surface(srcRowMajor, m, channels, dstSurface, dstBytes));
}

hipError_t unpackFp16SurfaceHost(const uint8_t* srcSurface, size_t srcBytes,
                                 size_t m, size_t channels, uint16_t* dstRowMajor) {
    return toHipError(lily_ane_unpack_fp16_surface(srcSurface, srcBytes, m, channels, dstRowMajor));
}

hipError_t syncFileWait(int fd, int timeoutMs) {
    return toHipError(lily_ane_sync_file_wait(fd, timeoutMs));
}

int syncFileIsSignaled(int fd) {
    return lily_ane_sync_file_is_signaled(fd);
}

void CompiledHwx::reset(lily_ane_compiled_t* ptr) noexcept {
    if (ptr_) {
        lily_ane_compiled_destroy(ptr_);
    }
    ptr_ = ptr;
}

hipError_t CompiledHwx::compileLinearFp16(uint32_t targetChip, size_t m, size_t k, size_t n,
                                          const uint16_t* weightsF16, const uint16_t* biasF16,
                                          CompiledHwx& out) {
    lily_ane_compiled_t* raw = nullptr;
    const auto st = lily_ane_compile_linear_fp16(targetChip, m, k, n, weightsF16, biasF16, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

hipError_t CompiledHwx::compileFp16Projections(uint32_t targetChip, size_t m, size_t inputCount,
                                               const size_t* inputChannels, size_t outputCount,
                                               const Fp16ProjectionDesc* outputs,
                                               CompiledHwx& out) {
    lily_ane_compiled_t* raw = nullptr;
    const auto st = lily_ane_compile_fp16_projections(
        targetChip, m, inputChannels, inputCount, outputs, outputCount, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

hipError_t CompiledHwx::compileLinearInt8(uint32_t targetChip, size_t m, size_t k, size_t n,
                                          const int8_t* weightsI8, const float* scalesF32,
                                          size_t scaleCount, const uint16_t* biasF16,
                                          CompiledHwx& out) {
    lily_ane_compiled_t* raw = nullptr;
    const auto st = lily_ane_compile_linear_int8(
        targetChip, m, k, n, weightsI8, scalesF32, scaleCount, biasF16, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

hipError_t CompiledHwx::compileLinearInt4(uint32_t targetChip, size_t m, size_t k, size_t n,
                                          const int8_t* weightsI4, const float* scalesF32,
                                          size_t scaleCount, const uint16_t* biasF16,
                                          CompiledHwx& out) {
    lily_ane_compiled_t* raw = nullptr;
    const auto st = lily_ane_compile_linear_int4(
        targetChip, m, k, n, weightsI4, scalesF32, scaleCount, biasF16, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

hipError_t CompiledHwx::compileSwigluFfn(uint32_t targetChip, size_t m, size_t hidden, size_t ff,
                                         const WeightMatrixDesc& gate,
                                         const WeightMatrixDesc& up,
                                         const WeightMatrixDesc& down,
                                         CompiledHwx& out) {
    lily_ane_compiled_t* raw = nullptr;
    const auto st = lily_ane_compile_swiglu_ffn(targetChip, m, hidden, ff, &gate, &up, &down, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

hipError_t CompiledHwx::compileGegluFfn(uint32_t targetChip, size_t m, size_t hidden, size_t ff,
                                        const WeightMatrixDesc& gate,
                                        const WeightMatrixDesc& up,
                                        const WeightMatrixDesc& down,
                                        CompiledHwx& out) {
    lily_ane_compiled_t* raw = nullptr;
    const auto st = lily_ane_compile_geglu_ffn(targetChip, m, hidden, ff, &gate, &up, &down, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

hipError_t CompiledHwx::compileGeluMlp(uint32_t targetChip, size_t m, size_t hidden, size_t ff,
                                       const WeightMatrixDesc& up,
                                       const WeightMatrixDesc& down,
                                       CompiledHwx& out) {
    lily_ane_compiled_t* raw = nullptr;
    const auto st = lily_ane_compile_gelu_mlp(targetChip, m, hidden, ff, &up, &down, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

const uint8_t* CompiledHwx::data(size_t* outLen) const {
    if (!ptr_) {
        if (outLen) {
            *outLen = 0;
        }
        return nullptr;
    }
    size_t len = 0;
    const uint8_t* p = lily_ane_compiled_hwx_data(ptr_, &len);
    if (outLen) {
        *outLen = len;
    }
    return p;
}

size_t CompiledHwx::size() const {
    size_t len = 0;
    (void)data(&len);
    return len;
}

size_t CompiledHwx::inputStrideBytes() const {
    return ptr_ ? lily_ane_compiled_input_stride_bytes(ptr_) : 0;
}

size_t CompiledHwx::outputStrideBytes() const {
    return ptr_ ? lily_ane_compiled_output_stride_bytes(ptr_) : 0;
}

size_t CompiledHwx::inputAllocBytes() const {
    return ptr_ ? lily_ane_compiled_input_alloc_bytes(ptr_) : 0;
}

size_t CompiledHwx::outputAllocBytes() const {
    return ptr_ ? lily_ane_compiled_output_alloc_bytes(ptr_) : 0;
}

hipError_t CompiledHwx::surfaceDescs(std::vector<SurfaceDescRecord>& out) const {
    out.clear();
    if (!ptr_) {
        return hipErrorInvalidValue;
    }
    size_t count = 0;
    auto st = lily_ane_compiled_surface_descs(ptr_, nullptr, 0, &count);
    if (st != LILY_ANE_OK && st != LILY_ANE_ERR_BUFFER_TOO_SMALL) {
        return toHipError(st);
    }
    if (count == 0) {
        return hipSuccess;
    }
    out.resize(count);
    size_t written = 0;
    st = lily_ane_compiled_surface_descs(ptr_, out.data(), out.size(), &written);
    if (st != LILY_ANE_OK) {
        out.clear();
        return toHipError(st);
    }
    out.resize(written);
    return hipSuccess;
}

hipError_t SharedSurface::create(const char* devicePath, size_t sizeBytes, SharedSurface& out) {
    lily_ane_shared_surface_t* raw = nullptr;
    const auto st = lily_ane_shared_surface_create(devicePath, sizeBytes, &raw);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

int SharedSurface::rawFd() const {
    return ptr_ ? lily_ane_shared_surface_raw_fd(ptr_) : -1;
}

hipError_t SharedSurface::dupFd(OwnedFd& out) const {
    if (!ptr_) {
        return hipErrorInvalidValue;
    }
    int32_t fd = -1;
    const auto st = lily_ane_shared_surface_dup_fd(ptr_, &fd);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(fd);
    return hipSuccess;
}

size_t SharedSurface::byteLen() const {
    return ptr_ ? lily_ane_shared_surface_byte_len(ptr_) : 0;
}

void SharedSurface::reset(lily_ane_shared_surface_t* ptr) noexcept {
    if (ptr_) {
        lily_ane_shared_surface_destroy(ptr_);
    }
    ptr_ = ptr;
}

hipError_t AneProgram::load(const char* devicePath, const uint8_t* hwxData, size_t hwxLen,
                            const int32_t* externalSurfaceFds, size_t externalSurfaceCount,
                            AneProgram& out) {
    if (externalSurfaceCount > 0 && !externalSurfaceFds) {
        return hipErrorInvalidValue;
    }
    bool hasExternal = false;
    for (size_t i = 0; i < externalSurfaceCount; ++i) {
        if (externalSurfaceFds[i] >= 0) {
            hasExternal = true;
            break;
        }
    }
    const int32_t* fdsArg = hasExternal ? externalSurfaceFds : nullptr;
    const size_t countArg = hasExternal ? externalSurfaceCount : 0u;
    lily_ane_program_t* raw = nullptr;
    const auto st = lily_ane_program_load(
        devicePath, hwxData, hwxLen, fdsArg, countArg, &raw);
    if (st != LILY_ANE_OK) {
        if (st == LILY_ANE_ERR_RUNTIME) {
            const char* msg = lastLilyError();
            if (msg && (std::strstr(msg, "driver supports") ||
                        std::strstr(msg, "does not advertise") ||
                        std::strstr(msg, "unsupported"))) {
                return hipErrorNotSupported;
            }
        }
        return toHipError(st);
    }
    out.reset(raw);
    return hipSuccess;
}

void AneProgram::reset(lily_ane_program_t* ptr) noexcept {
    if (ptr_) {
        lily_ane_program_destroy(ptr_);
    }
    ptr_ = ptr;
}

size_t AneProgram::surfaceCount() const {
    return ptr_ ? lily_ane_program_surface_count(ptr_) : 0;
}

size_t AneProgram::residentBytes() const {
    return ptr_ ? lily_ane_program_kernel_resident_bytes(ptr_) : 0;
}

hipError_t AneProgram::surfaceDesc(size_t surfaceIndex, SurfaceDescRecord& out) const {
    if (!ptr_) {
        return hipErrorInvalidValue;
    }
    return toHipError(lily_ane_program_surface_desc(ptr_, surfaceIndex, &out));
}

hipError_t AneProgram::exportDmaBuf(size_t surfaceIndex, uint32_t flags, OwnedFd& out) const {
    if (!ptr_) {
        return hipErrorInvalidValue;
    }
    int32_t fd = -1;
    const auto st = lily_ane_program_export_dmabuf(ptr_, surfaceIndex, flags, &fd);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    out.reset(fd);
    return hipSuccess;
}

hipError_t AneProgram::mmapSurface(size_t surfaceIndex, void*& outPtr, size_t& outLen) {
    if (!ptr_) {
        return hipErrorInvalidValue;
    }
    void* p = nullptr;
    size_t len = 0;
    const auto st = lily_ane_program_mmap_surface(ptr_, surfaceIndex, &p, &len);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    outPtr = p;
    outLen = len;
    return hipSuccess;
}

hipError_t AneProgram::execInPlace() const {
    if (!ptr_) {
        return hipErrorInvalidValue;
    }
    return toHipError(lily_ane_program_exec_in_place(ptr_));
}

hipError_t AneProgram::execSync(int inFenceFd, bool wantOutFence, OwnedFd& outFence) const {
    outFence.reset();
    if (!ptr_) {
        return hipErrorInvalidValue;
    }
    int32_t fd = -1;
    const auto st = lily_ane_program_exec_sync(
        ptr_, inFenceFd, wantOutFence ? 1u : 0u, wantOutFence ? &fd : nullptr);
    if (st != LILY_ANE_OK) {
        return toHipError(st);
    }
    if (wantOutFence && fd >= 0) {
        outFence.reset(fd);
    }
    return hipSuccess;
}

#else // !AURORA_HAS_LILY_ANE

const char* lastLilyError() { return "liblily_ane is not compiled into this build"; }

hipError_t probeLilyDevices(std::vector<DeviceInfoRecord>& out) {
    out.clear();
    return hipSuccess;
}

hipError_t quantizePerChannelInt8(const float*, size_t, size_t, int8_t*, float*) {
    return hipErrorNotSupported;
}

hipError_t quantizePerChannelInt4(const float*, size_t, size_t, int8_t*, float*) {
    return hipErrorNotSupported;
}

hipError_t packFp16SurfaceHost(const uint16_t*, size_t, size_t, uint8_t*, size_t) {
    return hipErrorNotSupported;
}

hipError_t unpackFp16SurfaceHost(const uint8_t*, size_t, size_t, size_t, uint16_t*) {
    return hipErrorNotSupported;
}

hipError_t syncFileWait(int, int) { return hipErrorNotSupported; }

int syncFileIsSignaled(int) { return -1; }

void CompiledHwx::reset(lily_ane_compiled_t* ptr) noexcept { ptr_ = ptr; }

hipError_t CompiledHwx::compileLinearFp16(uint32_t, size_t, size_t, size_t,
                                          const uint16_t*, const uint16_t*, CompiledHwx&) {
    return hipErrorNotSupported;
}

hipError_t CompiledHwx::compileFp16Projections(uint32_t, size_t, size_t, const size_t*,
                                               size_t, const Fp16ProjectionDesc*, CompiledHwx&) {
    return hipErrorNotSupported;
}

hipError_t CompiledHwx::compileLinearInt8(uint32_t, size_t, size_t, size_t,
                                          const int8_t*, const float*, size_t,
                                          const uint16_t*, CompiledHwx&) {
    return hipErrorNotSupported;
}

hipError_t CompiledHwx::compileLinearInt4(uint32_t, size_t, size_t, size_t,
                                          const int8_t*, const float*, size_t,
                                          const uint16_t*, CompiledHwx&) {
    return hipErrorNotSupported;
}

hipError_t CompiledHwx::compileSwigluFfn(uint32_t, size_t, size_t, size_t,
                                         const WeightMatrixDesc&, const WeightMatrixDesc&,
                                         const WeightMatrixDesc&, CompiledHwx&) {
    return hipErrorNotSupported;
}

hipError_t CompiledHwx::compileGegluFfn(uint32_t, size_t, size_t, size_t,
                                        const WeightMatrixDesc&, const WeightMatrixDesc&,
                                        const WeightMatrixDesc&, CompiledHwx&) {
    return hipErrorNotSupported;
}

hipError_t CompiledHwx::compileGeluMlp(uint32_t, size_t, size_t, size_t,
                                       const WeightMatrixDesc&, const WeightMatrixDesc&,
                                       CompiledHwx&) {
    return hipErrorNotSupported;
}

const uint8_t* CompiledHwx::data(size_t* outLen) const {
    if (outLen) {
        *outLen = 0;
    }
    return nullptr;
}

size_t CompiledHwx::size() const { return 0; }
size_t CompiledHwx::inputStrideBytes() const { return 0; }
size_t CompiledHwx::outputStrideBytes() const { return 0; }
size_t CompiledHwx::inputAllocBytes() const { return 0; }
size_t CompiledHwx::outputAllocBytes() const { return 0; }

hipError_t CompiledHwx::surfaceDescs(std::vector<SurfaceDescRecord>& out) const {
    out.clear();
    return hipErrorNotSupported;
}

hipError_t SharedSurface::create(const char*, size_t, SharedSurface&) {
    return hipErrorNotSupported;
}

int SharedSurface::rawFd() const { return -1; }
hipError_t SharedSurface::dupFd(OwnedFd&) const { return hipErrorNotSupported; }
size_t SharedSurface::byteLen() const { return 0; }
void SharedSurface::reset(lily_ane_shared_surface_t* ptr) noexcept { ptr_ = ptr; }

hipError_t AneProgram::load(const char*, const uint8_t*, size_t,
                            const int32_t*, size_t, AneProgram&) {
    return hipErrorNotSupported;
}

void AneProgram::reset(lily_ane_program_t* ptr) noexcept { ptr_ = ptr; }
size_t AneProgram::surfaceCount() const { return 0; }
size_t AneProgram::residentBytes() const { return 0; }

hipError_t AneProgram::surfaceDesc(size_t, SurfaceDescRecord&) const {
    return hipErrorNotSupported;
}

hipError_t AneProgram::exportDmaBuf(size_t, uint32_t, OwnedFd&) const {
    return hipErrorNotSupported;
}

hipError_t AneProgram::mmapSurface(size_t, void*&, size_t&) {
    return hipErrorNotSupported;
}

hipError_t AneProgram::execInPlace() const { return hipErrorNotSupported; }

hipError_t AneProgram::execSync(int, bool, OwnedFd&) const {
    return hipErrorNotSupported;
}

#endif // AURORA_HAS_LILY_ANE

} // namespace aurora::ane
