// SPDX-License-Identifier: MIT
// Aurora ANE acceleration engine: device discovery, host weight preparation,
// zero-copy DMA-BUF + SYNC_FILE ring transport with mmap fallback, fault
// quarantine + hipBLAS fallback, concurrent GPU+ANE token-split execution,
// fused MLP subgraphs, and frozen-base LoRA/QLoRA linear accelerator.
#include "backend_lily.hpp"
#include "calibration.hpp"
#include "interop_kernels.hpp"

#include <algorithm>
#include <array>
#include <aurora/ane.h>
#include <aurora/interop.h>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace aurora::ane;

constexpr size_t kSemRingSlots = 12;
constexpr int kSyncWaitTimeoutMs = 30000;
constexpr size_t kDefaultGpuTile = 64;
constexpr size_t kDefaultMinSplitRows = 128;

bool isValidDtype(hipDataType dt) {
    return dt == HIP_R_32F || dt == HIP_R_16F || dt == HIP_R_16BF;
}

size_t dtypeSize(hipDataType dt) {
    return dt == HIP_R_32F ? 4u : 2u;
}

bool envFlagTrue(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw) {
        return false;
    }
    std::string s(raw);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

bool isValidQuant(AuroraAneQuant q) {
    return q == AURORA_ANE_QUANT_FP16 ||
           q == AURORA_ANE_QUANT_INT8 ||
           q == AURORA_ANE_QUANT_INT4;
}

bool isSupportedChip(uint32_t chipFamily) {
    return chipFamily == kChipH16 || chipFamily == kChipH17;
}

uint16_t floatToF16Bits(float v) {
    if (!std::isnan(v)) {
        v = std::clamp(v, -65504.0f, 65504.0f);
    }
    const _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16BitsToFloat(uint16_t bits) {
    _Float16 h = 0;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

uint16_t floatToBf16Bits(float v) {
    return hip_bfloat16::round_to_bfloat16(v).data;
}

float bf16BitsToFloat(uint16_t bits) {
    return static_cast<float>(hip_bfloat16(__hip_bfloat16_raw{bits}));
}

std::vector<float> convertHostToFloat(const void* src, size_t count, hipDataType dtype) {
    std::vector<float> out(count);
    if (dtype == HIP_R_32F) {
        std::memcpy(out.data(), src, count * sizeof(float));
    } else if (dtype == HIP_R_16F) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = f16BitsToFloat(p[i]);
        }
    } else {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = bf16BitsToFloat(p[i]);
        }
    }
    return out;
}

std::vector<uint16_t> convertHostToF16(const void* src, size_t count, hipDataType dtype) {
    std::vector<uint16_t> out(count);
    if (dtype == HIP_R_16F) {
        std::memcpy(out.data(), src, count * sizeof(uint16_t));
    } else if (dtype == HIP_R_32F) {
        const auto* p = static_cast<const float*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = floatToF16Bits(p[i]);
        }
    } else {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = floatToF16Bits(bf16BitsToFloat(p[i]));
        }
    }
    return out;
}

std::vector<float> transposeMatrixF32(const std::vector<float>& src, size_t rows, size_t cols) {
    std::vector<float> dst(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    return dst;
}

void packHostF16ToSurface(const uint16_t* srcRowMajor, size_t m, size_t channels,
                          size_t strideBytes, uint8_t* dstSurface) {
    const size_t strideU16 = strideBytes / 2u;
    auto* dst = reinterpret_cast<uint16_t*>(dstSurface);
    for (size_t c = 0; c < channels; ++c) {
        uint16_t* dstRow = dst + c * strideU16;
        for (size_t r = 0; r < m; ++r) {
            dstRow[r] = srcRowMajor[r * channels + c];
        }
    }
}

void unpackSurfaceToHostF16(const uint8_t* srcSurface, size_t m, size_t channels,
                            size_t strideBytes, uint16_t* dstRowMajor) {
    const size_t strideU16 = strideBytes / 2u;
    const auto* src = reinterpret_cast<const uint16_t*>(srcSurface);
    for (size_t c = 0; c < channels; ++c) {
        const uint16_t* srcRow = src + c * strideU16;
        for (size_t r = 0; r < m; ++r) {
            dstRowMajor[r * channels + c] = srcRow[r];
        }
    }
}

// Holds converted/quantized host weight storage for the duration of HWX compile.
struct PreparedWeights {
    AuroraAneQuant quant = AURORA_ANE_QUANT_FP16;
    size_t rows = 0;
    size_t cols = 0;
    std::vector<uint16_t> f16;
    std::vector<int8_t> q8;
    std::vector<float> scales;
    std::vector<uint16_t> biasF16;

    WeightMatrixDesc asDesc() const {
        WeightMatrixDesc d{};
        d.rows = rows;
        d.cols = cols;
        d.bias_f16 = biasF16.empty() ? nullptr : biasF16.data();
        switch (quant) {
        case AURORA_ANE_QUANT_FP16:
            d.quant = LILY_ANE_QUANT_FP16;
            d.weights_f16 = f16.data();
            break;
        case AURORA_ANE_QUANT_INT8:
            d.quant = LILY_ANE_QUANT_INT8;
            d.weights_i8 = q8.data();
            d.scales_f32 = scales.data();
            d.scale_count = scales.size();
            break;
        case AURORA_ANE_QUANT_INT4:
            d.quant = LILY_ANE_QUANT_INT4;
            d.weights_i8 = q8.data();
            d.scales_f32 = scales.data();
            d.scale_count = scales.size();
            break;
        }
        return d;
    }
};

hipError_t prepareWeights(const void* weightsHost, const void* biasHost,
                          size_t rows, size_t cols, hipDataType weightDtype,
                          AuroraAneQuant quant, PreparedWeights& out) {
    if (!weightsHost || rows == 0 || cols == 0 || !isValidDtype(weightDtype) ||
        !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }
    if (rows > std::numeric_limits<size_t>::max() / cols) {
        return hipErrorInvalidValue;
    }
    const size_t count = rows * cols;
    out = PreparedWeights{};
    out.quant = quant;
    out.rows = rows;
    out.cols = cols;

    if (biasHost) {
        out.biasF16 = convertHostToF16(biasHost, rows, weightDtype);
    }
    if (quant == AURORA_ANE_QUANT_FP16) {
        out.f16 = convertHostToF16(weightsHost, count, weightDtype);
        return hipSuccess;
    }
    const std::vector<float> wf32 = convertHostToFloat(weightsHost, count, weightDtype);
    out.q8.resize(count);
    out.scales.resize(rows);
    if (quant == AURORA_ANE_QUANT_INT8) {
        return quantizePerChannelInt8(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
    }
    return quantizePerChannelInt4(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
}

hipError_t prepareWeightsFromF32(const std::vector<float>& wf32, size_t rows, size_t cols,
                                 AuroraAneQuant quant, PreparedWeights& out) {
    out = PreparedWeights{};
    out.quant = quant;
    out.rows = rows;
    out.cols = cols;
    if (quant == AURORA_ANE_QUANT_FP16) {
        out.f16.resize(wf32.size());
        for (size_t i = 0; i < wf32.size(); ++i) {
            out.f16[i] = floatToF16Bits(wf32[i]);
        }
        return hipSuccess;
    }
    out.q8.resize(wf32.size());
    out.scales.resize(rows);
    if (quant == AURORA_ANE_QUANT_INT8) {
        return quantizePerChannelInt8(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
    }
    return quantizePerChannelInt4(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
}

hipError_t compileLinearHwx(uint32_t chipFamily, size_t chunkM, const PreparedWeights& w,
                            CompiledHwx& out) {
    const uint16_t* bias = w.biasF16.empty() ? nullptr : w.biasF16.data();
    switch (w.quant) {
    case AURORA_ANE_QUANT_FP16:
        return CompiledHwx::compileLinearFp16(chipFamily, chunkM, w.cols, w.rows,
                                              w.f16.data(), bias, out);
    case AURORA_ANE_QUANT_INT8:
        return CompiledHwx::compileLinearInt8(chipFamily, chunkM, w.cols, w.rows,
                                              w.q8.data(), w.scales.data(), w.scales.size(),
                                              bias, out);
    case AURORA_ANE_QUANT_INT4:
        return CompiledHwx::compileLinearInt4(chipFamily, chunkM, w.cols, w.rows,
                                              w.q8.data(), w.scales.data(), w.scales.size(),
                                              bias, out);
    }
    return hipErrorInvalidValue;
}

hipError_t hipblasToHipError(hipblasStatus_t st) {
    switch (st) {
    case HIPBLAS_STATUS_SUCCESS:
        return hipSuccess;
    case HIPBLAS_STATUS_ALLOC_FAILED:
        return hipErrorOutOfMemory;
    case HIPBLAS_STATUS_INVALID_VALUE:
    case HIPBLAS_STATUS_INVALID_ENUM:
        return hipErrorInvalidValue;
    case HIPBLAS_STATUS_NOT_SUPPORTED:
    case HIPBLAS_STATUS_ARCH_MISMATCH:
        return hipErrorNotSupported;
    default:
        return hipErrorLaunchFailure;
    }
}

struct StreamRestoreGuard {
    hipblasHandle_t handle = nullptr;
    hipStream_t prev = nullptr;
    bool active = false;

    hipError_t set(hipblasHandle_t h, hipStream_t stream) {
        handle = h;
        auto st = hipblasGetStream(handle, &prev);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            return hipblasToHipError(st);
        }
        st = hipblasSetStream(handle, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            return hipblasToHipError(st);
        }
        active = true;
        return hipSuccess;
    }

    ~StreamRestoreGuard() {
        if (active && handle) {
            (void)hipblasSetStream(handle, prev);
        }
    }
};

// Computes row-major Y[m, outCols] = X[m, inCols] @ W^T (+ bias) when
// transposeWeight is false (W stored row-major [outCols, inCols]), or
// dX[m, outCols] = dY[m, inCols] @ W when transposeWeight is true (W stored
// row-major [inCols, outCols]).
hipError_t gpuLinearRows(hipblasHandle_t blas, bool transposeWeight,
                         const void* xDev, const void* gpuWeightsDev,
                         const void* gpuBiasDev, void* yDev, hipDataType dtype,
                         size_t m, size_t inCols, size_t outCols,
                         hipStream_t stream) {
    if (m == 0 || inCols == 0 || outCols == 0) {
        return hipSuccess;
    }
    if (!blas || !xDev || !gpuWeightsDev || !yDev || !isValidDtype(dtype)) {
        return hipErrorInvalidValue;
    }
    if (m > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        inCols > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        outCols > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return hipErrorInvalidValue;
    }

    StreamRestoreGuard guard;
    if (auto rc = guard.set(blas, stream)) {
        return rc;
    }

    // Column-major view of row-major matrices:
    //   forward:  Y^T[outCols, m] = W_row[outCols, inCols] @ X^T[inCols, m]
    //             W_col is [inCols, outCols] (lda=inCols), op_A=T
    //             X_col is [inCols, m] (ldb=inCols), op_B=N
    //   backward: dX^T[outCols, m] = W_row^T[outCols, inCols] @ dY^T[inCols, m]
    //             W_col is [outCols, inCols] (lda=outCols), op_A=N
    //             dY_col is [inCols, m] (ldb=inCols), op_B=N
    const hipblasOperation_t transA = transposeWeight ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    const int lda = static_cast<int>(transposeWeight ? outCols : inCols);
    const int ldb = static_cast<int>(inCols);
    const int ldc = static_cast<int>(outCols);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (gpuBiasDev && !transposeWeight && dtype == HIP_R_32F) {
        return hipblasToHipError(auroraGemmFusedEx(
            blas, transA, HIPBLAS_OP_N,
            static_cast<int>(outCols), static_cast<int>(m), static_cast<int>(inCols),
            &alpha, gpuWeightsDev, dtype, lda,
            xDev, dtype, ldb,
            &beta, yDev, dtype, ldc,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT,
            AURORA_EPILOGUE_BIAS, static_cast<const float*>(gpuBiasDev)));
    }

    hipError_t rc = hipblasToHipError(hipblasGemmEx(
        blas, transA, HIPBLAS_OP_N,
        static_cast<int>(outCols), static_cast<int>(m), static_cast<int>(inCols),
        &alpha, gpuWeightsDev, dtype, lda,
        xDev, dtype, ldb,
        &beta, yDev, dtype, ldc,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    if (rc == hipSuccess && gpuBiasDev && !transposeWeight) {
        rc = addBiasRows(yDev, gpuBiasDev, dtype, m, outCols, stream);
    }
    return rc;
}

// Cached probe of the first healthy ABI v3 H16/H17 ANE device.
struct CachedAneProbe {
    std::mutex mu;
    bool probed = false;
    bool found = false;
    DeviceInfoRecord dev{};
};

CachedAneProbe& aneProbeCache() {
    static CachedAneProbe cache;
    return cache;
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

// Shared ANE runtime transport for linear projections, fused subgraphs, and
// frozen-base LoRA/QLoRA projections. Supports zero-copy DMA-BUF + SYNC_FILE
// (with a ring of external semaphore pairs) and synchronous mmap fallback.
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
                             size_t outChannels,
                             std::unique_ptr<AneRuntimeProgram>& out) {
        size_t hwxLen = 0;
        const uint8_t* hwxData = hwx.data(&hwxLen);
        if (!hwxData || hwxLen == 0) {
            return hipErrorInvalidValue;
        }

        auto rt = std::make_unique<AneRuntimeProgram>();
        rt->chunkM_ = chunkM;
        rt->inChannels_ = inChannels;
        rt->outChannels_ = outChannels;
        rt->inStrideBytes_ = hwx.inputStrideBytes();
        rt->outStrideBytes_ = hwx.outputStrideBytes();
        rt->chipFamily_ = info.chipFamily;
        if (rt->inStrideBytes_ == 0) {
            rt->inStrideBytes_ = auroraAneSurfaceRowStrideBytes(chunkM);
        }
        if (rt->outStrideBytes_ == 0) {
            rt->outStrideBytes_ = auroraAneSurfaceRowStrideBytes(chunkM);
        }

        if (auto rc = AneProgram::load(info.devicePath, hwxData, hwxLen, nullptr, 0, rt->prog_)) {
            return rc;
        }

        // Discover input and output surface indices from the loaded program.
        const size_t scount = rt->prog_.surfaceCount();
        bool foundIn = false;
        bool foundOut = false;
        SurfaceDescRecord inDesc{};
        SurfaceDescRecord outDesc{};
        for (size_t i = 0; i < scount; ++i) {
            SurfaceDescRecord desc{};
            if (rt->prog_.surfaceDesc(i, desc) != hipSuccess) {
                continue;
            }
            if (!foundIn && desc.direction == LILY_ANE_SURFACE_DIR_INPUT) {
                inDesc = desc;
                foundIn = true;
            } else if (!foundOut && desc.direction == LILY_ANE_SURFACE_DIR_OUTPUT) {
                outDesc = desc;
                foundOut = true;
            }
        }
        if (!foundIn && scount >= 1) {
            if (auto rc = rt->prog_.surfaceDesc(0, inDesc)) {
                return rc;
            }
            foundIn = true;
        }
        if (!foundOut && scount >= 2) {
            if (auto rc = rt->prog_.surfaceDesc(1, outDesc)) {
                return rc;
            }
            foundOut = true;
        }
        if (!foundIn || !foundOut) {
            return hipErrorInvalidValue;
        }
        if (inDesc.row_stride_bytes > 0) {
            rt->inStrideBytes_ = inDesc.row_stride_bytes;
        }
        if (outDesc.row_stride_bytes > 0) {
            rt->outStrideBytes_ = outDesc.row_stride_bytes;
        }

        const bool wantDmaBuf = info.supportsDmaBufSync != 0 && !envFlagTrue("AURORA_ANE_NO_DMABUF");
        if (wantDmaBuf) {
            if (rt->initDmaBuf(inDesc, outDesc) == hipSuccess) {
                rt->useDmaBuf_ = true;
                out = std::move(rt);
                return hipSuccess;
            }
            rt->releaseDmaBufResources();
        }

        if (auto rc = rt->initMmap(inDesc, outDesc)) {
            return rc;
        }
        rt->useDmaBuf_ = false;
        out = std::move(rt);
        return hipSuccess;
    }

    size_t chunkM() const { return chunkM_; }
    size_t inChannels() const { return inChannels_; }
    size_t outChannels() const { return outChannels_; }
    size_t residentBytes() const { return prog_.residentBytes(); }
    bool usesDmaBuf() const { return useDmaBuf_; }
    bool isFaulted() const { return faulted_; }
    uint32_t chipFamily() const { return chipFamily_; }

    hipError_t kick(const void* xDev, hipDataType dtype, size_t m, hipStream_t stream) {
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

    hipError_t finish(void* yDev, hipDataType dtype, size_t m, int accumulate, hipStream_t stream) {
        if (faulted_) {
            hasPendingKick_ = false;
            return hipErrorLaunchFailure;
        }
        if (!hasPendingKick_ || m != activeM_) {
            return hipErrorInvalidValue;
        }
        if (!yDev || !isValidDtype(dtype)) {
            return hipErrorInvalidValue;
        }
        if (auto rc = rejectIfCapturing(stream)) {
            return rc;
        }
        const hipError_t rc = useDmaBuf_
                                  ? finishDmaBuf(yDev, dtype, m, accumulate, stream)
                                  : finishMmap(yDev, dtype, m, accumulate, stream);
        hasPendingKick_ = false;
        return rc;
    }

private:
    struct SemSlot {
        auroraExternalSemaphore_t gpuToAne = nullptr;
        auroraExternalSemaphore_t aneToGpu = nullptr;
        hipEvent_t gpuFinishEvent = nullptr;
        bool gpuFinishPending = false;
        OwnedFd inFlightFence;
    };

    hipError_t initDmaBuf(const SurfaceDescRecord& inDesc, const SurfaceDescRecord& outDesc) {
        OwnedFd inFd;
        OwnedFd outFd;
        if (auto rc = prog_.exportDmaBuf(inDesc.index,
                                         static_cast<uint32_t>(O_RDWR | O_CLOEXEC), inFd)) {
            return rc;
        }
        if (auto rc = prog_.exportDmaBuf(outDesc.index,
                                         static_cast<uint32_t>(O_RDONLY | O_CLOEXEC), outFd)) {
            return rc;
        }
        void* inPtr = nullptr;
        if (auto rc = auroraImportDmaBuf(inFd.get(), static_cast<size_t>(inDesc.size_bytes),
                                         /*readOnly=*/0, &inPtr)) {
            return rc;
        }
        (void)inFd.release(); // Ownership transferred to aurora-hip runtime.
        inDevPtr_ = inPtr;

        void* outPtr = nullptr;
        if (auto rc = auroraImportDmaBuf(outFd.get(), static_cast<size_t>(outDesc.size_bytes),
                                         /*readOnly=*/1, &outPtr)) {
            return rc;
        }
        (void)outFd.release(); // Ownership transferred to aurora-hip runtime.
        outDevPtr_ = outPtr;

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
        inForeign_ = false;
        return hipSuccess;
    }

    hipError_t initMmap(const SurfaceDescRecord& inDesc, const SurfaceDescRecord& outDesc) {
        if (auto rc = prog_.mmapSurface(inDesc.index, inMapPtr_, inMapLen_)) {
            return rc;
        }
        if (auto rc = prog_.mmapSurface(outDesc.index, outMapPtr_, outMapLen_)) {
            return rc;
        }
        const size_t minIn = (inChannels_ - 1u) * inStrideBytes_ + chunkM_ * 2u;
        const size_t minOut = (outChannels_ - 1u) * outStrideBytes_ + chunkM_ * 2u;
        if (!inMapPtr_ || !outMapPtr_ || inMapLen_ < minIn || outMapLen_ < minOut) {
            return hipErrorInvalidValue;
        }
        return hipSuccess;
    }

    hipError_t kickDmaBuf(const void* xDev, hipDataType dtype, size_t m, hipStream_t stream) {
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

        if (inForeign_) {
            if (auto rc = auroraStreamAcquireExternalBuffer(stream, inDevPtr_)) {
                faulted_ = true;
                return rc;
            }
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
        if (auto rc = auroraStreamSignalExternalSemaphore(stream, slot.gpuToAne)) {
            faulted_ = true;
            return rc;
        }
        inForeign_ = true;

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

    hipError_t finishDmaBuf(void* yDev, hipDataType dtype, size_t m, int accumulate,
                            hipStream_t stream) {
        SemSlot& slot = semRing_[activeSlot_];
        if (auto rc = auroraStreamWaitExternalSemaphore(stream, slot.aneToGpu)) {
            faulted_ = true;
            return rc;
        }
        if (auto rc = auroraStreamAcquireExternalBuffer(stream, outDevPtr_)) {
            faulted_ = true;
            return rc;
        }
        if (auto rc = auroraAneUnpackSurface(outDevPtr_, yDev, dtype, m, outChannels_,
                                             outStrideBytes_, accumulate, stream)) {
            faulted_ = true;
            return rc;
        }
        if (auto rc = auroraStreamReleaseExternalBuffer(stream, outDevPtr_)) {
            faulted_ = true;
            return rc;
        }
        if (auto rc = hipEventRecord(slot.gpuFinishEvent, stream)) {
            faulted_ = true;
            return rc;
        }
        slot.gpuFinishPending = true;
        return hipSuccess;
    }

    hipError_t rejectIfCapturing(hipStream_t stream) const {
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        if (auto rc = hipStreamIsCapturing(stream, &capture)) {
            return rc;
        }
        if (capture != hipStreamCaptureStatusNone) {
            return hipErrorNotSupported;
        }
        return hipSuccess;
    }

    hipError_t kickMmap(const void* xDev, hipDataType dtype, size_t m, hipStream_t stream) {
        if (auto rc = rejectIfCapturing(stream)) {
            return rc;
        }
        const size_t elemCount = m * inChannels_;
        const size_t bytes = elemCount * dtypeSize(dtype);
        hostRawScratch_.resize(bytes);
        if (auto rc = hipMemcpyAsync(hostRawScratch_.data(), xDev, bytes,
                                     hipMemcpyDeviceToHost, stream)) {
            return rc;
        }
        if (auto rc = hipStreamSynchronize(stream)) {
            return rc;
        }
        hostF16Scratch_ = convertHostToF16(hostRawScratch_.data(), elemCount, dtype);
        packHostF16ToSurface(hostF16Scratch_.data(), m, inChannels_, inStrideBytes_,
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

    hipError_t finishMmap(void* yDev, hipDataType dtype, size_t m, int accumulate,
                          hipStream_t stream) {
        if (auto rc = rejectIfCapturing(stream)) {
            return rc;
        }
        const size_t elemCount = m * outChannels_;
        const size_t bytes = elemCount * dtypeSize(dtype);
        hostF16Scratch_.resize(elemCount);
        unpackSurfaceToHostF16(static_cast<const uint8_t*>(outMapPtr_), m, outChannels_,
                               outStrideBytes_, hostF16Scratch_.data());

        hostRawScratch_.resize(bytes);
        if (accumulate != 0) {
            if (auto rc = hipMemcpyAsync(hostRawScratch_.data(), yDev, bytes,
                                         hipMemcpyDeviceToHost, stream)) {
                return rc;
            }
            if (auto rc = hipStreamSynchronize(stream)) {
                return rc;
            }
            const std::vector<float> prev = convertHostToFloat(hostRawScratch_.data(), elemCount, dtype);
            if (dtype == HIP_R_32F) {
                auto* dst = reinterpret_cast<float*>(hostRawScratch_.data());
                for (size_t i = 0; i < elemCount; ++i) {
                    dst[i] = prev[i] + f16BitsToFloat(hostF16Scratch_[i]);
                }
            } else if (dtype == HIP_R_16F) {
                auto* dst = reinterpret_cast<uint16_t*>(hostRawScratch_.data());
                for (size_t i = 0; i < elemCount; ++i) {
                    dst[i] = floatToF16Bits(prev[i] + f16BitsToFloat(hostF16Scratch_[i]));
                }
            } else {
                auto* dst = reinterpret_cast<uint16_t*>(hostRawScratch_.data());
                for (size_t i = 0; i < elemCount; ++i) {
                    dst[i] = floatToBf16Bits(prev[i] + f16BitsToFloat(hostF16Scratch_[i]));
                }
            }
        } else {
            if (dtype == HIP_R_16F) {
                std::memcpy(hostRawScratch_.data(), hostF16Scratch_.data(), bytes);
            } else if (dtype == HIP_R_32F) {
                auto* dst = reinterpret_cast<float*>(hostRawScratch_.data());
                for (size_t i = 0; i < elemCount; ++i) {
                    dst[i] = f16BitsToFloat(hostF16Scratch_[i]);
                }
            } else {
                auto* dst = reinterpret_cast<uint16_t*>(hostRawScratch_.data());
                for (size_t i = 0; i < elemCount; ++i) {
                    dst[i] = floatToBf16Bits(f16BitsToFloat(hostF16Scratch_[i]));
                }
            }
        }
        if (auto rc = hipMemcpyAsync(yDev, hostRawScratch_.data(), bytes,
                                     hipMemcpyHostToDevice, stream)) {
            return rc;
        }
        return hipStreamSynchronize(stream);
    }

    void releaseDmaBufResources() {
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
        if (outDevPtr_) {
            (void)auroraFreeExternalBuffer(outDevPtr_);
            outDevPtr_ = nullptr;
        }
    }

    void destroy() {
        releaseDmaBufResources();
        // Destroy program after releasing imported GPU dma-buf handles & fences.
        prog_.reset();
    }

    AneProgram prog_;
    size_t chunkM_ = 0;
    size_t inChannels_ = 0;
    size_t outChannels_ = 0;
    size_t inStrideBytes_ = 0;
    size_t outStrideBytes_ = 0;
    uint32_t chipFamily_ = 0;

    bool useDmaBuf_ = false;
    bool faulted_ = false;
    bool aneFaulted_ = false;
    bool hasPendingKick_ = false;
    size_t activeM_ = 0;
    size_t activeSlot_ = 0;
    size_t nextSlot_ = 0;
    bool inForeign_ = false;

    void* inDevPtr_ = nullptr;
    void* outDevPtr_ = nullptr;
    std::array<SemSlot, kSemRingSlots> semRing_{};

    void* inMapPtr_ = nullptr;
    size_t inMapLen_ = 0;
    void* outMapPtr_ = nullptr;
    size_t outMapLen_ = 0;
    std::vector<uint8_t> hostRawScratch_;
    std::vector<uint16_t> hostF16Scratch_;
};

// Shared chunking + concurrent GPU+ANE split execution helper for both
// AuroraAneLinear and AuroraAneFrozenLinear.
hipError_t runSplitLinear(AneRuntimeProgram* prog, bool transposeWeight,
                          hipblasHandle_t blas,
                          const void* xDev, const void* gpuWeightsDev,
                          const void* gpuBiasDev, void* yDev,
                          hipDataType dtype, size_t m,
                          size_t inCols, size_t outCols,
                          AuroraAneSplitPolicy policy, double explicitAneShare,
                          hipStream_t stream) {
    if (m == 0) {
        return hipSuccess;
    }
    if (!xDev || !yDev || !isValidDtype(dtype)) {
        return hipErrorInvalidValue;
    }
    const size_t elemBytes = dtypeSize(dtype);
    auto rowPtrConst = [elemBytes](const void* base, size_t row, size_t width) -> const void* {
        return static_cast<const uint8_t*>(base) + row * width * elemBytes;
    };
    auto rowPtrMut = [elemBytes](void* base, size_t row, size_t width) -> void* {
        return static_cast<uint8_t*>(base) + row * width * elemBytes;
    };

    const bool canUseAne = prog && !prog->isFaulted() && policy != AURORA_ANE_SPLIT_GPU_ONLY;
    if (!canUseAne) {
        if (!blas || !gpuWeightsDev) {
            return hipErrorNotSupported;
        }
        return gpuLinearRows(blas, transposeWeight, xDev, gpuWeightsDev, gpuBiasDev, yDev,
                             dtype, m, inCols, outCols, stream);
    }

    const bool canSplit = blas != nullptr && gpuWeightsDev != nullptr;
    size_t aneRows = m;
    if (canSplit && policy != AURORA_ANE_SPLIT_FULL_ANE) {
        AuroraExternalInteropCaps caps{};
        const int hasGpuMatrixUnits =
            (auroraGetExternalInteropCaps(&caps) == hipSuccess && caps.hasCoopMat16x16x16) ? 1 : 0;
        const double defaultShare =
            auroraAneDefaultTokenShare(prog->chipFamily(), hasGpuMatrixUnits);
        aneRows = computeTokenSplitAneRows(prog->usesDmaBuf(), policy, defaultShare,
                                           explicitAneShare, prog->chunkM(),
                                           kDefaultGpuTile, kDefaultMinSplitRows, m);
    }

    if (aneRows == 0) {
        return gpuLinearRows(blas, transposeWeight, xDev, gpuWeightsDev, gpuBiasDev, yDev,
                             dtype, m, inCols, outCols, stream);
    }

    const size_t chunkM = prog->chunkM();
    const size_t launchCount = (aneRows + chunkM - 1u) / chunkM;
    size_t gpuCursor = aneRows;

    for (size_t idx = 0; idx < launchCount; ++idx) {
        const size_t aneStart = idx * chunkM;
        const size_t aneLen = std::min(chunkM, aneRows - aneStart);
        const size_t remainingGpu = m - gpuCursor;
        const size_t launchesLeft = launchCount - idx;
        size_t gpuLen = 0;
        if (remainingGpu > 0 && canSplit) {
            if (launchesLeft == 1) {
                gpuLen = remainingGpu;
            } else {
                const size_t raw = (remainingGpu + launchesLeft - 1u) / launchesLeft;
                gpuLen = std::min(remainingGpu,
                                  ((raw + kDefaultGpuTile - 1u) / kDefaultGpuTile) * kDefaultGpuTile);
            }
        }
        const size_t gpuStart = gpuCursor;

        // Phase 1: Kick ANE on [aneStart .. aneStart + aneLen).
        hipError_t aneRc = prog->kick(rowPtrConst(xDev, aneStart, inCols), dtype, aneLen, stream);
        if (aneRc != hipSuccess) {
            if (!canSplit) {
                return aneRc;
            }
            // ANE failed mid-flight; finish all remaining ANE + GPU rows on GPU.
            if (auto rc = gpuLinearRows(blas, transposeWeight,
                                        rowPtrConst(xDev, aneStart, inCols), gpuWeightsDev,
                                        gpuBiasDev, rowPtrMut(yDev, aneStart, outCols),
                                        dtype, aneRows - aneStart, inCols, outCols, stream)) {
                return rc;
            }
            if (gpuCursor < m) {
                return gpuLinearRows(blas, transposeWeight,
                                     rowPtrConst(xDev, gpuCursor, inCols), gpuWeightsDev,
                                     gpuBiasDev, rowPtrMut(yDev, gpuCursor, outCols),
                                     dtype, m - gpuCursor, inCols, outCols, stream);
            }
            return hipSuccess;
        }

        // Phase 2: Execute complementary GPU slice concurrently while ANE runs.
        if (gpuLen > 0) {
            if (auto rc = gpuLinearRows(blas, transposeWeight,
                                        rowPtrConst(xDev, gpuStart, inCols), gpuWeightsDev,
                                        gpuBiasDev, rowPtrMut(yDev, gpuStart, outCols),
                                        dtype, gpuLen, inCols, outCols, stream)) {
                // Still consume the pending ANE finish to leave state clean.
                (void)prog->finish(rowPtrMut(yDev, aneStart, outCols), dtype, aneLen, 0, stream);
                return rc;
            }
            gpuCursor += gpuLen;
        }

        // Phase 3: Join ANE output directly into [aneStart .. aneStart + aneLen).
        aneRc = prog->finish(rowPtrMut(yDev, aneStart, outCols), dtype, aneLen, 0, stream);
        if (aneRc != hipSuccess) {
            if (!canSplit) {
                return aneRc;
            }
            if (auto rc = gpuLinearRows(blas, transposeWeight,
                                        rowPtrConst(xDev, aneStart, inCols), gpuWeightsDev,
                                        gpuBiasDev, rowPtrMut(yDev, aneStart, outCols),
                                        dtype, aneRows - aneStart, inCols, outCols, stream)) {
                return rc;
            }
            if (gpuCursor < m) {
                return gpuLinearRows(blas, transposeWeight,
                                     rowPtrConst(xDev, gpuCursor, inCols), gpuWeightsDev,
                                     gpuBiasDev, rowPtrMut(yDev, gpuCursor, outCols),
                                     dtype, m - gpuCursor, inCols, outCols, stream);
            }
            return hipSuccess;
        }
    }

    if (gpuCursor < m && canSplit) {
        return gpuLinearRows(blas, transposeWeight,
                             rowPtrConst(xDev, gpuCursor, inCols), gpuWeightsDev,
                             gpuBiasDev, rowPtrMut(yDev, gpuCursor, outCols),
                             dtype, m - gpuCursor, inCols, outCols, stream);
    }
    return hipSuccess;
}

hipError_t createSubgraphInternal(size_t chunkM, size_t hidden, size_t ff,
                                  const void* gateHost, const void* upHost,
                                  const void* downHost, hipDataType weightDtype,
                                  AuroraAneQuant quant, int mode,
                                  auroraAneSubgraph_t* out);

} // namespace

struct AuroraAneLinear {
    std::unique_ptr<AneRuntimeProgram> prog;
};

struct AuroraAneSubgraph {
    std::unique_ptr<AneRuntimeProgram> prog;
};

struct AuroraAneFrozenLinear {
    size_t inFeatures = 0;
    size_t outFeatures = 0;
    size_t minAneTokens = 0;
    std::unique_ptr<AneRuntimeProgram> fwd;
    std::unique_ptr<AneRuntimeProgram> bwd;
};

namespace {

hipError_t createSubgraphInternal(size_t chunkM, size_t hidden, size_t ff,
                                  const void* gateHost, const void* upHost,
                                  const void* downHost, hipDataType weightDtype,
                                  AuroraAneQuant quant, int mode,
                                  auroraAneSubgraph_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (chunkM == 0 || hidden == 0 || ff == 0 || !upHost || !downHost ||
        (mode != 2 && !gateHost) || !isValidDtype(weightDtype) || !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }

    AuroraAneDeviceInfo info{};
    if (auto rc = auroraAneGetDeviceInfo(&info)) {
        return rc;
    }
    if (!info.available || !info.compiledWithLilyAne) {
        return hipErrorNotSupported;
    }

    PreparedWeights gateW;
    PreparedWeights upW;
    PreparedWeights downW;
    if (mode != 2) {
        if (auto rc = prepareWeights(gateHost, nullptr, ff, hidden, weightDtype, quant, gateW)) {
            return rc;
        }
    }
    if (auto rc = prepareWeights(upHost, nullptr, ff, hidden, weightDtype, quant, upW)) {
        return rc;
    }
    if (auto rc = prepareWeights(downHost, nullptr, hidden, ff, weightDtype, quant, downW)) {
        return rc;
    }

    CompiledHwx hwx;
    hipError_t compileRc = hipErrorInvalidValue;
    if (mode == 0) {
        compileRc = CompiledHwx::compileSwigluFfn(info.chipFamily, chunkM, hidden, ff,
                                                  gateW.asDesc(), upW.asDesc(), downW.asDesc(), hwx);
    } else if (mode == 1) {
        compileRc = CompiledHwx::compileGegluFfn(info.chipFamily, chunkM, hidden, ff,
                                                 gateW.asDesc(), upW.asDesc(), downW.asDesc(), hwx);
    } else {
        compileRc = CompiledHwx::compileGeluMlp(info.chipFamily, chunkM, hidden, ff,
                                                upW.asDesc(), downW.asDesc(), hwx);
    }
    if (compileRc != hipSuccess) {
        return compileRc;
    }

    std::unique_ptr<AneRuntimeProgram> prog;
    if (auto rc = AneRuntimeProgram::create(info, hwx, chunkM, hidden, hidden, prog)) {
        return rc;
    }
    auto* handle = new AuroraAneSubgraph{std::move(prog)};
    *out = handle;
    return hipSuccess;
}

} // namespace

extern "C" {

int auroraAneAvailable(void) {
    AuroraAneDeviceInfo info{};
    if (auroraAneGetDeviceInfo(&info) != hipSuccess) {
        return 0;
    }
    return (info.available && info.compiledWithLilyAne) ? 1 : 0;
}

hipError_t auroraAneGetDeviceInfo(AuroraAneDeviceInfo* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = AuroraAneDeviceInfo{};
    out->compiledWithLilyAne = kCompiledWithLilyAne ? 1 : 0;
    if (!kCompiledWithLilyAne) {
        return hipSuccess;
    }

    DeviceInfoRecord dev{};
    if (!getCachedAneDevice(dev)) {
        return hipSuccess;
    }

    out->available = 1;
    std::snprintf(out->devicePath, sizeof(out->devicePath), "%s", dev.path);
    out->abiVersion = dev.abi_version;
    out->chipFamily = dev.chip_family;
    out->tileCount = dev.tile_count;
    out->supportsDmaBufSync = queryDmaBufSyncUsable(dev) ? 1 : 0;
    out->supportsExternalSurfaces = dev.supports_h16_external_surfaces ? 1 : 0;
    out->dropsReplaySnapshot = dev.drops_h16_replay_snapshot ? 1 : 0;
    return hipSuccess;
}

hipError_t auroraAneLinearCreate(size_t chunkM, size_t k, size_t n, const void* weightsHost,
                                 const void* biasHost, hipDataType weightDtype,
                                 AuroraAneQuant quant, auroraAneLinear_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (chunkM == 0 || k == 0 || n == 0 || !weightsHost ||
        !isValidDtype(weightDtype) || !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }

    AuroraAneDeviceInfo info{};
    if (auto rc = auroraAneGetDeviceInfo(&info)) {
        return rc;
    }
    if (!info.available || !info.compiledWithLilyAne) {
        return hipErrorNotSupported;
    }

    PreparedWeights w;
    if (auto rc = prepareWeights(weightsHost, biasHost, n, k, weightDtype, quant, w)) {
        return rc;
    }
    CompiledHwx hwx;
    if (auto rc = compileLinearHwx(info.chipFamily, chunkM, w, hwx)) {
        return rc;
    }
    std::unique_ptr<AneRuntimeProgram> prog;
    if (auto rc = AneRuntimeProgram::create(info, hwx, chunkM, k, n, prog)) {
        return rc;
    }
    *out = new AuroraAneLinear{std::move(prog)};
    return hipSuccess;
}

void auroraAneLinearDestroy(auroraAneLinear_t linear) {
    delete linear;
}

size_t auroraAneLinearResidentBytes(const auroraAneLinear_t linear) {
    return (linear && linear->prog) ? linear->prog->residentBytes() : 0u;
}

int auroraAneLinearUsesDmaBuf(const auroraAneLinear_t linear) {
    return (linear && linear->prog && linear->prog->usesDmaBuf()) ? 1 : 0;
}

size_t auroraAneLinearChunkM(const auroraAneLinear_t linear) {
    return (linear && linear->prog) ? linear->prog->chunkM() : 0u;
}

hipError_t auroraAneLinearKick(auroraAneLinear_t linear, const void* xDev, hipDataType dtype,
                               size_t m, hipStream_t stream) {
    if (!linear || !linear->prog) {
        return hipErrorInvalidValue;
    }
    return linear->prog->kick(xDev, dtype, m, stream);
}

hipError_t auroraAneLinearFinish(auroraAneLinear_t linear, void* yDev, hipDataType dtype, size_t m,
                                 int accumulate, hipStream_t stream) {
    if (!linear || !linear->prog) {
        return hipErrorInvalidValue;
    }
    return linear->prog->finish(yDev, dtype, m, accumulate, stream);
}

hipError_t auroraAneLinearForward(auroraAneLinear_t linear, hipblasHandle_t blas,
                                  const void* xDev, const void* gpuWeightsDev,
                                  const void* gpuBiasDev, void* yDev, hipDataType dtype, size_t m,
                                  AuroraAneSplitPolicy policy, double explicitAneShare,
                                  hipStream_t stream) {
    if (!linear || !linear->prog) {
        return hipErrorInvalidValue;
    }
    return runSplitLinear(linear->prog.get(), /*transposeWeight=*/false, blas,
                          xDev, gpuWeightsDev, gpuBiasDev, yDev, dtype, m,
                          linear->prog->inChannels(), linear->prog->outChannels(),
                          policy, explicitAneShare, stream);
}

hipError_t auroraAneSubgraphCreateSwiglu(size_t chunkM, size_t hidden, size_t ff,
                                         const void* gateHost, const void* upHost,
                                         const void* downHost, hipDataType weightDtype,
                                         AuroraAneQuant quant, auroraAneSubgraph_t* out) {
    return createSubgraphInternal(chunkM, hidden, ff, gateHost, upHost, downHost,
                                  weightDtype, quant, /*mode=*/0, out);
}

hipError_t auroraAneSubgraphCreateGeglu(size_t chunkM, size_t hidden, size_t ff,
                                        const void* gateHost, const void* upHost,
                                        const void* downHost, hipDataType weightDtype,
                                        AuroraAneQuant quant, auroraAneSubgraph_t* out) {
    return createSubgraphInternal(chunkM, hidden, ff, gateHost, upHost, downHost,
                                  weightDtype, quant, /*mode=*/1, out);
}

hipError_t auroraAneSubgraphCreateGeluMlp(size_t chunkM, size_t hidden, size_t ff,
                                          const void* upHost, const void* downHost,
                                          hipDataType weightDtype, AuroraAneQuant quant,
                                          auroraAneSubgraph_t* out) {
    return createSubgraphInternal(chunkM, hidden, ff, nullptr, upHost, downHost,
                                  weightDtype, quant, /*mode=*/2, out);
}

void auroraAneSubgraphDestroy(auroraAneSubgraph_t sub) {
    delete sub;
}

size_t auroraAneSubgraphResidentBytes(const auroraAneSubgraph_t sub) {
    return (sub && sub->prog) ? sub->prog->residentBytes() : 0u;
}

hipError_t auroraAneSubgraphKick(auroraAneSubgraph_t sub, const void* xDev, hipDataType dtype,
                                 size_t m, hipStream_t stream) {
    if (!sub || !sub->prog) {
        return hipErrorInvalidValue;
    }
    return sub->prog->kick(xDev, dtype, m, stream);
}

hipError_t auroraAneSubgraphFinish(auroraAneSubgraph_t sub, void* yDev, hipDataType dtype, size_t m,
                                   int accumulate, hipStream_t stream) {
    if (!sub || !sub->prog) {
        return hipErrorInvalidValue;
    }
    return sub->prog->finish(yDev, dtype, m, accumulate, stream);
}

hipError_t auroraAneFrozenLinearCreate(size_t chunkM, size_t inFeatures, size_t outFeatures,
                                       const void* weightsHost, const void* biasHost,
                                       hipDataType weightDtype, AuroraAneQuant quant,
                                       int compileBackwardTranspose, size_t minAneTokens,
                                       auroraAneFrozenLinear_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (chunkM == 0 || inFeatures == 0 || outFeatures == 0 || !weightsHost ||
        !isValidDtype(weightDtype) || !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }

    auto handle = std::make_unique<AuroraAneFrozenLinear>();
    handle->inFeatures = inFeatures;
    handle->outFeatures = outFeatures;
    handle->minAneTokens = minAneTokens;

    AuroraAneDeviceInfo info{};
    if (auroraAneGetDeviceInfo(&info) == hipSuccess &&
        info.available && info.compiledWithLilyAne) {
        PreparedWeights fwdW;
        if (prepareWeights(weightsHost, biasHost, outFeatures, inFeatures,
                           weightDtype, quant, fwdW) == hipSuccess) {
            CompiledHwx fwdHwx;
            if (compileLinearHwx(info.chipFamily, chunkM, fwdW, fwdHwx) == hipSuccess) {
                (void)AneRuntimeProgram::create(info, fwdHwx, chunkM, inFeatures,
                                                outFeatures, handle->fwd);
            }
        }
        if (compileBackwardTranspose != 0 && handle->fwd) {
            const std::vector<float> wf32 =
                convertHostToFloat(weightsHost, outFeatures * inFeatures, weightDtype);
            const std::vector<float> wt32 =
                transposeMatrixF32(wf32, outFeatures, inFeatures);
            PreparedWeights bwdW;
            if (prepareWeightsFromF32(wt32, inFeatures, outFeatures, quant, bwdW) == hipSuccess) {
                CompiledHwx bwdHwx;
                if (compileLinearHwx(info.chipFamily, chunkM, bwdW, bwdHwx) == hipSuccess) {
                    (void)AneRuntimeProgram::create(info, bwdHwx, chunkM, outFeatures,
                                                    inFeatures, handle->bwd);
                }
            }
        }
    }

    *out = handle.release();
    return hipSuccess;
}

void auroraAneFrozenLinearDestroy(auroraAneFrozenLinear_t fl) {
    delete fl;
}

hipError_t auroraAneFrozenLinearForward(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                        const void* xDev, const void* gpuWeightsDev,
                                        const void* gpuBiasDev, void* yDev, hipDataType dtype,
                                        size_t tokens, AuroraAneSplitPolicy policy,
                                        double explicitAneShare, hipStream_t stream) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    AneRuntimeProgram* prog =
        (fl->fwd && tokens >= fl->minAneTokens) ? fl->fwd.get() : nullptr;
    return runSplitLinear(prog, /*transposeWeight=*/false, blas,
                          xDev, gpuWeightsDev, gpuBiasDev, yDev, dtype, tokens,
                          fl->inFeatures, fl->outFeatures, policy, explicitAneShare, stream);
}

hipError_t auroraAneFrozenLinearBackwardInput(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                              const void* dyDev, const void* gpuWeightsDev,
                                              void* dxDev, hipDataType dtype, size_t tokens,
                                              AuroraAneSplitPolicy policy, double explicitAneShare,
                                              hipStream_t stream) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    AneRuntimeProgram* prog =
        (fl->bwd && tokens >= fl->minAneTokens) ? fl->bwd.get() : nullptr;
    return runSplitLinear(prog, /*transposeWeight=*/true, blas,
                          dyDev, gpuWeightsDev, /*gpuBiasDev=*/nullptr, dxDev, dtype, tokens,
                          fl->outFeatures, fl->inFeatures, policy, explicitAneShare, stream);
}

} // extern "C"
