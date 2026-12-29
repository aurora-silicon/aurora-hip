// SPDX-License-Identifier: MIT
// Host-side QLoRA dispatch: validation, dual-regime GEMV vs tiled strip
// dequantization + hipblasGemmEx, and cached per-device 32 MiB scratch slab.
#define AURORA_QLORA_INTERNAL
#include <algorithm>
#include <aurora/qlora.h>
#include <climits>
#include <cstdint>
#include <mutex>
#include <unordered_map>

using namespace aurora::qlora;

namespace {
using I = int64_t;
using D = hipDataType;
using S = hipStream_t;
using E = hipError_t;

constexpr E kInvalid = hipErrorInvalidValue;
constexpr size_t kDefaultScratchBytes = size_t(32) << 20; // 32 MiB per device
constexpr I kDirectTokenLimit = 8;

bool validFpDtype(D d) { return d == HIP_R_32F || d == HIP_R_16F || d == HIP_R_16BF; }

size_t elemBytes(D d) {
    switch (d) {
    case HIP_R_32F:
        return 4;
    case HIP_R_16F:
    case HIP_R_16BF:
        return 2;
    default:
        return 0;
    }
}

bool validBlockSize(int blockSize) { return blockSize == 64 || blockSize == 128; }
bool validFormat(int format) {
    return format == AURORA_QLORA_NF4 || format == AURORA_QLORA_INT4;
}

bool fitsMul(I a, I b, I bytes = 4) {
    if (a < 0 || b < 0 || bytes <= 0)
        return false;
    if (a == 0 || b == 0)
        return true;
    return a <= (INT64_MAX / bytes) / b;
}

E mapBlasStatus(hipblasStatus_t st) {
    switch (st) {
    case HIPBLAS_STATUS_SUCCESS:
        return hipSuccess;
    case HIPBLAS_STATUS_NOT_INITIALIZED:
    case HIPBLAS_STATUS_HANDLE_IS_NULLPTR:
        return hipErrorInvalidHandle;
    case HIPBLAS_STATUS_ALLOC_FAILED:
        return hipErrorOutOfMemory;
    case HIPBLAS_STATUS_INVALID_VALUE:
    case HIPBLAS_STATUS_INVALID_ENUM:
        return hipErrorInvalidValue;
    case HIPBLAS_STATUS_NOT_SUPPORTED:
        return hipErrorNotSupported;
    default:
        return hipErrorUnknown;
    }
}

template <class... A> E launch(Kernel k, D d, I blocks, S stream, A... args) {
    if (blocks <= 0)
        return hipSuccess;
    void* params[] = {&args...};
    return hipLaunchKernel(kernel(k, d), dim3(unsigned(std::min<I>(65535, blocks))), dim3(kBlock),
                           params, 0, stream);
}

E launchDequantStrip(const uint8_t* packed, const float* scales, void* dst, D dtype, I elemStart,
                     I count, int blockSize, int format, S stream) {
    if (count <= 0)
        return hipSuccess;
    const uintptr_t packedAddr = reinterpret_cast<uintptr_t>(packed + (elemStart >> 1));
    const uintptr_t dstAddr = reinterpret_cast<uintptr_t>(dst);
    I workItems = count >> 1;
    if (((elemStart & 15) == 0) && ((count & 15) == 0) && ((packedAddr & 7u) == 0u) &&
        ((dstAddr & 15u) == 0u)) {
        workItems = count >> 4;
    } else if (((elemStart & 7) == 0) && ((count & 7) == 0) && ((packedAddr & 3u) == 0u) &&
               ((dstAddr & 15u) == 0u)) {
        workItems = count >> 3;
    }
    I blocks = (workItems + kBlock - 1) / kBlock;
    return launch(DequantizeStrip, dtype, blocks, stream, packed, scales, dst, elemStart, count,
                  blockSize, format);
}

E launchDirectForward(const void* x, const uint8_t* wPacked, const float* wScales, const void* bias,
                      void* y, D dtype, I tokens, I outFeatures, I inFeatures, int blockSize,
                      int format, S stream) {
    const size_t eb = elemBytes(dtype);
    constexpr I kWarps = kBlock / 32;
    const I blocks = (outFeatures + kWarps - 1) / kWarps;
    for (I t0 = 0; t0 < tokens; t0 += kDirectTokenLimit) {
        const I chunk = std::min<I>(kDirectTokenLimit, tokens - t0);
        const void* xSlice = static_cast<const uint8_t*>(x) + size_t(t0 * inFeatures) * eb;
        void* ySlice = static_cast<uint8_t*>(y) + size_t(t0 * outFeatures) * eb;
        if (auto e = launch(GemvForward, dtype, blocks, stream, xSlice, wPacked, wScales, bias,
                            ySlice, chunk, outFeatures, inFeatures, blockSize, format))
            return e;
    }
    return hipSuccess;
}

E launchDirectBackward(const void* dy, const uint8_t* wPacked, const float* wScales, void* dx,
                       D dtype, I tokens, I outFeatures, I inFeatures, int blockSize, int format,
                       S stream) {
    const size_t eb = elemBytes(dtype);
    const I numPairs = inFeatures >> 1;
    const I blocks = (numPairs + kBlock - 1) / kBlock;
    for (I t0 = 0; t0 < tokens; t0 += kDirectTokenLimit) {
        const I chunk = std::min<I>(kDirectTokenLimit, tokens - t0);
        const void* dySlice = static_cast<const uint8_t*>(dy) + size_t(t0 * outFeatures) * eb;
        void* dxSlice = static_cast<uint8_t*>(dx) + size_t(t0 * inFeatures) * eb;
        if (auto e = launch(GemvBackward, dtype, blocks, stream, dySlice, wPacked, wScales,
                            dxSlice, chunk, outFeatures, inFeatures, blockSize, format))
            return e;
    }
    return hipSuccess;
}

struct ScratchEntry {
    void* ptr = nullptr;
    size_t bytes = 0;
};

struct ScratchCache {
    std::mutex mu;
    std::unordered_map<int, ScratchEntry> byDevice;
};

ScratchCache& scratchCache() {
    static ScratchCache cache;
    return cache;
}

// Resolves the scratch slab to use. If userScratch is null, uses/allocates the
// per-device 32 MiB cache unless the stream is actively capturing and no cache
// has been allocated yet (in which case *useDirectFallback = true).
E acquireScratch(void* userScratch, size_t userBytes, S stream, void*& outPtr, size_t& outBytes,
                 bool& useDirectFallback) {
    useDirectFallback = false;
    if (userScratch != nullptr) {
        outPtr = userScratch;
        outBytes = userBytes;
        return hipSuccess;
    }
    int dev = 0;
    if (auto e = hipGetDevice(&dev))
        return e;

    auto& cache = scratchCache();
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        auto it = cache.byDevice.find(dev);
        if (it != cache.byDevice.end() && it->second.ptr != nullptr) {
            outPtr = it->second.ptr;
            outBytes = it->second.bytes;
            return hipSuccess;
        }
    }

    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (auto e = hipStreamIsCapturing(stream, &capture))
        return e;
    if (capture != hipStreamCaptureStatusNone) {
        useDirectFallback = true;
        outPtr = nullptr;
        outBytes = 0;
        return hipSuccess;
    }

    std::lock_guard<std::mutex> lock(cache.mu);
    auto& entry = cache.byDevice[dev];
    if (entry.ptr == nullptr) {
        void* p = nullptr;
        if (auto e = hipMalloc(&p, kDefaultScratchBytes))
            return e;
        entry.ptr = p;
        entry.bytes = kDefaultScratchBytes;
    }
    outPtr = entry.ptr;
    outBytes = entry.bytes;
    return hipSuccess;
}

// Chooses a strip height (in rows of W) that fits in scratchBytes, preferring
// multiples of 64 so every strip hits direct cooperative-matrix GEMM tiles.
I chooseStripRows(I outFeatures, I inFeatures, size_t eb, size_t scratchBytes) {
    const size_t rowBytes = size_t(inFeatures) * eb;
    if (rowBytes == 0)
        return 0;
    const I maxRows = I(scratchBytes / rowBytes);
    if (maxRows <= 0)
        return 0;
    if (maxRows >= outFeatures)
        return outFeatures;
    if (maxRows >= 64) {
        I maxTile = (maxRows / 64) * 64;
        if (outFeatures % 64 == 0) {
            I strips = (outFeatures + maxTile - 1) / maxTile;
            I balanced = (((outFeatures / 64) + strips - 1) / strips) * 64;
            if (balanced >= 64 && balanced <= maxTile)
                return balanced;
        }
        return maxTile;
    }
    if (maxRows >= 16)
        return (maxRows / 16) * 16;
    return maxRows;
}

// RAII guard for hipblas handle stream & pointer mode without triggering
// stream synchronization when the handle is already configured on `stream`.
struct BlasGuard {
    hipblasHandle_t blas = nullptr;
    hipStream_t prevStream = nullptr;
    hipblasPointerMode_t prevMode = HIPBLAS_POINTER_MODE_HOST;
    bool changedStream = false;
    bool changedMode = false;
    bool capturing = false;

    E bind(hipblasHandle_t h, S stream) {
        blas = h;
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        if (auto e = hipStreamIsCapturing(stream, &status))
            return e;
        capturing = (status != hipStreamCaptureStatusNone);

        if (auto st = hipblasGetStream(blas, &prevStream); st != HIPBLAS_STATUS_SUCCESS)
            return mapBlasStatus(st);
        if (prevStream != stream) {
            if (auto st = hipblasSetStream(blas, stream); st != HIPBLAS_STATUS_SUCCESS)
                return mapBlasStatus(st);
            changedStream = true;
        }
        if (auto st = hipblasGetPointerMode(blas, &prevMode); st != HIPBLAS_STATUS_SUCCESS)
            return mapBlasStatus(st);
        if (prevMode != HIPBLAS_POINTER_MODE_HOST) {
            if (auto st = hipblasSetPointerMode(blas, HIPBLAS_POINTER_MODE_HOST);
                st != HIPBLAS_STATUS_SUCCESS)
                return mapBlasStatus(st);
            changedMode = true;
        }
        return hipSuccess;
    }

    ~BlasGuard() {
        if (!blas)
            return;
        if (changedMode)
            hipblasSetPointerMode(blas, prevMode);
        if (changedStream && !capturing)
            hipblasSetStream(blas, prevStream);
    }
};
} // namespace

extern "C" {

E auroraQloraQuantize(const void* src, uint8_t* packed, float* scales, D dtype, I rows, I cols,
                      int blockSize, int format, S stream) {
    if (!validFpDtype(dtype) || !validBlockSize(blockSize) || !validFormat(format) ||
        !fitsMul(rows, cols, I(elemBytes(dtype))))
        return kInvalid;
    const I total = rows * cols;
    if (total == 0)
        return hipSuccess;
    if (!src || !packed || !scales || (cols & 1) != 0 || (total % blockSize) != 0)
        return kInvalid;

    const I totalBlocks = total / blockSize;
    const I blocksPerWG = (blockSize == 128) ? (kBlock / 32) : (kBlock / 16);
    const I grid = (totalBlocks + blocksPerWG - 1) / blocksPerWG;
    return launch(Quantize, dtype, grid, stream, src, packed, scales, totalBlocks, blockSize,
                  format);
}

E auroraQloraDequantize(const uint8_t* packed, const float* scales, void* dst, D dtype, I rows,
                        I cols, int blockSize, int format, S stream) {
    if (!validFpDtype(dtype) || !validBlockSize(blockSize) || !validFormat(format) ||
        !fitsMul(rows, cols, I(elemBytes(dtype))))
        return kInvalid;
    const I total = rows * cols;
    if (total == 0)
        return hipSuccess;
    if (!packed || !scales || !dst || (cols & 1) != 0 || (total % blockSize) != 0)
        return kInvalid;

    return launchDequantStrip(packed, scales, dst, dtype, 0, total, blockSize, format, stream);
}

E auroraQloraLinearForward(hipblasHandle_t blas, const void* x, const uint8_t* wPacked,
                           const float* wScales, const void* bias, void* y, D dtype, I tokens,
                           I outFeatures, I inFeatures, int blockSize, int format, void* scratch,
                           size_t scratchBytes, S stream) {
    const size_t eb = elemBytes(dtype);
    if (!blas || !validFpDtype(dtype) || !validBlockSize(blockSize) || !validFormat(format) ||
        !fitsMul(outFeatures, inFeatures, I(eb)) || !fitsMul(tokens, inFeatures, I(eb)) ||
        !fitsMul(tokens, outFeatures, I(eb)))
        return kInvalid;
    if (tokens == 0 || outFeatures == 0)
        return hipSuccess;
    if (inFeatures == 0) {
        if (!y)
            return kInvalid;
        if (auto e = hipMemsetAsync(y, 0, size_t(tokens * outFeatures) * eb, stream))
            return e;
        if (bias)
            return launch(AddBias, dtype, tokens, stream, y, bias, tokens, outFeatures);
        return hipSuccess;
    }

    const I weightElems = outFeatures * inFeatures;
    if (!x || !wPacked || !wScales || !y || (inFeatures & 1) != 0 || (weightElems % blockSize) != 0)
        return kInvalid;

    // Regime 1: Decode / tiny batch -> direct fused dequant-in-registers GEMV (zero scratch).
    if (tokens <= kDirectTokenLimit) {
        return launchDirectForward(x, wPacked, wScales, bias, y, dtype, tokens, outFeatures,
                                   inFeatures, blockSize, format, stream);
    }

    // Regime 2: Training batch -> tiled row-strip dequantization + hipblasGemmEx.
    if (tokens > INT_MAX || outFeatures > INT_MAX || inFeatures > INT_MAX)
        return kInvalid;

    void* slab = nullptr;
    size_t slabBytes = 0;
    bool directFallback = false;
    if (auto e = acquireScratch(scratch, scratchBytes, stream, slab, slabBytes, directFallback))
        return e;
    if (directFallback) {
        return launchDirectForward(x, wPacked, wScales, bias, y, dtype, tokens, outFeatures,
                                   inFeatures, blockSize, format, stream);
    }

    const I tileO = chooseStripRows(outFeatures, inFeatures, eb, slabBytes);
    if (tileO <= 0)
        return kInvalid;

    BlasGuard guard;
    if (auto e = guard.bind(blas, stream))
        return e;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    uint8_t* yBytes = static_cast<uint8_t*>(y);

    // Row-major Y[T, O] = X[T, I] @ W[O, I]^T
    // Col-major Y^T[O, T] = W_strip_cm^T[tileO, I] @ X_cm[I, T]
    for (I o0 = 0; o0 < outFeatures; o0 += tileO) {
        const I curO = std::min<I>(tileO, outFeatures - o0);
        if (auto e = launchDequantStrip(wPacked, wScales, slab, dtype, o0 * inFeatures,
                                        curO * inFeatures, blockSize, format, stream))
            return e;
        void* ySlice = yBytes + size_t(o0) * eb;
        hipblasStatus_t st = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(curO), int(tokens),
                                           int(inFeatures), &alpha, slab, dtype, int(inFeatures), x,
                                           dtype, int(inFeatures), &beta, ySlice, dtype,
                                           int(outFeatures), HIPBLAS_COMPUTE_32F,
                                           HIPBLAS_GEMM_DEFAULT);
        if (st != HIPBLAS_STATUS_SUCCESS)
            return mapBlasStatus(st);
    }

    if (bias != nullptr) {
        if (auto e = launch(AddBias, dtype, tokens, stream, y, bias, tokens, outFeatures))
            return e;
    }
    return hipSuccess;
}

E auroraQloraLinearBackwardInput(hipblasHandle_t blas, const void* dy, const uint8_t* wPacked,
                                 const float* wScales, void* dx, D dtype, I tokens, I outFeatures,
                                 I inFeatures, int blockSize, int format, void* scratch,
                                 size_t scratchBytes, S stream) {
    const size_t eb = elemBytes(dtype);
    if (!blas || !validFpDtype(dtype) || !validBlockSize(blockSize) || !validFormat(format) ||
        !fitsMul(outFeatures, inFeatures, I(eb)) || !fitsMul(tokens, inFeatures, I(eb)) ||
        !fitsMul(tokens, outFeatures, I(eb)))
        return kInvalid;
    if (tokens == 0 || inFeatures == 0)
        return hipSuccess;
    if (outFeatures == 0) {
        if (!dx)
            return kInvalid;
        return hipMemsetAsync(dx, 0, size_t(tokens * inFeatures) * eb, stream);
    }

    const I weightElems = outFeatures * inFeatures;
    if (!dy || !wPacked || !wScales || !dx || (inFeatures & 1) != 0 ||
        (weightElems % blockSize) != 0)
        return kInvalid;

    // Regime 1: Decode / tiny batch -> direct fused dequant-in-registers backward (zero scratch).
    if (tokens <= kDirectTokenLimit) {
        return launchDirectBackward(dy, wPacked, wScales, dx, dtype, tokens, outFeatures,
                                    inFeatures, blockSize, format, stream);
    }

    // Regime 2: Training batch -> tiled K-strip dequantization + hipblasGemmEx accumulation.
    if (tokens > INT_MAX || outFeatures > INT_MAX || inFeatures > INT_MAX)
        return kInvalid;

    void* slab = nullptr;
    size_t slabBytes = 0;
    bool directFallback = false;
    if (auto e = acquireScratch(scratch, scratchBytes, stream, slab, slabBytes, directFallback))
        return e;
    if (directFallback) {
        return launchDirectBackward(dy, wPacked, wScales, dx, dtype, tokens, outFeatures,
                                    inFeatures, blockSize, format, stream);
    }

    const I tileK = chooseStripRows(outFeatures, inFeatures, eb, slabBytes);
    if (tileK <= 0)
        return kInvalid;

    BlasGuard guard;
    if (auto e = guard.bind(blas, stream))
        return e;

    const float alpha = 1.0f;
    const uint8_t* dyBytes = static_cast<const uint8_t*>(dy);

    // Row-major dX[T, I] = sum_s dY[T, o0:o0+tileK] @ W[o0:o0+tileK, I]
    // Col-major dX^T[I, T] = sum_s W_strip_cm[I, tileK] @ dY_slice_cm[tileK, T]
    for (I o0 = 0; o0 < outFeatures; o0 += tileK) {
        const I curK = std::min<I>(tileK, outFeatures - o0);
        if (auto e = launchDequantStrip(wPacked, wScales, slab, dtype, o0 * inFeatures,
                                        curK * inFeatures, blockSize, format, stream))
            return e;
        const float beta = (o0 == 0) ? 0.0f : 1.0f;
        const void* dySlice = dyBytes + size_t(o0) * eb;
        hipblasStatus_t st = hipblasGemmEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, int(inFeatures),
                                           int(tokens), int(curK), &alpha, slab, dtype,
                                           int(inFeatures), dySlice, dtype, int(outFeatures), &beta,
                                           dx, dtype, int(inFeatures), HIPBLAS_COMPUTE_32F,
                                           HIPBLAS_GEMM_DEFAULT);
        if (st != HIPBLAS_STATUS_SUCCESS)
            return mapBlasStatus(st);
    }
    return hipSuccess;
}

E auroraQloraFreeCache(void) {
    auto& cache = scratchCache();
    std::lock_guard<std::mutex> lock(cache.mu);
    E firstErr = hipSuccess;
    int origDev = 0;
    bool haveOrig = (hipGetDevice(&origDev) == hipSuccess);
    for (auto& kv : cache.byDevice) {
        if (kv.second.ptr != nullptr) {
            if (haveOrig && kv.first != origDev)
                (void)hipSetDevice(kv.first);
            E e = hipFree(kv.second.ptr);
            if (e != hipSuccess && firstErr == hipSuccess)
                firstErr = e;
            kv.second.ptr = nullptr;
            kv.second.bytes = 0;
        }
    }
    cache.byDevice.clear();
    if (haveOrig)
        (void)hipSetDevice(origDev);
    return firstErr;
}

} // extern "C"
