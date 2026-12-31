// SPDX-License-Identifier: MIT
// NVFP4 block-16 (E2M1 + unsigned E4M3FN) quantization, dequantization,
// 256-point orthonormal Walsh-Hadamard hardened transforms, and linear GEMM.
#include <aurora/nvfp4.h>
#include <hipblas/hipblas.h>
#include "nvfp4_shaders.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
using namespace aurora::nvfp4_spv;

constexpr int64_t kStripMinM = 32;
constexpr size_t kMaxCachedHandlesPerDev = 32;

bool coopDisabled() {
    const char* env = std::getenv("AURORA_HIP_DISABLE_COOPMAT");
    return env && std::strcmp(env, "0") != 0;
}

bool stripEnabled() {
    const char* env = std::getenv("AURORA_HIP_NVFP4_STRIP");
    return !env || std::strcmp(env, "0") != 0;
}

int dtypeIndex(hipDataType dtype) {
    switch (dtype) {
    case HIP_R_32F:
        return 0;
    case HIP_R_16F:
        return 1;
    case HIP_R_16BF:
        return 2;
    default:
        return -1;
    }
}

size_t dtypeBytes(hipDataType dtype) {
    return dtype == HIP_R_32F ? 4u : 2u;
}

bool validSpan(const void* ptr, size_t bytes, size_t alignment, bool* aligned16 = nullptr) {
    if (aligned16) *aligned16 = false;
    if (!bytes) return true;
    if (!ptr || uintptr_t(ptr) % alignment != 0) return false;
    void* base = nullptr;
    size_t size = 0;
    if (hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
        return false;
    const size_t off = uintptr_t(ptr) - uintptr_t(base);
    if (bytes > size || off > size - bytes) return false;
    if (aligned16) *aligned16 = ((uintptr_t(ptr) & 15u) == 0u) && ((off & 15u) == 0u);
    return true;
}

// Reserve headroom for Vulkan minStorageBufferOffsetAlignment subview prefixes
// added in 32-bit element indices inside the shaders.
constexpr uint64_t kMaxNvfp4Elems = uint64_t(UINT32_MAX) - 65536u;

bool fitsU32Mul(int64_t a, int64_t b) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) return true;
    return a <= int64_t(UINT32_MAX) / b;
}

bool fitsCapMul(int64_t a, int64_t b, uint64_t cap = kMaxNvfp4Elems) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) return true;
    return uint64_t(a) <= cap / uint64_t(b);
}

bool validNvfp4Params(int64_t rows, int64_t cols, int64_t align) {
    if (rows < 0 || cols <= 0 || cols % align != 0) return false;
    if (rows > INT32_MAX || cols > INT32_MAX) return false;
    return fitsCapMul(rows, cols);
}

bool grid1D(uint64_t items, dim3& out) {
    constexpr uint64_t kMax = 65535u;
    if (items > kMax * kMax) return false;
    const uint32_t x = uint32_t(std::min<uint64_t>(kMax, std::max<uint64_t>(1u, items)));
    const uint64_t y = (items + x - 1u) / x;
    if (y > kMax) return false;
    out = dim3(x, uint32_t(std::max<uint64_t>(1u, y)), 1u);
    return true;
}

bool hasSubgroupBasic(const aurora::CoopMatrixCaps& caps) {
    return caps.subgroupSize == 32 || caps.subgroupSize == 64;
}

hipError_t mapBlasStatus(hipblasStatus_t st) {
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

struct StreamKey {
    int dev = 0;
    hipStream_t stream = nullptr;
    std::thread::id tid{};
    bool operator==(const StreamKey& o) const {
        return dev == o.dev && stream == o.stream && tid == o.tid;
    }
};

StreamKey makeStreamKey(int dev, hipStream_t stream) {
    if (stream == hipStreamLegacy) stream = nullptr;
    std::thread::id tid{};
    if (stream == hipStreamPerThread) tid = std::this_thread::get_id();
    return StreamKey{dev, stream, tid};
}

struct StreamKeyHash {
    size_t operator()(const StreamKey& k) const {
        const size_t h1 = std::hash<int>{}(k.dev);
        const size_t h2 = std::hash<const void*>{}(k.stream);
        const size_t h3 = std::hash<std::thread::id>{}(k.tid);
        size_t h = h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6u) + (h1 >> 2u));
        return h ^ (h3 + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
    }
};

struct Nvfp4DeviceState {
    void* slab = nullptr;
    size_t slabBytes = 0;
    unsigned slabId = 0;
    hipEvent_t lastDone = nullptr;
    StreamKey lastStream{};
    bool hasLastWork = false;
    std::unordered_map<StreamKey, hipblasHandle_t, StreamKeyHash> handles;
    hipblasHandle_t overflowHandle = nullptr;
};

struct Nvfp4StripCache {
    std::mutex mu;
    std::unordered_map<int, Nvfp4DeviceState> byDevice;
};

// Intentionally leaked on process teardown so static destructors never invoke
// hipFree / hipblasDestroy after the HIP runtime has shut down.
Nvfp4StripCache& stripCache() {
    static Nvfp4StripCache cache;
    return cache;
}

// Choose strip height (in output rows of W) fitting inside `scratchBytes`,
// preferring multiples of 64 for aligned direct-NAX tiles and guaranteeing
// 4-byte alignment of `wScales + n0 * (k / 16)` on multi-strip boundaries.
int64_t chooseNvfp4StripRows(int64_t n, int64_t k, size_t eb, size_t scratchBytes) {
    const size_t rowBytes = size_t(k) * eb;
    if (rowBytes == 0) return 0;
    const int64_t maxRows = int64_t(scratchBytes / rowBytes);
    if (maxRows <= 0) return 0;
    if (maxRows >= n) return n;
    if (maxRows >= 64) {
        const int64_t maxTile = (maxRows / 64) * 64;
        if (n % 64 == 0) {
            const int64_t strips = (n + maxTile - 1) / maxTile;
            const int64_t balanced = (((n / 64) + strips - 1) / strips) * 64;
            if (balanced >= 64 && balanced <= maxTile) return balanced;
        }
        return maxTile;
    }
    if (maxRows >= 16) return (maxRows / 16) * 16;
    if (maxRows >= 4) return (maxRows / 4) * 4;
    const int64_t nBlocks = k / 16;
    if (nBlocks % 4 == 0) return maxRows;
    if (nBlocks % 2 == 0 && maxRows >= 2) return (maxRows / 2) * 2;
    return 0;
}

hipError_t launchAddBias(void* y, const void* outBias, int dt, int64_t m,
                         int64_t n, const hipDeviceProp_t& props, hipStream_t stream) {
    const Shader& sh = nvfp4_add_bias[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    const uint32_t gx = uint32_t(std::min<uint64_t>(65535u, (uint64_t(n) + 127u) / 128u));
    const uint32_t gy = uint32_t(std::min<uint64_t>(65535u, uint64_t(m)));
    const uint32_t halfMask = (dt != 0) ? 3u : 0u;
    return aurora::launch(dim3(gx, gy, 1u), dim3(128), 0, stream, sh.words, sh.bytes,
                          {y, outBias}, {uint32_t(m), uint32_t(n)}, sh.shared,
                          /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

bool tryStripForward(const void* x, const uint32_t* wPacked, const uint8_t* wScales,
                     const void* outBias, void* y, hipDataType dtype, int dt, int64_t m,
                     int64_t n, int64_t k, const hipDeviceProp_t& props, hipStream_t stream,
                     hipError_t& errOut) {
    errOut = hipSuccess;
    if (!stripEnabled() || m < kStripMinM) return false;
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX) return false;

    int dev = 0;
    if (auto err = hipGetDevice(&dev)) {
        errOut = err;
        return true;
    }

    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (auto err = hipStreamIsCapturing(stream, &capture)) {
        errOut = err;
        return true;
    }
    // Never alias the global scratch slab across captured graph replays or
    // forked capture branches; fall back to the zero-scratch inline kernels.
    if (capture != hipStreamCaptureStatusNone) return false;

    auto& cache = stripCache();
    std::lock_guard<std::mutex> lock(cache.mu);
    auto& state = cache.byDevice[dev];

    // Validate the cached scratch slab against hipDeviceReset().
    if (state.slab != nullptr) {
        unsigned curId = 0;
        const hipError_t ptrErr =
            hipPointerGetAttribute(&curId, HIP_POINTER_ATTRIBUTE_BUFFER_ID, state.slab);
        if (ptrErr != hipSuccess || curId != state.slabId) {
            if (ptrErr != hipSuccess) (void)hipGetLastError();
            state.slab = nullptr;
            state.slabBytes = 0;
            state.slabId = 0;
            state.lastDone = nullptr;
            state.hasLastWork = false;
            state.lastStream = StreamKey{};
            // Do NOT call hipblasDestroy() on pre-reset handles: hipblasDestroy
            // unconditionally hipFree()s cached scratch without buffer-ID checks,
            // which could free a live post-reset allocation that reused the VA.
            state.handles.clear();
            state.overflowHandle = nullptr;
        }
    }

    if (state.slab == nullptr) {
        void* ptr = nullptr;
        size_t allocBytes = 0;
        for (size_t tryBytes :
             {size_t(32) << 20, size_t(16) << 20, size_t(8) << 20, size_t(4) << 20}) {
            if (hipMalloc(&ptr, tryBytes) == hipSuccess) {
                allocBytes = tryBytes;
                break;
            }
            (void)hipGetLastError();
        }
        if (!ptr) return false;
        unsigned id = 0;
        if (hipPointerGetAttribute(&id, HIP_POINTER_ATTRIBUTE_BUFFER_ID, ptr) != hipSuccess) {
            (void)hipGetLastError();
            (void)hipFree(ptr);
            return false;
        }
        state.slab = ptr;
        state.slabBytes = allocBytes;
        state.slabId = id;
    }

    const size_t eb = dtypeBytes(dtype);
    const int64_t stripN = chooseNvfp4StripRows(n, k, eb, state.slabBytes);
    if (stripN <= 0) return false;

    const StreamKey key = makeStreamKey(dev, stream);

    // Acquire a hipBLAS handle bound to `stream` without host synchronization.
    hipblasHandle_t blas = nullptr;
    auto it = state.handles.find(key);
    if (it != state.handles.end()) {
        blas = it->second;
    } else {
        if (state.handles.size() >= kMaxCachedHandlesPerDev) {
            // Prune entries whose streams have been destroyed (safe here since
            // the slab buffer-ID check above confirmed no hipDeviceReset).
            for (auto hit = state.handles.begin(); hit != state.handles.end();) {
                const hipStream_t hs = hit->first.stream;
                if (hs != nullptr && hs != hipStreamLegacy && hs != hipStreamPerThread) {
                    unsigned flags = 0;
                    const hipError_t qerr = hipStreamGetFlags(hs, &flags);
                    if (qerr == hipErrorInvalidResourceHandle) {
                        (void)hipblasDestroy(hit->second);
                        hit = state.handles.erase(hit);
                        (void)hipGetLastError();
                        continue;
                    }
                    if (qerr != hipSuccess) (void)hipGetLastError();
                }
                ++hit;
            }
        }
        if (state.handles.size() < kMaxCachedHandlesPerDev) {
            hipblasHandle_t h = nullptr;
            if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) return false;
            if (hipblasSetStream(h, stream) != HIPBLAS_STATUS_SUCCESS ||
                hipblasSetPointerMode(h, HIPBLAS_POINTER_MODE_HOST) != HIPBLAS_STATUS_SUCCESS) {
                (void)hipblasDestroy(h);
                return false;
            }
            state.handles.emplace(key, h);
            blas = h;
        } else {
            auto ensureOverflow = [&]() -> bool {
                if (state.overflowHandle) return true;
                if (hipblasCreate(&state.overflowHandle) != HIPBLAS_STATUS_SUCCESS) return false;
                if (hipblasSetPointerMode(state.overflowHandle, HIPBLAS_POINTER_MODE_HOST) !=
                    HIPBLAS_STATUS_SUCCESS) {
                    (void)hipblasDestroy(state.overflowHandle);
                    state.overflowHandle = nullptr;
                    return false;
                }
                return true;
            };
            if (!ensureOverflow()) return false;
            if (hipblasSetStream(state.overflowHandle, stream) != HIPBLAS_STATUS_SUCCESS) {
                // Previous stream may have been destroyed while splitkScratch was
                // attached; drop the wedged handle and recreate once.
                (void)hipblasDestroy(state.overflowHandle);
                state.overflowHandle = nullptr;
                (void)hipGetLastError();
                if (!ensureOverflow()) return false;
                if (hipblasSetStream(state.overflowHandle, stream) != HIPBLAS_STATUS_SUCCESS) {
                    (void)hipGetLastError();
                    return false;
                }
            }
            blas = state.overflowHandle;
        }
    }

    if (!state.lastDone) {
        if (hipEventCreateWithFlags(&state.lastDone, hipEventDisableTiming) != hipSuccess) {
            state.lastDone = nullptr;
            (void)hipGetLastError();
            return false;
        }
    }
    if (state.hasLastWork && !(state.lastStream == key)) {
        if (auto err = hipStreamWaitEvent(stream, state.lastDone, 0)) {
            errOut = err;
            return true;
        }
    }

    const int64_t nBlocks = k / 16;
    const int64_t wordsPerRow = k / 8;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    uint8_t* yBytes = static_cast<uint8_t*>(y);

    // Row-major Y[:, n0:n0+sn] = X[m, k] @ W_strip[sn, k]^T
    // Col-major C_cm[sn, m]    = W_strip_cm^T[sn, k] @ X_cm[k, m] with ldc = n.
    {
        struct SlabFenceGuard {
            Nvfp4DeviceState& state;
            hipStream_t stream;
            StreamKey key;
            bool armed = false;
            ~SlabFenceGuard() {
                if (armed && state.lastDone) {
                    (void)hipEventRecord(state.lastDone, stream);
                    state.lastStream = key;
                    state.hasLastWork = true;
                }
            }
        } slabFence{state, stream, key};

        for (int64_t n0 = 0; n0 < n; n0 += stripN) {
            const int64_t sn = std::min<int64_t>(stripN, n - n0);
            const uint32_t* wStrip = wPacked + uint64_t(n0) * uint64_t(wordsPerRow);
            const uint8_t* sStrip = wScales + uint64_t(n0) * uint64_t(nBlocks);
            if (auto err =
                    auroraNvfp4Dequantize(wStrip, sStrip, state.slab, dtype, sn, k, stream)) {
                errOut = err;
                return true;
            }
            slabFence.armed = true;
            void* ySlice = yBytes + size_t(n0) * eb;
            hipblasStatus_t st = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, int(sn), int(m),
                                               int(k), &alpha, state.slab, dtype, int(k), x, dtype,
                                               int(k), &beta, ySlice, dtype, int(n),
                                               HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st != HIPBLAS_STATUS_SUCCESS) {
                if (n0 == 0 && st == HIPBLAS_STATUS_NOT_SUPPORTED) return false;
                errOut = mapBlasStatus(st);
                return true;
            }
        }
    }

    if (outBias != nullptr) {
        errOut = launchAddBias(y, outBias, dt, m, n, props, stream);
        return true;
    }
    errOut = hipSuccess;
    return true;
}

} // namespace

extern "C" {

hipError_t auroraNvfp4Quantize(const void* src, uint32_t* packedWords, uint8_t* scales,
                               hipDataType srcDtype, int64_t rows, int64_t cols,
                               hipStream_t stream) {
    const int dt = dtypeIndex(srcDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 16))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(srcDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    if (!validSpan(src, totalElems * eb, eb) ||
        !validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const Shader& sh = nvfp4_quant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D((totalBlocks + 3u) / 4u, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? 1u : 0u;
    return aurora::launch(grid, dim3(64), 0, stream, sh.words, sh.bytes,
                          {src, packedWords, scales},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraNvfp4Dequantize(const uint32_t* packedWords, const uint8_t* scales, void* dst,
                                 hipDataType dstDtype, int64_t rows, int64_t cols,
                                 hipStream_t stream) {
    const int dt = dtypeIndex(dstDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 16))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(dstDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    bool dstAligned16 = false;
    if (!validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4) ||
        !validSpan(dst, totalElems * eb, eb, &dstAligned16))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    if (dstAligned16) {
        const Shader& shVec = nvfp4_dequant_vec8[dt];
        dim3 grid{};
        if (shVec.shared <= props.sharedMemPerBlock &&
            grid1D((totalWords + 127u) / 128u, grid)) {
            return aurora::launch(grid, dim3(128), 0, stream, shVec.words, shVec.bytes,
                                  {packedWords, scales, dst},
                                  {uint32_t(rows), uint32_t(cols)},
                                  shVec.shared, /*dynamic=*/false, /*subviews=*/true,
                                  /*halfMask=*/0u, /*needsHalf=*/false, 0u, 0u, 0u,
                                  /*vec4Mask=*/(1u << 2));
        }
    }

    const Shader& sh = nvfp4_dequant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D((totalElems + 127u) / 128u, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? (1u << 2) : 0u;
    return aurora::launch(grid, dim3(128), 0, stream, sh.words, sh.bytes,
                          {packedWords, scales, dst},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraNvfp4WhtQuantize(const void* src, uint32_t* packedWords, uint8_t* scales,
                                  hipDataType srcDtype, int64_t rows, int64_t cols,
                                  hipStream_t stream) {
    const int dt = dtypeIndex(srcDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 256))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(srcDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    const uint64_t totalSegs = totalElems / 256u;
    if (!validSpan(src, totalElems * eb, eb) ||
        !validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;
    if (props.maxThreadsPerBlock < 256) return hipErrorNotSupported;

    const Shader& sh = nvfp4_wht_quant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D(totalSegs, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? 1u : 0u;
    return aurora::launch(grid, dim3(256), 0, stream, sh.words, sh.bytes,
                          {src, packedWords, scales},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraNvfp4WhtDequantize(const uint32_t* packedWords, const uint8_t* scales, void* dst,
                                    hipDataType dstDtype, int64_t rows, int64_t cols,
                                    hipStream_t stream) {
    const int dt = dtypeIndex(dstDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 256))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(dstDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    const uint64_t totalSegs = totalElems / 256u;
    if (!validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4) ||
        !validSpan(dst, totalElems * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;
    if (props.maxThreadsPerBlock < 256) return hipErrorNotSupported;

    const Shader& sh = nvfp4_wht_dequant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D(totalSegs, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? (1u << 2) : 0u;
    return aurora::launch(grid, dim3(256), 0, stream, sh.words, sh.bytes,
                          {packedWords, scales, dst},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraLinearNvfp4Forward(const void* x, const uint32_t* wPacked, const uint8_t* wScales,
                                    const void* outBias, void* y, hipDataType dtype, int64_t m,
                                    int64_t n, int64_t k, hipStream_t stream) {
    const int dt = dtypeIndex(dtype);
    if (dt < 0 || m < 0 || n < 0 || k <= 0 || k % 16 != 0)
        return hipErrorInvalidValue;
    if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX)
        return hipErrorInvalidValue;
    if (m == 0 || n == 0) return hipSuccess;

    const int64_t nBlocks = k / 16;
    const int64_t wordsPerRow = k / 8;
    if (!fitsCapMul(m, k) || !fitsCapMul(m, n) || !fitsCapMul(n, k) ||
        !fitsU32Mul(n, wordsPerRow) || !fitsU32Mul(n, nBlocks))
        return hipErrorInvalidValue;

    const size_t eb = dtypeBytes(dtype);
    if (!validSpan(x, uint64_t(m) * uint64_t(k) * eb, eb) ||
        !validSpan(wPacked, uint64_t(n) * uint64_t(wordsPerRow) * sizeof(uint32_t), 4) ||
        !validSpan(wScales, uint64_t(n) * uint64_t(nBlocks), 4) ||
        (outBias && !validSpan(outBias, uint64_t(n) * eb, eb)) ||
        !validSpan(y, uint64_t(m) * uint64_t(n) * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    // Dual-regime dispatch:
    //  - Decode (M <= 16): zero-scratch linear_nvfp4_port beats FP16 and Q4.
    //  - Prefill (M >= 32): <=32 MiB vectorized strip-dequant + hipblasGemmEx
    //    hits the zero-barrier direct-NAX / CoopMat2 GEMM (and M4 8x8x8 / SGEMM).
    hipError_t stripErr = hipSuccess;
    if (tryStripForward(x, wPacked, wScales, outBias, y, dtype, dt, m, n, k, props, stream,
                        stripErr)) {
        return stripErr;
    }

    const uint32_t hasBias = outBias ? 1u : 0u;
    const uint32_t halfMask = (dt != 0) ? ((1u << 0) | (1u << 3) | (1u << 4)) : 0u;
    const uint32_t nullMask = outBias ? 0u : (1u << 3);
    const std::vector<const void*> ptrs{x, wPacked, wScales, outBias, y};
    const std::vector<uint32_t> scalars{
        uint32_t(m), uint32_t(n), uint32_t(k), hasBias,
    };

    const auto caps = aurora::coopMatrixCaps();
    const uint32_t feat = (dt == 2) ? aurora::CoopMatBF16_16x16x16_F32
                                    : aurora::CoopMatFP16_16x16x16_F32;
    // Live M5 Max measurements show linear_nvfp4_port (512 B SMEM, 4 warps x 8 rows)
    // beats the 16x16x16 cooperative-matrix tile by 1.7x-2.1x for decode-sized M <= 16,
    // while NAX pulls cleanly ahead for M > 16 (4.70 TFLOPS vs 3.21 TFLOPS at M=64).
    // Still use NAX when N exceeds the portable 4-col grid limit (e.g. 256K-vocab heads).
    const bool portGridOverflow = (uint64_t(n) + 3u) / 4u > 65535u;
    const bool tryNax = !coopDisabled() && dt != 0 && (m > 16 || portGridOverflow) &&
                        hasSubgroupBasic(caps) && caps.maxInvocations >= 128 &&
                        (caps.mask & feat);
    if (tryNax) {
        const Shader& sh = (dt == 2) ? linear_nvfp4_nax_bf16 : linear_nvfp4_nax_f16;
        const uint64_t gx = (uint64_t(n) + 15u) / 16u;
        const uint64_t gy = (uint64_t(m) + 15u) / 16u;
        if (sh.shared <= props.sharedMemPerBlock && gx <= 65535u && gy <= 65535u) {
            auto rc = aurora::launch(dim3(uint32_t(gx), uint32_t(gy), 1u), dim3(128), 0, stream,
                                     sh.words, sh.bytes, ptrs, scalars, sh.shared,
                                     /*dynamic=*/false, /*subviews=*/true, halfMask,
                                     /*needsHalf=*/true, /*subgroupOps=*/0x01u,
                                     /*minWarpSize=*/caps.subgroupSize, 0u, 0u,
                                     nullptr, nullptr, nullMask);
            if (rc != hipErrorNotSupported) return rc;
        }
    }

    const Shader& sh = linear_nvfp4_port[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    const uint64_t gx = (uint64_t(n) + 3u) / 4u;
    const uint64_t gy = (uint64_t(m) + 7u) / 8u;
    if (gx > 65535u || gy > 65535u) return hipErrorInvalidConfiguration;
    return aurora::launch(dim3(uint32_t(gx), uint32_t(gy), 1u), dim3(128), 0, stream,
                          sh.words, sh.bytes, ptrs, scalars, sh.shared,
                          /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0, 0u, 0u, 0u, 0u,
                          nullptr, nullptr, nullMask);
}

} // extern "C"
