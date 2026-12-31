// SPDX-License-Identifier: MIT
// Host-side dispatch for libaurora_gdn: Gated DeltaNet causal depthwise conv1d,
// gated RMSNorm, decode/prefill recurrence, INT8 block-32 state codec, and
// fused position-invariant LoRA side-branch.
#include <aurora/gdn.h>
#include "gdn_shaders.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace {
using I = int64_t;
using D = hipDataType;
using S = hipStream_t;
using E = hipError_t;
using aurora::gdn_spv::Shader;

constexpr E kInvalid = hipErrorInvalidValue;
constexpr uint32_t kMaxGrid = 65535u;
constexpr size_t kMinLoraScratchBytes = size_t(1) << 20; // 1 MiB minimum cached slab

int dtypeIndex(D d) {
    switch (d) {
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

size_t elemBytes(D d) {
    return d == HIP_R_32F ? 4u : 2u;
}

bool fitsU32Mul(I a, I b) {
    if (a < 0 || b < 0)
        return false;
    if (a == 0 || b == 0)
        return true;
    return a <= I(UINT32_MAX) / b;
}

bool fitsU32Mul3(I a, I b, I c) {
    if (!fitsU32Mul(a, b))
        return false;
    return fitsU32Mul(a * b, c);
}

bool rangesOverlap(const void* a, size_t aBytes, const void* b, size_t bBytes) {
    if (!a || !b || aBytes == 0 || bBytes == 0)
        return false;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    return (pa <= pb) ? (pb - pa < aBytes) : (pa - pb < bBytes);
}

dim3 grid1DTo2D(I groups) {
    const uint64_t g = uint64_t(groups);
    const uint32_t gy = uint32_t(std::min<uint64_t>(kMaxGrid, (g + kMaxGrid - 1u) / kMaxGrid));
    const uint32_t gx = uint32_t(std::min<uint64_t>(kMaxGrid, (g + gy - 1u) / gy));
    return dim3(gx, gy, 1u);
}

struct StreamKey {
    int dev;
    S stream;
    std::thread::id tid;
    bool operator==(const StreamKey& o) const {
        return dev == o.dev && stream == o.stream && tid == o.tid;
    }
};

StreamKey makeStreamKey(int dev, S stream) {
    if (stream == hipStreamLegacy)
        stream = nullptr;
    std::thread::id tid{};
    if (stream == hipStreamPerThread)
        tid = std::this_thread::get_id();
    return StreamKey{dev, stream, tid};
}

struct StreamKeyHash {
    size_t operator()(const StreamKey& k) const {
        const size_t h1 = std::hash<int>{}(k.dev);
        const size_t h2 = std::hash<const void*>{}(k.stream);
        const size_t h3 = std::hash<std::thread::id>{}(k.tid);
        const size_t h = h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6u) + (h1 >> 2u));
        return h ^ (h3 + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u));
    }
};

struct ScratchEntry {
    float* ptr = nullptr;
    size_t bytes = 0;
    unsigned bufId = 0;
};

struct LoraScratchCache {
    std::mutex mu;
    std::unordered_map<StreamKey, ScratchEntry, StreamKeyHash> byStream;
};

// Intentionally leaked on process teardown (matching src/qlora.cpp) so static
// destructors never call hipFree after the runtime has shut down.
LoraScratchCache& loraScratchCache() {
    static LoraScratchCache cache;
    return cache;
}

E acquireLoraScratch(size_t neededBytes, S stream, float*& outPtr,
                     std::unique_lock<std::mutex>& scratchLock) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (auto rc = hipStreamIsCapturing(stream, &capture))
        return rc;
    if (capture != hipStreamCaptureStatusNone)
        return hipErrorStreamCaptureUnsupported;

    int dev = 0;
    if (auto rc = hipGetDevice(&dev))
        return rc;

    auto& cache = loraScratchCache();
    scratchLock = std::unique_lock<std::mutex>(cache.mu);
    auto& entry = cache.byStream[makeStreamKey(dev, stream)];
    if (entry.ptr != nullptr) {
        unsigned current = 0;
        if (hipPointerGetAttribute(&current, HIP_POINTER_ATTRIBUTE_BUFFER_ID, entry.ptr) !=
                hipSuccess ||
            current != entry.bufId) {
            entry.ptr = nullptr;
            entry.bytes = 0;
            entry.bufId = 0;
        } else if (entry.bytes >= neededBytes) {
            outPtr = entry.ptr;
            return hipSuccess;
        }
    }

    size_t allocBytes = std::max(neededBytes, kMinLoraScratchBytes);
    if (entry.bytes > 0 && allocBytes < entry.bytes * 2)
        allocBytes = entry.bytes * 2;
    if (entry.ptr != nullptr) {
        if (auto rc = hipStreamSynchronize(stream))
            return rc;
        if (auto rc = hipFree(entry.ptr))
            return rc;
        entry.ptr = nullptr;
        entry.bytes = 0;
        entry.bufId = 0;
    }
    void* p = nullptr;
    if (auto rc = hipMalloc(&p, allocBytes))
        return rc;
    unsigned newId = 0;
    if (auto rc = hipPointerGetAttribute(&newId, HIP_POINTER_ATTRIBUTE_BUFFER_ID, p)) {
        (void)hipFree(p);
        return rc;
    }
    entry.ptr = static_cast<float*>(p);
    entry.bytes = allocBytes;
    entry.bufId = newId;
    outPtr = entry.ptr;
    return hipSuccess;
}

E runGdnRecurrence(const void* q, const void* k, const void* v, const float* decay,
                   const float* beta, float* state, void* out, D dtype, I seqLen, int numKHeads,
                   int numHeads, int dk, int dv, float scale, int l2NormQk, bool isPrefill,
                   S stream) {
    const int di = dtypeIndex(dtype);
    if (di < 0 || seqLen < 0 || numKHeads <= 0 || numHeads <= 0 || (numHeads % numKHeads) != 0 ||
        dk <= 0 || dv <= 0 || (l2NormQk != 0 && l2NormQk != 1) || !std::isfinite(scale))
        return kInvalid;
    if (!fitsU32Mul3(seqLen, numKHeads, dk) || !fitsU32Mul3(seqLen, numHeads, dv) ||
        !fitsU32Mul(seqLen, numHeads) || !fitsU32Mul3(numHeads, dk, dv))
        return kInvalid;
    if (seqLen == 0)
        return hipSuccess;
    if (!q || !k || !v || !decay || !beta || !state || !out)
        return kInvalid;

    const I dvTiles = (I(dv) + 63) / 64;
    if (uint64_t(numHeads) > kMaxGrid || uint64_t(dvTiles) > kMaxGrid)
        return kInvalid;

    const float effScale = (scale <= 0.0f) ? (1.0f / std::sqrt(float(dk))) : scale;
    const bool is16 = (dtype != HIP_R_32F);
    const Shader& shader = isPrefill ? aurora::gdn_spv::gdn_prefill[di]
                                     : aurora::gdn_spv::gdn_step[di];
    const uint32_t halfMask = is16 ? ((1u << 0) | (1u << 1) | (1u << 2) | (1u << 6)) : 0u;
    const size_t sharedBytes = (256u + 256u + 64u + 64u) * sizeof(float);
    return aurora::launch(dim3(unsigned(numHeads), unsigned(dvTiles), 1u), dim3(64u, 1u, 1u), 0,
                          stream, shader.words, shader.bytes,
                          {q, k, v, decay, beta, state, out},
                          {uint32_t(seqLen), uint32_t(numKHeads), uint32_t(numHeads), uint32_t(dk),
                           uint32_t(dv), aurora::bits(effScale), uint32_t(l2NormQk)},
                          sharedBytes, false, true, halfMask, is16);
}
} // namespace

extern "C" {

E auroraGdnCausalConv1d(const void* x, const float* weight, const float* bias,
                        const float* stateIn, float* stateOut, void* out, D dtype, I seqLen,
                        I channels, int kernelSize, int applySilu, S stream) {
    const int di = dtypeIndex(dtype);
    if (di < 0 || seqLen < 0 || channels < 0 || kernelSize < 1 || kernelSize > 16 ||
        (applySilu != 0 && applySilu != 1))
        return kInvalid;
    if (!fitsU32Mul(seqLen, channels) || !fitsU32Mul(channels, kernelSize) ||
        !fitsU32Mul(I(kernelSize - 1), channels))
        return kInvalid;
    if (channels == 0)
        return hipSuccess;

    const size_t stateBytes = size_t(kernelSize - 1) * size_t(channels) * sizeof(float);
    if (stateIn && stateOut && stateIn != stateOut && rangesOverlap(stateIn, stateBytes, stateOut, stateBytes))
        return kInvalid;

    if (seqLen == 0) {
        if (stateOut != nullptr && stateOut != stateIn && stateBytes > 0) {
            if (stateIn != nullptr)
                return hipMemcpyAsync(stateOut, stateIn, stateBytes, hipMemcpyDeviceToDevice,
                                      stream);
            return hipMemsetAsync(stateOut, 0, stateBytes, stream);
        }
        return hipSuccess;
    }
    if (!x || !weight || !out)
        return kInvalid;

    const bool is16 = (dtype != HIP_R_32F);
    const Shader& shader = aurora::gdn_spv::gdn_causal_conv1d[di];
    const I groups = (channels + 127) / 128;
    const uint32_t halfMask = is16 ? ((1u << 0) | (1u << 5)) : 0u;
    const uint32_t nullMask = (1u << 2) | (1u << 3) | (1u << 4);
    const float* effStateIn = (kernelSize > 1) ? stateIn : nullptr;
    float* effStateOut = (kernelSize > 1) ? stateOut : nullptr;
    return aurora::launch(grid1DTo2D(groups), dim3(128u, 1u, 1u), 0, stream, shader.words,
                          shader.bytes, {x, weight, bias, effStateIn, effStateOut, out},
                          {uint32_t(seqLen), uint32_t(channels), uint32_t(kernelSize),
                           uint32_t(applySilu), uint32_t(bias != nullptr),
                           uint32_t(effStateIn != nullptr),
                           uint32_t(effStateOut != nullptr)},
                          0, false, true, halfMask, is16, 0, 0, 0, 0, nullptr, nullptr, nullMask);
}

E auroraGdnGatedRmsNorm(const void* x, const void* z, const float* weight, void* out, D dtype,
                        I rows, I dim, float eps, S stream) {
    const int di = dtypeIndex(dtype);
    if (di < 0 || rows < 0 || dim < 0 || (rows > 0 && dim == 0) || !std::isfinite(eps) ||
        eps < 0.0f)
        return kInvalid;
    if (!fitsU32Mul(rows, dim))
        return kInvalid;
    if (rows == 0)
        return hipSuccess;
    if (!x || !z || !weight || !out)
        return kInvalid;

    const bool is16 = (dtype != HIP_R_32F);
    const Shader& shader = aurora::gdn_spv::gdn_gated_rmsnorm[di];
    const uint32_t halfMask = is16 ? ((1u << 0) | (1u << 1) | (1u << 3)) : 0u;
    const size_t sharedBytes = 128u * sizeof(float);
    return aurora::launch(grid1DTo2D(rows), dim3(128u, 1u, 1u), 0, stream, shader.words,
                          shader.bytes, {x, z, weight, out},
                          {uint32_t(rows), uint32_t(dim), aurora::bits(eps)}, sharedBytes, false,
                          true, halfMask, is16);
}

E auroraGdnStep(const void* q, const void* k, const void* v, const float* decay,
                const float* beta, float* state, void* out, D dtype, int numKHeads, int numHeads,
                int dk, int dv, float scale, int l2NormQk, S stream) {
    return runGdnRecurrence(q, k, v, decay, beta, state, out, dtype, 1, numKHeads, numHeads, dk,
                            dv, scale, l2NormQk, false, stream);
}

E auroraGdnPrefill(const void* q, const void* k, const void* v, const float* decay,
                   const float* beta, float* state, void* out, D dtype, I seqLen, int numKHeads,
                   int numHeads, int dk, int dv, float scale, int l2NormQk, S stream) {
    return runGdnRecurrence(q, k, v, decay, beta, state, out, dtype, seqLen, numKHeads, numHeads,
                            dk, dv, scale, l2NormQk, true, stream);
}

E auroraStateCodecEncode(const float* src, int8_t* codes, uint16_t* scalesBf16, I rows, I cols,
                         S stream) {
    if (rows < 0 || cols < 0 || (cols % 32) != 0)
        return kInvalid;
    if (!fitsU32Mul(rows, cols))
        return kInvalid;
    if (rows == 0 || cols == 0)
        return hipSuccess;
    if (!src || !codes || !scalesBf16)
        return kInvalid;
    if ((reinterpret_cast<uintptr_t>(src) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(codes) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(scalesBf16) & 1u) != 0u)
        return kInvalid;

    const I totalBlocks = rows * (cols / 32);
    const I groups = (totalBlocks + 63) / 64;
    const Shader& shader = aurora::gdn_spv::state_codec_encode;
    const size_t sharedBytes = 128u * sizeof(uint32_t);
    return aurora::launch(grid1DTo2D(groups), dim3(128u, 1u, 1u), 0, stream, shader.words,
                          shader.bytes, {src, codes, scalesBf16}, {uint32_t(totalBlocks)},
                          sharedBytes, false, true, 1u << 2, true);
}

E auroraStateCodecDecode(const int8_t* codes, const uint16_t* scalesBf16, float* dst, I rows,
                         I cols, S stream) {
    if (rows < 0 || cols < 0 || (cols % 32) != 0)
        return kInvalid;
    if (!fitsU32Mul(rows, cols))
        return kInvalid;
    if (rows == 0 || cols == 0)
        return hipSuccess;
    if (!codes || !scalesBf16 || !dst)
        return kInvalid;
    if ((reinterpret_cast<uintptr_t>(codes) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(scalesBf16) & 1u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst) & 3u) != 0u)
        return kInvalid;

    const I totalBlocks = rows * (cols / 32);
    const I groups = (totalBlocks + 63) / 64;
    const Shader& shader = aurora::gdn_spv::state_codec_decode;
    return aurora::launch(grid1DTo2D(groups), dim3(128u, 1u, 1u), 0, stream, shader.words,
                          shader.bytes, {codes, scalesBf16, dst}, {uint32_t(totalBlocks)}, 0, false,
                          true, 1u << 1, true);
}

E auroraLoraAdd(const void* x, const void* loraA, const void* loraB, void* y, D dtype, I m,
                I inDim, I outDim, I rank, I yStride, I yColOffset, float scale, float* scratch,
                S stream) {
    const int di = dtypeIndex(dtype);
    if (di < 0 || m < 0 || inDim < 0 || outDim < 0 || rank < 0 || yStride < 0 || yColOffset < 0 ||
        !std::isfinite(scale))
        return kInvalid;
    if (outDim > 0 && (yColOffset > INT64_MAX - outDim || yStride < yColOffset + outDim))
        return kInvalid;
    if (!fitsU32Mul(m, inDim) || !fitsU32Mul(rank, inDim) || !fitsU32Mul(outDim, rank) ||
        !fitsU32Mul(m, yStride) || !fitsU32Mul(m, rank))
        return kInvalid;
    if (m == 0 || inDim == 0 || outDim == 0 || rank == 0 || scale == 0.0f)
        return hipSuccess;
    if (!x || !loraA || !loraB || !y)
        return kInvalid;

    const I outGroups = (outDim + 127) / 128;
    if (uint64_t(rank) > kMaxGrid || uint64_t(outGroups) > kMaxGrid)
        return kInvalid;

    const I maxChunkM = std::min<I>(m, kMaxGrid);
    float* hBuf = scratch;
    std::unique_lock<std::mutex> scratchLock;
    if (hBuf == nullptr) {
        const size_t neededBytes = size_t(maxChunkM) * size_t(rank) * sizeof(float);
        if (auto rc = acquireLoraScratch(neededBytes, stream, hBuf, scratchLock))
            return rc;
    }

    const bool is16 = (dtype != HIP_R_32F);
    const size_t eb = elemBytes(dtype);
    const Shader& projA = aurora::gdn_spv::lora_proj_a[di];
    const Shader& projB = aurora::gdn_spv::lora_proj_b[di];
    const uint32_t halfMaskA = is16 ? ((1u << 0) | (1u << 1)) : 0u;
    const uint32_t halfMaskB = is16 ? ((1u << 1) | (1u << 2)) : 0u;

    for (I row0 = 0; row0 < m; row0 += maxChunkM) {
        const I chunkM = std::min<I>(maxChunkM, m - row0);
        const void* xChunk = static_cast<const uint8_t*>(x) + size_t(row0 * inDim) * eb;
        void* yChunk = static_cast<uint8_t*>(y) + size_t(row0 * yStride) * eb;

        if (auto rc = aurora::launch(dim3(unsigned(rank), unsigned(chunkM), 1u),
                                     dim3(32u, 1u, 1u), 0, stream, projA.words, projA.bytes,
                                     {xChunk, loraA, hBuf},
                                     {uint32_t(chunkM), uint32_t(inDim), uint32_t(rank)},
                                     32u * sizeof(float), false, true, halfMaskA, is16))
            return rc;

        if (auto rc = aurora::launch(
                dim3(unsigned(outGroups), unsigned(chunkM), 1u), dim3(128u, 1u, 1u), 0, stream,
                projB.words, projB.bytes, {hBuf, loraB, yChunk},
                {uint32_t(chunkM), uint32_t(outDim), uint32_t(rank), uint32_t(yStride),
                 uint32_t(yColOffset), aurora::bits(scale)},
                1024u * sizeof(float), false, true, halfMaskB, is16))
            return rc;
    }

    return hipSuccess;
}

} // extern "C"
