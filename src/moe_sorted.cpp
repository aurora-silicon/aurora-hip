// SPDX-License-Identifier: MIT
// Two-bucket indirect sorted and quantized affine grouped MoE kernels
// ported from Aurora Lily's `moe_sorted_nax` design.
//
// Zero host sync on device `expertOffsets`: a single GPU classifier workgroup
// partitions non-empty experts into the small-M bucket (count <= smallThreshold)
// and wide-M bucket (count > smallThreshold), writes compact bucket counts and
// index lists into a small per-stream metadata buffer, then dispatches
// specialized small-M and wide-M grouped GEMM passes.
#include <aurora/quant_nax.h>
#include "quant_nax_shaders.hpp"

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
using namespace aurora::quant_nax_spv;

// meta[0]        = uvec4(nSmall, nWide, valid, 0)
// meta[1..3]     = reserved for 64-byte header alignment
// meta[4..259]   = smallList[0..255] = uvec4(m0, expert, m_end, 0)
// meta[260..515] = wideList[0..255]  = uvec4(m0, expert, m_end, 0)
constexpr size_t kBucketBytes = 516u * 16u;

bool coopDisabled() {
    const char* env = std::getenv("AURORA_HIP_DISABLE_COOPMAT");
    return env && std::strcmp(env, "0") != 0;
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

size_t availableBytes(const void* ptr, size_t alignment) {
    if (!ptr || uintptr_t(ptr) % alignment != 0) return 0;
    void* base = nullptr;
    size_t size = 0;
    if (hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
        return 0;
    return size - (uintptr_t(ptr) - uintptr_t(base));
}

bool isAligned16(const void* ptr) {
    if (!ptr || (uintptr_t(ptr) & 15u) != 0u) return false;
    void* base = nullptr;
    size_t size = 0;
    if (hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
        return false;
    return ((uintptr_t(ptr) - uintptr_t(base)) & 15u) == 0u;
}

uint32_t computeWorkers(size_t capacity, int numExperts, uint32_t tileM) {
    const uint64_t tilesM = (uint64_t(capacity) + uint64_t(tileM) - 1u) / uint64_t(tileM);
    const uint32_t cappedTiles = uint32_t(std::min<uint64_t>(tilesM, 65535u));
    const uint32_t budget = std::clamp(1024u / uint32_t(numExperts), 4u, 128u);
    return std::max(1u, std::min(cappedTiles, budget));
}

bool fitsU32Mul(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return true;
    return a <= uint64_t(UINT32_MAX) / b;
}

bool fitsU32Mul3(uint64_t a, uint64_t b, uint64_t c) {
    if (!fitsU32Mul(a, b)) return false;
    return fitsU32Mul(a * b, c);
}

struct StreamKey {
    int dev;
    hipStream_t stream;
    std::thread::id tid;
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

struct BucketEntry {
    void* ptr = nullptr;
    unsigned id = 0;
};

struct BucketCache {
    std::mutex mutex;
    std::unordered_map<StreamKey, BucketEntry, StreamKeyHash> byStream;
};

// Intentionally leaked on process teardown so static destructors never call
// hipFree after the runtime has shut down.
BucketCache& bucketCache() {
    static BucketCache cache;
    return cache;
}

hipError_t acquireBucketBuffer(hipStream_t stream, void*& out,
                               std::unique_lock<std::mutex>& cacheLock) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (auto err = hipStreamIsCapturing(stream, &capture)) return err;
    if (capture != hipStreamCaptureStatusNone) return hipErrorStreamCaptureUnsupported;

    int dev = 0;
    if (auto err = hipGetDevice(&dev)) return err;

    auto& cache = bucketCache();
    cacheLock = std::unique_lock<std::mutex>(cache.mutex);
    auto& entry = cache.byStream[makeStreamKey(dev, stream)];
    if (entry.ptr != nullptr) {
        unsigned current = 0;
        if (hipPointerGetAttribute(&current, HIP_POINTER_ATTRIBUTE_BUFFER_ID, entry.ptr) ==
                hipSuccess &&
            current == entry.id) {
            out = entry.ptr;
            return hipSuccess;
        }
        entry.ptr = nullptr;
        entry.id = 0;
    }

    void* ptr = nullptr;
    if (auto err = hipMalloc(&ptr, kBucketBytes)) return err;
    unsigned current = 0;
    if (auto err = hipPointerGetAttribute(&current, HIP_POINTER_ATTRIBUTE_BUFFER_ID, ptr)) {
        (void)hipFree(ptr);
        return err;
    }
    entry.ptr = ptr;
    entry.id = current;
    out = ptr;
    return hipSuccess;
}

bool validNax(const aurora::CoopMatrixCaps& caps, int dt, const hipDeviceProp_t& props,
              const Shader& sh, uint32_t numSubgroups) {
    if (coopDisabled() || dt == 0) return false;
    if (caps.subgroupSize != 32 && caps.subgroupSize != 64) return false;
    if (caps.subgroupSize * numSubgroups > caps.maxInvocations) return false;
    if (sh.shared > props.sharedMemPerBlock) return false;
    const uint32_t feat = (dt == 2) ? aurora::CoopMatBF16_16x16x16_F32
                                    : aurora::CoopMatFP16_16x16x16_F32;
    return (caps.mask & feat) != 0;
}

hipError_t launchClassify(const int32_t* expertOffsets, void* metaBuf, int numExperts,
                          uint32_t smallThreshold, uint32_t maxTokens, hipStream_t stream) {
    return aurora::launch(dim3(1u, 1u, 1u), dim3(256u), 0, stream,
                          moe_classify_buckets.words, moe_classify_buckets.bytes,
                          {expertOffsets, metaBuf},
                          {uint32_t(numExperts), smallThreshold, maxTokens},
                          moe_classify_buckets.shared, /*dynamic=*/false, /*subviews=*/true,
                          /*halfMask=*/0u, /*needsHalf=*/false, 0u, 0u, 0u, /*vec4Mask=*/2u);
}

} // namespace

extern "C" {

hipError_t auroraMoeSortedGroupedGemm(const void* A, const void* B, void* C,
                                      const int32_t* expertOffsets, hipDataType dtype,
                                      int numExperts, int K, int N, float alpha, float beta,
                                      int smallThreshold, hipStream_t stream) {
    const int dt = dtypeIndex(dtype);
    if (dt < 0 || !expertOffsets || numExperts < 1 || numExperts > 256 || K <= 0 || N <= 0)
        return hipErrorInvalidValue;
    const size_t eb = dtypeBytes(dtype);
    if (!fitsU32Mul3(uint64_t(numExperts), uint64_t(N), uint64_t(K)))
        return hipErrorInvalidValue;
    const uint64_t plane = uint64_t(K) * uint64_t(N);

    const size_t offBytes = availableBytes(expertOffsets, 4);
    if (offBytes < size_t(numExperts + 1) * sizeof(int32_t))
        return hipErrorInvalidDevicePointer;
    const size_t bBytes = availableBytes(B, eb);
    if (bBytes < size_t(numExperts) * size_t(plane) * eb)
        return hipErrorInvalidDevicePointer;

    if ((!A) != (!C)) return hipErrorInvalidDevicePointer;
    if (!A && !C) return hipSuccess;
    const size_t aBytes = availableBytes(A, eb);
    const size_t cBytes = availableBytes(C, eb);
    if (!aBytes || !cBytes) return hipErrorInvalidDevicePointer;

    const size_t capA = aBytes / eb / size_t(K);
    const size_t capC = cBytes / eb / size_t(N);
    const size_t maxRows = std::min<size_t>(size_t(UINT32_MAX / uint32_t(K)),
                                            size_t(UINT32_MAX / uint32_t(N)));
    const size_t capacity = std::min(std::min<size_t>(INT32_MAX, maxRows), std::min(capA, capC));
    if (capacity == 0) return hipSuccess;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const uint32_t gxSmall = uint32_t((uint64_t(N) + 3u) / 4u);
    const uint32_t gxWide32 = uint32_t((uint64_t(N) + 31u) / 32u);
    const uint32_t gxWide64 = uint32_t((uint64_t(N) + 63u) / 64u);
    if (gxSmall > 65535u || gxWide32 > 65535u) return hipErrorInvalidConfiguration;

    const uint32_t thr = smallThreshold < 0 ? 0u : uint32_t(smallThreshold);

    void* metaBuf = nullptr;
    std::unique_lock<std::mutex> bucketLock;
    if (auto err = acquireBucketBuffer(stream, metaBuf, bucketLock)) return err;
    if (auto err = launchClassify(expertOffsets, metaBuf, numExperts, thr, uint32_t(capacity),
                                  stream))
        return err;

    const uint32_t halfMask = (dt != 0) ? 7u : 0u;
    const std::vector<const void*> ptrs{A, B, C, metaBuf};
    const std::vector<uint32_t> scalars{
        uint32_t(K), uint32_t(N), aurora::bits(alpha), aurora::bits(beta),
    };

    // Bucket 1: small-M experts (count <= smallThreshold), weight reuse across rows.
    // Skip entirely when thr == 0 since no non-empty expert can satisfy count <= 0.
    if (thr > 0u) {
        const Shader& shSmall = moe_sorted_small[dt];
        if (shSmall.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
        if (auto err = aurora::launch(dim3(gxSmall, uint32_t(numExperts), 1u), dim3(128u), 0, stream,
                                      shSmall.words, shSmall.bytes, ptrs, scalars, shSmall.shared,
                                      /*dynamic=*/false, /*subviews=*/true, halfMask,
                                      /*needsHalf=*/dt != 0, 0u, 0u, 0u, /*vec4Mask=*/8u))
            return err;
    }

    // Bucket 2: wide-M experts (count > smallThreshold), NAX coopmat or portable tiled.
    // Grid order (workers, N-tiles, bucketIdx) keeps adjacent workgroups on the same
    // expert weight panel for L2 reuse.
    const auto caps = aurora::coopMatrixCaps();
    const bool directEligible = (K % 16 == 0) && (N % 64 == 0) &&
                                isAligned16(A) && isAligned16(B) && isAligned16(C);
    if (directEligible && dt != 0 && (caps.subgroupSize == 32 || caps.subgroupSize == 64)) {
        const Shader& shDir = (dt == 2)
            ? (caps.subgroupSize == 32 ? moe_sorted_wide_nax_dir_bf16_32
                                       : moe_sorted_wide_nax_dir_bf16_64)
            : (caps.subgroupSize == 32 ? moe_sorted_wide_nax_dir_f16_32
                                       : moe_sorted_wide_nax_dir_f16_64);
        if (validNax(caps, dt, props, shDir, 1u)) {
            const uint32_t dirBm = (caps.subgroupSize == 32) ? 32u : 64u;
            const uint32_t workers = computeWorkers(capacity, numExperts, dirBm);
            auto rc = aurora::launch(dim3(workers, gxWide64, uint32_t(numExperts)),
                                     dim3(caps.subgroupSize), 0, stream,
                                     shDir.words, shDir.bytes, ptrs, scalars, shDir.shared,
                                     /*dynamic=*/false, /*subviews=*/true, halfMask,
                                     /*needsHalf=*/true, /*subgroupOps=*/0x01u,
                                     /*minWarpSize=*/caps.subgroupSize, 0u, /*vec4Mask=*/8u);
            if (rc != hipErrorNotSupported) return rc;
        }
    }

    const Shader* shWideNax = (dt == 2) ? &moe_sorted_wide_nax_bf16
                            : (dt == 1) ? &moe_sorted_wide_nax_f16
                                        : nullptr;
    if (shWideNax && validNax(caps, dt, props, *shWideNax, 2u)) {
        const uint32_t workers = computeWorkers(capacity, numExperts, 64u);
        auto rc = aurora::launch(dim3(workers, gxWide64, uint32_t(numExperts)),
                                 dim3(caps.subgroupSize * 2u), 0, stream,
                                 shWideNax->words, shWideNax->bytes, ptrs, scalars, shWideNax->shared,
                                 /*dynamic=*/false, /*subviews=*/true, halfMask,
                                 /*needsHalf=*/true, /*subgroupOps=*/0x01u,
                                 /*minWarpSize=*/caps.subgroupSize, 0u, /*vec4Mask=*/8u);
        if (rc != hipErrorNotSupported) return rc;
    }

    const Shader& shWide = moe_sorted_wide[dt];
    if (shWide.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    const uint32_t workers = computeWorkers(capacity, numExperts, 32u);
    return aurora::launch(dim3(workers, gxWide32, uint32_t(numExperts)), dim3(256u), 0, stream,
                          shWide.words, shWide.bytes, ptrs, scalars, shWide.shared,
                          /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0, 0u, 0u, 0u, /*vec4Mask=*/8u);
}

hipError_t auroraMoeAffineGroupedGemm(const void* A, const uint32_t* wPacked, const float* wScales,
                                      const float* wBiases, void* C, const int32_t* expertOffsets,
                                      hipDataType dtype, int numExperts, int K, int N, int bits,
                                      int groupSize, hipStream_t stream) {
    const int dt = dtypeIndex(dtype);
    if (dt < 0 || !expertOffsets || numExperts < 1 || numExperts > 256 || K <= 0 || N <= 0)
        return hipErrorInvalidValue;
    if ((bits != 4 && bits != 8) || (groupSize != 32 && groupSize != 64) || K % groupSize != 0)
        return hipErrorInvalidValue;

    const size_t eb = dtypeBytes(dtype);
    const uint64_t cpw = uint64_t(32 / bits);
    const uint64_t nGroups = uint64_t(K / groupSize);
    const uint64_t wordsPerRow = uint64_t(K) / cpw;
    if (!fitsU32Mul3(uint64_t(numExperts), uint64_t(N), wordsPerRow) ||
        !fitsU32Mul3(uint64_t(numExperts), uint64_t(N), nGroups))
        return hipErrorInvalidValue;
    const uint64_t expRows = uint64_t(numExperts) * uint64_t(N);

    if (availableBytes(expertOffsets, 4) < size_t(numExperts + 1) * sizeof(int32_t) ||
        availableBytes(wPacked, 4) < size_t(expRows * wordsPerRow) * sizeof(uint32_t) ||
        availableBytes(wScales, 4) < size_t(expRows * nGroups) * sizeof(float) ||
        availableBytes(wBiases, 4) < size_t(expRows * nGroups) * sizeof(float))
        return hipErrorInvalidDevicePointer;

    if ((!A) != (!C)) return hipErrorInvalidDevicePointer;
    if (!A && !C) return hipSuccess;
    const size_t aBytes = availableBytes(A, eb);
    const size_t cBytes = availableBytes(C, eb);
    if (!aBytes || !cBytes) return hipErrorInvalidDevicePointer;

    const size_t capA = aBytes / eb / size_t(K);
    const size_t capC = cBytes / eb / size_t(N);
    const size_t maxRows = std::min<size_t>(size_t(UINT32_MAX / uint32_t(K)),
                                            size_t(UINT32_MAX / uint32_t(N)));
    const size_t capacity = std::min(std::min<size_t>(INT32_MAX, maxRows), std::min(capA, capC));
    if (capacity == 0) return hipSuccess;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const uint32_t gxSmall = uint32_t((uint64_t(N) + 3u) / 4u);
    const uint32_t gxWide32 = uint32_t((uint64_t(N) + 31u) / 32u);
    const uint32_t gxWide64 = uint32_t((uint64_t(N) + 63u) / 64u);
    if (gxSmall > 65535u || gxWide32 > 65535u) return hipErrorInvalidConfiguration;

    constexpr uint32_t kDefaultSmallThreshold = 8u;

    void* metaBuf = nullptr;
    std::unique_lock<std::mutex> bucketLock;
    if (auto err = acquireBucketBuffer(stream, metaBuf, bucketLock)) return err;
    if (auto err = launchClassify(expertOffsets, metaBuf, numExperts, kDefaultSmallThreshold,
                                  uint32_t(capacity), stream))
        return err;

    const uint32_t halfMask = (dt != 0) ? ((1u << 0) | (1u << 4)) : 0u;
    const std::vector<const void*> ptrs{A, wPacked, wScales, wBiases, C, metaBuf};
    const std::vector<uint32_t> scalars{uint32_t(K), uint32_t(N), uint32_t(groupSize)};

    // Bucket 1: small-M experts (1..8 rows), single-pass coalesced packed weight reuse.
    const Shader& shSmall = (bits == 4 ? moe_affine_small_q4 : moe_affine_small_q8)[dt];
    if (shSmall.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    if (auto err = aurora::launch(dim3(gxSmall, uint32_t(numExperts), 1u), dim3(128u), 0, stream,
                                  shSmall.words, shSmall.bytes, ptrs, scalars, shSmall.shared,
                                  /*dynamic=*/false, /*subviews=*/true, halfMask,
                                  /*needsHalf=*/dt != 0, 0u, 0u, 0u, /*vec4Mask=*/(1u << 5)))
        return err;

    // Bucket 2: wide-M experts (>8 rows), zero-dequant-slab 64x64x32 NAX coopmat or portable tiled.
    const auto caps = aurora::coopMatrixCaps();
    const bool directA = isAligned16(A);
    const uint32_t directCFlag = (isAligned16(C) && (N % 8 == 0)) ? 1u : 0u;
    const Shader* shWideNax = nullptr;
    if (dt == 1) {
        if (directA) {
            shWideNax = (bits == 4) ? &moe_affine_wide_nax_dir_q4_f16
                                    : &moe_affine_wide_nax_dir_q8_f16;
        } else {
            shWideNax = (bits == 4) ? &moe_affine_wide_nax_sm_q4_f16
                                    : &moe_affine_wide_nax_sm_q8_f16;
        }
    } else if (dt == 2) {
        if (directA) {
            shWideNax = (bits == 4) ? &moe_affine_wide_nax_dir_q4_bf16
                                    : &moe_affine_wide_nax_dir_q8_bf16;
        } else {
            shWideNax = (bits == 4) ? &moe_affine_wide_nax_sm_q4_bf16
                                    : &moe_affine_wide_nax_sm_q8_bf16;
        }
    }
    if (shWideNax && validNax(caps, dt, props, *shWideNax, 2u)) {
        const uint32_t workers = computeWorkers(capacity, numExperts, 64u);
        const std::vector<uint32_t> scalarsNax{
            uint32_t(K), uint32_t(N), uint32_t(groupSize), directCFlag,
        };
        auto rc = aurora::launch(dim3(workers, gxWide64, uint32_t(numExperts)),
                                 dim3(caps.subgroupSize * 2u), 0, stream,
                                 shWideNax->words, shWideNax->bytes, ptrs, scalarsNax,
                                 shWideNax->shared,
                                 /*dynamic=*/false, /*subviews=*/true, halfMask,
                                 /*needsHalf=*/true, /*subgroupOps=*/0x01u,
                                 /*minWarpSize=*/caps.subgroupSize, 0u, /*vec4Mask=*/(1u << 5));
        if (rc != hipErrorNotSupported) return rc;
    }

    const Shader& shWide = (bits == 4 ? moe_affine_wide_q4 : moe_affine_wide_q8)[dt];
    if (shWide.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    const uint32_t workers = computeWorkers(capacity, numExperts, 32u);
    return aurora::launch(dim3(workers, gxWide32, uint32_t(numExperts)), dim3(256u), 0, stream,
                          shWide.words, shWide.bytes, ptrs, scalars, shWide.shared,
                          /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0, 0u, 0u, 0u, /*vec4Mask=*/(1u << 5));
}

} // extern "C"
