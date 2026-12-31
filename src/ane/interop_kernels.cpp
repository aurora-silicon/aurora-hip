// SPDX-License-Identifier: MIT
// Zero-copy Borealis <-> ANE surface layout conversion and fused activation
// GPU kernels dispatched via aurora::launch using generated/ane_shaders.hpp.
#include "interop_kernels.hpp"
#include "ane_shaders.hpp"

#include <algorithm>
#include <aurora/ane.h>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace aurora::ane;

constexpr uint32_t kMaxGridDim = 65535u;
constexpr size_t kTransposeTileSharedBytes = 32u * 33u * sizeof(uint16_t);

bool checkShapeAndStride(size_t m, size_t channels, size_t strideBytes, uint32_t& strideU16Out) {
    if (m > std::numeric_limits<size_t>::max() / 2u) {
        return false;
    }
    if ((strideBytes & 1u) != 0u || strideBytes < m * 2u) {
        return false;
    }
    const size_t strideU16 = strideBytes / 2u;
    if (m > std::numeric_limits<uint32_t>::max() ||
        channels > std::numeric_limits<uint32_t>::max() ||
        strideU16 > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    if (m > 0u && channels > std::numeric_limits<uint32_t>::max() / m) {
        return false;
    }
    if (strideU16 > 0u && channels > std::numeric_limits<uint32_t>::max() / strideU16) {
        return false;
    }
    strideU16Out = static_cast<uint32_t>(strideU16);
    return true;
}

hipError_t launchGatedActivation(const aurora::ane_spv::Shader& shader,
                                 const void* gateSurfF16, size_t gateStrideBytes,
                                 const void* upSurfF16, size_t upStrideBytes,
                                 size_t upChannelOffset,
                                 void* dstSurfF16, size_t dstStrideBytes,
                                 size_t m, size_t channels, hipStream_t stream) {
    if (m == 0 || channels == 0) {
        return hipSuccess;
    }
    if (!gateSurfF16 || !upSurfF16 || !dstSurfF16) {
        return hipErrorInvalidValue;
    }
    uint32_t gateStrideU16 = 0;
    uint32_t upStrideU16 = 0;
    uint32_t dstStrideU16 = 0;
    if (!checkShapeAndStride(m, channels, gateStrideBytes, gateStrideU16) ||
        !checkShapeAndStride(m, channels, upStrideBytes, upStrideU16) ||
        !checkShapeAndStride(m, channels, dstStrideBytes, dstStrideU16)) {
        return hipErrorInvalidValue;
    }
    if (upChannelOffset > std::numeric_limits<uint32_t>::max() - static_cast<uint32_t>(channels)) {
        return hipErrorInvalidValue;
    }
    const uint32_t upChannelEnd = static_cast<uint32_t>(upChannelOffset + channels);
    if (upStrideU16 > 0u && upChannelEnd > std::numeric_limits<uint32_t>::max() / upStrideU16) {
        return hipErrorInvalidValue;
    }
    const uint32_t gx = static_cast<uint32_t>((m + 31u) / 32u);
    const uint32_t gy = static_cast<uint32_t>((channels + 7u) / 8u);
    if (gx > kMaxGridDim || gy > kMaxGridDim) {
        return hipErrorInvalidValue;
    }
    return aurora::launch(dim3(gx, gy, 1u), dim3(32u, 8u, 1u), 0, stream,
                          shader.words, shader.bytes,
                          {gateSurfF16, upSurfF16, dstSurfF16},
                          {static_cast<uint32_t>(m),
                           static_cast<uint32_t>(channels),
                           gateStrideU16,
                           upStrideU16,
                           static_cast<uint32_t>(upChannelOffset),
                           dstStrideU16},
                          /*staticBytes=*/0,
                          /*dynamic=*/false,
                          /*subviews=*/true,
                          /*halfMask=*/0x7u,
                          /*needsHalf=*/true);
}

} // namespace

namespace aurora::ane {

hipError_t addBiasRows(void* yDev, const void* biasDev, hipDataType dtype,
                       size_t m, size_t outCols, hipStream_t stream) {
    if (m == 0 || outCols == 0) {
        return hipSuccess;
    }
    if (!yDev || !biasDev) {
        return hipErrorInvalidValue;
    }
    if (m > std::numeric_limits<uint32_t>::max() ||
        outCols > std::numeric_limits<uint32_t>::max() ||
        m > std::numeric_limits<uint32_t>::max() / outCols) {
        return hipErrorInvalidValue;
    }
    const aurora::ane_spv::Shader* shader = nullptr;
    uint32_t halfMask = 0;
    bool needsHalf = false;
    switch (dtype) {
    case HIP_R_32F:
        shader = &aurora::ane_spv::ane_add_bias_f32;
        halfMask = 0x0u;
        needsHalf = false;
        break;
    case HIP_R_16BF:
        shader = &aurora::ane_spv::ane_add_bias_bf16;
        halfMask = 0x3u;
        needsHalf = true;
        break;
    case HIP_R_16F:
        shader = &aurora::ane_spv::ane_add_bias_f16;
        halfMask = 0x3u;
        needsHalf = true;
        break;
    default:
        return hipErrorInvalidValue;
    }
    const uint32_t gx = static_cast<uint32_t>((outCols + 31u) / 32u);
    const uint32_t gy = static_cast<uint32_t>(std::min<size_t>((m + 7u) / 8u, kMaxGridDim));
    if (gx > kMaxGridDim) {
        return hipErrorInvalidValue;
    }
    return aurora::launch(dim3(gx, gy, 1u), dim3(32u, 8u, 1u), 0, stream,
                          shader->words, shader->bytes,
                          {yDev, biasDev},
                          {static_cast<uint32_t>(m),
                           static_cast<uint32_t>(outCols)},
                          /*staticBytes=*/0,
                          /*dynamic=*/false,
                          /*subviews=*/true,
                          halfMask,
                          needsHalf);
}

} // namespace aurora::ane

extern "C" {

size_t auroraAneSurfaceRowStrideBytes(size_t chunkM) {
    if (chunkM == 0) {
        return 0;
    }
    if (chunkM > (std::numeric_limits<size_t>::max() - kAneSurfaceRowAlignBytes) / 2u) {
        return 0;
    }
    return alignUp(chunkM * 2u, kAneSurfaceRowAlignBytes);
}

size_t auroraAneSurfaceAllocBytes(size_t channels, size_t chunkM) {
    if (channels == 0 || chunkM == 0) {
        return 0;
    }
    const size_t rowStride = auroraAneSurfaceRowStrideBytes(chunkM);
    if (rowStride == 0 || channels > std::numeric_limits<size_t>::max() / rowStride) {
        return 0;
    }
    const size_t span = channels * rowStride;
    if (span > std::numeric_limits<size_t>::max() - kAneSurfacePageAlignBytes) {
        return 0;
    }
    return alignUp(span, kAneSurfacePageAlignBytes);
}

hipError_t auroraAnePackSurface(const void* srcRowMajor, void* dstSurfaceF16,
                                hipDataType srcDtype, size_t m, size_t channels,
                                size_t rowStrideBytes, hipStream_t stream) {
    if (m == 0 || channels == 0) {
        return hipSuccess;
    }
    if (!srcRowMajor || !dstSurfaceF16) {
        return hipErrorInvalidValue;
    }
    uint32_t rowStrideU16 = 0;
    if (!checkShapeAndStride(m, channels, rowStrideBytes, rowStrideU16)) {
        return hipErrorInvalidValue;
    }
    const aurora::ane_spv::Shader* shader = nullptr;
    uint32_t halfMask = 0;
    switch (srcDtype) {
    case HIP_R_32F:
        shader = &aurora::ane_spv::ane_pack_f32_to_f16;
        halfMask = 0x2u; // binding 0: f32, binding 1: f16
        break;
    case HIP_R_16BF:
        shader = &aurora::ane_spv::ane_pack_bf16_to_f16;
        halfMask = 0x3u; // binding 0: u16 (bf16), binding 1: f16
        break;
    case HIP_R_16F:
        shader = &aurora::ane_spv::ane_pack_f16_to_f16;
        halfMask = 0x3u; // binding 0: f16, binding 1: f16
        break;
    default:
        return hipErrorInvalidValue;
    }
    const uint32_t gx = static_cast<uint32_t>((channels + 31u) / 32u);
    const uint32_t gy = static_cast<uint32_t>((m + 31u) / 32u);
    if (gx > kMaxGridDim || gy > kMaxGridDim) {
        return hipErrorInvalidValue;
    }
    return aurora::launch(dim3(gx, gy, 1u), dim3(8u, 32u, 1u), 0, stream,
                          shader->words, shader->bytes,
                          {srcRowMajor, dstSurfaceF16},
                          {static_cast<uint32_t>(m),
                           static_cast<uint32_t>(channels),
                           rowStrideU16},
                          kTransposeTileSharedBytes,
                          /*dynamic=*/false,
                          /*subviews=*/true,
                          halfMask,
                          /*needsHalf=*/true);
}

hipError_t auroraAneUnpackSurface(const void* srcSurfaceF16, void* dstRowMajor,
                                  hipDataType dstDtype, size_t m, size_t channels,
                                  size_t rowStrideBytes, int accumulate,
                                  hipStream_t stream) {
    if (m == 0 || channels == 0) {
        return hipSuccess;
    }
    if (!srcSurfaceF16 || !dstRowMajor) {
        return hipErrorInvalidValue;
    }
    uint32_t rowStrideU16 = 0;
    if (!checkShapeAndStride(m, channels, rowStrideBytes, rowStrideU16)) {
        return hipErrorInvalidValue;
    }
    const aurora::ane_spv::Shader* shader = nullptr;
    uint32_t halfMask = 0;
    switch (dstDtype) {
    case HIP_R_32F:
        shader = &aurora::ane_spv::ane_unpack_f16_to_f32;
        halfMask = 0x1u; // binding 0: f16, binding 1: f32
        break;
    case HIP_R_16BF:
        shader = &aurora::ane_spv::ane_unpack_f16_to_bf16;
        halfMask = 0x3u; // binding 0: f16, binding 1: u16 (bf16)
        break;
    case HIP_R_16F:
        shader = &aurora::ane_spv::ane_unpack_f16_to_f16;
        halfMask = 0x3u; // binding 0: f16, binding 1: f16
        break;
    default:
        return hipErrorInvalidValue;
    }
    const uint32_t gx = static_cast<uint32_t>((m + 31u) / 32u);
    const uint32_t gy = static_cast<uint32_t>((channels + 31u) / 32u);
    if (gx > kMaxGridDim || gy > kMaxGridDim) {
        return hipErrorInvalidValue;
    }
    return aurora::launch(dim3(gx, gy, 1u), dim3(8u, 32u, 1u), 0, stream,
                          shader->words, shader->bytes,
                          {srcSurfaceF16, dstRowMajor},
                          {static_cast<uint32_t>(m),
                           static_cast<uint32_t>(channels),
                           rowStrideU16,
                           accumulate != 0 ? 1u : 0u},
                          kTransposeTileSharedBytes,
                          /*dynamic=*/false,
                          /*subviews=*/true,
                          halfMask,
                          /*needsHalf=*/true);
}

hipError_t auroraAneSurfaceSwiglu(const void* gateSurfF16, size_t gateStrideBytes,
                                  const void* upSurfF16, size_t upStrideBytes,
                                  size_t upChannelOffset, void* dstSurfF16,
                                  size_t dstStrideBytes, size_t m, size_t channels,
                                  hipStream_t stream) {
    return launchGatedActivation(aurora::ane_spv::ane_swiglu_f16,
                                 gateSurfF16, gateStrideBytes,
                                 upSurfF16, upStrideBytes, upChannelOffset,
                                 dstSurfF16, dstStrideBytes, m, channels, stream);
}

hipError_t auroraAneSurfaceGeglu(const void* gateSurfF16, size_t gateStrideBytes,
                                 const void* upSurfF16, size_t upStrideBytes,
                                 size_t upChannelOffset, void* dstSurfF16,
                                 size_t dstStrideBytes, size_t m, size_t channels,
                                 hipStream_t stream) {
    return launchGatedActivation(aurora::ane_spv::ane_geglu_f16,
                                 gateSurfF16, gateStrideBytes,
                                 upSurfF16, upStrideBytes, upChannelOffset,
                                 dstSurfF16, dstStrideBytes, m, channels, stream);
}

hipError_t auroraAneSurfaceGeluErf(const void* srcSurfF16, size_t srcStrideBytes,
                                   void* dstSurfF16, size_t dstStrideBytes,
                                   size_t m, size_t channels, hipStream_t stream) {
    if (m == 0 || channels == 0) {
        return hipSuccess;
    }
    if (!srcSurfF16 || !dstSurfF16) {
        return hipErrorInvalidValue;
    }
    uint32_t srcStrideU16 = 0;
    uint32_t dstStrideU16 = 0;
    if (!checkShapeAndStride(m, channels, srcStrideBytes, srcStrideU16) ||
        !checkShapeAndStride(m, channels, dstStrideBytes, dstStrideU16)) {
        return hipErrorInvalidValue;
    }
    const uint32_t gx = static_cast<uint32_t>((m + 31u) / 32u);
    const uint32_t gy = static_cast<uint32_t>((channels + 7u) / 8u);
    if (gx > kMaxGridDim || gy > kMaxGridDim) {
        return hipErrorInvalidValue;
    }
    return aurora::launch(dim3(gx, gy, 1u), dim3(32u, 8u, 1u), 0, stream,
                          aurora::ane_spv::ane_gelu_erf_f16.words,
                          aurora::ane_spv::ane_gelu_erf_f16.bytes,
                          {srcSurfF16, dstSurfF16},
                          {static_cast<uint32_t>(m),
                           static_cast<uint32_t>(channels),
                           srcStrideU16,
                           dstStrideU16},
                          /*staticBytes=*/0,
                          /*dynamic=*/false,
                          /*subviews=*/true,
                          /*halfMask=*/0x3u,
                          /*needsHalf=*/true);
}

} // extern "C"
