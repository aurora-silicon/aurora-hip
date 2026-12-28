// FlashAttention-2 FP16 prefill. Both paths enqueue one capture-safe dispatch.
#include <aurora/flash_attn.h>
#include "flash_attn_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
struct Span {
    const void* data;
    size_t bytes;

    bool valid() const {
        void* base{};
        size_t size{};
        return data && uintptr_t(data) % alignof(__half) == 0 &&
               hipMemGetAddressRange(&base, &size, const_cast<void*>(data)) == hipSuccess &&
               bytes <= size && uintptr_t(data) - uintptr_t(base) <= size - bytes;
    }

    bool overlaps(Span other) const {
        const auto a = uintptr_t(data), b = uintptr_t(other.data);
        return a <= b ? b - a < bytes : a - b < other.bytes;
    }
};
} // namespace

extern "C" hipError_t auroraFlashAttentionFP16(
    const __half* q, const __half* k, const __half* v, __half* out,
    int batch, int heads, int kvHeads, int seqLen, int headDim,
    float scale, int causal, hipStream_t stream) {
    if (batch <= 0 || heads <= 0 || kvHeads <= 0 || heads % kvHeads || seqLen <= 0 ||
        (headDim != 64 && headDim != 128) || (causal != 0 && causal != 1) ||
        !std::isfinite(scale) || uint32_t(batch) > UINT32_MAX / 2 / headDim / seqLen / heads)
        return hipErrorInvalidValue;
    if (scale <= 0) scale = 1.0f / std::sqrt(float(headDim));

    const size_t stride = size_t(seqLen) * headDim * sizeof(__half);
    const size_t qBytes = stride * heads * batch, kvBytes = stride * kvHeads * batch;
    const Span dest{out, qBytes};
    if (!dest.valid()) return hipErrorInvalidDevicePointer;
    bool aligned = true;
    for (Span src : {Span{q, qBytes}, Span{k, kvBytes}, Span{v, kvBytes}}) {
        if (!src.valid()) return hipErrorInvalidDevicePointer;
        if (dest.overlaps(src)) return hipErrorInvalidValue;
        aligned &= uintptr_t(src.data) % 16 == 0;
    }

    using namespace aurora::flash_spv;
    const auto caps = aurora::coopMatrixCaps();
    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    const auto sg = caps.subgroupSize;
    const Shader& cm = headDim == 64 ? (sg == 32 ? d64_sg32 : d64_sg64)
                                     : (sg == 32 ? d128_sg32 : d128_sg64);
    const bool coop = aligned && (caps.mask & aurora::CoopMatFP16_16x16x16_F32) &&
                      (sg == 32 || sg == 64) && props.hasShuffle &&
                      cm.threads <= caps.maxInvocations && cm.shared <= props.sharedMemPerBlock;
    const Shader& shader = coop ? cm : (headDim == 64 ? d64_sg0 : d128_sg0);
    const uint32_t tiles = (seqLen + shader.rows - 1) / shader.rows;
    const uint32_t total = tiles * heads * batch;
    const uint32_t x = std::min(total, uint32_t(props.maxGridSize[0]));
    const dim3 grid(x, (total + x - 1) / x);
    // The first three descriptors are uvec4 on the matrix path. Scalar
    // subviews, including unaligned input slices, use half offsets.
    constexpr uint32_t basicAndShuffle = 0x01u | 0x10u;
    return aurora::launch(grid, dim3(shader.threads), 0, stream, shader.words, shader.bytes,
                          {q, k, v, out},
                          {uint32_t(seqLen), uint32_t(heads / kvHeads), uint32_t(causal),
                           aurora::bits(scale), tiles, total},
                          shader.shared, /*dynamic=*/false, /*subviews=*/true,
                          /*halfMask=*/coop ? 8u : 15u, /*needsHalf=*/true,
                          coop ? basicAndShuffle : 0u, coop ? sg : 0u,
                          /*vec2Mask=*/0, /*vec4Mask=*/coop ? 7u : 0u);
}
