// FlashAttention-2. The two backward grids own disjoint gradients and
// recompute tile-local probabilities, so capture needs no device scratch.
#include <aurora/flash_attn.h>
#include "flash_attn_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace {
using namespace aurora::flash_spv;

struct Span {
    const void* data;
    size_t bytes;
    unsigned alignment = 2;

    bool valid() const {
        void* base{};
        size_t size{};
        return data && uintptr_t(data) % alignment == 0 &&
               hipMemGetAddressRange(&base, &size, const_cast<void*>(data)) == hipSuccess &&
               bytes <= size && uintptr_t(data) - uintptr_t(base) <= size - bytes;
    }

    bool overlaps(Span other) const {
        const auto a = uintptr_t(data), b = uintptr_t(other.data);
        return a <= b ? b - a < bytes : a - b < other.bytes;
    }
};

struct Attention {
    hipDataType dtype;
    int batch, heads, kvHeads, nq, nk, dim;
    float scale;
    int causal;
    hipStream_t stream;

    size_t qBytes{}, kvBytes{}, lseBytes{};
    hipDeviceProp_t props{};
    aurora::CoopMatrixCaps caps{};

    hipError_t setup() {
        if ((dtype != HIP_R_16F && dtype != HIP_R_16BF) || batch <= 0 || heads <= 0 ||
            kvHeads <= 0 || heads % kvHeads || nq <= 0 || nk <= 0 ||
            (dim != 64 && dim != 128 && dim != 256) || (causal != 0 && causal != 1) ||
            !std::isfinite(scale) || uint32_t(batch) > UINT32_MAX / 2 / dim / nq / heads ||
            uint32_t(batch) > UINT32_MAX / 2 / dim / nk / kvHeads)
            return hipErrorInvalidValue;
        if (scale <= 0) scale = 1.0f / std::sqrt(float(dim));
        qBytes = size_t(batch) * heads * nq * dim * 2;
        kvBytes = size_t(batch) * kvHeads * nk * dim * 2;
        lseBytes = size_t(batch) * heads * nq * sizeof(float);
        return hipSuccess;
    }

    hipError_t validate(std::initializer_list<Span> inputs, std::initializer_list<Span> outputs) {
        bool aligned = true;
        for (auto& src : inputs) {
            if (!src.valid()) return hipErrorInvalidDevicePointer;
            if (src.alignment == 2) aligned &= uintptr_t(src.data) % 16 == 0;
        }
        for (auto dst = outputs.begin(); dst != outputs.end(); ++dst) {
            if (!dst->bytes) continue; // Optional forward LSE.
            if (!dst->valid()) return hipErrorInvalidDevicePointer;
            for (auto& src : inputs)
                if (dst->overlaps(src)) return hipErrorInvalidValue;
            for (auto prev = outputs.begin(); prev != dst; ++prev)
                if (dst->overlaps(*prev)) return hipErrorInvalidValue;
        }
        if (auto err = hipGetDeviceProperties(&props, 0)) return err;
        if (aligned) caps = aurora::coopMatrixCaps();
        return hipSuccess;
    }

    hipError_t enqueue(const Shader* table, std::vector<const void*> buffers) const {
        const bool forward = table == fwd;
        const bool kv = table == dkv;
        const auto bit = dtype == HIP_R_16BF ? aurora::CoopMatBF16_16x16x16_F32
                                             : aurora::CoopMatFP16_16x16x16_F32;
        // Tables are indexed by dtype, head dimension and subgroup (0/32/64).
        const auto* variants = table + (dtype == HIP_R_16BF ? 9 : 0) +
                               (dim == 64 ? 0 : dim == 128 ? 3 : 6);
        const auto sg = caps.subgroupSize;
        const Shader& cm = variants[sg == 32 ? 1 : 2];
        const bool coop = (caps.mask & bit) && (sg == 32 || sg == 64) &&
                          (!forward || props.hasShuffle) && cm.threads <= caps.maxInvocations &&
                          cm.shared <= props.sharedMemPerBlock;
        const Shader& shader = coop ? cm : variants[0];
        const uint32_t tiles = ((kv ? nk : nq) + shader.rows - 1) / shader.rows;
        const uint32_t total = tiles * (kv ? kvHeads : heads) * batch;
        const uint32_t x = std::min(total, uint32_t(props.maxGridSize[0]));
        const dim3 grid(x, (total + x - 1) / x);
        // Bind Q as an unused descriptor for inference. Its prefix is in
        // half units even on a two-byte subview. No null storage allocation.
        const bool save = buffers[4] != nullptr;
        if (!save) buffers[4] = buffers[0];
        // Matrix kernels index Q/K/V and backward O/dO in 16-byte vectors.
        // Gradient stores still support arbitrary half-aligned subviews.
        const uint32_t vectors = coop ? (forward ? 7u : 0x2fu) : 0u;
        const uint32_t halves = ((1u << buffers.size()) - 1) & ~vectors & ~(save ? 16u : 0u);
        constexpr uint32_t basic = 0x01u, shuffle = 0x10u;
        return aurora::launch(grid, dim3(shader.threads), 0, stream, shader.words, shader.bytes,
                              buffers, {uint32_t(nq), uint32_t(nk), uint32_t(heads / kvHeads),
                                        uint32_t(causal), aurora::bits(scale), tiles, total, save},
                              shader.shared, /*dynamic=*/false, /*subviews=*/true, halves,
                              /*needsHalf=*/true, coop ? basic | (forward ? shuffle : 0u) : 0u,
                              coop ? sg : 0u, /*vec2Mask=*/0, vectors);
    }
};
} // namespace

extern "C" hipError_t auroraFlashAttentionForward(
    const void* q, const void* k, const void* v, void* out, float* lse, hipDataType dtype,
    int batch, int heads, int kvHeads, int seqLenQ, int seqLenKV, int headDim,
    float scale, int causal, hipStream_t stream) {
    Attention a{dtype, batch, heads, kvHeads, seqLenQ, seqLenKV, headDim, scale, causal, stream};
    if (auto err = a.setup()) return err;
    if (auto err = a.validate({{q, a.qBytes}, {k, a.kvBytes}, {v, a.kvBytes}},
                              {{out, a.qBytes}, {lse, lse ? a.lseBytes : 0, 4}}))
        return err;
    return a.enqueue(aurora::flash_spv::fwd, {q, k, v, out, lse});
}

extern "C" hipError_t auroraFlashAttentionFP16(
    const __half* q, const __half* k, const __half* v, __half* out,
    int batch, int heads, int kvHeads, int seqLen, int headDim,
    float scale, int causal, hipStream_t stream) {
    if (headDim != 64 && headDim != 128) return hipErrorInvalidValue;
    return auroraFlashAttentionForward(q, k, v, out, nullptr, HIP_R_16F, batch, heads, kvHeads,
                                       seqLen, seqLen, headDim, scale, causal, stream);
}

extern "C" hipError_t auroraFlashAttentionBackward(
    const void* q, const void* k, const void* v, const void* out, const void* dOut,
    const float* lse, void* dQ, void* dK, void* dV, hipDataType dtype,
    int batch, int heads, int kvHeads, int seqLenQ, int seqLenKV, int headDim,
    float scale, int causal, hipStream_t stream) {
    Attention a{dtype, batch, heads, kvHeads, seqLenQ, seqLenKV, headDim, scale, causal, stream};
    if (auto err = a.setup()) return err;
    if (auto err = a.validate({{q, a.qBytes}, {k, a.kvBytes}, {v, a.kvBytes}, {out, a.qBytes},
                               {dOut, a.qBytes}, {lse, a.lseBytes, 4}},
                              {{dQ, a.qBytes}, {dK, a.kvBytes}, {dV, a.kvBytes}}))
        return err;
    if (auto err = a.enqueue(aurora::flash_spv::dkv, {q, k, v, out, lse, dOut, dK, dV}))
        return err;
    return a.enqueue(aurora::flash_spv::dq, {q, k, v, out, lse, dOut, dQ});
}
