// FlashAttention-2. The two backward grids own disjoint gradients and
// recompute tile-local probabilities, so capture needs no device scratch.
#include <aurora/flash_attn.h>
#include "flash_attn_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>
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
        if (!bytes || !other.bytes) return false;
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

    bool packed = false;
    int windowLeft = -1;
    const int32_t *cuQ{}, *cuKV{};

    size_t qBytes{}, kvBytes{}, lseBytes{};
    hipDeviceProp_t props{};
    aurora::CoopMatrixCaps caps{};

    hipError_t setup() {
        const int minLength = packed ? 0 : 1;
        const uint32_t sequences = packed ? 1 : batch;
        if ((dtype != HIP_R_16F && dtype != HIP_R_16BF) || batch <= 0 || heads <= 0 ||
            kvHeads <= 0 || heads % kvHeads || nq < minLength || nk < minLength ||
            (dim != 64 && dim != 128 && dim != 256) || (causal != 0 && causal != 1) ||
            !std::isfinite(scale) ||
            sequences > UINT32_MAX / 2 / dim / std::max(nq, 1) / heads ||
            sequences > UINT32_MAX / 2 / dim / std::max(nk, 1) / kvHeads)
            return hipErrorInvalidValue;
        if (scale <= 0) scale = 1.0f / std::sqrt(float(dim));
        // Packed totals are device data and may change on replay. Validate
        // one token here and check the actual descriptor bounds in the shader.
        const size_t qRows = packed ? (nq ? heads : 0) : size_t(batch) * heads * nq;
        const size_t kRows = packed ? (nk ? kvHeads : 0) : size_t(batch) * kvHeads * nk;
        qBytes = qRows * dim * 2;
        kvBytes = kRows * dim * 2;
        lseBytes = qRows * sizeof(float);
        return hipSuccess;
    }

    hipError_t validate(std::initializer_list<Span> inputs, std::initializer_list<Span> outputs) {
        const size_t cuBytes = (size_t(batch) + 1) * sizeof(int32_t);
        const Span offsetsQ{cuQ, cuBytes, 4}, offsetsKV{cuKV, cuBytes, 4};
        if (packed && (!offsetsQ.valid() || !offsetsKV.valid()))
            return hipErrorInvalidDevicePointer;
        bool aligned = true;
        for (auto& src : inputs) {
            if (!src.bytes) continue;
            if (!src.valid()) return hipErrorInvalidDevicePointer;
            if (src.alignment == 2) aligned &= uintptr_t(src.data) % 16 == 0;
        }
        for (auto dst = outputs.begin(); dst != outputs.end(); ++dst) {
            if (!dst->bytes) continue; // Optional forward LSE.
            if (!dst->valid()) return hipErrorInvalidDevicePointer;
            if (packed && (dst->overlaps(offsetsQ) || dst->overlaps(offsetsKV)))
                return hipErrorInvalidValue;
            for (auto& src : inputs)
                if (dst->overlaps(src)) return hipErrorInvalidValue;
            for (auto prev = outputs.begin(); prev != dst; ++prev)
                if (dst->overlaps(*prev)) return hipErrorInvalidValue;
        }
        if (auto err = hipGetDeviceProperties(&props, 0)) return err;
        const auto devCaps = aurora::coopMatrixCaps();
        caps = aligned ? devCaps : aurora::CoopMatrixCaps{0, devCaps.subgroupSize, devCaps.maxInvocations};
        return hipSuccess;
    }

    hipError_t enqueue(const Shader* table, std::vector<const void*> buffers) const {
        const bool forward = table == fwd;
        const bool kv = table == dkv;
        if (packed) {
            if (!(kv ? nk : nq)) return hipSuccess;
            // A zero maximum permits null tensors on that side. Bind an
            // existing descriptor of suitable alignment for the unused slots.
            if (!nk) buffers[1] = buffers[2] = buffers[0];
            if (!nq) {
                buffers[0] = buffers[3] = buffers[5] = buffers[1];
                buffers[4] = cuQ;
            }
            table = forward ? var_fwd : kv ? var_dkv : var_dq;
        }
        const auto bit = dtype == HIP_R_16BF ? aurora::CoopMatBF16_16x16x16_F32
                                             : aurora::CoopMatFP16_16x16x16_F32;
        // Full dense fragments need no bounds checks. Packed lengths live on
        // device and can change on replay, so their kernels handle tails.
        // Each shape has portable, legacy SG32/64 and optimized SG32/64.
        const int shape = (dtype == HIP_R_16BF ? 3 : 0) + (dim == 64 ? 0 : dim == 128 ? 1 : 2);
        const auto* variants = table + 5 * shape;
        const auto sg = caps.subgroupSize;
        const char* legacy = std::getenv("AURORA_FA2_LEGACY_COOP");
        const bool fast = props.hasShuffle && (!legacy || std::strcmp(legacy, "1")) &&
                          (packed || (nq % 16 == 0 && nk % (forward ? 32 : 16) == 0));
        const Shader* cmPtr = &variants[(sg == 32 ? 1 : 2) + (fast ? 2 : 0)];
        // On Apple M5 (SG32 + CoopMat2), use direct-load backward kernels with
        // BQ=32/BK=16 (or 32x32 at D=64) for 2x L1/L2 reuse & 0.5x rowStats,
        // and BQ=16/BK=32 for smaller grids or odd-16 lengths. RADV (!CoopMat2)
        // keeps the existing staged/direct wave32/64 table unchanged.
        if (!packed && !forward && fast && sg == 32 && (caps.mask & aurora::CoopMat2)) {
            const char* bwdOptEnv = std::getenv("AURORA_HIP_FA2_BWD_OPT");
            if (!bwdOptEnv || std::strcmp(bwdOptEnv, "0") != 0) {
                const Shader* m5Table = kv ? dkv_m5 : dq_m5;
                const int ownedLen = kv ? nk : nq;
                const uint64_t grid32 = (ownedLen % 32 == 0)
                    ? uint64_t(ownedLen / 32) * uint64_t(kv ? kvHeads : heads) * uint64_t(batch)
                    : 0u;
                const bool force16x32 = bwdOptEnv && std::strcmp(bwdOptEnv, "16x32") == 0;
                const bool force32 = bwdOptEnv && (std::strcmp(bwdOptEnv, "32") == 0 ||
                                                   std::strcmp(bwdOptEnv, "32x16") == 0 ||
                                                   std::strcmp(bwdOptEnv, "32x32") == 0);
                const bool use32 = !force16x32 && ownedLen % 32 == 0 && (force32 || grid32 >= 80u);
                const Shader& opt = m5Table[shape * 2 + (use32 ? 1 : 0)];
                if (opt.threads <= caps.maxInvocations && opt.shared <= props.sharedMemPerBlock)
                    cmPtr = &opt;
            }
        }
        const Shader& cm = *cmPtr;
        const bool coop = (caps.mask & bit) && (sg == 32 || sg == 64) &&
                          (!forward || props.hasShuffle) && cm.threads <= caps.maxInvocations &&
                          cm.shared <= props.sharedMemPerBlock;
        const char* forceSwaEnv = std::getenv("AURORA_HIP_FORCE_NON_NAX_SWA");
        const bool forceSwa = forceSwaEnv && std::strcmp(forceSwaEnv, "1") == 0;
        const bool save = buffers[4] != nullptr;
        if (packed && forward && windowLeft >= 0 && (!coop || forceSwa) &&
            (sg == 32 || sg == 64) && props.hasHalf) {
            const Shader& swa = var_swa[shape * 2 + (sg == 64 ? 1 : 0)];
            if (swa.threads <= caps.maxInvocations) {
                const uint32_t swaTiles = (uint32_t(nq) + swa.rows - 1) / swa.rows;
                dim3 swaGrid(swaTiles, batch, heads);
                std::vector<uint32_t> swaParams{
                    uint32_t(nq), uint32_t(nk), uint32_t(heads / kvHeads),
                    uint32_t(causal), aurora::bits(scale),
                    uint32_t(heads), uint32_t(kvHeads), save, uint32_t(windowLeft),
                };
                std::vector<const void*> swaBufs = buffers;
                if (!save) swaBufs[4] = swaBufs[0];
                const uint32_t swaHalves = 15u | (save ? 0u : 16u);
                swaBufs.insert(swaBufs.end(), {cuQ, cuKV});
                auto rc = aurora::launch(swaGrid, dim3(swa.threads), 0, stream,
                                         swa.words, swa.bytes, swaBufs, std::move(swaParams),
                                         0, /*dynamic=*/false, /*subviews=*/true, swaHalves,
                                         /*needsHalf=*/true, /*subgroupOps=*/0x05u,
                                         /*minWarpSize=*/sg);
                if (rc != hipErrorNotSupported) return rc;
            }
        }
        const Shader& shader = coop ? cm : variants[0];
        const uint32_t tiles = ((kv ? nk : nq) + shader.rows - 1) / shader.rows;
        dim3 grid(tiles, batch, kv ? kvHeads : heads);
        std::vector<uint32_t> params{uint32_t(nq), uint32_t(nk), uint32_t(heads / kvHeads),
                                     uint32_t(causal), aurora::bits(scale)};
        if (packed) {
            params.insert(params.end(), {uint32_t(heads), uint32_t(kvHeads), save,
                                         windowLeft < 0 ? uint32_t(INT32_MAX) : uint32_t(windowLeft)});
        } else {
            const uint32_t total = tiles * (kv ? kvHeads : heads) * batch;
            const uint32_t x = std::min(total, uint32_t(props.maxGridSize[0]));
            grid = dim3(x, (total + x - 1) / x);
            params.insert(params.end(), {tiles, total, save});
        }
        // Bind Q as an unused descriptor for inference. Its prefix is in
        // half units even on a two-byte subview. No null storage allocation.
        if (!save) buffers[4] = buffers[0];
        // Matrix kernels index Q/K/V and backward O/dO in 16-byte vectors.
        // Gradient stores still support arbitrary half-aligned subviews.
        const uint32_t vectors = coop ? (forward ? 7u : 0x2fu) : 0u;
        const uint32_t halves = ((1u << buffers.size()) - 1) & ~vectors & ~(save ? 16u : 0u);
        // Offset arrays have four-byte elements, outside the half mask.
        if (packed) buffers.insert(buffers.end(), {cuQ, cuKV});
        constexpr uint32_t basic = 0x01u, shuffle = 0x10u;
        return aurora::launch(grid, dim3(shader.threads), 0, stream, shader.words, shader.bytes,
                              buffers, std::move(params),
                              shader.shared, /*dynamic=*/false, /*subviews=*/true, halves,
                              /*needsHalf=*/true, coop ? basic | (forward || fast ? shuffle : 0u) : 0u,
                              coop ? sg : 0u, /*vec2Mask=*/0, vectors);
    }
};

hipError_t forward(Attention a, const void* q, const void* k, const void* v,
                   void* out, float* lse) {
    if (auto err = a.setup()) return err;
    if (auto err = a.validate({{q, a.qBytes}, {k, a.kvBytes}, {v, a.kvBytes}},
                              {{out, a.qBytes}, {lse, lse ? a.lseBytes : 0, 4}}))
        return err;
    return a.enqueue(fwd, {q, k, v, out, lse});
}

hipError_t backward(Attention a, const void* q, const void* k, const void* v,
                    const void* out, const void* dOut, const float* lse,
                    void* dQ, void* dK, void* dV) {
    if (auto err = a.setup()) return err;
    if (auto err = a.validate({{q, a.qBytes}, {k, a.kvBytes}, {v, a.kvBytes}, {out, a.qBytes},
                               {dOut, a.qBytes}, {lse, a.lseBytes, 4}},
                              {{dQ, a.qBytes}, {dK, a.kvBytes}, {dV, a.kvBytes}}))
        return err;
    if (auto err = a.enqueue(dkv, {q, k, v, out, lse, dOut, dK, dV}))
        return err;
    return a.enqueue(dq, {q, k, v, out, lse, dOut, dQ});
}
} // namespace

extern "C" hipError_t auroraFlashAttentionForward(
    const void* q, const void* k, const void* v, void* out, float* lse, hipDataType dtype,
    int batch, int heads, int kvHeads, int seqLenQ, int seqLenKV, int headDim,
    float scale, int causal, hipStream_t stream) {
    Attention a{dtype, batch, heads, kvHeads, seqLenQ, seqLenKV, headDim, scale, causal, stream};
    return forward(a, q, k, v, out, lse);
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
    return backward(a, q, k, v, out, dOut, lse, dQ, dK, dV);
}

extern "C" hipError_t auroraFlashAttentionVarlenForward(
    const void* q, const void* k, const void* v, void* out, float* lse,
    const int32_t* cuSeqlensQ, const int32_t* cuSeqlensKV,
    hipDataType dtype, int batch, int heads, int kvHeads,
    int maxSeqLenQ, int maxSeqLenKV, int headDim,
    float scale, int causal, int windowLeft, hipStream_t stream) {
    Attention a{dtype, batch, heads, kvHeads, maxSeqLenQ, maxSeqLenKV, headDim, scale, causal,
                stream, true, windowLeft, cuSeqlensQ, cuSeqlensKV};
    return forward(a, q, k, v, out, lse);
}

extern "C" hipError_t auroraFlashAttentionVarlenBackward(
    const void* q, const void* k, const void* v, const void* out, const void* dOut,
    const float* lse, const int32_t* cuSeqlensQ, const int32_t* cuSeqlensKV,
    void* dQ, void* dK, void* dV, hipDataType dtype,
    int batch, int heads, int kvHeads, int maxSeqLenQ, int maxSeqLenKV,
    int headDim, float scale, int causal, int windowLeft, hipStream_t stream) {
    Attention a{dtype, batch, heads, kvHeads, maxSeqLenQ, maxSeqLenKV, headDim, scale, causal,
                stream, true, windowLeft, cuSeqlensQ, cuSeqlensKV};
    return backward(a, q, k, v, out, dOut, lse, dQ, dK, dV);
}
