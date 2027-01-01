#!/usr/bin/env python3
"""Generate and validate Vulkan FlashAttention-2 forward and backward kernels."""
# Independent implementation inspired by Tri Dao's FlashAttention-2, algorithm 1
# (Dao-AILab/flash-attention, MIT), and ggml-org/llama.cpp's Vulkan
# ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp (MIT).
from itertools import product
import struct
import subprocess
import sys
from pathlib import Path


HEADER = r"""#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#if SG
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#if FWD_OPT
#extension GL_KHR_shader_subgroup_vote : require
#endif
#pragma use_vulkan_memory_model
#endif
#if BF && SG
#extension GL_EXT_bfloat16 : require
#define T bfloat16_t
#else
#define T float16_t
#endif

#if BF && !SG
// Widen from storage without native BF16 or Int16 arithmetic.
#define Storage uint16_t
#define READ(x) uintBitsToFloat(uint(x) << 16)
uint narrow(float x) {
    uint u = floatBitsToUint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
#define WRITE(x) uint16_t(narrow(x))
#define Vec vec4
#else
#define Storage T
#define READ(x) float(x)
#define WRITE(x) T(x)
#define Vec f16vec4
#endif
#define LOAD4(a, x) Vec(READ(a[x]), READ(a[x+1]), READ(a[x+2]), READ(a[x+3]))

#if SG
#define A coopmat<T, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define B coopmat<T, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
#endif
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(push_constant) uniform Params {
#if VARLEN
    uint maxQ, maxKV, groupSize, causal;
#else
    uint nq, nk, groupSize, causal;
#endif
    float scale;
#if VARLEN
    uint heads, kvHeads, saveLse, window;
#else
    uint tiles, total, saveLse;
#if DENSE_WINDOW
    uint window;
#endif
#endif
    uint q0, k0, v0, o0, l0;
#if BACKWARD
    uint do0, grad0;
#if KV
    uint dv0;
#endif
#endif
#if VARLEN
    uint cq0, ck0;
#endif
};

#if SG
#define Input uvec4
#else
#define Input Storage
#endif
layout(binding=0) readonly buffer Queries { Input q[]; };
layout(binding=1) readonly buffer Keys { Input k[]; };
layout(binding=2) readonly buffer Values { Input v[]; };
#if BACKWARD
layout(binding=3) readonly buffer Output { Input o[]; };
layout(binding=4) readonly buffer Norm { float lse[]; };
layout(binding=5) readonly buffer DOutput { Input dout[]; };
layout(binding=6) writeonly buffer Gradient { Storage grad[]; };
#if KV
layout(binding=7) writeonly buffer DValues { Storage dv[]; };
#endif

#else
layout(binding=3) writeonly buffer Output { Storage o[]; };
layout(binding=4) writeonly buffer Norm { float lse[]; };
#endif

#if VARLEN
#define CU (5 + BACKWARD * 2 + KV)
layout(binding=CU) readonly buffer QOffsets { uint cuQ[]; };
layout(binding=CU+1) readonly buffer KVOffsets { uint cuKV[]; };
uint nq, nk;
#define QSTEP heads
#define KSTEP kvHeads
#define HSTEP 1u
#else
#define QSTEP 1u
#define KSTEP 1u
#define HSTEP nq
#endif

// Base addresses count head rows. Dense heads contain contiguous sequences,
// while consecutive packed tokens are separated by all heads of that tensor.
bool locate(out uint first, out uint qHead, out uint kHead) {
#if VARLEN
    uint b = gl_WorkGroupID.y, head = gl_WorkGroupID.z;
    uint qs = cuQ[cq0+b], qe = cuQ[cq0+b+1];
    uint ks = cuKV[ck0+b], ke = cuKV[ck0+b+1];
    nq = qe - qs;
    nk = ke - ks;
    first = gl_WorkGroupID.x * BQ;
    if (first >= (KV != 0 ? nk : nq)) return false;
    if (qs > qe || ks > ke || nq > maxQ || nk > maxKV) return false;
    // Device offsets may change between graph launches. Check before
    // multiplying by the strides so even a bad prefix cannot wrap.
#if SG
#define WIDTH_IN (D/8)
#else
#define WIDTH_IN D
#endif
    if (qe > (q.length()-q0)/WIDTH_IN/heads ||
        ke > (k.length()-k0)/WIDTH_IN/kvHeads ||
        ke > (v.length()-v0)/WIDTH_IN/kvHeads ||
        (saveLse != 0 && qe > (lse.length()-l0)/heads)) return false;
#if BACKWARD
    if (qe > (o.length()-o0)/WIDTH_IN/heads ||
        qe > (dout.length()-do0)/WIDTH_IN/heads) return false;
#if KV
    if (ke > (grad.length()-grad0)/D/kvHeads || ke > (dv.length()-dv0)/D/kvHeads) return false;
#else
    if (qe > (grad.length()-grad0)/D/heads) return false;
#endif
#else
    if (qe > (o.length()-o0)/D/heads) return false;
#endif
    qHead = qs * heads + (KV != 0 ? head * groupSize : head);
    kHead = ks * kvHeads + (KV != 0 ? head : head / groupSize);
#else
    uint index = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (index >= total) return false;
#if FWD_OPT
    // Group query heads sharing a KV head (GQA) on the same tileIdx for L2
    // K/V reuse, and schedule longest causal tiles first (LPT) so short tail
    // tiles drain cleanly across all GPU cores.
    uint numHeads = total / tiles;
    uint tileIdx = index / numHeads;
    uint head = index % numHeads;
    if (causal != 0u) tileIdx = tiles - 1u - tileIdx;
    first = tileIdx * BQ;
#elif BWD_OPT
    uint head, tileIdx;
    if (causal != 0u) {
        // Schedule longest causal tiles first across all heads (LPT) so
        // short tail tiles drain cleanly across all GPU cores.
        uint numHeads = total / tiles;
        tileIdx = index / numHeads;
        head = index % numHeads;
        if (KV == 0) tileIdx = tiles - 1u - tileIdx;
    } else {
        head = index / tiles;
        tileIdx = index % tiles;
    }
    first = tileIdx * BQ;
#else
    uint head = index / tiles;
    first = (index % tiles) * BQ;
#endif
    qHead = (KV != 0 ? head * groupSize : head) * nq;
    kHead = (KV != 0 ? head : head / groupSize) * nk;
#endif
    return true;
}

// Transposing the mask for dKV swaps the left and right radii. Stream
// from the first visible token, including for unaligned window sizes.
uint lower(uint pos) {
#if VARLEN || DENSE_WINDOW
    uint radius = KV != 0 && causal != 0 ? 0 : window;
    return pos - min(pos, radius);
#else
    return KV != 0 && causal != 0 ? pos : 0;
#endif
}
uint upper(uint pos) {
#if VARLEN || DENSE_WINDOW
    uint radius = KV == 0 && causal != 0 ? 0 : window;
    return min(KV != 0 ? nq : nk, pos + radius);
#else
    return KV != 0 ? nq : causal != 0 ? min(nk, pos) : nk;
#endif
}
"""

FORWARD = r"""
const float masked = -3.40282346e38;
bool interior(uint first, uint j) {
#if VARLEN || DENSE_WINDOW
    return j >= lower(first + BQ - 1) && j + BK <= upper(first + 1);
#else
    return false; // Dense rows only need a single upper-bound comparison.
#endif
}
float weight(float score, float peak) {
#if VARLEN || DENSE_WINDOW
    // A row may not see a key until a later tile, or at all.
    if (score == masked) return 0;
#endif
#if SG
    return exp2((score - peak) * 1.44269504089);
#else
    return exp(score - peak);
#endif
}
"""

COOP = r"""
#define LANES (SG / 16)
#define COUNT (BK / LANES)
#define STAGED_SG32 (!DIRECT && SG == 32)
#if !DIRECT
#define NT (SG * (BQ / 16))
#define PARTS (BK * (D/8) / NT)

// Q becomes register resident before K and V reuse its storage.
// Each subgroup owns all the output columns for 16 query rows.
// The 8-half pad spreads matrix loads over shared-memory banks.
#define STRIDE (D + 8)
#define VSTRIDE (BK + 8)
#if FAST
// Packed tokens are far apart in storage. Fetch each 16-byte vector
// once per workgroup and preserve its bits for both matrix layouts.
#define PITCH (STRIDE/8)
#if D <= 128
#define VBASE (BK * PITCH)
#else
#define VBASE 0
#endif
shared uvec4 tile[max(BQ * PITCH, VBASE + BK * PITCH)];
void stage(uint i, uvec4 data, bool value) {
    tile[(value ? VBASE : 0) + i/(D/8)*PITCH + i%(D/8)] = data;
}
#else
// SG32 at D<=128 fits K and transposed V side by side. They can be
// published together, leaving only subgroup-local scratch dependencies.
#if SG == 32 && D <= 128
#define VBASE (BK * STRIDE)
#else
#define VBASE 0
#endif
shared T tile[max(BQ * STRIDE, VBASE + D * VSTRIDE)];

void stage(uint i, uvec4 data, bool transpose) {
    uint y = i / (D/8), x = (i % (D/8)) * 8;
    for (int b = 0; b < 4; ++b) {
#if BF
        vec2 pair = uintBitsToFloat(uvec2(data[b] << 16, data[b] & 0xffff0000u));
#else
        f16vec2 pair = unpackFloat2x16(data[b]);
#endif
        for (int m = 0; m < 2; ++m) {
            uint col = x + 2*b + m;
            tile[transpose ? VBASE + col * VSTRIDE + y : y * STRIDE + col] = T(pair[m]);
        }
    }
}

#endif
uint kvIndex(uint head, uint j, uint i) {
#if VARLEN
    return (head + min(j + i/(D/8), nk-1) * KSTEP) * (D/8) + i%(D/8);
#else
    return head * (D/8) + min(j * (D/8) + i, nk * (D/8) - 1);
#endif
}

#endif
shared float scratch[BQ * BK];
shared T prob[BQ * (BK+8)];
shared float rebase[BQ];

void main() {
    uint t = gl_LocalInvocationIndex;
    uint lane = gl_SubgroupInvocationID;
    uint r = gl_SubgroupID * 16;
    uint row = r + lane % 16;
    uint first, qHead, kHead;
    if (!locate(first, qHead, kHead)) return;
    uint qbase = (qHead + first * QSTEP) * D;
    // Stream only tiles intersecting the union of these rows. Dense
    // direct workgroups cover just 16 queries, tightening the causal end.
    uint begin = lower(first), end = upper(min(nq, first + BQ));
#if DENSE_WINDOW && DIRECT
    // Direct loads read complete fragments. Round down the first tile so
    // the final load stays inside the aligned sequence, even for odd radii.
    begin -= begin % BK;
#endif
    uint left = lower(first + row), limit = upper(first + row + 1);
#if !DIRECT
    for (uint i = t; i < BQ * (D/8); i += NT)
        stage(i, q[q0 + qbase/8 + min(i/(D/8), nq-first-1)*QSTEP*(D/8) + i%(D/8)], false);
    barrier();
#endif
    A query[D/16];
    C result[D/16];
    for (int d = 0; d < D/16; ++d) {
#if DIRECT
        coopMatLoad(query[d], q, q0 + qbase/8 + d*2, D/8, ROW);
#elif FAST
        coopMatLoad(query[d], tile, r * PITCH + d*2, PITCH, ROW);
#else
        coopMatLoad(query[d], tile, r * STRIDE + d * 16, STRIDE, ROW);
#endif
        result[d] = C(0.0);
    }
    float peak = masked, mass = 0;
#if !DIRECT && !STAGED_SG32
    uvec4 vk[PARTS], vv[PARTS];
    if (begin < end)
        for (int i = 0; i < PARTS; ++i)
            vk[i] = k[k0 + kvIndex(kHead, begin, t + i*NT)];
#endif
    for (uint j = begin; j < end; j += BK) {
        bool full = interior(first, j);
#if !DIRECT
        barrier();
#if STAGED_SG32
        // Load K (and V when side-by-side) right before staging so no async
        // DEVICE_LOAD stays live across softmax LOCAL_STORE writes (avoids
        // G16G spilling and DEVICE_LOAD x LOCAL_STORE scoreboard hazards).
        for (int i = 0; i < PARTS; ++i) {
            stage(t + i*NT, k[k0 + kvIndex(kHead, j, t + i*NT)], false);
#if VBASE
            stage(t + i*NT, v[v0 + kvIndex(kHead, j, t + i*NT)], true);
#endif
        }
#else
        for (int i = 0; i < PARTS; ++i) {
            stage(t + i*NT, vk[i], false);
            vv[i] = v[v0 + kvIndex(kHead, j, t + i*NT)];
#if VBASE
            stage(t + i*NT, vv[i], true);
#endif
        }
#endif
        barrier();
#endif
        C scores[BK/16];
        for (int b = 0; b < BK/16; ++b) scores[b] = C(0.0);
        for (int d = 0; d < D/16; ++d) {
            for (int b = 0; b < BK/16; ++b) {
                B keys;
#if DIRECT
                coopMatLoad(keys, k, k0 + (kHead + j + b*16)*(D/8) + d*2, D/8, COL);
#elif FAST
                coopMatLoad(keys, tile, b*16*PITCH + d*2, PITCH, COL);
#else
                coopMatLoad(keys, tile, b * 16 * STRIDE + d * 16, STRIDE, COL);
#endif
                scores[b] = coopMatMulAdd(query[d], keys, scores[b]);
            }
        }
        for (int b = 0; b < BK/16; ++b)
            coopMatStore(scores[b], scratch, r * BK + b * 256, 16, COL);
#if DIRECT || VBASE
        subgroupBarrier();
#else
        barrier();
#if STAGED_SG32
        for (int i = 0; i < PARTS; ++i)
            stage(t + i*NT, v[v0 + kvIndex(kHead, j, t + i*NT)], true);
#else
        for (int i = 0; i < PARTS; ++i)
            stage(t + i*NT, vv[i], true);
#endif
#endif
#if !DIRECT && !STAGED_SG32
        // Dense heads can prefetch unconditionally with the clamped index.
#if VARLEN
        if (j + BK < end)
#endif
            for (int i = 0; i < PARTS; ++i)
                vk[i] = k[k0 + kvIndex(kHead, j + BK, t + i*NT)];
#endif
        // Transposed scores give consecutive lanes consecutive addresses.
        // A row spans 2 or 4 lanes, independent of matrix fragment layout.
#if STAGED_SG32
        // 2-pass SMEM softmax avoids float weights[COUNT] (frees 16 r32 on M4).
        float top = peak;
        for (int i = 0; i < COUNT; ++i) {
            uint col = i * LANES + lane / 16;
            if (full || (j + col >= left && j + col < limit))
                top = max(top, scratch[r * BK + lane + i * SG] * scale);
        }
        for (uint delta = 16; delta < SG; delta *= 2)
            top = max(top, subgroupShuffleXor(top, delta));
        float correction = exp2((peak - top) * 1.44269504089);
        peak = top;
        float sum = 0;
        for (int i = 0; i < COUNT; ++i) {
            uint col = i * LANES + lane / 16;
            float p = 0;
            if (full || (j + col >= left && j + col < limit)) {
                float s = scratch[r * BK + lane + i * SG] * scale;
                p = weight(s, top);
            }
            sum += p;
            prob[row * (BK+8) + i * LANES + lane / 16] = T(p);
        }
#else
        float weights[COUNT];
        float top = peak;
        for (int i = 0; i < COUNT; ++i) {
            uint col = i * LANES + lane / 16;
            float s = scratch[r * BK + lane + i * SG];
            weights[i] = full || (j + col >= left && j + col < limit) ? s * scale : masked;
            top = max(top, weights[i]);
        }
        for (uint delta = 16; delta < SG; delta *= 2)
            top = max(top, subgroupShuffleXor(top, delta));
        float correction = exp2((peak - top) * 1.44269504089);
        peak = top;
        float sum = 0;
        for (int i = 0; i < COUNT; ++i) {
            float p = weight(weights[i], top);
            sum += p;
            prob[row * (BK+8) + i * LANES + lane / 16] = T(p);
        }
#endif
        for (uint delta = 16; delta < SG; delta *= 2)
            sum += subgroupShuffleXor(sum, delta);
        mass = mass * correction + sum;
        if (lane < 16) rebase[row] = correction;
#if DIRECT || VBASE
        subgroupBarrier();
#else
        barrier();
#endif

        // A zero column stride broadcasts the 16 row factors to every
        // column without assuming a vendor-specific lane-to-row mapping.
        C factor;
        coopMatLoad(factor, rebase, r, 0, COL);
        for (int d = 0; d < D/16; ++d)
            for (int i = 0; i < factor.length(); ++i)
                result[d][i] *= factor[i];
        for (int b = 0; b < BK/16; ++b) {
            A p;
            coopMatLoad(p, prob, r * (BK+8) + b * 16, BK+8, ROW);
            for (int d = 0; d < D/16; ++d) {
                B values;
#if DIRECT
                coopMatLoad(values, v, v0 + (kHead + j + b*16)*(D/8) + d*2, D/8, ROW);
#elif FAST
                coopMatLoad(values, tile, VBASE + b*16*PITCH + d*2, PITCH, ROW);
#else
                coopMatLoad(values, tile, VBASE + d * 16 * VSTRIDE + b * 16, VSTRIDE, COL);
#endif
                result[d] = coopMatMulAdd(p, values, result[d]);
            }
        }
    }

    // Reuse the score space in BK-column slices for the bounded epilogue.
    subgroupBarrier();
    if (lane < 16) {
        rebase[row] = mass > 0 ? 1.0 / mass : 0;
        if (saveLse != 0 && first + row < nq)
            lse[l0 + qHead + (first + row) * QSTEP] = mass > 0 ? peak + log(mass) : 0;
    }
    subgroupBarrier();
    for (int base = 0; base < D; base += BK) {
        for (int b = 0; b < BK/16; ++b)
            coopMatStore(result[base/16 + b], scratch, r * BK + b * 16, BK, ROW);
        subgroupBarrier();
        for (uint i = lane; i < 16 * BK; i += SG) {
            uint y = r + i / BK;
            if (first + y < nq)
                o[o0 + qbase + y * QSTEP * D + base + i % BK] =
                    WRITE(scratch[r * BK + i] * rebase[y]);
        }
        subgroupBarrier();
    }
}
"""

PORTABLE = r"""
// No subgroup operations. Eight lanes share a query, one or two keys per lane.
// Portable BF16 widens on load and uses smaller tiles at D=256.
#define NT (BQ * 8)
shared Vec qt[BQ * (D/4)], kt[BK * (D/4)], vt[BK * (D/4)];
shared float score[BQ * BK];

void main() {
    uint t = gl_LocalInvocationIndex;
    uint row = t / 8, lane = t % 8;
    uint first, qHead, kHead;
    if (!locate(first, qHead, kHead)) return;
    uint qbase = (qHead + first * QSTEP) * D;
    uint begin = lower(first), end = upper(min(nq, first + BQ));
    uint left = lower(first + row), limit = upper(first + row + 1);
    for (uint i = t; i < BQ * (D/4); i += NT) {
        uint x = q0 + qbase + i/(D/4)*QSTEP*D + i%(D/4)*4;
        qt[i] = first + i / (D/4) < nq ?
            LOAD4(q, x) : Vec(0);
    }
    vec4 acc[D/32];
    for (int d = 0; d < D/32; ++d) acc[d] = vec4(0);
    float peak = masked, mass = 0;
    for (uint j = begin; j < end; j += BK) {
        bool full = interior(first, j);
        for (uint i = t; i < BK * (D/4); i += NT) {
            uint pos = (kHead + (j + i/(D/4))*KSTEP)*D + i%(D/4)*4;
            uint x = k0 + pos, y = v0 + pos;
            bool valid = j + i / (D/4) < nk;
            kt[i] = valid ? LOAD4(k, x) : Vec(0);
            vt[i] = valid ? LOAD4(v, y) : Vec(0);
        }
        barrier();
        vec2 s = vec2(0);
        for (int d = 0; d < D/4; ++d) {
            vec4 x = vec4(qt[row * (D/4) + d]);
            s.x += dot(x, vec4(kt[lane * (D/4) + d]));
#if BK == 16
            s.y += dot(x, vec4(kt[(lane+8) * (D/4) + d]));
#endif
        }
        score[row*BK + lane] = full || (j+lane >= left && j+lane < limit) ? s.x * scale : masked;
#if BK == 16
        score[row*BK + lane+8] = full || (j+lane+8 >= left && j+lane+8 < limit) ? s.y * scale : masked;
#endif
        barrier();
        float top = peak;
        for (int i = 0; i < BK; ++i) top = max(top, score[row*BK + i]);
        float correction = exp(peak - top);
        mass *= correction;
        peak = top;
        for (int d = 0; d < D/32; ++d) acc[d] *= correction;
        for (int i = 0; i < BK; ++i) {
            float p = weight(score[row*BK + i], peak);
            mass += p;
            for (int d = 0; d < D/32; ++d)
                acc[d] += p * vec4(vt[i * (D/4) + d * 8 + lane]);
        }
        barrier();
    }
    if (saveLse != 0 && lane == 0 && first + row < nq)
        lse[l0 + qHead + (first + row) * QSTEP] = mass > 0 ? peak + log(mass) : 0;
    if (first + row < nq)
        for (int d = 0; d < D/32; ++d)
            for (int i = 0; i < 4; ++i)
                o[o0 + qbase + row * QSTEP * D + 32*d + 4*lane + i] = WRITE(mass > 0 ? acc[d][i]/mass : 0);
}
"""


BACKWARD = r"""
#ifndef BWD_OPT
#define BWD_OPT 0
#endif
// D=64 has just one subgroup per row-tile, including during the reduction.
// Retain the original SG64 barriers for the staged control.
// In BWD_OPT, dQ with D=64 (PARTS==1) keeps each row-tile subgroup-local
// (even at BQ=32 / MTILES=2), needing zero cross-subgroup workgroup barriers.
#if BWD_OPT
#define MTILES (BQ / 16)
#define KSTEPS (BK / 16)
#define PARTS (D / PART_COLS)
#define FRAGMENTS (PART_COLS / 16)
#define NT (SG * PARTS * MTILES)
#define DS_STRIDE 24
#define DS_BLOCK (16 * DS_STRIDE)
#define STAT_ROWS (KV != 0 ? BK : BQ)
#if PARTS == 1 && (MTILES == 1 || !KV)
#define tileBarrier subgroupBarrier
#else
#define tileBarrier barrier
#endif
#elif SG && D == 64 && (DIRECT || SG == 32)
#define tileBarrier subgroupBarrier
#else
#define tileBarrier barrier
#endif

// Rows always index the owned gradient. For dKV the score tile is K*Q^T
// and dP is V*dO^T. For dQ they are Q*K^T and dO*V^T. This way the
// gradient products can use the same row-major layout in both passes.
#if SG
#if !BWD_OPT
// Split the two inner products over the same 64 columns as the output.
// A 32-column split at D=128 pushed SG32 dKV past 16 KiB per group
// and slowed the RX 7900 XTX wave32 control.
#define PARTS (D/64)
#define NT (SG * PARTS)
#define STAT_ROWS BQ
#endif
// Offset adjacent rows by one vector to spread matrix loads across banks.
#if !DIRECT
#define PITCH (D/8 + 1)
shared uvec4 x[BQ * PITCH], y[BQ * PITCH];
#endif
#if BWD_OPT
shared float scores[MTILES * PARTS * KSTEPS * 256], dots[MTILES * PARTS * KSTEPS * 256];
#else
shared float scores[PARTS * 256], dots[PARTS * 256];
#endif
#define Weight T
#else
#define NT 64
#define WIDTH (D/4)
#define STAT_ROWS BQ
#if BF
// Pack the original BF16 bits in shared memory, including subnormals.
#define Pack uvec2
#define PACK4(a, i) uvec2(uint(a[i]) | (uint(a[i+1]) << 16), uint(a[i+2]) | (uint(a[i+3]) << 16))
vec4 expand(uvec2 v) {
    return uintBitsToFloat(uvec4(v.x << 16, v.x & 0xffff0000u,
                                  v.y << 16, v.y & 0xffff0000u));
}
#else
#define Pack f16vec4
#define PACK4 LOAD4
#define expand vec4
#endif
shared Pack x[BQ * WIDTH], y[BQ * WIDTH], fixedX[BQ * WIDTH], fixedY[BQ * WIDTH];
#define Weight float
#endif
#if BWD_OPT
shared Weight ds[MTILES * KSTEPS * DS_BLOCK];
#if KV
shared Weight prob[MTILES * KSTEPS * DS_BLOCK];
#endif
#else
shared Weight ds[BQ * BQ];
#if KV
shared Weight prob[BQ * BQ];
#endif
#endif
#if !FAST
shared float partial[NT];
#endif
shared float delta[STAT_ROWS], norm[STAT_ROWS];

#if SG
// One lane owns two (SG64) or four (SG32) eight-half vectors
// in every tile. Keep the next tile in registers while its
// predecessor uses the padded shared arrays in both orientations.
#define LANES (NT/STAT_ROWS)
#define NVECS (D/8/LANES)
struct Tile {
    uvec4 a[NVECS], b[NVECS];
    float sum, logSumExp;
};

vec4 expand(uvec2 v) {
#if BF
    return uintBitsToFloat(uvec4(v.x << 16, v.x & 0xffff0000u,
                                  v.y << 16, v.y & 0xffff0000u));
#else
    return vec4(unpackFloat2x16(v.x), unpackFloat2x16(v.y));
#endif
}

// Arrange row lanes by subgroup explicitly. Local invocation numbering
// need not match subgroup order. LANES divides SG for every head size.
#if FAST
#define ROW_THREAD (gl_SubgroupID * SG + gl_SubgroupInvocationID)
void publishStats(uint r, uint lane, float sum, float logSumExp) {
    for (uint width = 1; width < LANES; width *= 2)
        sum += subgroupShuffleXor(sum, width);
    if (lane == 0) {
        delta[r] = sum;
        norm[r] = logSumExp;
    }
}
#else
#define ROW_THREAD gl_LocalInvocationIndex
#endif

#if DIRECT
// The score barrier publishes the row statistics too. The weight
// barrier protects both arrays from reuse by the next iteration.
void rowStats(uint base, uint count) {
    uint t = ROW_THREAD;
    uint r = t / LANES, lane = t % LANES;
    uint row = base + min(r, count-1) * QSTEP;
    float sum = 0;
    for (int h = 0; h < NVECS; ++h) {
        uint i = row * (D/8) + lane + h * LANES;
        uvec4 a = o[o0+i], b = dout[do0+i];
        sum += dot(expand(a.xy), expand(b.xy)) + dot(expand(a.zw), expand(b.zw));
    }
    publishStats(r, lane, sum, lse[l0 + row]);
}
#else
Tile fetch(uint base, uint count, bool query) {
    uint t = ROW_THREAD;
    uint row = base + min(t / LANES, count-1) * (query ? QSTEP : KSTEP);
    Tile data;
    data.sum = 0;
    data.logSumExp = query ? lse[l0 + row] : 0;
    for (int h = 0; h < NVECS; ++h) {
        uint i = row * (D/8) + t % LANES + h * LANES;
        data.a[h] = query ? q[q0+i] : k[k0+i];
        uvec4 b = query ? dout[do0+i] : v[v0+i];
        data.b[h] = b;
        if (query) {
            uvec4 a = o[o0+i];
            data.sum += dot(expand(a.xy), expand(b.xy)) + dot(expand(a.zw), expand(b.zw));
        }
    }
    return data;
}

void stage(Tile data, bool query) {
    uint t = ROW_THREAD;
    uint r = t / LANES, lane = t % LANES;
    for (int h = 0; h < NVECS; ++h) {
        uint i = r * PITCH + lane + h * LANES;
        x[i] = data.a[h];
        y[i] = data.b[h];
    }
#if FAST
    if (query) publishStats(r, lane, data.sum, data.logSumExp);
    tileBarrier();
#else
    if (query) {
        partial[t] = data.sum;
        if (lane == 0) norm[r] = data.logSumExp;
    }
    tileBarrier();
    // Publish delta at the next existing barrier (after the fixed
    // operands or the matrix products), before any weights read it.
    if (query && t < BQ) {
        float sum = 0;
        for (int i = 0; i < LANES; ++i) sum += partial[t*LANES+i];
        delta[t] = sum;
    }
#endif
}
#endif
#else
// Preprocess D_i alongside the Q/dO load. The query pass does this once,
// the KV pass once per streamed tile. Nothing persists between dispatches.
void stage(uint base, uint count, bool query) {
    uint t = gl_LocalInvocationIndex;
    float sum = 0;
    uint r = t / (NT/BQ);
    uint lane = t % (NT/BQ);
    uint row = base + min(r, count-1) * (query ? QSTEP : KSTEP);
    if (query && lane == 0) norm[r] = lse[l0 + row];
    for (uint c = lane; c < WIDTH; c += NT/BQ) {
        uint i = row * D + c * 4;
        Pack b = query ? PACK4(dout, i+do0) : PACK4(v, i+v0);
        x[r*WIDTH+c] = query ? PACK4(q, i+q0) : PACK4(k, i+k0);
        y[r*WIDTH+c] = b;
        if (query) sum += dot(expand(b), vec4(LOAD4(o, i+o0)));
    }
    if (query) {
        partial[t] = sum;
        tileBarrier();
        if (t < BQ) {
            float totalDot = 0;
            for (int i = 0; i < NT/BQ; ++i) totalDot += partial[t*(NT/BQ)+i];
            delta[t] = totalDot;
        }
    }
    tileBarrier();
}
#endif

#if !BWD_OPT
void weights(uint i, uint first, uint j, float score, float dp) {
#if KV
    uint r = i % BQ;
#else
    uint r = i / BQ;
#endif
    // The lower and upper bounds are monotone across the owned rows.
    bool edge = j < lower(first + BQ - 1) || j + BQ > upper(first + 1);
#if SG
    float p = exp2((score * scale - norm[r]) * 1.44269504089);
#else
    float p = exp(score * scale - norm[r]);
#endif
    if (edge) {
        uint owned = first + i / BQ, streamed = j + i % BQ;
        if (streamed < lower(owned) || streamed >= upper(owned + 1)) p = 0;
    }
    ds[i] = Weight(p * (dp - delta[r]));
#if KV
    prob[i] = Weight(p);
#endif
}
#endif

void main() {
    uint t = gl_LocalInvocationIndex;
    uint first, qHead, kHead;
    if (!locate(first, qHead, kHead)) return;
    uint begin = lower(first), end = upper(min(KV != 0 ? nk : nq, first + BQ));
#if DENSE_WINDOW && DIRECT
    // Direct loads read complete fragments. Round down the first tile so
    // the final load stays inside the aligned sequence, even for odd radii.
    begin -= begin % BQ;
#endif
#if KV
#define FIXED_X k
#define FIXED_X0 k0
#define FIXED_Y v
#define FIXED_Y0 v0
#define STREAM_X q
#define STREAM_X0 q0
#define STREAM_Y dout
#define STREAM_Y0 do0
    uint base = kHead + first * KSTEP, count = nk - first;
    uint src = qHead, groups = groupSize, stepIn = QSTEP, stepOut = KSTEP;
#else
#define FIXED_X q
#define FIXED_X0 q0
#define FIXED_Y dout
#define FIXED_Y0 do0
#define STREAM_X k
#define STREAM_X0 k0
#define STREAM_Y v
#define STREAM_Y0 v0
    uint base = qHead + first * QSTEP, count = nq - first;
    uint src = kHead, groups = 1, stepIn = KSTEP, stepOut = QSTEP;
#endif
#if BWD_OPT
#if !KV
    rowStats(base, count);
#endif
    uint mTile = gl_SubgroupID / uint(PARTS);
    uint pId = gl_SubgroupID % uint(PARTS);
    uint col = pId * uint(PART_COLS);
    uint mFirst = first + mTile * 16u;
    uint mBase = base + mTile * 16u * stepOut;
    uint mScoreBase = mTile * uint(PARTS * KSTEPS * 256);
    uint slot = mScoreBase + pId * uint(KSTEPS * 256);
    uint dsBase = mTile * uint(KSTEPS * DS_BLOCK);
    A fixedX[FRAGMENTS], fixedY[FRAGMENTS];
    C acc[FRAGMENTS];
#if KV
    C val[FRAGMENTS];
#endif
    for (int h = 0; h < FRAGMENTS; ++h) {
        uint off = mBase * (D/8) + col/8 + uint(h * 2);
        coopMatLoad(fixedX[h], FIXED_X, FIXED_X0 + off, D/8, ROW);
        coopMatLoad(fixedY[h], FIXED_Y, FIXED_Y0 + off, D/8, ROW);
        acc[h] = C(0.0);
#if KV
        val[h] = C(0.0);
#endif
    }
    uint lt = pId * uint(SG) + gl_SubgroupInvocationID;
    uint gnt = uint(PARTS * SG);
    for (uint g = 0u; g < groups; ++g) {
        if (begin >= end) break;
        uint start = src + g * HSTEP;
        for (uint j = begin; j < end; j += uint(BK)) {
            uint streamRow = start + j * stepIn;
            int kCount = (KSTEPS > 1 && (j + 16u < end)) ? KSTEPS : 1;
#if KV
            rowStats(streamRow, end - j);
#endif
            for (int kb = 0; kb < kCount; ++kb) {
                C s = C(0.0), dp = C(0.0);
                uint kRow = streamRow + uint(kb * 16) * stepIn;
                for (int h = 0; h < FRAGMENTS; ++h) {
                    B u, w;
                    uint off = kRow * (D/8) + col/8 + uint(h * 2);
                    coopMatLoad(u, STREAM_X, STREAM_X0 + off, D/8, COL);
                    coopMatLoad(w, STREAM_Y, STREAM_Y0 + off, D/8, COL);
                    s = coopMatMulAdd(fixedX[h], u, s);
                    dp = coopMatMulAdd(fixedY[h], w, dp);
                }
                coopMatStore(s, scores, slot + uint(kb * 256), 16, ROW);
                coopMatStore(dp, dots, slot + uint(kb * 256), 16, ROW);
            }
            tileBarrier();
            for (int kb = 0; kb < kCount; ++kb) {
                uint jSub = j + uint(kb * 16);
                bool edge = jSub < lower(mFirst + 15u) || jSub + 16u > upper(mFirst + 1u);
                uint outOff = dsBase + uint(kb * DS_BLOCK);
                uint kbOff = uint(kb * 256);
                for (uint i = lt; i < 256u; i += gnt) {
                    float score = 0.0, dotp = 0.0;
                    for (int b = 0; b < PARTS; ++b) {
                        uint sIdx = mScoreBase + uint(b * KSTEPS * 256) + kbOff + i;
                        score += scores[sIdx];
                        dotp += dots[sIdx];
                    }
                    uint rLoc = i >> 4u;
                    uint cLoc = i & 15u;
#if KV
                    uint statR = uint(kb * 16) + cLoc;
#else
                    uint statR = mTile * 16u + rLoc;
#endif
                    float p = exp2((score * scale - norm[statR]) * 1.44269504089);
                    if (edge) {
                        uint owned = mFirst + rLoc, streamed = jSub + cLoc;
                        if (streamed < lower(owned) || streamed >= upper(owned + 1u)) p = 0.0;
                    }
                    uint dst = outOff + rLoc * uint(DS_STRIDE) + cLoc;
                    ds[dst] = Weight(p * (dotp - delta[statR]));
#if KV
                    prob[dst] = Weight(p);
#endif
                }
            }
            tileBarrier();
            for (int kb = 0; kb < kCount; ++kb) {
                A deriv;
                coopMatLoad(deriv, ds, dsBase + uint(kb * DS_BLOCK), DS_STRIDE, ROW);
#if KV
                A pMat;
                coopMatLoad(pMat, prob, dsBase + uint(kb * DS_BLOCK), DS_STRIDE, ROW);
#endif
                uint kRow = streamRow + uint(kb * 16) * stepIn;
                for (int h = 0; h < FRAGMENTS; ++h) {
                    B u;
                    uint off = kRow * (D/8) + col/8 + uint(h * 2);
                    coopMatLoad(u, STREAM_X, STREAM_X0 + off, D/8, ROW);
                    acc[h] = coopMatMulAdd(deriv, u, acc[h]);
#if KV
                    B w;
                    coopMatLoad(w, STREAM_Y, STREAM_Y0 + off, D/8, ROW);
                    val[h] = coopMatMulAdd(pMat, w, val[h]);
#endif
                }
            }
        }
    }
    tileBarrier();
    for (int h = 0; h < FRAGMENTS; ++h) {
        coopMatStore(acc[h], scores, slot, 16, ROW);
#if KV
        coopMatStore(val[h], dots, slot, 16, ROW);
#endif
        subgroupBarrier();
        for (uint i = gl_SubgroupInvocationID; i < 256u; i += SG) {
            uint rLoc = i >> 4u, cLoc = i & 15u;
            if (mTile * 16u + rLoc >= count) continue;
            uint pos = (mBase + rLoc * stepOut) * D + col + uint(h * 16) + cLoc;
            grad[grad0 + pos] = WRITE(scores[slot + i] * scale);
#if KV
            dv[dv0 + pos] = WRITE(dots[slot + i]);
#endif
        }
        subgroupBarrier();
    }
#elif SG
#if DIRECT
#if !KV
    rowStats(base, count);
#endif
#else
    stage(fetch(base, count, KV == 0), KV == 0);
#endif
    uint col = gl_SubgroupID * 64;
    uint slot = gl_SubgroupID * 256;
    A fixedX[4], fixedY[4];
    C acc[4];
#if KV
    C val[4];
#endif
    for (int h = 0; h < 4; ++h) {
#if DIRECT
        uint off = base*(D/8) + col/8 + h*2;
        coopMatLoad(fixedX[h], FIXED_X, FIXED_X0+off, D/8, ROW);
        coopMatLoad(fixedY[h], FIXED_Y, FIXED_Y0+off, D/8, ROW);
#else
        coopMatLoad(fixedX[h], x, col/8 + h*2, PITCH, ROW);
        coopMatLoad(fixedY[h], y, col/8 + h*2, PITCH, ROW);
#endif
        acc[h] = C(0.0);
#if KV
        val[h] = C(0.0);
#endif
    }
#else
    stage(base, count, KV == 0);
    for (uint i = t; i < BQ * WIDTH; i += NT) {
        fixedX[i] = x[i];
        fixedY[i] = y[i];
    }
    uint row = t / BQ, lane = t % BQ;
    vec4 acc[D/32], val[D/32];
    for (int h = 0; h < D/32; ++h) {
        acc[h] = vec4(0);
        val[h] = vec4(0);
    }
#endif
#if !BWD_OPT
    for (uint g = 0; g < groups; ++g) {
#if SG
        if (begin >= end) break;
        uint start = src + g*HSTEP;
#if !DIRECT && SG != 32
        Tile next = fetch(start + begin*stepIn, end - begin, KV != 0);
#endif
#endif
        for (uint j = begin; j < end; j += BQ) {
#if DIRECT
            uint streamRow = start + j*stepIn;
#if KV
            rowStats(streamRow, end-j);
#endif
#else
            tileBarrier();
#endif
#if SG
#if !DIRECT
#if SG == 32
            // Fetch right before staging on staged SG32 (M4 G16G) to free
            // 32 r32 (Tile next) and keep zero DEVICE_LOADs live across
            // coopMatStore / ds / prob LOCAL_STORE writes.
            stage(fetch(start + j*stepIn, end - j, KV != 0), KV != 0);
#else
            stage(next, KV != 0);
            if (j + BQ < end)
                next = fetch(start + (j + BQ)*stepIn, end - j - BQ, KV != 0);
#endif
#endif
            C s = C(0.0), dp = C(0.0);
            for (int h = 0; h < 4; ++h) {
                B u, w;
#if DIRECT
                uint off = streamRow*(D/8) + col/8 + h*2;
                coopMatLoad(u, STREAM_X, STREAM_X0+off, D/8, COL);
                coopMatLoad(w, STREAM_Y, STREAM_Y0+off, D/8, COL);
#else
                coopMatLoad(u, x, col/8 + h*2, PITCH, COL);
                coopMatLoad(w, y, col/8 + h*2, PITCH, COL);
#endif
                s = coopMatMulAdd(fixedX[h], u, s);
                dp = coopMatMulAdd(fixedY[h], w, dp);
            }
            coopMatStore(s, scores, slot, 16, ROW);
            coopMatStore(dp, dots, slot, 16, ROW);
            tileBarrier();
            for (uint i = t; i < 256; i += NT) {
                float score = 0, dotp = 0;
                for (int b = 0; b < PARTS; ++b) {
                    score += scores[b*256+i];
                    dotp += dots[b*256+i];
                }
                weights(i, first, j, score, dotp);
            }
            tileBarrier();
            A deriv;
            coopMatLoad(deriv, ds, 0, 16, ROW);
#if KV
            A p;
            coopMatLoad(p, prob, 0, 16, ROW);
#endif
            for (int h = 0; h < 4; ++h) {
                B u;
#if DIRECT
                uint off = streamRow*(D/8) + col/8 + h*2;
                coopMatLoad(u, STREAM_X, STREAM_X0+off, D/8, ROW);
#else
                coopMatLoad(u, x, col/8 + h*2, PITCH, ROW);
#endif
                acc[h] = coopMatMulAdd(deriv, u, acc[h]);
#if KV
                B w;
#if DIRECT
                coopMatLoad(w, STREAM_Y, STREAM_Y0+off, D/8, ROW);
#else
                coopMatLoad(w, y, col/8 + h*2, PITCH, ROW);
#endif
                val[h] = coopMatMulAdd(p, w, val[h]);
#endif
            }
#else
            stage(src + g*HSTEP + j*stepIn, end - j, KV != 0);
            float s = 0, dp = 0;
            for (int h = 0; h < WIDTH; ++h) {
                s += dot(expand(fixedX[row*WIDTH+h]), expand(x[lane*WIDTH+h]));
                dp += dot(expand(fixedY[row*WIDTH+h]), expand(y[lane*WIDTH+h]));
            }
            weights(t, first, j, s, dp);
            tileBarrier();
            for (int i = 0; i < BQ; ++i) {
                for (int h = 0; h < D/32; ++h) {
                    acc[h] += ds[row*BQ+i] * expand(x[i*WIDTH+h*8+lane]);
#if KV
                    val[h] += prob[row*BQ+i] * expand(y[i*WIDTH+h*8+lane]);
#endif
                }
            }
#endif
        }
    }
#if SG
    // Reuse the two partial product buffers for FP32 accumulator stores.
    tileBarrier();
    for (int h = 0; h < 4; ++h) {
        coopMatStore(acc[h], scores, slot, 16, ROW);
#if KV
        coopMatStore(val[h], dots, slot, 16, ROW);
#endif
        subgroupBarrier();
        for (uint i = gl_SubgroupInvocationID; i < 256; i += SG) {
            if (i/16 >= count) continue;
            uint pos = (base + i/16 * stepOut) * D + col + h*16 + i%16;
            grad[grad0+pos] = WRITE(scores[slot+i] * scale);
#if KV
            dv[dv0+pos] = WRITE(dots[slot+i]);
#endif
        }
        subgroupBarrier();
    }
#else
    if (row >= count) return;
    for (int h = 0; h < D/32; ++h) {
        for (int i = 0; i < 4; ++i) {
            uint pos = (base + row * stepOut) * D + h*32 + lane*4 + i;
            grad[grad0+pos] = WRITE(acc[h][i] * scale);
#if KV
            dv[dv0+pos] = WRITE(val[h][i]);
#endif
        }
    }
#endif
#endif
}
"""


FWD_OPT_SHADER = r"""
// Dedicated direct-load FlashAttention-2 forward kernel for SG32 + CoopMat2
// (Apple M5 NAX). Features:
//  - Multi-subgroup BQ tiles (up to 4x L1 K/V reuse) with zero WG barriers
//    at D=64/128 (PARTS=1), and 4-subgroup D-split (64 cols/sg) at D=256
//    (PARTS=4) to eliminate register spilling.
//  - Per-subgroup tight causal bounds and interior tile fast path.
//  - 2-pass streaming SMEM softmax in log2 domain (zero weights[] register
//    array), packed 32-bit probability writes, and subgroup-uniform rescale skip.
//  - Burst-loaded K and V fragments to overlap memory latency with NAX MMAs.
const float masked = -3.40282346e38;
#define LOG2E 1.4426950408889634
#define P_STRIDE ((BK + 8) / 2)
#define MTILES (BQ / 16)

uint pack2(float a, float b) {
#if BF
    return (floatBitsToUint(float(T(a))) >> 16u) |
           (floatBitsToUint(float(T(b))) & 0xffff0000u);
#else
    return packHalf2x16(vec2(a, b));
#endif
}

#if PARTS == 1
shared float scratch[BQ * BK];
#else
shared float pscores[MTILES * PARTS * 16 * BK];
#endif
shared uint prob[BQ * P_STRIDE];
shared float rebase[BQ];

void main() {
    uint lane = gl_SubgroupInvocationID;
    uint first, qHead, kHead;
    if (!locate(first, qHead, kHead)) return;
    const float scaleLog2 = scale * LOG2E;
#if PARTS == 1
    uint r = gl_SubgroupID * 16u;
    if (first + r >= nq) return;
    uint row = r + (lane & 15u);
    uint qRowBase = qHead + first + r;
    uint sgEnd = upper(min(nq, first + r + 16u));
    uint limit = upper(first + row + 1u);
    uint minLimit = upper(first + r + 1u);

    A query[D / 16];
    C result[D / 16];
    for (int d = 0; d < D / 16; ++d) {
        coopMatLoad(query[d], q, q0 + qRowBase * (D / 8) + uint(d * 2), D / 8, ROW);
        result[d] = C(0.0);
    }
    float peakRaw = masked, peakLog2 = masked, mass = 0.0;

    for (uint j = 0u; j < sgEnd; j += uint(BK)) {
#if BK == 64
        bool secondHalf = (j + 32u < sgEnd);
        uint activeBK = secondHalf ? 64u : 32u;
        int activeCount = secondHalf ? 32 : 16;
        int activeBlocks = secondHalf ? 4 : 2;
#else
        uint activeBK = 32u;
        int activeCount = 16;
        int activeBlocks = 2;
#endif
        bool full = (causal == 0u) || (j + activeBK <= minLimit);

#if BK == 64 && D == 128
        // Compute Q*K^T in two 32-col strips reusing scores[2] to stay <= 240 halfregs.
        for (int strip = 0; strip < (secondHalf ? 2 : 1); ++strip) {
            C scores[2];
            scores[0] = C(0.0);
            scores[1] = C(0.0);
            uint kStrip = k0 + (kHead + j + uint(strip * 32)) * (D / 8);
            for (int d = 0; d < D / 16; ++d) {
                B k0m, k1m;
                uint off = kStrip + uint(d * 2);
                coopMatLoad(k0m, k, off, D / 8, COL);
                coopMatLoad(k1m, k, off + 16u * (D / 8), D / 8, COL);
                scores[0] = coopMatMulAdd(query[d], k0m, scores[0]);
                scores[1] = coopMatMulAdd(query[d], k1m, scores[1]);
            }
            coopMatStore(scores[0], scratch, r * uint(BK) + uint(strip * 512), 16, COL);
            coopMatStore(scores[1], scratch, r * uint(BK) + uint(strip * 512 + 256), 16, COL);
        }
#elif BK == 64
        // D == 64: scores[4] stays comfortably within register budget.
        if (secondHalf) {
            C scores[4];
            scores[0] = C(0.0);
            scores[1] = C(0.0);
            scores[2] = C(0.0);
            scores[3] = C(0.0);
            uint kBase = k0 + (kHead + j) * (D / 8);
            for (int d = 0; d < D / 16; ++d) {
                B k0m, k1m, k2m, k3m;
                uint off = kBase + uint(d * 2);
                coopMatLoad(k0m, k, off, D / 8, COL);
                coopMatLoad(k1m, k, off + 16u * (D / 8), D / 8, COL);
                coopMatLoad(k2m, k, off + 32u * (D / 8), D / 8, COL);
                coopMatLoad(k3m, k, off + 48u * (D / 8), D / 8, COL);
                scores[0] = coopMatMulAdd(query[d], k0m, scores[0]);
                scores[1] = coopMatMulAdd(query[d], k1m, scores[1]);
                scores[2] = coopMatMulAdd(query[d], k2m, scores[2]);
                scores[3] = coopMatMulAdd(query[d], k3m, scores[3]);
            }
            coopMatStore(scores[0], scratch, r * uint(BK) + 0u, 16, COL);
            coopMatStore(scores[1], scratch, r * uint(BK) + 256u, 16, COL);
            coopMatStore(scores[2], scratch, r * uint(BK) + 512u, 16, COL);
            coopMatStore(scores[3], scratch, r * uint(BK) + 768u, 16, COL);
        } else {
            C scores[2];
            scores[0] = C(0.0);
            scores[1] = C(0.0);
            uint kBase = k0 + (kHead + j) * (D / 8);
            for (int d = 0; d < D / 16; ++d) {
                B k0m, k1m;
                uint off = kBase + uint(d * 2);
                coopMatLoad(k0m, k, off, D / 8, COL);
                coopMatLoad(k1m, k, off + 16u * (D / 8), D / 8, COL);
                scores[0] = coopMatMulAdd(query[d], k0m, scores[0]);
                scores[1] = coopMatMulAdd(query[d], k1m, scores[1]);
            }
            coopMatStore(scores[0], scratch, r * uint(BK) + 0u, 16, COL);
            coopMatStore(scores[1], scratch, r * uint(BK) + 256u, 16, COL);
        }
#else
        // BK == 32 (D == 64 or D == 128)
        {
            C scores[2];
            scores[0] = C(0.0);
            scores[1] = C(0.0);
            uint kBase = k0 + (kHead + j) * (D / 8);
#if D == 64
            for (int d = 0; d < D / 16; d += 2) {
                B k00, k01, k10, k11;
                uint off0 = kBase + uint(d * 2);
                uint off1 = kBase + uint((d + 1) * 2);
                coopMatLoad(k00, k, off0, D / 8, COL);
                coopMatLoad(k01, k, off0 + 16u * (D / 8), D / 8, COL);
                coopMatLoad(k10, k, off1, D / 8, COL);
                coopMatLoad(k11, k, off1 + 16u * (D / 8), D / 8, COL);
                scores[0] = coopMatMulAdd(query[d], k00, scores[0]);
                scores[1] = coopMatMulAdd(query[d], k01, scores[1]);
                scores[0] = coopMatMulAdd(query[d + 1], k10, scores[0]);
                scores[1] = coopMatMulAdd(query[d + 1], k11, scores[1]);
            }
#else
            for (int d = 0; d < D / 16; ++d) {
                B k0m, k1m;
                uint off = kBase + uint(d * 2);
                coopMatLoad(k0m, k, off, D / 8, COL);
                coopMatLoad(k1m, k, off + 16u * (D / 8), D / 8, COL);
                scores[0] = coopMatMulAdd(query[d], k0m, scores[0]);
                scores[1] = coopMatMulAdd(query[d], k1m, scores[1]);
            }
#endif
            coopMatStore(scores[0], scratch, r * uint(BK) + 0u, 16, COL);
            coopMatStore(scores[1], scratch, r * uint(BK) + 256u, 16, COL);
        }
#endif
        subgroupBarrier();

        uint sBase = r * uint(BK) + lane;
        float tileRawMax = masked;
        if (full) {
            for (int i = 0; i < activeCount; ++i)
                tileRawMax = max(tileRawMax, scratch[sBase + uint(i * 32)]);
        } else {
            for (int i = 0; i < activeCount; ++i) {
                uint col = uint(i * 2) + (lane >> 4u);
                if (j + col < limit)
                    tileRawMax = max(tileRawMax, scratch[sBase + uint(i * 32)]);
            }
        }
        tileRawMax = max(tileRawMax, subgroupShuffleXor(tileRawMax, 16u));
        float topRaw = max(peakRaw, tileRawMax);
        float topLog2 = (topRaw == masked) ? masked : topRaw * scaleLog2;
        bool rowNeedsRescale = (peakRaw != masked) && (topRaw > peakRaw);
        float correction = rowNeedsRescale ? exp2(peakLog2 - topLog2) : 1.0;

        float sum = 0.0;
        if (full) {
            for (int i = 0; i < activeCount; ++i) {
                float s = scratch[sBase + uint(i * 32)];
                float p = exp2(fma(s, scaleLog2, -topLog2));
                sum += p;
                float pOther = subgroupShuffleXor(p, 16u);
                if (lane < 16u)
                    prob[row * uint(P_STRIDE) + uint(i)] = pack2(p, pOther);
            }
        } else {
            for (int i = 0; i < activeCount; ++i) {
                uint col = uint(i * 2) + (lane >> 4u);
                float p = 0.0;
                if (j + col < limit) {
                    float s = scratch[sBase + uint(i * 32)];
                    p = exp2(fma(s, scaleLog2, -topLog2));
                }
                sum += p;
                float pOther = subgroupShuffleXor(p, 16u);
                if (lane < 16u)
                    prob[row * uint(P_STRIDE) + uint(i)] = pack2(p, pOther);
            }
        }
        sum += subgroupShuffleXor(sum, 16u);
        mass = mass * correction + sum;
        peakRaw = topRaw;
        peakLog2 = topLog2;

        bool doRescale = subgroupAny(rowNeedsRescale);
        if (doRescale && lane < 16u) rebase[row] = correction;
        subgroupBarrier();
        if (doRescale) {
            C factor;
            coopMatLoad(factor, rebase, r, 0, COL);
            for (int d = 0; d < D / 16; ++d)
                for (int i = 0; i < factor.length(); ++i)
                    result[d][i] *= factor[i];
        }

        for (int b = 0; b < activeBlocks; ++b) {
            A p;
            coopMatLoad(p, prob, r * uint(P_STRIDE) + uint(b * 8), uint(P_STRIDE), ROW);
            uint vBase = v0 + (kHead + j + uint(b * 16)) * (D / 8);
            for (int d = 0; d < D / 16; d += 4) {
                B v0m, v1m, v2m, v3m;
                coopMatLoad(v0m, v, vBase + uint((d + 0) * 2), D / 8, ROW);
                coopMatLoad(v1m, v, vBase + uint((d + 1) * 2), D / 8, ROW);
                coopMatLoad(v2m, v, vBase + uint((d + 2) * 2), D / 8, ROW);
                coopMatLoad(v3m, v, vBase + uint((d + 3) * 2), D / 8, ROW);
                result[d + 0] = coopMatMulAdd(p, v0m, result[d + 0]);
                result[d + 1] = coopMatMulAdd(p, v1m, result[d + 1]);
                result[d + 2] = coopMatMulAdd(p, v2m, result[d + 2]);
                result[d + 3] = coopMatMulAdd(p, v3m, result[d + 3]);
            }
        }
    }

    subgroupBarrier();
    if (lane < 16u) {
        rebase[row] = mass > 0.0 ? 1.0 / mass : 0.0;
        if (saveLse != 0u && first + row < nq)
            lse[l0 + qHead + first + row] = mass > 0.0 ? peakRaw * scale + log(mass) : 0.0;
    }
    subgroupBarrier();
    uint oBase = o0 + (qHead + first) * uint(D);
    for (int base = 0; base < D; base += BK) {
        for (int b = 0; b < BK / 16; ++b)
            coopMatStore(result[base / 16 + b], scratch, r * uint(BK) + uint(b * 16), uint(BK), ROW);
        subgroupBarrier();
        for (uint i = lane; i < uint(16 * BK); i += 32u) {
            uint y = r + i / uint(BK);
            if (first + y < nq)
                o[oBase + y * uint(D) + uint(base) + i % uint(BK)] =
                    WRITE(scratch[r * uint(BK) + i] * rebase[y]);
        }
        subgroupBarrier();
    }
#else
    // PARTS == 4 (D == 256, BK == 32): each subgroup owns 64 columns (4 fragments),
    // eliminating the 416-halfreg spilling with only 2 barrier()s per K-tile.
    uint mTile = gl_SubgroupID / 4u;
    uint pId = gl_SubgroupID & 3u;
    uint r = mTile * 16u;
    uint row = r + (lane & 15u);
    uint colD = pId * 64u;
    uint colD8 = pId * 8u;
    bool validTile = (first + r < nq);
    uint qRowBase = qHead + (validTile ? (first + r) : first);
    uint end = upper(min(nq, first + uint(BQ)));
    uint mEnd = validTile ? upper(min(nq, first + r + 16u)) : 0u;
    uint limit = upper(first + row + 1u);
    uint minLimit = upper(first + r + 1u);

    A query[4];
    C result[4];
    for (int h = 0; h < 4; ++h) {
        coopMatLoad(query[h], q, q0 + qRowBase * (D / 8) + colD8 + uint(h * 2), D / 8, ROW);
        result[h] = C(0.0);
    }
    float peakRaw = masked, peakLog2 = masked, mass = 0.0;
    uint mScoreBase = mTile * 2048u;
    uint pSlot = mScoreBase + pId * 512u;

    for (uint j = 0u; j < end; j += 32u) {
        bool activeIter = validTile && (j < mEnd);
        if (activeIter) {
            C scores[2];
            scores[0] = C(0.0);
            scores[1] = C(0.0);
            uint kBase = k0 + (kHead + j) * (D / 8) + colD8;
            for (int h = 0; h < 4; h += 2) {
                B k00, k01, k10, k11;
                uint off0 = kBase + uint(h * 2);
                uint off1 = kBase + uint((h + 1) * 2);
                coopMatLoad(k00, k, off0, D / 8, COL);
                coopMatLoad(k01, k, off0 + 16u * (D / 8), D / 8, COL);
                coopMatLoad(k10, k, off1, D / 8, COL);
                coopMatLoad(k11, k, off1 + 16u * (D / 8), D / 8, COL);
                scores[0] = coopMatMulAdd(query[h], k00, scores[0]);
                scores[1] = coopMatMulAdd(query[h], k01, scores[1]);
                scores[0] = coopMatMulAdd(query[h + 1], k10, scores[0]);
                scores[1] = coopMatMulAdd(query[h + 1], k11, scores[1]);
            }
            coopMatStore(scores[0], pscores, pSlot, 16, COL);
            coopMatStore(scores[1], pscores, pSlot + 256u, 16, COL);
        }
        barrier();

        bool doRescale = false;
        if (activeIter) {
            bool full = (causal == 0u) || (j + 32u <= minLimit);
            float tileRawMax = masked;
            if (full) {
                for (int i = 0; i < 16; ++i) {
                    uint idx = mScoreBase + lane + uint(i * 32);
                    float s = (pscores[idx] + pscores[idx + 512u]) +
                              (pscores[idx + 1024u] + pscores[idx + 1536u]);
                    tileRawMax = max(tileRawMax, s);
                }
            } else {
                for (int i = 0; i < 16; ++i) {
                    uint col = uint(i * 2) + (lane >> 4u);
                    if (j + col < limit) {
                        uint idx = mScoreBase + lane + uint(i * 32);
                        float s = (pscores[idx] + pscores[idx + 512u]) +
                                  (pscores[idx + 1024u] + pscores[idx + 1536u]);
                        tileRawMax = max(tileRawMax, s);
                    }
                }
            }
            tileRawMax = max(tileRawMax, subgroupShuffleXor(tileRawMax, 16u));
            float topRaw = max(peakRaw, tileRawMax);
            float topLog2 = (topRaw == masked) ? masked : topRaw * scaleLog2;
            bool rowNeedsRescale = (peakRaw != masked) && (topRaw > peakRaw);
            doRescale = subgroupAny(rowNeedsRescale);

            if (pId == 0u) {
                float correction = rowNeedsRescale ? exp2(peakLog2 - topLog2) : 1.0;
                float sum = 0.0;
                if (full) {
                    for (int i = 0; i < 16; ++i) {
                        uint idx = mScoreBase + lane + uint(i * 32);
                        float s = (pscores[idx] + pscores[idx + 512u]) +
                                  (pscores[idx + 1024u] + pscores[idx + 1536u]);
                        float p = exp2(fma(s, scaleLog2, -topLog2));
                        sum += p;
                        float pOther = subgroupShuffleXor(p, 16u);
                        if (lane < 16u)
                            prob[row * uint(P_STRIDE) + uint(i)] = pack2(p, pOther);
                    }
                } else {
                    for (int i = 0; i < 16; ++i) {
                        uint col = uint(i * 2) + (lane >> 4u);
                        float p = 0.0;
                        if (j + col < limit) {
                            uint idx = mScoreBase + lane + uint(i * 32);
                            float s = (pscores[idx] + pscores[idx + 512u]) +
                                      (pscores[idx + 1024u] + pscores[idx + 1536u]);
                            p = exp2(fma(s, scaleLog2, -topLog2));
                        }
                        sum += p;
                        float pOther = subgroupShuffleXor(p, 16u);
                        if (lane < 16u)
                            prob[row * uint(P_STRIDE) + uint(i)] = pack2(p, pOther);
                    }
                }
                sum += subgroupShuffleXor(sum, 16u);
                mass = mass * correction + sum;
                if (doRescale && lane < 16u) rebase[row] = correction;
            }
            peakRaw = topRaw;
            peakLog2 = topLog2;
        }
        barrier();

        if (activeIter) {
            if (doRescale) {
                C factor;
                coopMatLoad(factor, rebase, r, 0, COL);
                for (int h = 0; h < 4; ++h)
                    for (int i = 0; i < factor.length(); ++i)
                        result[h][i] *= factor[i];
            }
            for (int b = 0; b < 2; ++b) {
                A p;
                coopMatLoad(p, prob, r * uint(P_STRIDE) + uint(b * 8), uint(P_STRIDE), ROW);
                uint vBase = v0 + (kHead + j + uint(b * 16)) * (D / 8) + colD8;
                B v0m, v1m, v2m, v3m;
                coopMatLoad(v0m, v, vBase + 0u, D / 8, ROW);
                coopMatLoad(v1m, v, vBase + 2u, D / 8, ROW);
                coopMatLoad(v2m, v, vBase + 4u, D / 8, ROW);
                coopMatLoad(v3m, v, vBase + 6u, D / 8, ROW);
                result[0] = coopMatMulAdd(p, v0m, result[0]);
                result[1] = coopMatMulAdd(p, v1m, result[1]);
                result[2] = coopMatMulAdd(p, v2m, result[2]);
                result[3] = coopMatMulAdd(p, v3m, result[3]);
            }
        }
    }

    barrier();
    if (validTile && pId == 0u && lane < 16u) {
        rebase[row] = mass > 0.0 ? 1.0 / mass : 0.0;
        if (saveLse != 0u && first + row < nq)
            lse[l0 + qHead + first + row] = mass > 0.0 ? peakRaw * scale + log(mass) : 0.0;
    }
    barrier();
    uint oBase = o0 + (qHead + first) * uint(D);
    for (int h = 0; h < 4; h += 2) {
        coopMatStore(result[h], pscores, pSlot, 16, ROW);
        coopMatStore(result[h + 1], pscores, pSlot + 256u, 16, ROW);
        subgroupBarrier();
        if (validTile) {
            for (uint b = 0u; b < 2u; ++b) {
                for (uint i = lane; i < 256u; i += 32u) {
                    uint y = r + (i >> 4u);
                    uint x = colD + uint((h + int(b)) * 16) + (i & 15u);
                    if (first + y < nq)
                        o[oBase + y * uint(D) + x] =
                            WRITE(pscores[pSlot + b * 256u + i] * rebase[y]);
                }
            }
        }
        subgroupBarrier();
    }
#endif
}
"""


SWA_ROW_OWN = r"""#version 460
// Non-NAX row-own sliding-window attention (SWA) forward kernel ported from
// Aurora Lily's attention_swa_non_nax.comp. Zero cooperative matrices, zero
// GL_EXT_bfloat16 arithmetic, zero shared memory, and zero barriers.
// Each subgroup owns 2 consecutive query rows of one head `hq` and reuses
// every K and V load across both rows in registers with 4-key unrolled
// online softmax. Supports FP16 & BF16, causal & bidirectional sliding
// windows, GQA, D = 64/128/256, SG = 32/64, and optional FP32 LSE output.
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#if BF
#define Storage uint16_t
#define READ(x) uintBitsToFloat(uint(x) << 16u)
uint narrow(float x) {
    uint u = floatBitsToUint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x40u;
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}
#define WRITE(x) uint16_t(narrow(x))
#else
#define Storage float16_t
#define READ(x) float(x)
#define WRITE(x) float16_t(x)
#endif

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(push_constant) uniform Params {
    uint maxQ, maxKV, groupSize, causal;
    float scale;
    uint heads, kvHeads, saveLse, window;
    uint q0, k0, v0, o0, l0;
    uint cq0, ck0;
};

layout(binding=0) readonly buffer Queries { Storage q[]; };
layout(binding=1) readonly buffer Keys { Storage k[]; };
layout(binding=2) readonly buffer Values { Storage v[]; };
layout(binding=3) writeonly buffer Output { Storage o[]; };
layout(binding=4) writeonly buffer Norm { float lse[]; };
layout(binding=5) readonly buffer QOffsets { uint cuQ[]; };
layout(binding=6) readonly buffer KVOffsets { uint cuKV[]; };

#define ELEMS (D / SG)
#define LOG2E 1.4426950408889634
#define SWA_NEG_INF (-3.40282346e38)

uint swa_lower(uint pos) {
    return pos - min(pos, window);
}
uint swa_upper(uint pos, uint nk) {
    return min(nk, pos + (causal != 0u ? 0u : min(window, nk)));
}

void main() {
    uint b = gl_WorkGroupID.y;
    uint hq = gl_WorkGroupID.z;
    uint qs = cuQ[cq0 + b], qe = cuQ[cq0 + b + 1u];
    uint ks = cuKV[ck0 + b], ke = cuKV[ck0 + b + 1u];
    if (qs > qe || ks > ke) return;
    uint nq = qe - qs;
    uint nk = ke - ks;
    if (nq > maxQ || nk > maxKV) return;
    if (qe > (q.length() - q0) / D / heads ||
        ke > (k.length() - k0) / D / kvHeads ||
        ke > (v.length() - v0) / D / kvHeads ||
        qe > (o.length() - o0) / D / heads ||
        (saveLse != 0u && qe > (lse.length() - l0) / heads)) return;

    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint r0 = gl_WorkGroupID.x * BQ + sg * 2u;
    if (r0 >= nq) return;
    bool has_r1 = (r0 + 1u) < nq;
    uint r1 = has_r1 ? (r0 + 1u) : r0;

    uint hk = hq / groupSize;
    uint d0 = lane * ELEMS;
    uint qHead = qs * heads + hq;
    uint kHead = ks * kvHeads + hk;

    uint qStride = heads * D;
    uint kStride = kvHeads * D;
    uint qbase0 = q0 + (qHead + r0 * heads) * D + d0;
    uint qbase1 = q0 + (qHead + r1 * heads) * D + d0;
    uint kbase = k0 + kHead * D + d0;
    uint vbase = v0 + kHead * D + d0;

    float qv0[ELEMS], qv1[ELEMS];
    float acc0[ELEMS], acc1[ELEMS];
    for (uint e = 0u; e < ELEMS; ++e) {
        qv0[e] = READ(q[qbase0 + e]);
        qv1[e] = has_r1 ? READ(q[qbase1 + e]) : 0.0;
        acc0[e] = 0.0;
        acc1[e] = 0.0;
    }

    uint left0 = swa_lower(r0), limit0 = swa_upper(r0 + 1u, nk);
    uint left1 = swa_lower(r1), limit1 = swa_upper(r1 + 1u, nk);
    float m0 = SWA_NEG_INF, l0_sum = 0.0;
    float m1 = SWA_NEG_INF, l1_sum = 0.0;

    uint shared_lo = max(left0, left1);
    uint shared_hi = min(limit0, limit1);

    if (has_r1 && shared_lo < shared_hi) {
        // Optional leading keys visible to r0 only.
        for (uint j = left0; j < shared_lo; ++j) {
            uint ko = kbase + j * kStride;
            uint vo = vbase + j * kStride;
            float dp = 0.0;
            for (uint e = 0u; e < ELEMS; ++e) dp = fma(qv0[e], READ(k[ko + e]), dp);
            float s = subgroupAdd(dp) * scale;
            float mn = max(m0, s);
            float a = (l0_sum > 0.0) ? exp2((m0 - mn) * LOG2E) : 0.0;
            float w = exp2((s - mn) * LOG2E);
            l0_sum = l0_sum * a + w;
            m0 = mn;
            for (uint e = 0u; e < ELEMS; ++e) acc0[e] = fma(w, READ(v[vo + e]), acc0[e] * a);
        }

        // Shared range [shared_lo, shared_hi): reuse every K and V load across r0 and r1.
        uint cur = shared_lo;
        for (; cur + 4u <= shared_hi; cur += 4u) {
            float sc0[4], sc1[4];
            for (uint j = 0u; j < 4u; ++j) {
                uint ko = kbase + (cur + j) * kStride;
                float d_0 = 0.0, d_1 = 0.0;
                for (uint e = 0u; e < ELEMS; ++e) {
                    float kv = READ(k[ko + e]);
                    d_0 = fma(qv0[e], kv, d_0);
                    d_1 = fma(qv1[e], kv, d_1);
                }
                sc0[j] = subgroupAdd(d_0) * scale;
                sc1[j] = subgroupAdd(d_1) * scale;
            }
            float bmax0 = max(max(sc0[0], sc0[1]), max(sc0[2], sc0[3]));
            float mn0 = max(m0, bmax0);
            float a0 = (l0_sum > 0.0) ? exp2((m0 - mn0) * LOG2E) : 0.0;
            float w0[4];
            for (uint j = 0u; j < 4u; ++j) w0[j] = exp2((sc0[j] - mn0) * LOG2E);
            l0_sum = l0_sum * a0 + ((w0[0] + w0[1]) + (w0[2] + w0[3]));
            m0 = mn0;

            float bmax1 = max(max(sc1[0], sc1[1]), max(sc1[2], sc1[3]));
            float mn1 = max(m1, bmax1);
            float a1 = (l1_sum > 0.0) ? exp2((m1 - mn1) * LOG2E) : 0.0;
            float w1[4];
            for (uint j = 0u; j < 4u; ++j) w1[j] = exp2((sc1[j] - mn1) * LOG2E);
            l1_sum = l1_sum * a1 + ((w1[0] + w1[1]) + (w1[2] + w1[3]));
            m1 = mn1;

            for (uint e = 0u; e < ELEMS; ++e) {
                acc0[e] *= a0;
                acc1[e] *= a1;
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint vo = vbase + (cur + j) * kStride;
                for (uint e = 0u; e < ELEMS; ++e) {
                    float vv = READ(v[vo + e]);
                    acc0[e] = fma(w0[j], vv, acc0[e]);
                    acc1[e] = fma(w1[j], vv, acc1[e]);
                }
            }
        }
        for (; cur < shared_hi; ++cur) {
            uint ko = kbase + cur * kStride;
            uint vo = vbase + cur * kStride;
            float d_0 = 0.0, d_1 = 0.0;
            for (uint e = 0u; e < ELEMS; ++e) {
                float kv = READ(k[ko + e]);
                d_0 = fma(qv0[e], kv, d_0);
                d_1 = fma(qv1[e], kv, d_1);
            }
            float s0 = subgroupAdd(d_0) * scale;
            float s1 = subgroupAdd(d_1) * scale;
            float mn0 = max(m0, s0);
            float a0 = (l0_sum > 0.0) ? exp2((m0 - mn0) * LOG2E) : 0.0;
            float w0 = exp2((s0 - mn0) * LOG2E);
            l0_sum = l0_sum * a0 + w0;
            m0 = mn0;

            float mn1 = max(m1, s1);
            float a1 = (l1_sum > 0.0) ? exp2((m1 - mn1) * LOG2E) : 0.0;
            float w1 = exp2((s1 - mn1) * LOG2E);
            l1_sum = l1_sum * a1 + w1;
            m1 = mn1;

            for (uint e = 0u; e < ELEMS; ++e) {
                float vv = READ(v[vo + e]);
                acc0[e] = fma(w0, vv, acc0[e] * a0);
                acc1[e] = fma(w1, vv, acc1[e] * a1);
            }
        }

        // Optional trailing keys visible to r1 only.
        for (uint j = shared_hi; j < limit1; ++j) {
            uint ko = kbase + j * kStride;
            uint vo = vbase + j * kStride;
            float dp = 0.0;
            for (uint e = 0u; e < ELEMS; ++e) dp = fma(qv1[e], READ(k[ko + e]), dp);
            float s = subgroupAdd(dp) * scale;
            float mn = max(m1, s);
            float a = (l1_sum > 0.0) ? exp2((m1 - mn) * LOG2E) : 0.0;
            float w = exp2((s - mn) * LOG2E);
            l1_sum = l1_sum * a + w;
            m1 = mn;
            for (uint e = 0u; e < ELEMS; ++e) acc1[e] = fma(w, READ(v[vo + e]), acc1[e] * a);
        }
    } else {
        // Single row or disjoint windows (e.g. window == 0).
        for (uint j = left0; j < limit0; ++j) {
            uint ko = kbase + j * kStride;
            uint vo = vbase + j * kStride;
            float dp = 0.0;
            for (uint e = 0u; e < ELEMS; ++e) dp = fma(qv0[e], READ(k[ko + e]), dp);
            float s = subgroupAdd(dp) * scale;
            float mn = max(m0, s);
            float a = (l0_sum > 0.0) ? exp2((m0 - mn) * LOG2E) : 0.0;
            float w = exp2((s - mn) * LOG2E);
            l0_sum = l0_sum * a + w;
            m0 = mn;
            for (uint e = 0u; e < ELEMS; ++e) acc0[e] = fma(w, READ(v[vo + e]), acc0[e] * a);
        }
        if (has_r1) {
            for (uint j = left1; j < limit1; ++j) {
                uint ko = kbase + j * kStride;
                uint vo = vbase + j * kStride;
                float dp = 0.0;
                for (uint e = 0u; e < ELEMS; ++e) dp = fma(qv1[e], READ(k[ko + e]), dp);
                float s = subgroupAdd(dp) * scale;
                float mn = max(m1, s);
                float a = (l1_sum > 0.0) ? exp2((m1 - mn) * LOG2E) : 0.0;
                float w = exp2((s - mn) * LOG2E);
                l1_sum = l1_sum * a + w;
                m1 = mn;
                for (uint e = 0u; e < ELEMS; ++e) acc1[e] = fma(w, READ(v[vo + e]), acc1[e] * a);
            }
        }
    }

    uint obase0 = o0 + (qHead + r0 * heads) * D + d0;
    float inv0 = (l0_sum > 0.0) ? (1.0 / l0_sum) : 0.0;
    for (uint e = 0u; e < ELEMS; ++e) o[obase0 + e] = WRITE(acc0[e] * inv0);
    if (saveLse != 0u && lane == 0u)
        lse[l0 + qHead + r0 * heads] = (l0_sum > 0.0) ? (m0 + log(l0_sum)) : 0.0;

    if (has_r1) {
        uint obase1 = o0 + (qHead + r1 * heads) * D + d0;
        float inv1 = (l1_sum > 0.0) ? (1.0 / l1_sum) : 0.0;
        for (uint e = 0u; e < ELEMS; ++e) o[obase1 + e] = WRITE(acc1[e] * inv1);
        if (saveLse != 0u && lane == 0u)
            lse[l0 + qHead + r1 * heads] = (l1_sum > 0.0) ? (m1 + log(l1_sum)) : 0.0;
    }
}
"""


def shader(d, sg, bf, mode, fast, direct):
    if direct:
        if mode == 'fwd':
            bk = 32
            shared = 16 * (bk * 4 + (bk + 8) * 2 + 4)
            return FORWARD + COOP, 16, bk, sg, shared
        groups = d // 64
        shared = groups * 2*256*4 + (1 + (mode == 'dkv'))*256*2 + 2*16*4
        return BACKWARD, 16, 16, sg * groups, shared
    if mode != 'fwd':
        kv = mode == 'dkv'
        bq = 16 if sg else 8
        threads = sg * (d // 64) if sg else 64
        # Two streaming tiles and two partial products per subgroup on
        # the matrix path. Portable keeps all four operands in shared.
        shared = (2*bq*(d+8)*2 + 2*(d//64)*256*4 if sg else 4*bq*d*2)
        shared += (1 + kv)*bq*bq*(2 if sg else 4) + ((0 if fast else threads) + 2*bq)*4
        return BACKWARD, bq, bq, threads, shared
    if sg:
        bq, bk = (32 if d == 256 else 64), 32
        threads = sg * (bq // 16)
        vbase = bk * (d + 8) if sg == 32 and d <= 128 else 0
        tile = max(bq * (d + 8), vbase + d * (bk + 8)) * 2
        if fast:
            tile = max(bq, bk * (2 if d <= 128 else 1)) * (d + 8) * 2
        shared = tile + bq * (bk * 4 + (bk + 8) * 2 + 4)
    else:
        bq = bk = 8 if bf and d == 256 else 16
        threads = bq * 8
        shared = (bq + 2*bk) * d * (4 if bf else 2) + bq * bk * 4
    return FORWARD + (COOP if sg else PORTABLE), bq, bk, threads, shared


def workgroup_bytes(binary):
    """Reflect the fixed scalar/vector arrays that survived optimization."""
    words = struct.unpack(f'<{len(binary)//4}I', binary)
    sizes, constants = {}, {}
    total, pos = 0, 5  # Skip the SPIR-V module header.
    while pos < len(words):
        size, op = divmod(words[pos], 65536)
        args = words[pos+1:pos+size]
        if op in (21, 22):  # OpTypeInt, OpTypeFloat
            sizes[args[0]] = args[1] // 8
        elif op == 23:  # OpTypeVector
            sizes[args[0]] = sizes[args[1]] * args[2]
        elif op == 43:  # OpConstant
            constants[args[1]] = args[2]
        elif op == 28 and args[1] in sizes and args[2] in constants:  # OpTypeArray
            sizes[args[0]] = sizes[args[1]] * constants[args[2]]
        elif op == 32 and args[1] == 4:  # OpTypePointer Workgroup
            sizes[args[0]] = sizes[args[2]]
        elif op == 59 and args[2] == 4:  # OpVariable Workgroup
            total += sizes[args[0]]
        pos += size
    return total


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <glslc> <output.hpp>")
    glslc, path = sys.argv[1], Path(sys.argv[2])
    lines = ["// Generated by tools/flash_attn_shaders.py.", "#pragma once",
             "#include <cstdint>", "#include <cstddef>", "namespace aurora::flash_spv {",
             "struct Shader { const uint32_t* words; size_t bytes, shared; unsigned rows, threads; };"]
    tables = []
    for prefix, mode in product(('', 'var_', 'window_'), ('fwd', 'dkv', 'dq')):
        entries = []
        for bf in (0, 1):
            for d in ((64,) if prefix == 'window_' else (64, 128, 256)):
                for sg, fast in ((0, False), (32, False), (64, False), (32, True), (64, True)):
                    # On RADV, reloading both orientations from storage loses
                    # to reuse in shared memory for wide heads and wave32 dKV.
                    # Keep the subgroup row reduction in those staged kernels.
                    dense_direct = mode == 'fwd' or (d < 256 and (mode == 'dq' or sg == 64))
                    direct = fast and (prefix == 'window_' or (not prefix and dense_direct))
                    source, bq, bk, threads, shared = shader(d, sg, bf, mode, fast, direct)
                    name = f'{prefix}{mode}_bf{bf}_d{d}_sg{sg}' + ('_fast' if fast else '')
                    if shared > 32768:
                        sys.exit(f"{name} uses {shared} bytes of shared memory")
                    env = 'vulkan1.2' if sg else 'vulkan1.1'
                    cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O',
                           f'-DD={d}', f'-DSG={sg}', f'-DBQ={bq}', f'-DBK={bk}', f'-DBF={bf}',
                           f'-DBACKWARD={int(mode != "fwd")}', f'-DKV={int(mode == "dkv")}',
                           f'-DDIRECT={int(direct)}', f'-DFAST={int(fast)}',
                           f"-DVARLEN={int(prefix == 'var_')}",
                           f"-DDENSE_WINDOW={int(prefix == 'window_')}", '-o', '-', '-']
                    binary = subprocess.check_output(cmd, input=(HEADER + source).encode())
                    subprocess.run(['spirv-val', '--target-env', env, '-'], input=binary, check=True)
                    if not sg:
                        subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', '-'], input=binary, check=True)
                    reflected = workgroup_bytes(binary)
                    if reflected != shared:
                        sys.exit(f"{name} uses {reflected} bytes of shared memory, expected {shared}")
                    words = [f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary)]
                    lines.append(f'static constexpr uint32_t {name}[] = {{')
                    for start in range(0, len(words), 8):
                        lines.append('    ' + ', '.join(words[start:start+8]) + ',')
                    lines.append('};')
                    entries.append(f'    {{{name}, sizeof({name}), {shared}, {bq}, {threads}}},')
        tables += [f'static constexpr Shader {prefix}{mode}[] = {{', *entries, '};']

    # Dedicated direct-load forward kernels for SG32 + CoopMat2 (Apple M5 NAX):
    # Layout per BF (8 entries):
    #   D=64  (off 0): (16,32), (32,32), (64,64)  [PARTS=1, 0 WG barriers]
    #   D=128 (off 3): (16,32), (64,32), (32,64)  [PARTS=1, 0 WG barriers]
    #   D=256 (off 6): (16,32), (32,32)           [PARTS=4, 64 cols/sg, 0 spills]
    # Keeps existing RADV (!CoopMat2, SG64) forward tables 100% untouched.
    fwd_m5_entries = []
    fwd_m5_specs = (
        (64,  ((16, 32, 1), (32, 32, 1), (64, 64, 1))),
        (128, ((16, 32, 1), (64, 32, 1), (32, 64, 1))),
        (256, ((16, 32, 4), (32, 32, 4))),
    )
    for bf in (0, 1):
        for d, tiers in fwd_m5_specs:
            for bq, bk, parts in tiers:
                sg = 32
                mtiles = bq // 16
                threads = sg * parts * mtiles
                p_stride = (bk + 8) // 2
                score_bytes = (bq * bk * 4) if parts == 1 else (mtiles * parts * 16 * bk * 4)
                shared = score_bytes + bq * p_stride * 4 + bq * 4
                name = f'fwd_m5_bf{bf}_d{d}_q{bq}_k{bk}'
                if shared > 32768:
                    sys.exit(f"{name} uses {shared} bytes of shared memory")
                cmd = [glslc, '-fshader-stage=compute', '--target-env=vulkan1.2', '-O',
                       f'-DD={d}', f'-DSG={sg}', f'-DBQ={bq}', f'-DBK={bk}', f'-DBF={bf}',
                       f'-DPARTS={parts}', '-DBACKWARD=0', '-DKV=0', '-DDIRECT=1',
                       '-DFAST=1', '-DVARLEN=0', '-DFWD_OPT=1', '-o', '-', '-']
                binary = subprocess.check_output(cmd, input=(HEADER + FWD_OPT_SHADER).encode())
                subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', '-'], input=binary, check=True)
                reflected = workgroup_bytes(binary)
                if reflected != shared:
                    sys.exit(f"{name} uses {reflected} bytes of shared memory, expected {shared}")
                words = [f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary)]
                lines.append(f'static constexpr uint32_t {name}[] = {{')
                for start in range(0, len(words), 8):
                    lines.append('    ' + ', '.join(words[start:start+8]) + ',')
                lines.append('};')
                fwd_m5_entries.append(f'    {{{name}, sizeof({name}), {shared}, {bq}, {threads}}},')
    tables += ['static constexpr Shader fwd_m5[] = {', *fwd_m5_entries, '};']

    # Dedicated direct-load backward kernels for SG32 + CoopMat2 (Apple M5 NAX):
    # - Tier 0: BQ=16, BK=32 (always valid for nq%16==0 && nk%16==0, high WG count for small S)
    # - Tier 1: BQ=32, BK=32 (D=64) or BQ=32, BK=16 (D=128/256) (2x L1/L2 reuse & 0.5x rowStats)
    # Keeps existing RADV wave32/wave64 staged/direct tables untouched.
    # A GQA key/value tile processes multiple query heads serially. Split
    # its columns across twice as many subgroups to shorten that loop.
    gqa_entries = []
    for mode in ('dkv', 'dq'):
        m5_entries = []
        kv = int(mode == 'dkv')
        for bf in (0, 1):
            for d in (64, 128, 256):
                tiers = [(16, 32, 64), (32, 32 if d == 64 else 16, 64)]
                if kv and bf and d in (64, 128):
                    tiers.append((32, 16, 32))
                for bq, bk, cols in tiers:
                    sg = 32
                    mtiles = bq // 16
                    ksteps = bk // 16
                    parts = d // cols
                    threads = sg * parts * mtiles
                    stat_rows = bk if kv else bq
                    ds_block = 16 * 24
                    shared = (2 * mtiles * parts * ksteps * 256 * 4 +
                              (1 + kv) * mtiles * ksteps * ds_block * 2 +
                              2 * stat_rows * 4)
                    name = f'{mode}_m5_bf{bf}_d{d}_q{bq}_k{bk}_c{cols}'
                    if shared > 32768:
                        sys.exit(f"{name} uses {shared} bytes of shared memory")
                    cmd = [glslc, '-fshader-stage=compute', '--target-env=vulkan1.2', '-O',
                           f'-DD={d}', f'-DSG={sg}', f'-DBQ={bq}', f'-DBK={bk}', f'-DBF={bf}',
                           '-DBACKWARD=1', f'-DKV={kv}', '-DDIRECT=1', '-DFAST=1',
                           '-DVARLEN=0', '-DBWD_OPT=1', f'-DPART_COLS={cols}', '-o', '-', '-']
                    binary = subprocess.check_output(cmd, input=(HEADER + BACKWARD).encode())
                    subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', '-'], input=binary, check=True)
                    reflected = workgroup_bytes(binary)
                    if reflected != shared:
                        sys.exit(f"{name} uses {reflected} bytes of shared memory, expected {shared}")
                    words = [f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary)]
                    lines.append(f'static constexpr uint32_t {name}[] = {{')
                    for start in range(0, len(words), 8):
                        lines.append('    ' + ', '.join(words[start:start+8]) + ',')
                    lines.append('};')
                    target = gqa_entries if cols == 32 else m5_entries
                    target.append(f'    {{{name}, sizeof({name}), {shared}, {bq}, {threads}}},')
        tables += [f'static constexpr Shader {mode}_m5[] = {{', *m5_entries, '};']

    tables += ['static constexpr Shader dkv_gqa_m5[] = {', *gqa_entries, '};']

    swa_entries = []
    for bf in (0, 1):
        for d in (64, 128, 256):
            for sg in (32, 64):
                bq = 8 if sg == 32 else 4
                threads = 128
                name = f'var_swa_bf{bf}_d{d}_sg{sg}'
                cmd = [glslc, '-fshader-stage=compute', '--target-env=vulkan1.1', '-O',
                       f'-DD={d}', f'-DSG={sg}', f'-DBQ={bq}', f'-DBF={bf}', '-o', '-', '-']
                binary = subprocess.check_output(cmd, input=SWA_ROW_OWN.encode())
                subprocess.run(['spirv-val', '--target-env', 'vulkan1.1', '-'], input=binary, check=True)
                subprocess.run(['spirv-val', '--target-env', 'vulkan1.2', '-'], input=binary, check=True)
                reflected = workgroup_bytes(binary)
                if reflected != 0:
                    sys.exit(f"{name} uses {reflected} bytes of shared memory, expected 0")
                words = [f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary)]
                lines.append(f'static constexpr uint32_t {name}[] = {{')
                for start in range(0, len(words), 8):
                    lines.append('    ' + ', '.join(words[start:start+8]) + ',')
                lines.append('};')
                swa_entries.append(f'    {{{name}, sizeof({name}), 0, {bq}, {threads}}},')
    tables += ['static constexpr Shader var_swa[] = {', *swa_entries, '};']

    lines.extend(tables)
    lines.append('} // namespace aurora::flash_spv\n')
    text = '\n'.join(lines)
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


if __name__ == '__main__':
    main()
