#!/usr/bin/env python3
"""Generate and validate Vulkan FlashAttention-2 forward and backward kernels."""
# Independent implementation inspired by Tri Dao's FlashAttention-2, algorithm 1
# (Dao-AILab/flash-attention, MIT), and ggml-org/llama.cpp's Vulkan
# ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp (MIT).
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
    uint nq, nk, groupSize, causal;
    float scale;
    uint tiles, total, saveLse;
    uint q0, k0, v0, o0, l0;
#if BACKWARD
    uint do0, grad0, dv0;
#endif
};
"""

FORWARD = r"""
#if SG
#define Input uvec4
#else
#define Input Storage
#endif
layout(binding=0) readonly buffer Queries { Input q[]; };
layout(binding=1) readonly buffer Keys { Input k[]; };
layout(binding=2) readonly buffer Values { Input v[]; };
layout(binding=3) writeonly buffer Output { Storage o[]; };
layout(binding=4) writeonly buffer Norm { float lse[]; };
const float masked = -3.40282346e38;
"""

COOP = r"""
#define LANES (SG / 16)
#define COUNT (BK / LANES)
#define NT (SG * (BQ / 16))
#define PARTS (BK * (D/8) / NT)

// Q becomes register resident before K and V take turns using its storage.
// Each subgroup owns all the output columns for 16 query rows.
// The 8-half pad spreads matrix loads over shared-memory banks. V is
// staged transposed, so both operands of P*V have contiguous inner axes.
#define STRIDE (D + 8)
#define VSTRIDE (BK + 8)
shared T tile[max(BQ * STRIDE, D * VSTRIDE)];
shared float scratch[BQ * BK];
shared T prob[BQ * (BK+8)];
shared float rebase[BQ];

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
            tile[transpose ? col * VSTRIDE + y : y * STRIDE + col] = T(pair[m]);
        }
    }
}

void main() {
    uint t = gl_LocalInvocationIndex;
    uint lane = gl_SubgroupInvocationID;
    uint r = gl_SubgroupID * 16;
    uint row = r + lane % 16;
    uint index = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (index >= total) return;
    uint head = index / tiles;
    uint first = (index % tiles) * BQ;
    uint qbase = (head * nq + first) * D;
    uint kvbase = (head / groupSize) * nk * (D / 8);
    uint end = causal != 0 ? min(nk, first + BQ) : nk;
    uint limit = causal != 0 ? min(nk, first + row + 1) : nk;
    for (uint i = t; i < BQ * (D/8); i += NT)
        stage(i, q[q0 + qbase/8 + min(i, (nq-first)*(D/8)-1)], false);
    barrier();

    A query[D/16];
    C result[D/16];
    for (int d = 0; d < D/16; ++d) {
        coopMatLoad(query[d], tile, r * STRIDE + d * 16, STRIDE, ROW);
        result[d] = C(0.0);
    }
    float peak = masked, mass = 0;
    // Prefetch V during Q*K and the next K during softmax and P*V.
    // Clamp speculative and padded reads to a valid vector of this head.
    // Only valid queries are stored, and invalid keys get zero probability.
    uvec4 vk[PARTS], vv[PARTS];
    uint last = nk * (D/8) - 1;
    for (int i = 0; i < PARTS; ++i)
        vk[i] = k[k0 + kvbase + min(t + i*NT, last)];
    for (uint j = 0; j < end; j += BK) {
        barrier();
        for (int i = 0; i < PARTS; ++i) {
            stage(t + i*NT, vk[i], false);
            vv[i] = v[v0 + kvbase + min(j * (D/8) + t + i*NT, last)];
        }
        barrier();
        C scores[BK/16];
        for (int b = 0; b < BK/16; ++b) scores[b] = C(0.0);
        for (int d = 0; d < D/16; ++d) {
            for (int b = 0; b < BK/16; ++b) {
                B keys;
                coopMatLoad(keys, tile, b * 16 * STRIDE + d * 16, STRIDE, COL);
                scores[b] = coopMatMulAdd(query[d], keys, scores[b]);
            }
        }
        for (int b = 0; b < BK/16; ++b)
            coopMatStore(scores[b], scratch, r * BK + b * 256, 16, COL);
        barrier();

        for (int i = 0; i < PARTS; ++i) {
            stage(t + i*NT, vv[i], true);
            vk[i] = k[k0 + kvbase + min((j+BK) * (D/8) + t + i*NT, last)];
        }

        // Transposed scores give consecutive lanes consecutive addresses.
        // A row spans 2 or 4 lanes, independent of matrix fragment layout.
        float weights[COUNT];
        float top = peak;
        for (int i = 0; i < COUNT; ++i) {
            uint col = i * LANES + lane / 16;
            float s = scratch[r * BK + lane + i * SG];
            weights[i] = j + col < limit ? s * scale : masked;
            top = max(top, weights[i]);
        }
        for (uint delta = 16; delta < SG; delta *= 2)
            top = max(top, subgroupShuffleXor(top, delta));
        float correction = exp2((peak - top) * 1.44269504089);
        peak = top;
        float sum = 0;
        for (int i = 0; i < COUNT; ++i) {
            float p = exp2((weights[i] - top) * 1.44269504089);
            sum += p;
            prob[row * (BK+8) + i * LANES + lane / 16] = T(p);
        }
        for (uint delta = 16; delta < SG; delta *= 2)
            sum += subgroupShuffleXor(sum, delta);
        mass = mass * correction + sum;
        if (lane < 16) rebase[row] = correction;
        barrier();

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
                coopMatLoad(values, tile, d * 16 * VSTRIDE + b * 16, VSTRIDE, COL);
                result[d] = coopMatMulAdd(p, values, result[d]);
            }
        }
    }

    // Reuse the score space in BK-column slices for the bounded epilogue.
    subgroupBarrier();
    if (lane < 16) {
        rebase[row] = 1.0 / mass;
        if (saveLse != 0 && first + row < nq)
            lse[l0 + head * nq + first + row] = peak + log(mass);
    }
    subgroupBarrier();
    for (int base = 0; base < D; base += BK) {
        for (int b = 0; b < BK/16; ++b)
            coopMatStore(result[base/16 + b], scratch, r * BK + b * 16, BK, ROW);
        subgroupBarrier();
        for (uint i = lane; i < 16 * BK; i += SG) {
            uint y = r + i / BK;
            if (first + y < nq)
                o[o0 + qbase + y * D + base + i % BK] =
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
    uint index = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (index >= total) return;
    uint head = index / tiles;
    uint first = (index % tiles) * BQ;
    uint qbase = (head * nq + first) * D;
    uint kvbase = (head / groupSize) * nk * D;
    uint end = causal != 0 ? min(nk, first + BQ) : nk;
    uint limit = causal != 0 ? min(nk, first + row + 1) : nk;
    for (uint i = t; i < BQ * (D/4); i += NT) {
        uint x = q0 + qbase + i * 4;
        qt[i] = first + i / (D/4) < nq ?
            LOAD4(q, x) : Vec(0);
    }
    vec4 acc[D/32];
    for (int d = 0; d < D/32; ++d) acc[d] = vec4(0);
    float peak = masked, mass = 0;
    for (uint j = 0; j < end; j += BK) {
        for (uint i = t; i < BK * (D/4); i += NT) {
            uint x = k0 + kvbase + j * D + i * 4;
            uint y = v0 + kvbase + j * D + i * 4;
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
        score[row*BK + lane] = j+lane < limit ? s.x * scale : masked;
#if BK == 16
        score[row*BK + lane+8] = j+lane+8 < limit ? s.y * scale : masked;
#endif
        barrier();
        float top = peak;
        for (int i = 0; i < BK; ++i) top = max(top, score[row*BK + i]);
        float correction = exp(peak - top);
        mass *= correction;
        peak = top;
        for (int d = 0; d < D/32; ++d) acc[d] *= correction;
        for (int i = 0; i < BK; ++i) {
            float p = exp(score[row*BK + i] - peak);
            mass += p;
            for (int d = 0; d < D/32; ++d)
                acc[d] += p * vec4(vt[i * (D/4) + d * 8 + lane]);
        }
        barrier();
    }
    if (saveLse != 0 && lane == 0 && first + row < nq)
        lse[l0 + head * nq + first + row] = peak + log(mass);
    if (first + row < nq)
        for (int d = 0; d < D/32; ++d)
            for (int i = 0; i < 4; ++i)
                o[o0 + qbase + row * D + 32*d + 4*lane + i] = WRITE(acc[d][i]/mass);
}
"""


BACKWARD = r"""
// Rows always index the owned gradient. For dKV the score tile is K*Q^T
// and dP is V*dO^T. For dQ they are Q*K^T and dO*V^T. This way the
// gradient products can use the same row-major layout in both passes.
#if SG
#define Input uvec4
#else
#define Input Storage
#endif
layout(binding=0) readonly buffer Queries { Input q[]; };
layout(binding=1) readonly buffer Keys { Input k[]; };
layout(binding=2) readonly buffer Values { Input v[]; };
layout(binding=3) readonly buffer Output { Input o[]; };
layout(binding=4) readonly buffer Norm { float lse[]; };
layout(binding=5) readonly buffer DOutput { Input dout[]; };
layout(binding=6) writeonly buffer Gradient { Storage grad[]; };
#if KV
layout(binding=7) writeonly buffer DValues { Storage dv[]; };
#endif

#if SG
// Each subgroup owns 64 output columns. Split the inner dimension
// identically for the two dot products to bound accumulator pressure.
#define PARTS (D/64)
#define NT (SG * PARTS)
// Offset adjacent rows by one vector to spread matrix loads across banks.
#define PITCH (D/8 + 1)
shared uvec4 x[BQ * PITCH], y[BQ * PITCH];
shared float scores[PARTS * 256], dots[PARTS * 256];
#define Weight T
#else
#define NT 64
#define WIDTH (D/4)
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
shared Weight ds[BQ * BQ];
#if KV
shared Weight prob[BQ * BQ];
#endif
shared float partial[NT], delta[BQ], norm[BQ];

#if SG
// One lane owns the same two (SG64) or four (SG32) eight-half
// vectors in every tile. Keep the next tile in registers while its
// predecessor uses the padded shared arrays in both orientations.
#define LANES (NT/BQ)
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

Tile fetch(uint base, uint count, bool query) {
    uint t = gl_LocalInvocationIndex;
    uint row = base + min(t / LANES, count-1);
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
    uint t = gl_LocalInvocationIndex;
    uint r = t / LANES, lane = t % LANES;
    for (int h = 0; h < NVECS; ++h) {
        uint i = r * PITCH + lane + h * LANES;
        x[i] = data.a[h];
        y[i] = data.b[h];
    }
    if (query) {
        partial[t] = data.sum;
        if (lane == 0) norm[r] = data.logSumExp;
    }
    barrier();
    // Publish delta at the next existing barrier (after the fixed
    // operands or the matrix products), before any weights read it.
    if (query && t < BQ) {
        float sum = 0;
        for (int i = 0; i < LANES; ++i) sum += partial[t*LANES+i];
        delta[t] = sum;
    }
}
#else
// Preprocess D_i alongside the Q/dO load. The query pass does this once,
// the KV pass once per streamed tile. Nothing persists between dispatches.
void stage(uint base, uint count, bool query) {
    uint t = gl_LocalInvocationIndex;
    float sum = 0;
    uint r = t / (NT/BQ);
    uint lane = t % (NT/BQ);
    uint row = base + min(r, count-1);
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
        barrier();
        if (t < BQ) {
            float totalDot = 0;
            for (int i = 0; i < NT/BQ; ++i) totalDot += partial[t*(NT/BQ)+i];
            delta[t] = totalDot;
        }
    }
    barrier();
}
#endif

void weights(uint i, uint first, uint j, float score, float dp) {
#if KV
    uint r = i % BQ, qi = j + r, ki = first + i / BQ;
#else
    uint r = i / BQ, qi = first + r, ki = j + i % BQ;
#endif
    // Only a partial streamed tile or the causal diagonal needs masking.
    // Out-of-range owned rows are discarded in the epilogue.
    bool edge = j + BQ > (KV != 0 ? nq : nk) || (causal != 0 && j == first);
    float p = exp(score * scale - norm[r]);
    if (edge && (qi >= nq || ki >= nk || (causal != 0 && ki > qi))) p = 0;
    ds[i] = Weight(p * (dp - delta[r]));
#if KV
    prob[i] = Weight(p);
#endif
}

void main() {
    uint t = gl_LocalInvocationIndex;
    uint index = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (index >= total) return;
    uint head = index / tiles, first = (index % tiles) * BQ;
#if KV
    uint base = head * nk + first, count = nk - first;
    uint begin = causal != 0 ? first : 0, end = nq;
    uint src = head * groupSize * nq, groups = groupSize;
#else
    uint base = head * nq + first, count = nq - first;
    uint begin = 0, end = causal != 0 ? min(nk, first + BQ) : nk;
    uint src = (head / groupSize) * nk, groups = 1;
#endif
#if SG
    stage(fetch(base, count, KV == 0), KV == 0);
    uint col = gl_SubgroupID * 64;
    uint slot = gl_SubgroupID * 256;
    A fixedX[4], fixedY[4];
    C acc[4], val[4];
    for (int h = 0; h < 4; ++h) {
        coopMatLoad(fixedX[h], x, col/8 + h*2, PITCH, ROW);
        coopMatLoad(fixedY[h], y, col/8 + h*2, PITCH, ROW);
        acc[h] = C(0.0);
        val[h] = C(0.0);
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
    for (uint g = 0; g < groups; ++g) {
#if SG
        if (begin >= end) break;
        uint start = src + g*nq;
        Tile next = fetch(start + begin, end - begin, KV != 0);
#endif
        for (uint j = begin; j < end; j += BQ) {
            barrier();
#if SG
            stage(next, KV != 0);
            if (j + BQ < end)
                next = fetch(start + j + BQ, end - j - BQ, KV != 0);
            C s = C(0.0), dp = C(0.0);
            for (int h = 0; h < 4; ++h) {
                B u, w;
                coopMatLoad(u, x, col/8 + h*2, PITCH, COL);
                coopMatLoad(w, y, col/8 + h*2, PITCH, COL);
                s = coopMatMulAdd(fixedX[h], u, s);
                dp = coopMatMulAdd(fixedY[h], w, dp);
            }
            coopMatStore(s, scores, slot, 16, ROW);
            coopMatStore(dp, dots, slot, 16, ROW);
            barrier();
            for (uint i = t; i < 256; i += NT) {
                float score = 0, dotp = 0;
                for (int b = 0; b < PARTS; ++b) {
                    score += scores[b*256+i];
                    dotp += dots[b*256+i];
                }
                weights(i, first, j, score, dotp);
            }
            barrier();
            A deriv;
            coopMatLoad(deriv, ds, 0, 16, ROW);
#if KV
            A p;
            coopMatLoad(p, prob, 0, 16, ROW);
#endif
            for (int h = 0; h < 4; ++h) {
                B u;
                coopMatLoad(u, x, col/8 + h*2, PITCH, ROW);
                acc[h] = coopMatMulAdd(deriv, u, acc[h]);
#if KV
                B w;
                coopMatLoad(w, y, col/8 + h*2, PITCH, ROW);
                val[h] = coopMatMulAdd(p, w, val[h]);
#endif
            }
#else
            stage(src + g*nq + j, end - j, KV != 0);
            float s = 0, dp = 0;
            for (int h = 0; h < WIDTH; ++h) {
                s += dot(expand(fixedX[row*WIDTH+h]), expand(x[lane*WIDTH+h]));
                dp += dot(expand(fixedY[row*WIDTH+h]), expand(y[lane*WIDTH+h]));
            }
            weights(t, first, j, s, dp);
            barrier();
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
    barrier();
    for (int h = 0; h < 4; ++h) {
        coopMatStore(acc[h], scores, slot, 16, ROW);
#if KV
        coopMatStore(val[h], dots, slot, 16, ROW);
#endif
        subgroupBarrier();
        for (uint i = gl_SubgroupInvocationID; i < 256; i += SG) {
            if (i/16 >= count) continue;
            uint pos = (base + i/16) * D + col + h*16 + i%16;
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
            uint pos = (base + row) * D + h*32 + lane*4 + i;
            grad[grad0+pos] = WRITE(acc[h][i] * scale);
#if KV
            dv[dv0+pos] = WRITE(val[h][i]);
#endif
        }
    }
#endif
}
"""


def shader(d, sg, bf, mode):
    if mode != 'fwd':
        kv = mode == 'dkv'
        bq = 16 if sg else 8
        threads = sg * (d // 64) if sg else 64
        # Two streaming tiles and two partial products per subgroup on
        # the matrix path. Portable keeps all four operands in shared.
        shared = (2*bq*(d+8)*2 + 2*(d//64)*256*4 if sg else 4*bq*d*2)
        shared += (1 + kv)*bq*bq*(2 if sg else 4) + (threads + 2*bq)*4
        return BACKWARD, bq, bq, threads, shared
    if sg:
        bq, bk = (32 if d == 256 else 64), 32
        threads = sg * (bq // 16)
        tile = max(bq * (d + 8), d * (bk + 8)) * 2
        shared = tile + bq * (bk * 4 + (bk + 8) * 2 + 4)
    else:
        bq = bk = 8 if bf and d == 256 else 16
        threads = bq * 8
        shared = (bq + 2*bk) * d * (4 if bf else 2) + bq * bk * 4
    return FORWARD + (COOP if sg else PORTABLE), bq, bk, threads, shared


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <glslc> <output.hpp>")
    glslc, path = sys.argv[1], Path(sys.argv[2])
    lines = ["// Generated by tools/flash_attn_shaders.py.", "#pragma once",
             "#include <cstdint>", "#include <cstddef>", "namespace aurora::flash_spv {",
             "struct Shader { const uint32_t* words; size_t bytes, shared; unsigned rows, threads; };"]
    tables = []
    for mode in ('fwd', 'dkv', 'dq'):
        entries = []
        for bf in (0, 1):
            for d in (64, 128, 256):
                for sg in (0, 32, 64):
                    source, bq, bk, threads, shared = shader(d, sg, bf, mode)
                    name = f'{mode}_bf{bf}_d{d}_sg{sg}'
                    if shared > 32768:
                        sys.exit(f"{name} uses {shared} bytes of shared memory")
                    env = 'vulkan1.2' if sg else 'vulkan1.1'
                    cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O',
                           f'-DD={d}', f'-DSG={sg}', f'-DBQ={bq}', f'-DBK={bk}', f'-DBF={bf}',
                           f'-DBACKWARD={int(mode != "fwd")}', f'-DKV={int(mode == "dkv")}',
                           '-o', '-', '-']
                    binary = subprocess.check_output(cmd, input=(HEADER + source).encode())
                    subprocess.run(['spirv-val', '--target-env', env, '-'], input=binary, check=True)
                    words = [f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary)]
                    lines.append(f'static constexpr uint32_t {name}[] = {{')
                    for start in range(0, len(words), 8):
                        lines.append('    ' + ', '.join(words[start:start+8]) + ',')
                    lines.append('};')
                    entries.append(f'    {{{name}, sizeof({name}), {shared}, {bq}, {threads}}},')
        tables += [f'static constexpr Shader {mode}[] = {{', *entries, '};']
    lines.extend(tables)
    lines.append('} // namespace aurora::flash_spv\n')
    text = '\n'.join(lines)
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


if __name__ == '__main__':
    main()
