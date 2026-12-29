#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate single-dispatch grouped GEMMs, indexed by dtype, subgroup and mode."""
from pathlib import Path
import sys

from gemm_shaders import compile_glsl


HEADER = r"""#version 460
#if !FP32
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
#if SG
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#pragma use_vulkan_memory_model
#endif
#if BF && SG
#extension GL_EXT_bfloat16 : require
#define T bfloat16_t
#elif BF
#define T uint16_t
#define READ(v) uintBitsToFloat(uint(v) << 16)
uint narrow(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
#define WRITE(v) uint16_t(narrow(v))
#elif FP32
#define T float
#else
#define T float16_t
#endif
#ifndef READ
#define READ(v) float(v)
#define WRITE(v) T(v)
#endif

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
#if PACK
#define INPUT uvec2
vec4 unpackBF(uvec2 v) {
    return uintBitsToFloat(uvec4(v.x << 16, v.x & 0xffff0000u,
                                 v.y << 16, v.y & 0xffff0000u));
}
#else
#define INPUT T
#endif
layout(binding=0) readonly buffer Left { INPUT a[]; };
layout(binding=1) readonly buffer Right { INPUT b[]; };
layout(binding=2) buffer Output { T c[]; };
layout(binding=3) readonly buffer Offsets { uint off[]; };
layout(push_constant) uniform Params {
    uint K, N, capacity;
    float alpha, beta;
    uint a0, b0, c0, o0;
};

#define FWD (MODE == 0)
#define DW (MODE == 2)
#define BN 64
uint rows, cols, depth, left, right, dst;
void multiply(uint row, uint col);

void main() {
    uint e = gl_WorkGroupID.z;
    uint begin = off[o0 + e], end = off[o0 + e + 1];
    // The graph can see a new partition on every replay. Reject bad spans
    // before multiplying a device-provided offset by a leading dimension.
    if (begin > end || end > capacity || off[o0] != 0) return;
    rows = DW ? N : end - begin;
    cols = FWD ? N : K;
    depth = DW ? end - begin : (FWD ? K : N);
    left = a0 * (PACK != 0 ? 4 : 1) + begin * (FWD ? K : N);
    right = b0 * (PACK != 0 ? 4 : 1) + (DW ? begin * K : e * K * N);
    dst = c0 + (DW ? e * K * N : begin * cols);
    if (DW && depth == 0 && beta == 1.0) return;

    // Z selects the expert directly. Y covers all dW rows, or a fixed
    // number of independent workers per expert for variable-length X/Y.
#if SG && FWD
    // The forward grid puts workers along X to reuse the same weights.
    for (uint r = gl_WorkGroupID.x * BM; r < rows; r += gl_NumWorkGroups.x * BM)
        multiply(r, gl_WorkGroupID.y * BN);
#else
    for (uint r = gl_WorkGroupID.y * BM; r < rows; r += gl_NumWorkGroups.y * BM)
        multiply(r, gl_WorkGroupID.x * BN);
#endif
}
"""


COOP = r"""
#define MA coopmat<T, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<T, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MH coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
#define RM (BM / 16)
#define RN (BN / 16)
#if DW
shared T tailA[16 * BM], tailB[16 * BN];
#else
shared T smallA[16 * 16];
#endif
#if BF || !DW
shared float result[16 * BN];
#endif

void multiply(uint row, uint col) {
    uint tid = gl_LocalInvocationIndex;
    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

    // Complete fragments use direct memory access, including unaligned
    // expert boundaries (strides are multiples of 16 bytes). Slide the
    // last M fragment inward and suppress overlapping rows on store.
    for (uint p = 0; p < (depth & ~15u); p += 16) {
        MA x[RM];
        MB y[RN];
#if DW
        for (int i = 0; i < RM; ++i)
            coopMatLoad(x[i], a, left + p * N + row + i * 16, N, COL);
#else
        if (rows < 16) {
            for (uint t = tid; t < 256; t += SG)
                smallA[t] = t / 16 < rows ? a[left + t / 16 * depth + p + t % 16] : T(0.0);
            barrier();
            coopMatLoad(x[0], smallA, 0, 16, ROW);
            barrier();
            for (int i = 1; i < RM; ++i) x[i] = x[0];
        } else {
            for (int i = 0; i < RM; ++i) {
                uint r = min(row + i * 16, rows - 16);
                coopMatLoad(x[i], a, left + r * depth + p, depth, ROW);
            }
        }
#endif
        for (int j = 0; j < RN; ++j) {
#if FWD
            coopMatLoad(y[j], b, right + (col + j * 16) * K + p, K, COL);
#else
            coopMatLoad(y[j], b, right + p * K + col + j * 16, K, ROW);
#endif
        }
        for (int i = 0; i < RM; ++i)
            for (int j = 0; j < RN; ++j)
                acc[i*RN+j] = coopMatMulAdd(x[i], y[j], acc[i*RN+j]);
    }
#if DW
    // Only the final reduction fragment needs padding. Never round into
    // the following expert, even when the next activation contains NaNs.
    if ((depth & 15u) != 0) {
        for (uint t = tid; t < 16 * BM; t += SG) {
            uint p = (depth & ~15u) + t / BM;
            tailA[t] = p < depth ? a[left + p * N + row + t % BM] : T(0.0);
        }
        for (uint t = tid; t < 16 * BN; t += SG) {
            uint p = (depth & ~15u) + t / BN;
            tailB[t] = p < depth ? b[right + p * K + col + t % BN] : T(0.0);
        }
        barrier();
        MA x[RM];
        MB y[RN];
        for (int i = 0; i < RM; ++i) coopMatLoad(x[i], tailA, i * 16, BM, COL);
        for (int j = 0; j < RN; ++j) coopMatLoad(y[j], tailB, j * 16, BN, ROW);
        for (int i = 0; i < RM; ++i)
            for (int j = 0; j < RN; ++j)
                acc[i*RN+j] = coopMatMulAdd(x[i], y[j], acc[i*RN+j]);
    }
#endif
    for (int i = 0; i < RM; ++i) {
        uint r = row + i * 16;
        if (r >= rows) break;
#if !BF
        if (DW || r + 16 <= rows) {
            for (int j = 0; j < RN; ++j) {
                uint idx = dst + r * cols + col + j * 16;
                MC value = acc[i*RN+j] * (depth == 0 ? 0.0 : alpha);
                if (beta != 0.0) {
                    MH old;
                    coopMatLoad(old, c, idx, cols, ROW);
                    value = value + MC(old) * beta;
                }
                coopMatStore(MH(value), c, idx, cols, ROW);
            }
            continue;
        }
#endif
#if BF || !DW
        // BF16 input capability does not imply BF16 accumulator support.
        for (int j = 0; j < RN; ++j)
            coopMatStore(acc[i*RN+j], result, j * 16, BN, ROW);
        barrier();
        uint shift = rows < 16 ? 0 : r - min(r, rows - 16);
        for (uint t = tid; t < min(16u, rows - r) * BN; t += SG) {
            uint idx = dst + (r + t / BN) * cols + col + t % BN;
            float v = depth == 0 ? 0.0 : alpha * result[shift * BN + t];
            if (beta != 0.0) v += beta * float(c[idx]);
            c[idx] = T(v);
        }
        barrier();
#endif
    }
}
"""


PORTABLE = r"""
// Shared FP32 tiles keep the BF16 exponent range on devices without
// native BF16 matrices. Transpose on the way in for contiguous reads.
shared float x[16 * 68], y[16 * 68];

void multiply(uint row, uint col) {
    uint tid = gl_LocalInvocationIndex;
    uint r = (tid / 8) * 8, s = (tid % 8) * 8;
    vec4 acc[16];
    for (int i = 0; i < 16; ++i) acc[i] = vec4(0.0);
    for (uint p = 0; p < depth; p += 16) {
#if PACK
        // A 64-bit transaction feeds four FMAs. All feature axes are
        // complete tiles here, only the routed dimension needs masking.
        for (uint t = tid * 4; t < 1024; t += 256) {
            uint i = DW ? t % 64 : t / 16;
            uint j = FWD ? t / 16 : t % 64;
            uint u = DW ? t / 64 : t % 16;
            uint v = FWD ? t % 16 : t / 64;
            uint ai = DW ? (p+u)*N + row+i : (row+i)*depth + p+u;
            uint bi = FWD ? (col+j)*K + p+v : (p+v)*K + col+j;
            vec4 av = (DW ? p+u < depth : row+i < rows)
                          ? unpackBF(a[(left+ai)/4]) : vec4(0);
            vec4 bv = (!DW || p+v < depth) ? unpackBF(b[(right+bi)/4]) : vec4(0);
            for (int z = 0; z < 4; ++z) {
                x[u*68+i+z*(DW ? 1 : 68)] = av[z];
                y[v*68+j+z*(FWD ? 68 : 1)] = bv[z];
            }
        }
#else
        for (uint t = tid; t < 1024; t += 64) {
            uint i = DW ? t % 64 : t / 16;
            uint j = FWD ? t / 16 : t % 64;
            uint u = DW ? t / 64 : t % 16;
            uint v = FWD ? t % 16 : t / 64;
            uint ai = DW ? (p+u)*N + row+i : (row+i)*depth + p+u;
            uint bi = FWD ? (col+j)*K + p+v : (p+v)*K + col+j;
            x[u*68+i] = row+i < rows && p+u < depth ? READ(a[left+ai]) : 0.0;
            y[v*68+j] = col+j < cols && p+v < depth ? READ(b[right+bi]) : 0.0;
        }
#endif
        barrier();
        for (uint q = 0; q < 16; ++q) {
            uint k = q * 68 + s;
            vec4 lo = vec4(y[k], y[k+1], y[k+2], y[k+3]);
            vec4 hi = vec4(y[k+4], y[k+5], y[k+6], y[k+7]);
            for (int i = 0; i < 8; ++i) {
                float value = x[q*68+r+i];
                acc[2*i] += value * lo;
                acc[2*i+1] += value * hi;
            }
        }
        barrier();
    }
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            if (row+r+i >= rows || col+s+j >= cols) continue;
            uint idx = dst + (row+r+i)*cols + col+s+j;
            float v = depth == 0 ? 0.0 : alpha * acc[2*i+j/4][j%4];
            if (beta != 0.0) v += beta * READ(c[idx]);
            c[idx] = WRITE(v);
        }
}
"""


def main():
    args = sys.argv[1:]
    validate = '--validate' in args
    if validate:
        args.remove('--validate')
    glslc, path = args
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ['#pragma once', 'namespace aurora::moe_spv {',
             'struct Shader { const uint32_t* words; size_t bytes; unsigned threads, rows, shared; };']
    table = []
    for dtype in ('fp16', 'bf16', 'fp32', 'packed'):
        for sg in ((0,) if dtype in ('fp32', 'packed') else (0, 32, 64)):
            for mode in range(3):
                bm = 32 if sg == 32 else 64
                bf = dtype in ('bf16', 'packed')
                defs = dict(SG=sg, BM=bm, MODE=mode, BF=int(bf), FP32=int(dtype == 'fp32'),
                            PACK=int(dtype == 'packed'))
                source = HEADER + (COOP if sg else PORTABLE)
                shared = 2 * 16 * 68 * 4
                if sg:
                    shared = 2 * 16 * (bm + 64 if mode == 2 else 16)
                    if bf or mode != 2:
                        shared += 4 * 16 * 64
                assert shared <= 32768
                words = compile_glsl(glslc, source, 'vulkan1.2', defs, validate)
                name = f'{dtype}_{sg}_{mode}'
                lines.append(f'inline constexpr uint32_t {name}[] = {{{words}}};')
                table.append(f'{{{name}, sizeof({name}), {sg or 64}, {bm}, {shared}}}')
    lines.extend(['inline constexpr Shader shaders[] = {', ',\n'.join(table), '};', '}'])
    output.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
