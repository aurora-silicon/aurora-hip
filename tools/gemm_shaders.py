#!/usr/bin/env python3
"""Compile specialized Vulkan compute shaders for hipBLAS GEMM into a C++ header."""
import concurrent.futures
import os
import subprocess
import sys
from pathlib import Path

# Shared-memory tiled 16x16x16 FP16->FP32 cooperative matrix GEMM (32x64 fallback
# when M is a multiple of 32 but not 64).
H_COOP_SM = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { uvec4 a4[]; };
layout(binding=1) readonly buffer B { uvec4 b4[]; };
#if C_F32
layout(binding=2) buffer C { float c[]; };
#else
layout(binding=2) buffer C { float16_t c[]; };
#endif
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
};

#define BM (SG_M * RM * 16)
#define BN (SG_N * RN * 16)
#if TA
#define SM_A (BK + PAD)
shared uint As[(SM_A * BM) / 2];
#else
#define SM_A (BM + PAD)
shared uint As[(SM_A * BK) / 2];
#endif
#if TB
#define SM_B (BN + PAD)
shared uint Bs[(SM_B * BK) / 2];
#else
#define SM_B (BK + PAD)
shared uint Bs[(SM_B * BN) / 2];
#endif

#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MH coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint nthreads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    uint sg = tid / gl_SubgroupSize;
    uint sg_m = sg % SG_M;
    uint sg_n = sg / SG_M;

    uint batch = gl_WorkGroupID.z;
    uint a04 = (baseA + batch * strideA) >> 3;
    uint b04 = (baseB + batch * strideB) >> 3;
    uint c0 = baseC + batch * strideC;

    uint row0 = gl_WorkGroupID.x * BM;
    uint col0 = gl_WorkGroupID.y * BN;
    uint lda4 = lda >> 3;
    uint ldb4 = ldb >> 3;

    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

    for (uint p = 0; p < k; p += BK) {
#if TA
        for (uint idx = tid; idx < (BK >> 3) * BM; idx += nthreads) {
            uint k4 = idx % (BK >> 3);
            uint r = idx / (BK >> 3);
            uvec4 v = a4[a04 + (row0 + r) * lda4 + (p >> 3) + k4];
            uint dst = (r * SM_A >> 1) + (k4 << 2);
            As[dst + 0] = v.x; As[dst + 1] = v.y; As[dst + 2] = v.z; As[dst + 3] = v.w;
        }
#else
        for (uint idx = tid; idx < (BM >> 3) * BK; idx += nthreads) {
            uint r4 = idx % (BM >> 3);
            uint kk = idx / (BM >> 3);
            uvec4 v = a4[a04 + (p + kk) * lda4 + (row0 >> 3) + r4];
            uint dst = (kk * SM_A >> 1) + (r4 << 2);
            As[dst + 0] = v.x; As[dst + 1] = v.y; As[dst + 2] = v.z; As[dst + 3] = v.w;
        }
#endif
#if TB
        for (uint idx = tid; idx < (BN >> 3) * BK; idx += nthreads) {
            uint c4 = idx % (BN >> 3);
            uint kk = idx / (BN >> 3);
            uvec4 v = b4[b04 + (p + kk) * ldb4 + (col0 >> 3) + c4];
            uint dst = (kk * SM_B >> 1) + (c4 << 2);
            Bs[dst + 0] = v.x; Bs[dst + 1] = v.y; Bs[dst + 2] = v.z; Bs[dst + 3] = v.w;
        }
#else
        for (uint idx = tid; idx < (BK >> 3) * BN; idx += nthreads) {
            uint k4 = idx % (BK >> 3);
            uint cc = idx / (BK >> 3);
            uvec4 v = b4[b04 + (col0 + cc) * ldb4 + (p >> 3) + k4];
            uint dst = (cc * SM_B >> 1) + (k4 << 2);
            Bs[dst + 0] = v.x; Bs[dst + 1] = v.y; Bs[dst + 2] = v.z; Bs[dst + 3] = v.w;
        }
#endif
        barrier();

        for (uint kk = 0; kk < BK; kk += 16) {
            MA xa[RM];
            MB yb[RN];
            for (int i = 0; i < RM; ++i) {
                uint rsub = (sg_m * RM + i) * 16;
#if TA
                coopMatLoad(xa[i], As, (rsub * SM_A + kk) >> 1, SM_A >> 1, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(xa[i], As, (kk * SM_A + rsub) >> 1, SM_A >> 1, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j) {
                uint csub = (sg_n * RN + j) * 16;
#if TB
                coopMatLoad(yb[j], Bs, (kk * SM_B + csub) >> 1, SM_B >> 1, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(yb[j], Bs, (csub * SM_B + kk) >> 1, SM_B >> 1, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j)
                for (int i = 0; i < RM; ++i)
                    acc[j * RM + i] = coopMatMulAdd(xa[i], yb[j], acc[j * RM + i]);
        }
        barrier();
    }

    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            uint off = c0 + (col0 + (sg_n * RN + j) * 16) * ldc + row0 + (sg_m * RM + i) * 16;
            MC res = acc[j * RM + i] * alpha;
#if C_F32
            if (beta != 0.0) {
                MC oldc;
                coopMatLoad(oldc, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                res = res + oldc * beta;
            }
            coopMatStore(res, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#else
            if (beta != 0.0) {
                MH oldh;
                coopMatLoad(oldh, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                res = res + MC(oldh) * beta;
            }
            coopMatStore(MH(res), c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
    }
}
'''

ACTIVATION = r'''
#if FUSED
layout(binding=3) readonly buffer Bias { float bias[]; };
float activate(float value) {
    uint activation = epilogue & ~4u;
    if (activation == 2u) value = max(value, 0.0);
    if (activation == 32u)
        value *= 0.5 * (1.0 + tanh(0.7978845608 * value * (1.0 + 0.044715 * value * value)));
    if (activation == 65536u) value /= 1.0 + exp(-value);
    return value;
}
#endif
'''

# A column stride of zero broadcasts the same bias vector to every
# column, independent of how the driver maps matrix elements to lanes.
FRAGMENT_EPILOGUE = ACTIVATION + r'''
#if FUSED
MC finishTile(MC value, uint row) {
    if ((epilogue & 4u) != 0u) {
        MC addend;
        coopMatLoad(addend, bias, baseBias + row, 0, gl_CooperativeMatrixLayoutColumnMajor);
        value = value + addend;
    }
    for (int l = 0; l < value.length(); ++l) value[l] = activate(value[l]);
    return value;
}
#endif
'''

# Direct 16x16x16 FP16->FP32 cooperative matrix GEMM with 8-wide L2 tile swizzle
# and optional register prefetch. Only EDGE variants use shared memory.
# Supports all four transpose modes (TA, TB), FP16 or FP32 output, and batching.
H_COOP_DIR = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#if BF
#extension GL_EXT_bfloat16 : require
#define INPUT bfloat16_t
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define INPUT float16_t
#endif
#extension GL_EXT_shader_16bit_storage : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { INPUT a[]; };
layout(binding=1) readonly buffer B { INPUT b[]; };
#if C_F32
layout(binding=2) buffer C { float c[]; };
#elif C_BF16
#if DIRECT_BF16
layout(binding=2) buffer C { bfloat16_t c[]; };
#else
layout(binding=2) buffer C4 { uvec2 c4[]; };
#endif
#else
layout(binding=2) buffer C { float16_t c[]; };
#endif
#if SWIGLU_DX
layout(binding=3) readonly buffer Gate { INPUT gate[]; };
layout(binding=4) readonly buffer Up { INPUT up[]; };
layout(binding=5) writeonly buffer DUp { INPUT dup[]; };
#elif LORA16
layout(binding=3) readonly buffer Adapter { INPUT adapter[]; };
layout(binding=4) readonly buffer Mid { INPUT mid[]; };
#endif
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
#if LORA16 || SWIGLU_DX
    uint tilesM, tilesN;
    // The runtime appends BF16 subview offsets in binding order.
    uint baseA, baseB, baseC;
#if SWIGLU_DX
    uint baseGate, baseUp, baseDup;
#else
    uint baseAdapter, baseMid;
#endif
#else
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
#if FUSED
    uint m, n, epilogue, baseBias;
#endif
#if EDGE
    uint m, n;
#endif
#if SPLITK
    uint m, n, splitK;
#endif
#endif
};
#if LORA16 || SWIGLU_DX
const uint strideA = 0u, strideB = 0u, strideC = 0u;
const float alpha = 1.0, beta = 0.0;
#endif
#if EDGE
// One subgroup owns the whole tile. Only the last K fragment and
// partially covered output fragments need shared storage.
shared INPUT As[16 * 64];
shared INPUT Bs[16 * 64];
shared float Cs[16 * 16];
#elif C_BF16 && !DIRECT_BF16
shared float Cs[SG_M * SG_N * RM * 256];
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#endif

#define MA coopmat<INPUT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<INPUT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MH coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

''' + FRAGMENT_EPILOGUE + r'''
void main() {
    uint wgx = gl_WorkGroupID.x;
    uint wgy = gl_WorkGroupID.y;
#if !LINEAR_GRID
    uint lin = wgy * tilesM + wgx;
    uint strip_tiles = tilesM * 8u;
    uint strip = lin / strip_tiles;
    uint rem = lin - strip * strip_tiles;
    uint first_n = strip * 8u;
    uint width_n = min(8u, tilesN - first_n);
    wgy = first_n + (rem % width_n);
    wgx = rem / width_n;
#endif

    uint sg = gl_LocalInvocationIndex / gl_SubgroupSize;
    uint sg_m = sg % SG_M;
    uint sg_n = sg / SG_M;
#if SPLITK
    uint batch = gl_WorkGroupID.z / splitK;
    uint slice = gl_WorkGroupID.z % splitK;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + gl_WorkGroupID.z * strideC;
    uint kBlocks = k >> 4u;
    uint baseBlocks = kBlocks / splitK;
    uint remBlocks = kBlocks % splitK;
    uint bStart = slice * baseBlocks + min(slice, remBlocks);
    uint bCount = baseBlocks + (slice < remBlocks ? 1u : 0u);
    uint kStart = bStart << 4u;
    uint kEnd = (bStart + bCount) << 4u;
#else
    uint batch = gl_WorkGroupID.z;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + batch * strideC;
    uint kStart = 0u;
    uint kEnd = k;
#endif

    uint row = (wgx * SG_M + sg_m) * (16u * RM);
    uint col = (wgy * SG_N + sg_n) * (16u * RN);
#if EDGE
    // Slide the final tile inward so every direct load stays in bounds.
    // Suppress the overlap on store, including when beta is nonzero.
    uint firstRow = row, firstCol = col;
    row = min(row, m - 64u);
    col = min(col, n - 64u);
#endif
    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

#if K4
    // Four-step K unroll (64 elements = 128 bytes = 1 full cache line per row/col)
    // for TN (TA=1, TB=0), where both A and B are K-contiguous. Consuming all four
    // 16-element slices back-to-back eliminates L1 set-conflict evictions on power-of-2
    // strides while interleaving the second B strip's loads with the first strip's MMAs.
    uint p = kStart;
    for (; p + 64u <= kEnd; p += 64u) {
        MA x[RM * 4];
        for (int i = 0; i < RM; ++i) {
            uint aOff = a0 + (row + uint(i * 16)) * lda + p;
            for (int kk = 0; kk < 4; ++kk)
                coopMatLoad(x[i * 4 + kk], a, aOff + uint(kk * 16), lda, gl_CooperativeMatrixLayoutRowMajor);
        }
        MB y0[4];
        uint bOff0 = b0 + col * ldb + p;
        for (int kk = 0; kk < 4; ++kk)
            coopMatLoad(y0[kk], b, bOff0 + uint(kk * 16), ldb, gl_CooperativeMatrixLayoutColumnMajor);
#if RN == 2
        MB y1[4];
        uint bOff1 = b0 + (col + 16u) * ldb + p;
        for (int kk = 0; kk < 4; ++kk) {
            coopMatLoad(y1[kk], b, bOff1 + uint(kk * 16), ldb, gl_CooperativeMatrixLayoutColumnMajor);
            for (int i = 0; i < RM; ++i)
                acc[i] = coopMatMulAdd(x[i * 4 + kk], y0[kk], acc[i]);
        }
        for (int kk = 0; kk < 4; ++kk)
            for (int i = 0; i < RM; ++i)
                acc[RM + i] = coopMatMulAdd(x[i * 4 + kk], y1[kk], acc[RM + i]);
#else
        for (int kk = 0; kk < 4; ++kk)
            for (int i = 0; i < RM; ++i)
                acc[i] = coopMatMulAdd(x[i * 4 + kk], y0[kk], acc[i]);
#endif
    }
    for (; p < kEnd; p += 16u) {
        MA x[RM];
        MB y[RN];
        for (int i = 0; i < RM; ++i)
            coopMatLoad(x[i], a, a0 + (row + uint(i * 16)) * lda + p, lda, gl_CooperativeMatrixLayoutRowMajor);
        for (int j = 0; j < RN; ++j)
            coopMatLoad(y[j], b, b0 + p + (col + uint(j * 16)) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                acc[j * RM + i] = coopMatMulAdd(x[i], y[j], acc[j * RM + i]);
    }
#elif PREFETCH
    if (kStart < kEnd) {
        MA x0[RM];
        MB y0[RN];
        for (int i = 0; i < RM; ++i) {
#if TA
            coopMatLoad(x0[i], a, a0 + (row + i * 16u) * lda + kStart, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(x0[i], a, a0 + row + i * 16u + kStart * lda, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (int j = 0; j < RN; ++j) {
#if TB
            coopMatLoad(y0[j], b, b0 + kStart * ldb + col + j * 16u, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(y0[j], b, b0 + kStart + (col + j * 16u) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (uint p = kStart + 16u; p < kEnd; p += 16u) {
            MA x1[RM];
            MB y1[RN];
            for (int i = 0; i < RM; ++i) {
#if TA
                coopMatLoad(x1[i], a, a0 + (row + i * 16u) * lda + p, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(x1[i], a, a0 + row + i * 16u + p * lda, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j) {
#if TB
                coopMatLoad(y1[j], b, b0 + p * ldb + col + j * 16u, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(y1[j], b, b0 + p + (col + j * 16u) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j)
                for (int i = 0; i < RM; ++i)
                    acc[j * RM + i] = coopMatMulAdd(x0[i], y0[j], acc[j * RM + i]);
            for (int i = 0; i < RM; ++i) x0[i] = x1[i];
            for (int j = 0; j < RN; ++j) y0[j] = y1[j];
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                acc[j * RM + i] = coopMatMulAdd(x0[i], y0[j], acc[j * RM + i]);
    }
#else
#if EDGE
    for (uint p = 0u; p < (k & ~15u); p += 16u) {
#else
    for (uint p = kStart; p < kEnd; p += 16u) {
#endif
        MA x[RM];
        MB y[RN];
        for (int i = 0; i < RM; ++i) {
#if TA
            coopMatLoad(x[i], a, a0 + (row + i * 16u) * lda + p, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(x[i], a, a0 + row + i * 16u + p * lda, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (int j = 0; j < RN; ++j) {
#if TB
            coopMatLoad(y[j], b, b0 + p * ldb + col + j * 16u, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(y[j], b, b0 + p + (col + j * 16u) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                acc[j * RM + i] = coopMatMulAdd(x[i], y[j], acc[j * RM + i]);
    }
#endif
#if EDGE
    if ((k & 15u) != 0u) {
        for (uint t = gl_LocalInvocationIndex; t < 1024u; t += gl_WorkGroupSize.x) {
            uint q = (k & ~15u) + t / 64u;
            uint r = row + t % 64u, s = col + t % 64u;
            As[t] = q < k ? a[a0 + (TA != 0 ? r * lda + q : q * lda + r)] : INPUT(0.0);
            Bs[t] = q < k ? b[b0 + (TB != 0 ? q * ldb + s : s * ldb + q)] : INPUT(0.0);
        }
        barrier();
        MA x[RM];
        MB y[RN];
        for (int i = 0; i < RM; ++i)
            coopMatLoad(x[i], As, i * 16, 64, gl_CooperativeMatrixLayoutColumnMajor);
        for (int j = 0; j < RN; ++j)
            coopMatLoad(y[j], Bs, j * 16, 64, gl_CooperativeMatrixLayoutRowMajor);
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                acc[j * RM + i] = coopMatMulAdd(x[i], y[j], acc[j * RM + i]);
    }
#endif

#if DIRECT_BF16
    // Keep FP32 accumulation and store a BF16 fragment without a
    // shared-memory round trip when C needs no scaling or accumulation.
    #define MBF coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
    for (int j = 0; j < RN; ++j)
        for (int i = 0; i < RM; ++i) {
#if SWIGLU_DX
            uint off = row + i * 16u + (col + j * 16u) * ldc;
            // Match the separate BF16 product before taking the SiLU derivative.
            // All three accumulator fragments share the same element layout.
            MBF g, u;
            coopMatLoad(g, gate, baseGate + off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(u, up, baseUp + off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
            MC x = MC(g), v = MC(u), grad = MC(MBF(acc[j * RM + i]));
            for (int l = 0; l < grad.length(); ++l) {
#if EAGER_SILU
                // aten::mul consumes rounded SiLU, and rounds its gradient before
                // aten::silu_backward. Match the two elementwise kernels' order.
                float z = x[l], den = 1.0 + exp(-z), s = 1.0 / den;
                float d = float(bfloat16_t(v[l] * grad[l]));
                x[l] = d * s * (1.0 + z * (1.0 - s));
                v[l] = grad[l] * float(bfloat16_t(z / den));
#else
                float z = x[l], s = 1.0 / (1.0 + exp(-z)), y = z * s;
                x[l] = v[l] * grad[l] * (s + y * (1.0 - s));
                v[l] = grad[l] * y;
#endif
            }
            coopMatStore(MBF(x), c, c0 + off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatStore(MBF(v), dup, baseDup + off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#else
            MBF result = MBF(acc[j * RM + i]);
            coopMatStore(result, c, c0 + row + i * 16u + (col + j * 16u) * ldc,
                         ldc, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
#elif C_BF16
    uint base = sg * uint(RM * 256);
#if LORA16
    // The adapter has the same orientation as the base weight. Load
    // after the large-K loop so its prefetch fragments are dead.
    MA up[RM];
    for (int i = 0; i < RM; ++i) {
#if TA
        coopMatLoad(up[i], adapter, baseAdapter + (row + i * 16u) * 16u,
                    16u, gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(up[i], adapter, baseAdapter + row + i * 16u,
                    ldc, gl_CooperativeMatrixLayoutColumnMajor);
#endif
    }
#endif
    for (int j = 0; j < RN; ++j) {
#if LORA16
        MB down;
        coopMatLoad(down, mid, baseMid + (col + j * 16u) * 16u,
                    16u, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        for (int i = 0; i < RM; ++i) {
#if LORA16
            // Reproduce the two GEMMs: round the base to BF16, then add
            // the independently accumulated FP32 rank-16 product.
            MC delta = coopMatMulAdd(up[i], down, MC(0.0));
            MC value = acc[j * RM + i];
            for (int l = 0; l < value.length(); ++l)
                value[l] = uintBitsToFloat(f32_to_bf16_bits(value[l]) << 16u);
            acc[j * RM + i] = delta + value;
#endif
            coopMatStore(acc[j * RM + i], Cs, base + uint(i * 16), RM * 16,
                         gl_CooperativeMatrixLayoutColumnMajor);
        }
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                       gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        uint s0 = col + uint(j * 16);
        for (uint t = gl_SubgroupInvocationID; t < uint(RM * 64); t += gl_SubgroupSize) {
            uint r4 = t % uint(RM * 4);
            uint lc_col = t / uint(RM * 4);
            uint rr = row + (r4 << 2u);
            uint cc = s0 + lc_col;
            uint csOff = base + lc_col * uint(RM * 16) + (r4 << 2u);
            vec4 val = alpha * vec4(Cs[csOff + 0u], Cs[csOff + 1u],
                                    Cs[csOff + 2u], Cs[csOff + 3u]);
            uint idx4 = (c0 + cc * ldc + rr) >> 2u;
            if (beta != 0.0) {
                uvec2 old = c4[idx4];
                val += beta * uintBitsToFloat(uvec4(
                    old.x << 16u, old.x & 0xffff0000u,
                    old.y << 16u, old.y & 0xffff0000u));
            }
            uint b0 = f32_to_bf16_bits(val.x);
            uint b1 = f32_to_bf16_bits(val.y);
            uint b2 = f32_to_bf16_bits(val.z);
            uint b3 = f32_to_bf16_bits(val.w);
            c4[idx4] = uvec2(b0 | (b1 << 16u), b2 | (b3 << 16u));
        }
        if (j + 1 < RN)
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
    }
#else
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
#if EDGE
            uint r = row + i * 16u, s = col + j * 16u;
            if (r + 16u <= firstRow || s + 16u <= firstCol) continue;
            if (r < firstRow || s < firstCol) {
                coopMatStore(acc[j * RM + i], Cs, 0, 16, gl_CooperativeMatrixLayoutColumnMajor);
                barrier();
                for (uint t = gl_LocalInvocationIndex; t < 256u; t += gl_WorkGroupSize.x) {
                    uint rr = r + t % 16u, cc = s + t / 16u;
                    if (rr >= firstRow && cc >= firstCol) {
                        uint idx = c0 + rr + cc * ldc;
                        float value = alpha * Cs[t];
                        if (beta != 0.0) value += beta * float(c[idx]);
#if C_F32
                        c[idx] = value;
#else
                        c[idx] = float16_t(value);
#endif
                    }
                }
                barrier();
                continue;
            }
#endif
            uint off = c0 + row + i * 16u + (col + j * 16u) * ldc;
#if SPLITK
            coopMatStore(acc[j * RM + i], c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#else
            MC res = acc[j * RM + i] * alpha;
#if C_F32
            if (beta != 0.0) {
                MC oldc;
                coopMatLoad(oldc, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                res = res + oldc * beta;
            }
#if FUSED
            res = finishTile(res, row + i * 16u);
#endif
            coopMatStore(res, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#else
            if (beta != 0.0) {
                MH oldh;
                coopMatLoad(oldh, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                res = res + MC(oldh) * beta;
            }
#if FUSED
            res = finishTile(res, row + i * 16u);
#endif
            coopMatStore(MH(res), c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#endif
#endif
        }
    }
#endif
}
'''

# Cooperative-matrix 8x8x8 BF16/FP16 -> FP32/BF16/FP16 tiled GEMM ported
# from Aurora Lily's gemm_m8.comp for GPUs exposing 8x8x8 matrix units (e.g.
# Apple M4) without 16x16x16 cooperative matrices.
# 128 threads (4 subgroups in a 2x2 grid) compute a 64x64 C tile (4x4 8x8
# accumulators per subgroup), walking K in steps of 32 staged into padded
# shared memory (stride 40 to avoid bank conflicts). Bounds-safe for all
# M, N, K and supports all four transpose modes (column-major BLAS layout).
H_COOP_M8 = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#if BF
#extension GL_EXT_bfloat16 : require
#define INPUT bfloat16_t
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define INPUT float16_t
#endif
#extension GL_EXT_shader_16bit_storage : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { INPUT a[]; };
layout(binding=0) readonly buffer A4 { uvec4 a4[]; };
layout(binding=1) readonly buffer B { INPUT b[]; };
layout(binding=1) readonly buffer B4 { uvec4 b4[]; };
#if C_F32
layout(binding=2) buffer C { float c[]; };
#elif C_BF16
layout(binding=2) buffer C { uint16_t c[]; };
#else
layout(binding=2) buffer C { float16_t c[]; };
#endif
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
    uint m;
    uint n;
};

#define MatA8 coopmat<INPUT, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define MatB8 coopmat<INPUT, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define MatC8 coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

#define TILE_M 64u
#define TILE_N 64u
#define TILE_K 32u
#define S_STRIDE 40u

shared INPUT s_a[TILE_M * S_STRIDE];
shared INPUT s_b[TILE_N * S_STRIDE];
shared float s_out[4u * 64u];

#if BF
INPUT m8_lo(uint w) { return bfloat16_t(uintBitsToFloat(w << 16u)); }
INPUT m8_hi(uint w) { return bfloat16_t(uintBitsToFloat(w & 0xffff0000u)); }
#else
INPUT m8_lo(uint w) { return unpackFloat2x16(w).x; }
INPUT m8_hi(uint w) { return unpackFloat2x16(w).y; }
#endif

#if C_BF16
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#endif

void m8_store_elem(uint c0, uint r, uint col, float v) {
    if (r < m && col < n) {
        uint idx = c0 + col * ldc + r;
        float outv = alpha * v;
        if (beta != 0.0) {
#if C_BF16
            outv += beta * uintBitsToFloat(uint(c[idx]) << 16u);
#else
            outv += beta * float(c[idx]);
#endif
        }
#if C_BF16
        c[idx] = uint16_t(f32_to_bf16_bits(outv));
#elif C_F32
        c[idx] = outv;
#else
        c[idx] = float16_t(outv);
#endif
    }
}

void main() {
    const uint tid = gl_LocalInvocationIndex;
    const uint sg = gl_SubgroupID;
    const uint lane = gl_SubgroupInvocationID;
    const uint row_loc = tid >> 1u;
    const uint col_loc = (tid & 1u) * 16u;

    const uint batch = gl_WorkGroupID.z;
    const uint a0 = baseA + batch * strideA;
    const uint b0 = baseB + batch * strideB;
    const uint c0 = baseC + batch * strideC;

    uint wgx = gl_WorkGroupID.x;
    uint wgy = gl_WorkGroupID.y;
    uint lin = wgy * tilesM + wgx;
    uint strip_tiles = tilesM * 8u;
    uint strip = lin / strip_tiles;
    uint rem = lin - strip * strip_tiles;
    uint first_n = strip * 8u;
    uint width_n = min(8u, tilesN - first_n);
    wgy = first_n + (rem % width_n);
    wgx = rem / width_n;
    const uint m0 = wgx * TILE_M;
    const uint n0 = wgy * TILE_N;
    const uint mr = m0 + row_loc;
    const uint nr = n0 + row_loc;
    const uint v8_blk = (tid & 7u) * 8u;
    const uint k_half = tid >> 3u;

    const bool fast_a = (TA != 0) && (((a0 | lda) & 7u) == 0u) && (mr < m);
    const bool fast_a_n = (TA == 0) && (((a0 | lda) & 7u) == 0u) && (m0 + v8_blk + 8u <= m);
    const bool fast_b = (TB == 0) && (((b0 | ldb) & 7u) == 0u) && (nr < n);
    const bool fast_b_t = (TB != 0) && (((b0 | ldb) & 7u) == 0u) && (n0 + v8_blk + 8u <= n);

    const uint sg_m = (sg >> 1u) * 32u;
    const uint sg_n = (sg & 1u) * 32u;

    MatC8 acc[4][4];
    for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = MatC8(0.0);

    for (uint k0 = 0u; k0 < k; k0 += TILE_K) {
        const uint s_base = row_loc * S_STRIDE + col_loc;
#if TA
        if (fast_a && k0 + TILE_K <= k) {
            const uint ap = (a0 + mr * lda + k0 + col_loc) >> 3u;
            const uvec4 av0 = a4[ap];
            const uvec4 av1 = a4[ap + 1u];
            s_a[s_base + 0u]  = m8_lo(av0.x); s_a[s_base + 1u]  = m8_hi(av0.x);
            s_a[s_base + 2u]  = m8_lo(av0.y); s_a[s_base + 3u]  = m8_hi(av0.y);
            s_a[s_base + 4u]  = m8_lo(av0.z); s_a[s_base + 5u]  = m8_hi(av0.z);
            s_a[s_base + 6u]  = m8_lo(av0.w); s_a[s_base + 7u]  = m8_hi(av0.w);
            s_a[s_base + 8u]  = m8_lo(av1.x); s_a[s_base + 9u]  = m8_hi(av1.x);
            s_a[s_base + 10u] = m8_lo(av1.y); s_a[s_base + 11u] = m8_hi(av1.y);
            s_a[s_base + 12u] = m8_lo(av1.z); s_a[s_base + 13u] = m8_hi(av1.z);
            s_a[s_base + 14u] = m8_lo(av1.w); s_a[s_base + 15u] = m8_hi(av1.w);
        } else {
            for (uint c_i = 0u; c_i < 16u; ++c_i) {
                const uint kk = k0 + col_loc + c_i;
                s_a[s_base + c_i] = (mr < m && kk < k) ? a[a0 + mr * lda + kk] : INPUT(0.0);
            }
        }
#else
        if (fast_a_n && k0 + TILE_K <= k) {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = k_half + step * 16u;
                const uint ap = (a0 + (k0 + kk_loc) * lda + m0 + v8_blk) >> 3u;
                const uvec4 av = a4[ap];
                const uint sb = v8_blk * S_STRIDE + kk_loc;
                s_a[sb + 0u * S_STRIDE] = m8_lo(av.x); s_a[sb + 1u * S_STRIDE] = m8_hi(av.x);
                s_a[sb + 2u * S_STRIDE] = m8_lo(av.y); s_a[sb + 3u * S_STRIDE] = m8_hi(av.y);
                s_a[sb + 4u * S_STRIDE] = m8_lo(av.z); s_a[sb + 5u * S_STRIDE] = m8_hi(av.z);
                s_a[sb + 6u * S_STRIDE] = m8_lo(av.w); s_a[sb + 7u * S_STRIDE] = m8_hi(av.w);
            }
        } else {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = k_half + step * 16u;
                const uint kk = k0 + kk_loc;
                const uint sb = v8_blk * S_STRIDE + kk_loc;
                for (uint r_i = 0u; r_i < 8u; ++r_i) {
                    const uint r = m0 + v8_blk + r_i;
                    s_a[sb + r_i * S_STRIDE] = (r < m && kk < k) ? a[a0 + kk * lda + r] : INPUT(0.0);
                }
            }
        }
#endif
#if TB
        if (fast_b_t && k0 + TILE_K <= k) {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = k_half + step * 16u;
                const uint bp = (b0 + (k0 + kk_loc) * ldb + n0 + v8_blk) >> 3u;
                const uvec4 bv = b4[bp];
                const uint sb = v8_blk * S_STRIDE + kk_loc;
                s_b[sb + 0u * S_STRIDE] = m8_lo(bv.x); s_b[sb + 1u * S_STRIDE] = m8_hi(bv.x);
                s_b[sb + 2u * S_STRIDE] = m8_lo(bv.y); s_b[sb + 3u * S_STRIDE] = m8_hi(bv.y);
                s_b[sb + 4u * S_STRIDE] = m8_lo(bv.z); s_b[sb + 5u * S_STRIDE] = m8_hi(bv.z);
                s_b[sb + 6u * S_STRIDE] = m8_lo(bv.w); s_b[sb + 7u * S_STRIDE] = m8_hi(bv.w);
            }
        } else {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = k_half + step * 16u;
                const uint kk = k0 + kk_loc;
                const uint sb = v8_blk * S_STRIDE + kk_loc;
                for (uint c_i = 0u; c_i < 8u; ++c_i) {
                    const uint c_pos = n0 + v8_blk + c_i;
                    s_b[sb + c_i * S_STRIDE] = (c_pos < n && kk < k) ? b[b0 + kk * ldb + c_pos] : INPUT(0.0);
                }
            }
        }
#else
        if (fast_b && k0 + TILE_K <= k) {
            const uint bp = (b0 + nr * ldb + k0 + col_loc) >> 3u;
            const uvec4 bv0 = b4[bp];
            const uvec4 bv1 = b4[bp + 1u];
            s_b[s_base + 0u]  = m8_lo(bv0.x); s_b[s_base + 1u]  = m8_hi(bv0.x);
            s_b[s_base + 2u]  = m8_lo(bv0.y); s_b[s_base + 3u]  = m8_hi(bv0.y);
            s_b[s_base + 4u]  = m8_lo(bv0.z); s_b[s_base + 5u]  = m8_hi(bv0.z);
            s_b[s_base + 6u]  = m8_lo(bv0.w); s_b[s_base + 7u]  = m8_hi(bv0.w);
            s_b[s_base + 8u]  = m8_lo(bv1.x); s_b[s_base + 9u]  = m8_hi(bv1.x);
            s_b[s_base + 10u] = m8_lo(bv1.y); s_b[s_base + 11u] = m8_hi(bv1.y);
            s_b[s_base + 12u] = m8_lo(bv1.z); s_b[s_base + 13u] = m8_hi(bv1.z);
            s_b[s_base + 14u] = m8_lo(bv1.w); s_b[s_base + 15u] = m8_hi(bv1.w);
        } else {
            for (uint c_i = 0u; c_i < 16u; ++c_i) {
                const uint kk = k0 + col_loc + c_i;
                s_b[s_base + c_i] = (nr < n && kk < k) ? b[b0 + nr * ldb + kk] : INPUT(0.0);
            }
        }
#endif
        barrier();

        for (uint ks = 0u; ks < TILE_K; ks += 8u) {
            MatA8 ma[4];
            MatB8 mb[4];
            for (uint i = 0u; i < 4u; ++i) {
                coopMatLoad(ma[i], s_a, (sg_m + 8u * i) * S_STRIDE + ks, S_STRIDE,
                            gl_CooperativeMatrixLayoutRowMajor);
            }
            for (uint j = 0u; j < 4u; ++j) {
                coopMatLoad(mb[j], s_b, (sg_n + 8u * j) * S_STRIDE + ks, S_STRIDE,
                            gl_CooperativeMatrixLayoutColumnMajor);
            }
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 4u; ++j) {
                    acc[i][j] = coopMatMulAdd(ma[i], mb[j], acc[i][j]);
                }
            }
        }
        barrier();
    }

    const uint out_base = sg * 64u;
    const uint e0 = 2u * lane;
    const uint lr0 = e0 & 7u, lc0 = e0 >> 3u;
    const uint e1 = e0 + 1u;
    const uint lr1 = e1 & 7u, lc1 = e1 >> 3u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint r0 = m0 + sg_m + 8u * i + lr0;
        const uint r1 = m0 + sg_m + 8u * i + lr1;
        for (uint j = 0u; j < 4u; ++j) {
            coopMatStore(acc[i][j], s_out, out_base, 8u, gl_CooperativeMatrixLayoutColumnMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            m8_store_elem(c0, r0, n0 + sg_n + 8u * j + lc0, s_out[out_base + e0]);
            m8_store_elem(c0, r1, n0 + sg_n + 8u * j + lc1, s_out[out_base + e1]);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
    }
}
'''

# Small-batch 16x32 cooperative-matrix 8x8x8 BF16/FP16 GEMM (64 threads,
# 2 subgroups in a 1x2 grid across N -> 2x2 8x8 accumulators per subgroup).
# Avoids the 75-87.5% dead-row waste of the 64x64 tile when M <= 16.
H_COOP_M8_SMALL = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#if BF
#extension GL_EXT_bfloat16 : require
#define INPUT bfloat16_t
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define INPUT float16_t
#endif
#extension GL_EXT_shader_16bit_storage : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { INPUT a[]; };
layout(binding=0) readonly buffer A4 { uvec4 a4[]; };
layout(binding=1) readonly buffer B { INPUT b[]; };
layout(binding=1) readonly buffer B4 { uvec4 b4[]; };
#if C_F32
layout(binding=2) buffer C { float c[]; };
#elif C_BF16
layout(binding=2) buffer C { uint16_t c[]; };
#else
layout(binding=2) buffer C { float16_t c[]; };
#endif
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
    uint m;
    uint n;
};

#define MatA8 coopmat<INPUT, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define MatB8 coopmat<INPUT, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define MatC8 coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

#define TILE_M 16u
#define TILE_N 32u
#define TILE_K 32u
#define S_STRIDE 40u

shared INPUT s_a[TILE_M * S_STRIDE];
shared INPUT s_b[TILE_N * S_STRIDE];
shared float s_out[2u * 64u];

#if BF
INPUT m8_lo(uint w) { return bfloat16_t(uintBitsToFloat(w << 16u)); }
INPUT m8_hi(uint w) { return bfloat16_t(uintBitsToFloat(w & 0xffff0000u)); }
#else
INPUT m8_lo(uint w) { return unpackFloat2x16(w).x; }
INPUT m8_hi(uint w) { return unpackFloat2x16(w).y; }
#endif

#if C_BF16
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#endif

void m8_store_elem(uint c0, uint r, uint col, float v) {
    if (r < m && col < n) {
        uint idx = c0 + col * ldc + r;
        float outv = alpha * v;
        if (beta != 0.0) {
#if C_BF16
            outv += beta * uintBitsToFloat(uint(c[idx]) << 16u);
#else
            outv += beta * float(c[idx]);
#endif
        }
#if C_BF16
        c[idx] = uint16_t(f32_to_bf16_bits(outv));
#elif C_F32
        c[idx] = outv;
#else
        c[idx] = float16_t(outv);
#endif
    }
}

void main() {
    const uint tid = gl_LocalInvocationIndex;
    const uint sg = gl_SubgroupID;
    const uint lane = gl_SubgroupInvocationID;

    // 64 threads load s_a[16, 32] (8 elems/thread) and s_b[32, 32] (16 elems/thread).
    const uint a_row_loc = tid >> 2u;
    const uint a_col_loc = (tid & 3u) * 8u;
    const uint b_row_loc = tid >> 1u;
    const uint b_col_loc = (tid & 1u) * 16u;

    const uint batch = gl_WorkGroupID.z;
    const uint a0 = baseA + batch * strideA;
    const uint b0 = baseB + batch * strideB;
    const uint c0 = baseC + batch * strideC;

    const uint m0 = gl_WorkGroupID.x * TILE_M;
    const uint n0 = gl_WorkGroupID.y * TILE_N;
    const uint mr = m0 + a_row_loc;
    const uint nr = n0 + b_row_loc;
    const uint a_m8_blk = (tid & 1u) * 8u;
    const uint a_k_loc = tid >> 1u;
    const uint b_n8_blk = (tid & 3u) * 8u;
    const uint b_k_half = tid >> 2u;

    const bool fast_a = (TA != 0) && (((a0 | lda) & 7u) == 0u) && (mr < m);
    const bool fast_a_n = (TA == 0) && (((a0 | lda) & 7u) == 0u) && (m0 + a_m8_blk + 8u <= m);
    const bool fast_b = (TB == 0) && (((b0 | ldb) & 7u) == 0u) && (nr < n);
    const bool fast_b_t = (TB != 0) && (((b0 | ldb) & 7u) == 0u) && (n0 + b_n8_blk + 8u <= n);

    const uint sg_n = sg * 16u;

    MatC8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = MatC8(0.0);

    for (uint k0 = 0u; k0 < k; k0 += TILE_K) {
        const uint sa_base = a_row_loc * S_STRIDE + a_col_loc;
        const uint sb_base = b_row_loc * S_STRIDE + b_col_loc;
#if TA
        if (fast_a && k0 + TILE_K <= k) {
            const uint ap = (a0 + mr * lda + k0 + a_col_loc) >> 3u;
            const uvec4 av0 = a4[ap];
            s_a[sa_base + 0u] = m8_lo(av0.x); s_a[sa_base + 1u] = m8_hi(av0.x);
            s_a[sa_base + 2u] = m8_lo(av0.y); s_a[sa_base + 3u] = m8_hi(av0.y);
            s_a[sa_base + 4u] = m8_lo(av0.z); s_a[sa_base + 5u] = m8_hi(av0.z);
            s_a[sa_base + 6u] = m8_lo(av0.w); s_a[sa_base + 7u] = m8_hi(av0.w);
        } else {
            for (uint c_i = 0u; c_i < 8u; ++c_i) {
                const uint kk = k0 + a_col_loc + c_i;
                s_a[sa_base + c_i] = (mr < m && kk < k) ? a[a0 + mr * lda + kk] : INPUT(0.0);
            }
        }
#else
        if (fast_a_n && k0 + TILE_K <= k) {
            const uint ap = (a0 + (k0 + a_k_loc) * lda + m0 + a_m8_blk) >> 3u;
            const uvec4 av = a4[ap];
            const uint sb = a_m8_blk * S_STRIDE + a_k_loc;
            s_a[sb + 0u * S_STRIDE] = m8_lo(av.x); s_a[sb + 1u * S_STRIDE] = m8_hi(av.x);
            s_a[sb + 2u * S_STRIDE] = m8_lo(av.y); s_a[sb + 3u * S_STRIDE] = m8_hi(av.y);
            s_a[sb + 4u * S_STRIDE] = m8_lo(av.z); s_a[sb + 5u * S_STRIDE] = m8_hi(av.z);
            s_a[sb + 6u * S_STRIDE] = m8_lo(av.w); s_a[sb + 7u * S_STRIDE] = m8_hi(av.w);
        } else {
            const uint kk = k0 + a_k_loc;
            const uint sb = a_m8_blk * S_STRIDE + a_k_loc;
            for (uint r_i = 0u; r_i < 8u; ++r_i) {
                const uint r = m0 + a_m8_blk + r_i;
                s_a[sb + r_i * S_STRIDE] = (r < m && kk < k) ? a[a0 + kk * lda + r] : INPUT(0.0);
            }
        }
#endif
#if TB
        if (fast_b_t && k0 + TILE_K <= k) {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = b_k_half + step * 16u;
                const uint bp = (b0 + (k0 + kk_loc) * ldb + n0 + b_n8_blk) >> 3u;
                const uvec4 bv = b4[bp];
                const uint sb = b_n8_blk * S_STRIDE + kk_loc;
                s_b[sb + 0u * S_STRIDE] = m8_lo(bv.x); s_b[sb + 1u * S_STRIDE] = m8_hi(bv.x);
                s_b[sb + 2u * S_STRIDE] = m8_lo(bv.y); s_b[sb + 3u * S_STRIDE] = m8_hi(bv.y);
                s_b[sb + 4u * S_STRIDE] = m8_lo(bv.z); s_b[sb + 5u * S_STRIDE] = m8_hi(bv.z);
                s_b[sb + 6u * S_STRIDE] = m8_lo(bv.w); s_b[sb + 7u * S_STRIDE] = m8_hi(bv.w);
            }
        } else {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = b_k_half + step * 16u;
                const uint kk = k0 + kk_loc;
                const uint sb = b_n8_blk * S_STRIDE + kk_loc;
                for (uint c_i = 0u; c_i < 8u; ++c_i) {
                    const uint c_pos = n0 + b_n8_blk + c_i;
                    s_b[sb + c_i * S_STRIDE] = (c_pos < n && kk < k) ? b[b0 + kk * ldb + c_pos] : INPUT(0.0);
                }
            }
        }
#else
        if (fast_b && k0 + TILE_K <= k) {
            const uint bp = (b0 + nr * ldb + k0 + b_col_loc) >> 3u;
            const uvec4 bv0 = b4[bp];
            const uvec4 bv1 = b4[bp + 1u];
            s_b[sb_base + 0u]  = m8_lo(bv0.x); s_b[sb_base + 1u]  = m8_hi(bv0.x);
            s_b[sb_base + 2u]  = m8_lo(bv0.y); s_b[sb_base + 3u]  = m8_hi(bv0.y);
            s_b[sb_base + 4u]  = m8_lo(bv0.z); s_b[sb_base + 5u]  = m8_hi(bv0.z);
            s_b[sb_base + 6u]  = m8_lo(bv0.w); s_b[sb_base + 7u]  = m8_hi(bv0.w);
            s_b[sb_base + 8u]  = m8_lo(bv1.x); s_b[sb_base + 9u]  = m8_hi(bv1.x);
            s_b[sb_base + 10u] = m8_lo(bv1.y); s_b[sb_base + 11u] = m8_hi(bv1.y);
            s_b[sb_base + 12u] = m8_lo(bv1.z); s_b[sb_base + 13u] = m8_hi(bv1.z);
            s_b[sb_base + 14u] = m8_lo(bv1.w); s_b[sb_base + 15u] = m8_hi(bv1.w);
        } else {
            for (uint c_i = 0u; c_i < 16u; ++c_i) {
                const uint kk = k0 + b_col_loc + c_i;
                s_b[sb_base + c_i] = (nr < n && kk < k) ? b[b0 + nr * ldb + kk] : INPUT(0.0);
            }
        }
#endif
        barrier();

        for (uint ks = 0u; ks < TILE_K; ks += 8u) {
            MatA8 ma[2];
            MatB8 mb[2];
            for (uint i = 0u; i < 2u; ++i) {
                coopMatLoad(ma[i], s_a, (8u * i) * S_STRIDE + ks, S_STRIDE,
                            gl_CooperativeMatrixLayoutRowMajor);
            }
            for (uint j = 0u; j < 2u; ++j) {
                coopMatLoad(mb[j], s_b, (sg_n + 8u * j) * S_STRIDE + ks, S_STRIDE,
                            gl_CooperativeMatrixLayoutColumnMajor);
            }
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 2u; ++j) {
                    acc[i][j] = coopMatMulAdd(ma[i], mb[j], acc[i][j]);
                }
            }
        }
        barrier();
    }

    const uint out_base = sg * 64u;
    const uint e0 = 2u * lane;
    const uint lr0 = e0 & 7u, lc0 = e0 >> 3u;
    const uint e1 = e0 + 1u;
    const uint lr1 = e1 & 7u, lc1 = e1 >> 3u;
    for (uint i = 0u; i < 2u; ++i) {
        const uint r0 = m0 + 8u * i + lr0;
        const uint r1 = m0 + 8u * i + lr1;
        for (uint j = 0u; j < 2u; ++j) {
            coopMatStore(acc[i][j], s_out, out_base, 8u, gl_CooperativeMatrixLayoutColumnMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            m8_store_elem(c0, r0, n0 + sg_n + 8u * j + lc0, s_out[out_base + e0]);
            m8_store_elem(c0, r1, n0 + sg_n + 8u * j + lc1, s_out[out_base + e1]);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
    }
}
'''

# Small-batch 32x16 cooperative-matrix 8x8x8 BF16/FP16 GEMM (64 threads,
# 2 subgroups in a 2x1 grid across M -> 2x2 8x8 accumulators per subgroup).
# Symmetric mirror of H_COOP_M8_SMALL for row-major small-batch workloads
# (column-major BLAS receives m = out, n = tokens <= 16).
H_COOP_M8_N16 = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#if BF
#extension GL_EXT_bfloat16 : require
#define INPUT bfloat16_t
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define INPUT float16_t
#endif
#extension GL_EXT_shader_16bit_storage : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { INPUT a[]; };
layout(binding=0) readonly buffer A4 { uvec4 a4[]; };
layout(binding=1) readonly buffer B { INPUT b[]; };
layout(binding=1) readonly buffer B4 { uvec4 b4[]; };
#if C_F32
layout(binding=2) buffer C { float c[]; };
#elif C_BF16
layout(binding=2) buffer C { uint16_t c[]; };
#else
layout(binding=2) buffer C { float16_t c[]; };
#endif
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
    uint m;
    uint n;
};

#define MatA8 coopmat<INPUT, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define MatB8 coopmat<INPUT, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define MatC8 coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

#define TILE_M 32u
#define TILE_N 16u
#define TILE_K 32u
#define S_STRIDE 40u

shared INPUT s_a[TILE_M * S_STRIDE];
shared INPUT s_b[TILE_N * S_STRIDE];
shared float s_out[2u * 64u];

#if BF
INPUT m8_lo(uint w) { return bfloat16_t(uintBitsToFloat(w << 16u)); }
INPUT m8_hi(uint w) { return bfloat16_t(uintBitsToFloat(w & 0xffff0000u)); }
#else
INPUT m8_lo(uint w) { return unpackFloat2x16(w).x; }
INPUT m8_hi(uint w) { return unpackFloat2x16(w).y; }
#endif

#if C_BF16
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#endif

void m8_store_elem(uint c0, uint r, uint col, float v) {
    if (r < m && col < n) {
        uint idx = c0 + col * ldc + r;
        float outv = alpha * v;
        if (beta != 0.0) {
#if C_BF16
            outv += beta * uintBitsToFloat(uint(c[idx]) << 16u);
#else
            outv += beta * float(c[idx]);
#endif
        }
#if C_BF16
        c[idx] = uint16_t(f32_to_bf16_bits(outv));
#elif C_F32
        c[idx] = outv;
#else
        c[idx] = float16_t(outv);
#endif
    }
}

void main() {
    const uint tid = gl_LocalInvocationIndex;
    const uint sg = gl_SubgroupID;
    const uint lane = gl_SubgroupInvocationID;

    // 64 threads load s_a[32, 32] (16 elems/thread) and s_b[16, 32] (8 elems/thread).
    const uint a_row_loc = tid >> 1u;
    const uint a_col_loc = (tid & 1u) * 16u;
    const uint b_row_loc = tid >> 2u;
    const uint b_col_loc = (tid & 3u) * 8u;

    const uint batch = gl_WorkGroupID.z;
    const uint a0 = baseA + batch * strideA;
    const uint b0 = baseB + batch * strideB;
    const uint c0 = baseC + batch * strideC;

    const uint m0 = gl_WorkGroupID.x * TILE_M;
    const uint n0 = gl_WorkGroupID.y * TILE_N;
    const uint mr = m0 + a_row_loc;
    const uint nr = n0 + b_row_loc;
    const uint a_m8_blk = (tid & 3u) * 8u;
    const uint a_k_half = tid >> 2u;
    const uint b_n8_blk = (tid & 1u) * 8u;
    const uint b_k_loc = tid >> 1u;

    const bool fast_a = (TA != 0) && (((a0 | lda) & 7u) == 0u) && (mr < m);
    const bool fast_a_n = (TA == 0) && (((a0 | lda) & 7u) == 0u) && (m0 + a_m8_blk + 8u <= m);
    const bool fast_b = (TB == 0) && (((b0 | ldb) & 7u) == 0u) && (nr < n);
    const bool fast_b_t = (TB != 0) && (((b0 | ldb) & 7u) == 0u) && (n0 + b_n8_blk + 8u <= n);

    const uint sg_m = sg * 16u;

    MatC8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = MatC8(0.0);

    for (uint k0 = 0u; k0 < k; k0 += TILE_K) {
        const uint sa_base = a_row_loc * S_STRIDE + a_col_loc;
        const uint sb_base = b_row_loc * S_STRIDE + b_col_loc;
#if TA
        if (fast_a && k0 + TILE_K <= k) {
            const uint ap = (a0 + mr * lda + k0 + a_col_loc) >> 3u;
            const uvec4 av0 = a4[ap];
            const uvec4 av1 = a4[ap + 1u];
            s_a[sa_base + 0u]  = m8_lo(av0.x); s_a[sa_base + 1u]  = m8_hi(av0.x);
            s_a[sa_base + 2u]  = m8_lo(av0.y); s_a[sa_base + 3u]  = m8_hi(av0.y);
            s_a[sa_base + 4u]  = m8_lo(av0.z); s_a[sa_base + 5u]  = m8_hi(av0.z);
            s_a[sa_base + 6u]  = m8_lo(av0.w); s_a[sa_base + 7u]  = m8_hi(av0.w);
            s_a[sa_base + 8u]  = m8_lo(av1.x); s_a[sa_base + 9u]  = m8_hi(av1.x);
            s_a[sa_base + 10u] = m8_lo(av1.y); s_a[sa_base + 11u] = m8_hi(av1.y);
            s_a[sa_base + 12u] = m8_lo(av1.z); s_a[sa_base + 13u] = m8_hi(av1.z);
            s_a[sa_base + 14u] = m8_lo(av1.w); s_a[sa_base + 15u] = m8_hi(av1.w);
        } else {
            for (uint c_i = 0u; c_i < 16u; ++c_i) {
                const uint kk = k0 + a_col_loc + c_i;
                s_a[sa_base + c_i] = (mr < m && kk < k) ? a[a0 + mr * lda + kk] : INPUT(0.0);
            }
        }
#else
        if (fast_a_n && k0 + TILE_K <= k) {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = a_k_half + step * 16u;
                const uint ap = (a0 + (k0 + kk_loc) * lda + m0 + a_m8_blk) >> 3u;
                const uvec4 av = a4[ap];
                const uint sb = a_m8_blk * S_STRIDE + kk_loc;
                s_a[sb + 0u * S_STRIDE] = m8_lo(av.x); s_a[sb + 1u * S_STRIDE] = m8_hi(av.x);
                s_a[sb + 2u * S_STRIDE] = m8_lo(av.y); s_a[sb + 3u * S_STRIDE] = m8_hi(av.y);
                s_a[sb + 4u * S_STRIDE] = m8_lo(av.z); s_a[sb + 5u * S_STRIDE] = m8_hi(av.z);
                s_a[sb + 6u * S_STRIDE] = m8_lo(av.w); s_a[sb + 7u * S_STRIDE] = m8_hi(av.w);
            }
        } else {
            for (uint step = 0u; step < 2u; ++step) {
                const uint kk_loc = a_k_half + step * 16u;
                const uint kk = k0 + kk_loc;
                const uint sb = a_m8_blk * S_STRIDE + kk_loc;
                for (uint r_i = 0u; r_i < 8u; ++r_i) {
                    const uint r = m0 + a_m8_blk + r_i;
                    s_a[sb + r_i * S_STRIDE] = (r < m && kk < k) ? a[a0 + kk * lda + r] : INPUT(0.0);
                }
            }
        }
#endif
#if TB
        if (fast_b_t && k0 + TILE_K <= k) {
            const uint bp = (b0 + (k0 + b_k_loc) * ldb + n0 + b_n8_blk) >> 3u;
            const uvec4 bv = b4[bp];
            const uint sb = b_n8_blk * S_STRIDE + b_k_loc;
            s_b[sb + 0u * S_STRIDE] = m8_lo(bv.x); s_b[sb + 1u * S_STRIDE] = m8_hi(bv.x);
            s_b[sb + 2u * S_STRIDE] = m8_lo(bv.y); s_b[sb + 3u * S_STRIDE] = m8_hi(bv.y);
            s_b[sb + 4u * S_STRIDE] = m8_lo(bv.z); s_b[sb + 5u * S_STRIDE] = m8_hi(bv.z);
            s_b[sb + 6u * S_STRIDE] = m8_lo(bv.w); s_b[sb + 7u * S_STRIDE] = m8_hi(bv.w);
        } else {
            const uint kk = k0 + b_k_loc;
            const uint sb = b_n8_blk * S_STRIDE + b_k_loc;
            for (uint c_i = 0u; c_i < 8u; ++c_i) {
                const uint c_pos = n0 + b_n8_blk + c_i;
                s_b[sb + c_i * S_STRIDE] = (c_pos < n && kk < k) ? b[b0 + kk * ldb + c_pos] : INPUT(0.0);
            }
        }
#else
        if (fast_b && k0 + TILE_K <= k) {
            const uint bp = (b0 + nr * ldb + k0 + b_col_loc) >> 3u;
            const uvec4 bv0 = b4[bp];
            s_b[sb_base + 0u] = m8_lo(bv0.x); s_b[sb_base + 1u] = m8_hi(bv0.x);
            s_b[sb_base + 2u] = m8_lo(bv0.y); s_b[sb_base + 3u] = m8_hi(bv0.y);
            s_b[sb_base + 4u] = m8_lo(bv0.z); s_b[sb_base + 5u] = m8_hi(bv0.z);
            s_b[sb_base + 6u] = m8_lo(bv0.w); s_b[sb_base + 7u] = m8_hi(bv0.w);
        } else {
            for (uint c_i = 0u; c_i < 8u; ++c_i) {
                const uint kk = k0 + b_col_loc + c_i;
                s_b[sb_base + c_i] = (nr < n && kk < k) ? b[b0 + nr * ldb + kk] : INPUT(0.0);
            }
        }
#endif
        barrier();

        for (uint ks = 0u; ks < TILE_K; ks += 8u) {
            MatA8 ma[2];
            MatB8 mb[2];
            for (uint i = 0u; i < 2u; ++i) {
                coopMatLoad(ma[i], s_a, (sg_m + 8u * i) * S_STRIDE + ks, S_STRIDE,
                            gl_CooperativeMatrixLayoutRowMajor);
            }
            for (uint j = 0u; j < 2u; ++j) {
                coopMatLoad(mb[j], s_b, (8u * j) * S_STRIDE + ks, S_STRIDE,
                            gl_CooperativeMatrixLayoutColumnMajor);
            }
            for (uint i = 0u; i < 2u; ++i) {
                for (uint j = 0u; j < 2u; ++j) {
                    acc[i][j] = coopMatMulAdd(ma[i], mb[j], acc[i][j]);
                }
            }
        }
        barrier();
    }

    const uint out_base = sg * 64u;
    const uint e0 = 2u * lane;
    const uint lr0 = e0 & 7u, lc0 = e0 >> 3u;
    const uint e1 = e0 + 1u;
    const uint lr1 = e1 & 7u, lc1 = e1 >> 3u;
    for (uint i = 0u; i < 2u; ++i) {
        const uint r0 = m0 + sg_m + 8u * i + lr0;
        const uint r1 = m0 + sg_m + 8u * i + lr1;
        for (uint j = 0u; j < 2u; ++j) {
            coopMatStore(acc[i][j], s_out, out_base, 8u, gl_CooperativeMatrixLayoutColumnMajor);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            m8_store_elem(c0, r0, n0 + 8u * j + lc0, s_out[out_base + e0]);
            m8_store_elem(c0, r1, n0 + 8u * j + lc1, s_out[out_base + e1]);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
    }
}
'''

# Direct 8x8x8 FP32->FP32 cooperative matrix GEMM with 8-wide L2 tile swizzle
# and optional register prefetch. Only EDGE variants use shared memory.
S_COOP_DIR = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { float a[]; };
layout(binding=1) readonly buffer B { float b[]; };
layout(binding=2) buffer C { float c[]; };
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
#if FUSED
    uint m, n, epilogue, baseBias;
#endif
#if SPLITK
    uint m, n, splitK;
#endif
};

#define MA coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define MB coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

''' + FRAGMENT_EPILOGUE + r'''
void main() {
    uint wgx = gl_WorkGroupID.x;
    uint wgy = gl_WorkGroupID.y;
    uint lin = wgy * tilesM + wgx;
    uint strip_tiles = tilesM * 8u;
    uint strip = lin / strip_tiles;
    uint rem = lin - strip * strip_tiles;
    uint first_n = strip * 8u;
    uint width_n = min(8u, tilesN - first_n);
    wgy = first_n + (rem % width_n);
    wgx = rem / width_n;

    uint sg = gl_LocalInvocationIndex / gl_SubgroupSize;
    uint sg_m = sg % SG_M;
    uint sg_n = sg / SG_M;
#if SPLITK
    uint batch = gl_WorkGroupID.z / splitK;
    uint slice = gl_WorkGroupID.z % splitK;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + gl_WorkGroupID.z * strideC;
    uint kBlocks = k >> 3u;
    uint baseBlocks = kBlocks / splitK;
    uint remBlocks = kBlocks % splitK;
    uint bStart = slice * baseBlocks + min(slice, remBlocks);
    uint bCount = baseBlocks + (slice < remBlocks ? 1u : 0u);
    uint kStart = bStart << 3u;
    uint kEnd = (bStart + bCount) << 3u;
#else
    uint batch = gl_WorkGroupID.z;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + batch * strideC;
    uint kStart = 0u;
    uint kEnd = k;
#endif

    uint row = (wgx * SG_M + sg_m) * (8u * RM);
    uint col = (wgy * SG_N + sg_n) * (8u * RN);
    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

    if (kStart < kEnd) {
        MA x0[RM];
        MB y0[RN];
        for (int i = 0; i < RM; ++i) {
#if TA
            coopMatLoad(x0[i], a, a0 + (row + i * 8u) * lda + kStart, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(x0[i], a, a0 + row + i * 8u + kStart * lda, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (int j = 0; j < RN; ++j) {
#if TB
            coopMatLoad(y0[j], b, b0 + kStart * ldb + col + j * 8u, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(y0[j], b, b0 + kStart + (col + j * 8u) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (uint p = kStart + 8u; p < kEnd; p += 8u) {
            MA x1[RM];
            MB y1[RN];
            for (int i = 0; i < RM; ++i) {
#if TA
                coopMatLoad(x1[i], a, a0 + (row + i * 8u) * lda + p, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(x1[i], a, a0 + row + i * 8u + p * lda, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j) {
#if TB
                coopMatLoad(y1[j], b, b0 + p * ldb + col + j * 8u, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(y1[j], b, b0 + p + (col + j * 8u) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j)
                for (int i = 0; i < RM; ++i)
                    acc[j * RM + i] = coopMatMulAdd(x0[i], y0[j], acc[j * RM + i]);
            for (int i = 0; i < RM; ++i) x0[i] = x1[i];
            for (int j = 0; j < RN; ++j) y0[j] = y1[j];
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                acc[j * RM + i] = coopMatMulAdd(x0[i], y0[j], acc[j * RM + i]);
    }

    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            uint off = c0 + row + i * 8u + (col + j * 8u) * ldc;
#if SPLITK
            coopMatStore(acc[j * RM + i], c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#else
            MC res = acc[j * RM + i] * alpha;
            if (beta != 0.0) {
                MC oldc;
                coopMatLoad(oldc, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                res = res + oldc * beta;
            }
#if FUSED
            res = finishTile(res, row + i * 8u);
#endif
            coopMatStore(res, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
    }
}
'''

# Shared-memory tiled 8x8x8 FP32->FP32 cooperative matrix GEMM (32x32 fallback
# when M is a multiple of 32 but not 64).
S_COOP_SM = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { vec4 a4[]; };
layout(binding=1) readonly buffer B { vec4 b4[]; };
layout(binding=2) buffer C { float c[]; };
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
};

#define BM (SG_M * RM * 8)
#define BN (SG_N * RN * 8)
#if TA
#define SM_A (BK + PAD)
shared float As[SM_A * BM];
#else
#define SM_A (BM + PAD)
shared float As[SM_A * BK];
#endif
#if TB
#define SM_B (BN + PAD)
shared float Bs[SM_B * BK];
#else
#define SM_B (BK + PAD)
shared float Bs[SM_B * BN];
#endif

#define MA coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define MB coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint nthreads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    uint sg = tid / gl_SubgroupSize;
    uint sg_m = sg % SG_M;
    uint sg_n = sg / SG_M;

    uint batch = gl_WorkGroupID.z;
    uint a04 = (baseA + batch * strideA) >> 2;
    uint b04 = (baseB + batch * strideB) >> 2;
    uint c0 = baseC + batch * strideC;

    uint row0 = gl_WorkGroupID.x * BM;
    uint col0 = gl_WorkGroupID.y * BN;
    uint lda4 = lda >> 2;
    uint ldb4 = ldb >> 2;

    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

    for (uint p = 0; p < k; p += BK) {
#if TA
        for (uint idx = tid; idx < (BK >> 2) * BM; idx += nthreads) {
            uint k4 = idx % (BK >> 2);
            uint r = idx / (BK >> 2);
            vec4 v = a4[a04 + (row0 + r) * lda4 + (p >> 2) + k4];
            uint dst = r * SM_A + (k4 << 2);
            As[dst + 0] = v.x; As[dst + 1] = v.y; As[dst + 2] = v.z; As[dst + 3] = v.w;
        }
#else
        for (uint idx = tid; idx < (BM >> 2) * BK; idx += nthreads) {
            uint r4 = idx % (BM >> 2);
            uint kk = idx / (BM >> 2);
            vec4 v = a4[a04 + (p + kk) * lda4 + (row0 >> 2) + r4];
            uint dst = kk * SM_A + (r4 << 2);
            As[dst + 0] = v.x; As[dst + 1] = v.y; As[dst + 2] = v.z; As[dst + 3] = v.w;
        }
#endif
#if TB
        for (uint idx = tid; idx < (BN >> 2) * BK; idx += nthreads) {
            uint c4 = idx % (BN >> 2);
            uint kk = idx / (BN >> 2);
            vec4 v = b4[b04 + (p + kk) * ldb4 + (col0 >> 2) + c4];
            uint dst = kk * SM_B + (c4 << 2);
            Bs[dst + 0] = v.x; Bs[dst + 1] = v.y; Bs[dst + 2] = v.z; Bs[dst + 3] = v.w;
        }
#else
        for (uint idx = tid; idx < (BK >> 2) * BN; idx += nthreads) {
            uint k4 = idx % (BK >> 2);
            uint cc = idx / (BK >> 2);
            vec4 v = b4[b04 + (col0 + cc) * ldb4 + (p >> 2) + k4];
            uint dst = cc * SM_B + (k4 << 2);
            Bs[dst + 0] = v.x; Bs[dst + 1] = v.y; Bs[dst + 2] = v.z; Bs[dst + 3] = v.w;
        }
#endif
        barrier();

        for (uint kk = 0; kk < BK; kk += 8) {
            MA xa[RM];
            MB yb[RN];
            for (int i = 0; i < RM; ++i) {
                uint rsub = (sg_m * RM + i) * 8;
#if TA
                coopMatLoad(xa[i], As, rsub * SM_A + kk, SM_A, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(xa[i], As, kk * SM_A + rsub, SM_A, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j) {
                uint csub = (sg_n * RN + j) * 8;
#if TB
                coopMatLoad(yb[j], Bs, kk * SM_B + csub, SM_B, gl_CooperativeMatrixLayoutRowMajor);
#else
                coopMatLoad(yb[j], Bs, csub * SM_B + kk, SM_B, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            }
            for (int j = 0; j < RN; ++j)
                for (int i = 0; i < RM; ++i)
                    acc[j * RM + i] = coopMatMulAdd(xa[i], yb[j], acc[j * RM + i]);
        }
        barrier();
    }

    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            uint off = c0 + (col0 + (sg_n * RN + j) * 8) * ldc + row0 + (sg_m * RM + i) * 8;
            MC res = acc[j * RM + i] * alpha;
            if (beta != 0.0) {
                MC oldc;
                coopMatLoad(oldc, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                res = res + oldc * beta;
            }
            coopMatStore(res, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
        }
    }
}
'''

# Portable Vulkan 1.1 shared-memory + 4x4 register-tiled SGEMM (64x64 tile, 16x16 threads, BK=16).
S_PORT_SM = r'''#version 450
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { vec4 a4[]; };
layout(binding=1) readonly buffer B { vec4 b4[]; };
layout(binding=2) buffer C { float c[]; };
layout(push_constant) uniform Params {
    uint k;
    uint lda;
    uint ldb;
    uint ldc;
    uint baseA;
    uint baseB;
    uint baseC;
    uint strideA;
    uint strideB;
    uint strideC;
    float alpha;
    float beta;
    uint tilesM;
    uint tilesN;
#if SYRK
    uint upper;
#elif FUSED
    uint m, n, epilogue, baseBias;
#endif
};

shared float As[16][68];
shared float Bs[64][20];

''' + ACTIVATION + r'''
void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 16 + tx;
    uint batch = gl_WorkGroupID.z;
    uint a04 = (baseA + batch * strideA) >> 2;
    uint b04 = (baseB + batch * strideB) >> 2;
    uint c0 = baseC + batch * strideC;

#if SYRK
    // Pair long and short columns so all independent GEMMs, including
    // the masked diagonal panels, fit in a single rectangular launch.
    uint x = gl_WorkGroupID.x, y = gl_WorkGroupID.y;
    uint row = x + y, column = y;
    if (row >= tilesM) {
        row = x - (gl_NumWorkGroups.x - tilesM);
        column = tilesM - y - (gl_NumWorkGroups.x - tilesM);
    }
    uint row0 = (upper != 0 ? column : row) * 64;
    uint col0 = (upper != 0 ? row : column) * 64;
#else
    uint row0 = gl_WorkGroupID.x * 64;
    uint col0 = gl_WorkGroupID.y * 64;
#endif
    uint lda4 = lda >> 2;
    uint ldb4 = ldb >> 2;

    vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);

    for (uint p = 0; p < k; p += 16) {
#if TA
        uint ak4 = tid & 3u;
        uint ar = tid >> 2u;
        vec4 va = a4[a04 + (row0 + ar) * lda4 + (p >> 2) + ak4];
        As[ak4 * 4 + 0][ar] = va.x; As[ak4 * 4 + 1][ar] = va.y;
        As[ak4 * 4 + 2][ar] = va.z; As[ak4 * 4 + 3][ar] = va.w;
#else
        uint ar4 = tid & 15u;
        uint ak = tid >> 4u;
        vec4 va = a4[a04 + (p + ak) * lda4 + (row0 >> 2) + ar4];
        As[ak][ar4 * 4 + 0] = va.x; As[ak][ar4 * 4 + 1] = va.y;
        As[ak][ar4 * 4 + 2] = va.z; As[ak][ar4 * 4 + 3] = va.w;
#endif
#if TB
        uint bc4 = tid & 15u;
        uint bk = tid >> 4u;
        vec4 vb = b4[b04 + (p + bk) * ldb4 + (col0 >> 2) + bc4];
        Bs[bc4 * 4 + 0][bk] = vb.x; Bs[bc4 * 4 + 1][bk] = vb.y;
        Bs[bc4 * 4 + 2][bk] = vb.z; Bs[bc4 * 4 + 3][bk] = vb.w;
#else
        uint bk4 = tid & 3u;
        uint bc = tid >> 2u;
        vec4 vb = b4[b04 + (col0 + bc) * ldb4 + (p >> 2) + bk4];
        Bs[bc][bk4 * 4 + 0] = vb.x; Bs[bc][bk4 * 4 + 1] = vb.y;
        Bs[bc][bk4 * 4 + 2] = vb.z; Bs[bc][bk4 * 4 + 3] = vb.w;
#endif
        barrier();

        for (uint kk = 0; kk < 16; ++kk) {
            vec4 a_val = vec4(As[kk][tx * 4 + 0], As[kk][tx * 4 + 1], As[kk][tx * 4 + 2], As[kk][tx * 4 + 3]);
            float b0 = Bs[ty * 4 + 0][kk];
            float b1 = Bs[ty * 4 + 1][kk];
            float b2 = Bs[ty * 4 + 2][kk];
            float b3 = Bs[ty * 4 + 3][kk];
            acc0 = fma(a_val, vec4(b0), acc0);
            acc1 = fma(a_val, vec4(b1), acc1);
            acc2 = fma(a_val, vec4(b2), acc2);
            acc3 = fma(a_val, vec4(b3), acc3);
        }
        barrier();
    }

    uint r = row0 + tx * 4;
    uint col = col0 + ty * 4;
    vec4 outs[4] = vec4[4](acc0, acc1, acc2, acc3);
    for (uint j = 0; j < 4; ++j) {
        uint ci = c0 + (col + j) * ldc + r;
        vec4 v = outs[j] * alpha;
#if SYRK
        for (uint i = 0; i < 4; ++i) {
            if (upper != 0 ? r + i <= col + j : r + i >= col + j) {
                if (beta != 0.0) v[i] += beta * c[ci + i];
                c[ci + i] = v[i];
            }
        }
#else
        if (beta != 0.0) {
            v += beta * vec4(c[ci], c[ci + 1], c[ci + 2], c[ci + 3]);
        }
#if FUSED
        for (uint i = 0; i < 4; ++i) {
            if ((epilogue & 4u) != 0u) v[i] += bias[baseBias + r + i];
            v[i] = activate(v[i]);
        }
#endif
        c[ci + 0] = v.x; c[ci + 1] = v.y; c[ci + 2] = v.z; c[ci + 3] = v.w;
#endif
    }
}
'''

# All guarded variants use element offsets. Keep the global loads contiguous
# in the stored orientation, then normalize the layout in shared memory.
GUARDED = r'''#version 460
#if DECODE4
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif
#if TENSOR
#extension GL_NV_cooperative_matrix2 : require
#endif
#if COOP
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#pragma use_vulkan_memory_model
#endif
#if I8 && COOP
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
#define INPUT int8_t
#elif I8
#define INPUT int
#elif BF && COOP
#extension GL_EXT_bfloat16 : require
#define INPUT bfloat16_t
#elif BF
// Widen directly from storage. No native BF16 or Int16 arithmetic needed.
#define INPUT uint16_t
#elif HALF
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define INPUT float16_t
#else
#define INPUT float
#endif
#if BF || HALF || C_BF16
#extension GL_EXT_shader_16bit_storage : require
#endif
#if I8
#define ACC int
#define OUTPUT int
#else
#define ACC float
#if C_F32
#define OUTPUT float
#elif C_BF16
#define OUTPUT uint16_t
#else
#define OUTPUT float16_t
#endif
#endif
#if COOP
#define TILE INPUT
#define READ(x) (x)
#else
#define TILE ACC
#if BF
#define READ(x) uintBitsToFloat(uint(x) << 16u)
#else
#define READ(x) float(x)
#endif
#endif

#if C_BF16
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#endif

#if TENSOR
// A fixed size avoids the maintenance4 requirement for LocalSizeId in SPIR-V 1.6.
layout(local_size_x=WG_SIZE) in;
#else
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
#endif
layout(binding=0) readonly buffer A { INPUT a[]; };
layout(binding=1) readonly buffer B { INPUT b[]; };
layout(binding=2) buffer C { OUTPUT c[]; };
#if TENSOR && C_BF16 && !SPLITK
layout(binding=2) buffer C2 { uint c2[]; };
layout(binding=2) buffer C4 { uvec2 c4[]; };
#endif
layout(push_constant) uniform Params {
    uint k, lda, ldb, ldc;
    uint baseA, baseB, baseC;
    uint strideA, strideB, strideC;
    ACC alpha, beta;
    uint tilesM, tilesN, m, n;
#if BLOCK_UPDATE
    uint offAlpha, offBeta, solve, scaleC;
#elif ROWS
    uint transA, transC;
#elif FUSED
    uint epilogue, baseBias;
#elif I8 && !COOP
    uint endA, lastA, endB, lastB;
#elif SPLITK
    uint splitK;
#endif
};

#if BLOCK_UPDATE
layout(binding=3) readonly buffer Alpha { float factors[]; };
layout(binding=4) readonly buffer Beta { float weights[]; };
#endif

#if I8 && !COOP
// The last allocation word may contain fewer than four bytes. It is
// supplied separately so a word load never crosses the descriptor range.
int readA(uint i) {
    int word = i >= endA ? int(lastA) : a[i >> 2];
    return bitfieldExtract(word, int(i & 3u) * 8, 8);
}
int readB(uint i) {
    int word = i >= endB ? int(lastB) : b[i >> 2];
    return bitfieldExtract(word, int(i & 3u) * 8, 8);
}
#else
#define readA(i) READ(a[i])
#define readB(i) READ(b[i])
#endif

''' + ACTIVATION + r'''
void writeC(uint c0, uint r, uint col, ACC sum) {
    if (r < m && col < n) {
        uint idx = c0 + col * ldc + r;
#if ROWS
        if (transC != 0) idx = c0 + r * ldc + col;
#endif
#if BLOCK_UPDATE
        // A solve subtracts the solved panel and scales the untouched RHS
        // once. Products accumulate into a diagonal result, except SYRK.
        float x = factors[offAlpha];
        float y = scaleC != 0 ? weights[offBeta] : 1.0;
        if (x == 0.0 && y == 1.0) return;
        float value = x == 0.0 ? 0.0 : (solve != 0 ? -sum : x * sum);
        if (y != 0.0) value += y * c[idx];
#elif C_BF16
        ACC value = alpha * sum;
        if (beta != ACC(0)) value += beta * uintBitsToFloat(uint(c[idx]) << 16u);
#else
        ACC value = alpha * sum;
        if (beta != ACC(0)) value += beta * ACC(c[idx]);
#endif
#if FUSED
        if ((epilogue & 4u) != 0u) value += bias[baseBias + r];
        value = activate(value);
#endif
#if C_BF16
        c[idx] = uint16_t(f32_to_bf16_bits(value));
#else
        c[idx] = OUTPUT(value);
#endif
    }
}
'''

# Inspired by the tensor addressing approach in ggml-org/llama.cpp's MIT
# ggml/src/ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp. Each layout describes
# physical rows and columns, with a view for column-major logical fragments.
# Uses 8-wide L2 tile swizzling and register prefetching across K steps.
TENSOR = GUARDED + r'''
#define MA coopmat<INPUT, gl_ScopeSubgroup, D, D, gl_MatrixUseA>
#define MB coopmat<INPUT, gl_ScopeSubgroup, D, D, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, D, D, gl_MatrixUseAccumulator>
#if !C_F32 && !C_BF16
#define MH coopmat<float16_t, gl_ScopeSubgroup, D, D, gl_MatrixUseAccumulator>
#endif
#define LAYOUT tensorLayoutNV<2, gl_CooperativeMatrixClampModeConstantNV>
#if C_BF16 && !SPLITK
shared float Cs[SG_M * SG_N * RM * D * D];
#endif

LAYOUT matrix(uint rows, uint cols, uint pitch) {
    LAYOUT t = createTensorLayoutNV(2, gl_CooperativeMatrixClampModeConstantNV);
    t = setTensorLayoutDimensionNV(t, rows, cols);
    t = setTensorLayoutStrideNV(t, pitch, 1);
    return setTensorLayoutClampValueNV(t, 0u);
}

void multiply(uint row, uint col, uint sgSlot) {
    if (row >= m || col >= n) return;
#if SPLITK
    uint batch = gl_WorkGroupID.z / splitK;
    uint slice = gl_WorkGroupID.z % splitK;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + gl_WorkGroupID.z * strideC;
    uint kBlocks = (k + uint(D - 1)) / uint(D);
    uint baseBlocks = kBlocks / splitK;
    uint remBlocks = kBlocks % splitK;
    uint bStart = slice * baseBlocks + min(slice, remBlocks);
    uint bCount = baseBlocks + (slice < remBlocks ? 1u : 0u);
    uint kStart = bStart * uint(D);
    uint kEnd = min(k, (bStart + bCount) * uint(D));
#else
    uint batch = gl_WorkGroupID.z;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + batch * strideC;
    uint kStart = 0u;
    uint kEnd = k;
#endif
    tensorViewNV<2, false, 1, 0> transposeView = createTensorViewNV(2, false, 1, 0);
    LAYOUT la = matrix(TA != 0 ? m : k, TA != 0 ? k : m, lda);
    LAYOUT lb = matrix(TB != 0 ? k : n, TB != 0 ? n : k, ldb);
    LAYOUT lc = matrix(n, m, ldc);

    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

    if (kStart < kEnd) {
        MA x0[RM];
        MB y0[RN];
        for (int i = 0; i < RM; ++i) {
            uint r = row + uint(i * D);
#if TA
            coopMatLoadTensorNV(x0[i], a, a0, sliceTensorLayoutNV(la, r, D, kStart, D));
#else
            coopMatLoadTensorNV(x0[i], a, a0, sliceTensorLayoutNV(la, kStart, D, r, D), transposeView);
#endif
        }
        for (int j = 0; j < RN; ++j) {
            uint s = col + uint(j * D);
#if TB
            coopMatLoadTensorNV(y0[j], b, b0, sliceTensorLayoutNV(lb, kStart, D, s, D));
#else
            coopMatLoadTensorNV(y0[j], b, b0, sliceTensorLayoutNV(lb, s, D, kStart, D), transposeView);
#endif
        }
        for (uint p = kStart + uint(D); p < kEnd; p += uint(D)) {
            MA x1[RM];
            MB y1[RN];
            for (int i = 0; i < RM; ++i) {
                uint r = row + uint(i * D);
#if TA
                coopMatLoadTensorNV(x1[i], a, a0, sliceTensorLayoutNV(la, r, D, p, D));
#else
                coopMatLoadTensorNV(x1[i], a, a0, sliceTensorLayoutNV(la, p, D, r, D), transposeView);
#endif
            }
            for (int j = 0; j < RN; ++j) {
                uint s = col + uint(j * D);
#if TB
                coopMatLoadTensorNV(y1[j], b, b0, sliceTensorLayoutNV(lb, p, D, s, D));
#else
                coopMatLoadTensorNV(y1[j], b, b0, sliceTensorLayoutNV(lb, s, D, p, D), transposeView);
#endif
            }
            for (int j = 0; j < RN; ++j)
                for (int i = 0; i < RM; ++i)
                    acc[j * RM + i] = coopMatMulAdd(x0[i], y0[j], acc[j * RM + i]);
            for (int i = 0; i < RM; ++i) x0[i] = x1[i];
            for (int j = 0; j < RN; ++j) y0[j] = y1[j];
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                acc[j * RM + i] = coopMatMulAdd(x0[i], y0[j], acc[j * RM + i]);
    }

#if SPLITK
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            LAYOUT tile = sliceTensorLayoutNV(lc, col + uint(j * D), D, row + uint(i * D), D);
            coopMatStoreTensorNV(acc[j * RM + i], c, c0, tile, transposeView);
        }
    }
#elif C_BF16
    uint base = sgSlot * uint(RM * D * D);
    bool aligned4 = ((c0 | ldc | m) & 3u) == 0u;
    bool aligned2 = ((c0 | ldc | m) & 1u) == 0u;
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i)
            coopMatStore(acc[j * RM + i], Cs, base + uint(i * D), RM * D,
                         gl_CooperativeMatrixLayoutColumnMajor);
        controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                       gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        uint s0 = col + uint(j * D);
        if (aligned4) {
            for (uint t = gl_SubgroupInvocationID; t < uint((RM * D / 4) * D); t += gl_SubgroupSize) {
                uint r4 = t % uint(RM * D / 4);
                uint lc_col = t / uint(RM * D / 4);
                uint rr = row + (r4 << 2u);
                uint cc = s0 + lc_col;
                if (rr < m && cc < n) {
                    uint csOff = base + lc_col * uint(RM * D) + (r4 << 2u);
                    vec4 val = alpha * vec4(Cs[csOff + 0u], Cs[csOff + 1u],
                                            Cs[csOff + 2u], Cs[csOff + 3u]);
                    uint idx4 = (c0 + cc * ldc + rr) >> 2u;
                    if (beta != 0.0) {
                        uvec2 old = c4[idx4];
                        val += beta * uintBitsToFloat(uvec4(
                            old.x << 16u, old.x & 0xffff0000u,
                            old.y << 16u, old.y & 0xffff0000u));
                    }
                    uint b0 = f32_to_bf16_bits(val.x);
                    uint b1 = f32_to_bf16_bits(val.y);
                    uint b2 = f32_to_bf16_bits(val.z);
                    uint b3 = f32_to_bf16_bits(val.w);
                    c4[idx4] = uvec2(b0 | (b1 << 16u), b2 | (b3 << 16u));
                }
            }
        } else if (aligned2) {
            for (uint t = gl_SubgroupInvocationID; t < uint((RM * D / 2) * D); t += gl_SubgroupSize) {
                uint r2 = t % uint(RM * D / 2);
                uint lc_col = t / uint(RM * D / 2);
                uint rr = row + (r2 << 1u);
                uint cc = s0 + lc_col;
                if (rr < m && cc < n) {
                    uint csOff = base + lc_col * uint(RM * D) + (r2 << 1u);
                    vec2 val = alpha * vec2(Cs[csOff + 0u], Cs[csOff + 1u]);
                    uint idx2 = (c0 + cc * ldc + rr) >> 1u;
                    if (beta != 0.0) {
                        uint old = c2[idx2];
                        val += beta * uintBitsToFloat(uvec2(old << 16u, old & 0xffff0000u));
                    }
                    c2[idx2] = f32_to_bf16_bits(val.x) | (f32_to_bf16_bits(val.y) << 16u);
                }
            }
        } else {
            for (uint t = gl_SubgroupInvocationID; t < uint(RM * D * D); t += gl_SubgroupSize) {
                uint rr = row + t % uint(RM * D), cc = s0 + t / uint(RM * D);
                if (rr < m && cc < n) {
                    uint idx = c0 + cc * ldc + rr;
                    float value = alpha * Cs[base + t];
                    if (beta != 0.0) value += beta * uintBitsToFloat(uint(c[idx]) << 16u);
                    c[idx] = uint16_t(f32_to_bf16_bits(value));
                }
            }
        }
        if (j + 1 < RN) {
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
    }
#else
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            LAYOUT tile = sliceTensorLayoutNV(lc, col + uint(j * D), D, row + uint(i * D), D);
            MC value = acc[j * RM + i] * alpha;
#if C_F32
            if (beta != 0.0) {
                MC old;
                coopMatLoadTensorNV(old, c, c0, tile, transposeView);
                value = value + old * beta;
            }
            coopMatStoreTensorNV(value, c, c0, tile, transposeView);
#else
            if (beta != 0.0) {
                MH old;
                coopMatLoadTensorNV(old, c, c0, tile, transposeView);
                value = value + MC(old) * beta;
            }
            coopMatStoreTensorNV(MH(value), c, c0, tile, transposeView);
#endif
        }
    }
#endif
}

void main() {
    uint wgx = gl_WorkGroupID.x;
    uint wgy = gl_WorkGroupID.y;
    uint lin = wgy * tilesM + wgx;
    uint strip_tiles = tilesM * 8u;
    uint strip = lin / strip_tiles;
    uint rem = lin - strip * strip_tiles;
    uint first_n = strip * 8u;
    uint width_n = min(8u, tilesN - first_n);
    wgy = first_n + (rem % width_n);
    wgx = rem / width_n;

    // Distribute subgroup tiles even if the driver varies subgroup size.
    for (uint i = gl_SubgroupID; i < uint(SG_M * SG_N); i += gl_NumSubgroups)
        multiply(wgx * uint(SG_M * RM * D) + (i % uint(SG_M)) * uint(RM * D),
                 wgy * uint(SG_N * RN * D) + (i / uint(SG_M)) * uint(RN * D), i);
}
'''

# One or two subgroups cover a 64x64 tile with 16x16 fragments.
I8_DIRECT = GUARDED + r'''
#define MA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MC coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
void main() {
    uint row = gl_WorkGroupID.x * 64u;
    uint col = gl_WorkGroupID.y * 64u + gl_SubgroupID * (16u * RN);
    uint a0 = baseA + gl_WorkGroupID.z * strideA;
    uint b0 = baseB + gl_WorkGroupID.z * strideB;
    uint c0 = baseC + gl_WorkGroupID.z * strideC;
    MC acc[4 * RN];
    for (int i = 0; i < 4 * RN; ++i) acc[i] = MC(0);
    for (uint p = 0; p < k; p += 16u) {
        MA x[4];
        MB y[RN];
        for (int i = 0; i < 4; ++i) {
            uint r = row + i * 16u;
#if TA
            coopMatLoad(x[i], a, a0 + r * lda + p, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(x[i], a, a0 + p * lda + r, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (int j = 0; j < RN; ++j) {
            uint s = col + j * 16u;
#if TB
            coopMatLoad(y[j], b, b0 + p * ldb + s, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(y[j], b, b0 + s * ldb + p, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
        }
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < 4; ++i)
                acc[j*4+i] = coopMatMulAdd(x[i], y[j], acc[j*4+i]);
    }
    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < 4; ++i) {
            uint off = c0 + row + i * 16u + (col + j * 16u) * ldc;
            MC value = acc[j*4+i] * alpha;
            if (beta != 0) {
                MC old;
                coopMatLoad(old, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                value = value + old * beta;
            }
            coopMatStore(value, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
        }
    }
}
'''

TAIL = GUARDED + r'''
#define AS (BM + PAD)
#define BS (BN + PAD)
shared TILE As[BK * AS];
shared TILE Bs[BK * BS];
#if COOP
#define MA coopmat<INPUT, gl_ScopeSubgroup, D, D, gl_MatrixUseA>
#define MB coopmat<INPUT, gl_ScopeSubgroup, D, D, gl_MatrixUseB>
#define MC coopmat<ACC, gl_ScopeSubgroup, D, D, gl_MatrixUseAccumulator>
#if !I8 && !C_F32 && !C_BF16
#define MH coopmat<float16_t, gl_ScopeSubgroup, D, D, gl_MatrixUseAccumulator>
#endif
#if HALF || BF
#define ALIGN_AB 8u
#else
#define ALIGN_AB 4u
#endif
#if C_F32
#define ALIGN_C 4u
#else
#define ALIGN_C 8u
#endif
shared ACC Cs[BM * BN];
#endif

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint nt = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
#if SPLITK
    uint batch = gl_WorkGroupID.z / splitK;
    uint slice = gl_WorkGroupID.z % splitK;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + gl_WorkGroupID.z * strideC;
#else
    uint batch = gl_WorkGroupID.z;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + batch * strideC;
#endif
    uint wgx = gl_WorkGroupID.x;
    uint wgy = gl_WorkGroupID.y;
#if COOP
    {
        uint lin = wgy * tilesM + wgx;
        uint strip_tiles = tilesM * 8u;
        uint strip = lin / strip_tiles;
        uint rem = lin - strip * strip_tiles;
        uint first_n = strip * 8u;
        uint width_n = min(8u, tilesN - first_n);
        wgy = first_n + (rem % width_n);
        wgx = rem / width_n;
    }
#endif
    uint row0 = wgx * uint(BM);
    uint col0 = wgy * uint(BN);

#if COOP
    uint sr = (gl_SubgroupID % uint(SG_M)) * uint(RM * D);
    uint sc = (gl_SubgroupID / uint(SG_M)) * uint(RN * D);
    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(ACC(0));
#else
    uint tx = gl_LocalInvocationID.x, ty = gl_LocalInvocationID.y;
#if I8
#define VEC ivec4
#else
#define VEC vec4
#endif
    VEC acc[4];
    for (int i = 0; i < 4; ++i) acc[i] = VEC(0);
#endif

#if BLOCK_UPDATE
    uint depth = factors[offAlpha] == 0.0 ? 0u : k;
#else
    uint depth = k;
#endif
#if SPLITK
    uint kBlocks = (depth + uint(BK - 1)) / uint(BK);
    uint baseBlocks = kBlocks / splitK;
    uint remBlocks = kBlocks % splitK;
    uint bStart = slice * baseBlocks + min(slice, remBlocks);
    uint bCount = baseBlocks + (slice < remBlocks ? 1u : 0u);
    uint kStart = bStart * uint(BK);
    uint kEnd = min(depth, (bStart + bCount) * uint(BK));
#else
    uint kStart = 0u;
    uint kEnd = depth;
#endif
#if COOP && !I8
    // Interior tiles with 16-byte aligned pitches load directly via coopMatLoad
    // without shared-memory staging or workgroup barriers.
    bool directA = (row0 + uint(BM) <= m) && (((a0 | lda) & (ALIGN_AB - 1u)) == 0u);
    bool directB = (col0 + uint(BN) <= n) && (((b0 | ldb) & (ALIGN_AB - 1u)) == 0u);
    uint kFull = kEnd > kStart ? kStart + ((kEnd - kStart) & ~uint(BK - 1)) : kStart;
    if (directA && directB) {
        for (uint p = kStart; p < kFull; p += uint(BK)) {
            for (uint q = 0u; q < uint(BK); q += uint(D)) {
                MA x[RM];
                MB y[RN];
                for (int i = 0; i < RM; ++i) {
                    uint r = row0 + sr + uint(i * D);
#if TA
                    coopMatLoad(x[i], a, a0 + r * lda + p + q, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
                    coopMatLoad(x[i], a, a0 + (p + q) * lda + r, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
                }
                for (int j = 0; j < RN; ++j) {
                    uint s = col0 + sc + uint(j * D);
#if TB
                    coopMatLoad(y[j], b, b0 + (p + q) * ldb + s, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
                    coopMatLoad(y[j], b, b0 + s * ldb + p + q, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
                }
                for (int j = 0; j < RN; ++j)
                    for (int i = 0; i < RM; ++i)
                        acc[j * RM + i] = coopMatMulAdd(x[i], y[j], acc[j * RM + i]);
            }
        }
    } else {
        for (uint p = kStart; p < kFull; p += uint(BK)) {
            if (!directA) {
                for (uint i = tid; i < uint(BM * BK); i += nt) {
#if TA
                    uint r = i / uint(BK), q = i % uint(BK);
                    uint ix = (row0 + r) * lda + p + q;
#else
                    uint r = i % uint(BM), q = i / uint(BM);
                    uint ix = (p + q) * lda + row0 + r;
#endif
                    bool valid = row0 + r < m;
                    TILE value = readA(a0 + (valid ? ix : 0u));
                    As[q * AS + r] = valid ? value : TILE(0.0);
                }
            }
            if (!directB) {
                for (uint i = tid; i < uint(BN * BK); i += nt) {
#if TB
                    uint col = i % uint(BN), q = i / uint(BN);
                    uint ix = (p + q) * ldb + col0 + col;
#else
                    uint col = i / uint(BK), q = i % uint(BK);
                    uint ix = (col0 + col) * ldb + p + q;
#endif
                    bool valid = col0 + col < n;
                    TILE value = readB(b0 + (valid ? ix : 0u));
                    Bs[q * BS + col] = valid ? value : TILE(0.0);
                }
            }
            barrier();
            for (uint q = 0u; q < uint(BK); q += uint(D)) {
                MA x[RM];
                MB y[RN];
                if (directA) {
                    for (int i = 0; i < RM; ++i) {
                        uint r = row0 + sr + uint(i * D);
#if TA
                        coopMatLoad(x[i], a, a0 + r * lda + p + q, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
                        coopMatLoad(x[i], a, a0 + (p + q) * lda + r, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
                    }
                } else {
                    for (int i = 0; i < RM; ++i)
                        coopMatLoad(x[i], As, q * AS + sr + uint(i * D), AS, gl_CooperativeMatrixLayoutColumnMajor);
                }
                if (directB) {
                    for (int j = 0; j < RN; ++j) {
                        uint s = col0 + sc + uint(j * D);
#if TB
                        coopMatLoad(y[j], b, b0 + (p + q) * ldb + s, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
                        coopMatLoad(y[j], b, b0 + s * ldb + p + q, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
                    }
                } else {
                    for (int j = 0; j < RN; ++j)
                        coopMatLoad(y[j], Bs, q * BS + sc + uint(j * D), BS, gl_CooperativeMatrixLayoutRowMajor);
                }
                for (int j = 0; j < RN; ++j)
                    for (int i = 0; i < RM; ++i)
                        acc[j * RM + i] = coopMatMulAdd(x[i], y[j], acc[j * RM + i]);
            }
            barrier();
        }
    }
    if (kFull < kEnd) {
        uint p = kFull;
        for (uint i = tid; i < uint(BM * BK); i += nt) {
#if TA
            uint r = i / uint(BK), q = i % uint(BK);
            uint ix = (row0 + r) * lda + p + q;
#else
            uint r = i % uint(BM), q = i / uint(BM);
            uint ix = (p + q) * lda + row0 + r;
#endif
            bool valid = row0 + r < m && p + q < kEnd;
            TILE value = readA(a0 + (valid ? ix : 0u));
            As[q * AS + r] = valid ? value : TILE(0.0);
        }
        for (uint i = tid; i < uint(BN * BK); i += nt) {
#if TB
            uint col = i % uint(BN), q = i / uint(BN);
            uint ix = (p + q) * ldb + col0 + col;
#else
            uint col = i / uint(BK), q = i % uint(BK);
            uint ix = (col0 + col) * ldb + p + q;
#endif
            bool valid = col0 + col < n && p + q < kEnd;
            TILE value = readB(b0 + (valid ? ix : 0u));
            Bs[q * BS + col] = valid ? value : TILE(0.0);
        }
        barrier();
        for (uint q = 0u; q < uint(BK); q += uint(D)) {
            if (p + q >= kEnd) break;
            MA x[RM];
            MB y[RN];
            for (int i = 0; i < RM; ++i)
                coopMatLoad(x[i], As, q * AS + sr + uint(i * D), AS, gl_CooperativeMatrixLayoutColumnMajor);
            for (int j = 0; j < RN; ++j)
                coopMatLoad(y[j], Bs, q * BS + sc + uint(j * D), BS, gl_CooperativeMatrixLayoutRowMajor);
            for (int j = 0; j < RN; ++j)
                for (int i = 0; i < RM; ++i)
                    acc[j * RM + i] = coopMatMulAdd(x[i], y[j], acc[j * RM + i]);
        }
        barrier();
    }
#else
    for (uint p = kStart; p < kEnd; p += BK) {
        for (uint i = tid; i < BM * BK; i += nt) {
#if TA
            uint r = i / BK, q = i % BK;
            uint ix = (row0 + r) * lda + p + q;
#else
            uint r = i % BM, q = i / BM;
            uint ix = (p + q) * lda + row0 + r;
#endif
            // Redirect invalid lanes to a valid address before loading, then
            // zero them. This lets the driver issue the loads together.
            bool valid = row0 + r < m && p + q < kEnd;
            TILE value = readA(a0 + (valid ? ix : 0));
            As[q * AS + r] = valid ? value : TILE(0.0);
        }
        for (uint i = tid; i < BN * BK; i += nt) {
#if TB
            uint col = i % BN, q = i / BN;
            uint ix = (p + q) * ldb + col0 + col;
#else
            uint col = i / BK, q = i % BK;
            uint ix = (col0 + col) * ldb + p + q;
#endif
            bool valid = col0 + col < n && p + q < kEnd;
            TILE value = readB(b0 + (valid ? ix : 0));
            Bs[q * BS + col] = valid ? value : TILE(0.0);
        }
        barrier();
#if COOP
        for (uint q = 0; q < BK; q += D) {
            MA x[RM];
            MB y[RN];
            for (int i = 0; i < RM; ++i)
                coopMatLoad(x[i], As, q * AS + sr + i * D, AS, gl_CooperativeMatrixLayoutColumnMajor);
            for (int j = 0; j < RN; ++j)
                coopMatLoad(y[j], Bs, q * BS + sc + j * D, BS, gl_CooperativeMatrixLayoutRowMajor);
            for (int j = 0; j < RN; ++j)
                for (int i = 0; i < RM; ++i)
                    acc[j * RM + i] = coopMatMulAdd(x[i], y[j], acc[j * RM + i]);
        }
#else
        for (uint q = 0; q < BK; ++q) {
            VEC x;
            for (uint i = 0; i < 4; ++i) x[i] = As[q * AS + tx + i * 16];
            for (uint j = 0; j < 4; ++j)
#if I8
                acc[j] += x * Bs[q * BS + ty + j * (BN / 4)];
#else
                acc[j] = fma(x, vec4(Bs[q * BS + ty + j * (BN / 4)]), acc[j]);
#endif
        }
#endif
        barrier();
    }
#endif

#if COOP
#if !I8 && !FUSED && !C_BF16
    bool directC = (row0 + uint(BM) <= m) && (col0 + uint(BN) <= n) &&
                   (((c0 | ldc) & (ALIGN_C - 1u)) == 0u);
    if (directC) {
        for (int j = 0; j < RN; ++j) {
            for (int i = 0; i < RM; ++i) {
                uint off = c0 + row0 + sr + uint(i * D) + (col0 + sc + uint(j * D)) * ldc;
#if SPLITK
                coopMatStore(acc[j * RM + i], c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#else
                MC res = acc[j * RM + i] * alpha;
#if C_F32
                if (beta != 0.0) {
                    MC oldc;
                    coopMatLoad(oldc, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                    res = res + oldc * beta;
                }
                coopMatStore(res, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#else
                if (beta != 0.0) {
                    MH oldh;
                    coopMatLoad(oldh, c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
                    res = res + MC(oldh) * beta;
                }
                coopMatStore(MH(res), c, off, ldc, gl_CooperativeMatrixLayoutColumnMajor);
#endif
#endif
            }
        }
    } else
#endif
    {
        // All subgroups store full fragments, even at the right and bottom edges.
        for (int j = 0; j < RN; ++j)
            for (int i = 0; i < RM; ++i)
                coopMatStore(acc[j * RM + i], Cs, (sc + uint(j * D)) * uint(BM) + sr + uint(i * D),
                             BM, gl_CooperativeMatrixLayoutColumnMajor);
        barrier();
        for (uint i = tid; i < uint(BM * BN); i += nt) {
#if SPLITK
            uint r = row0 + i % uint(BM), col = col0 + i / uint(BM);
            if (r < m && col < n) c[c0 + col * ldc + r] = Cs[i];
#else
            writeC(c0, row0 + i % uint(BM), col0 + i / uint(BM), Cs[i]);
#endif
        }
    }
#else
    for (uint j = 0; j < 4; ++j)
        for (uint i = 0; i < 4; ++i) {
#if SPLITK
            uint r = row0 + tx + i * 16u, col = col0 + ty + j * uint(BN / 4);
            if (r < m && col < n) c[c0 + col * ldc + r] = acc[j][i];
#else
            writeC(c0, row0 + tx + i * 16, col0 + ty + j * (BN / 4), acc[j][i]);
#endif
        }
#endif
}
'''

# Four simultaneous completions share each weight load. Assign one output
# column per subgroup, keeping the reduction in registers.
DECODE4 = GUARDED + r"""
layout(binding=0) readonly buffer APairs { uint ap[]; };
layout(binding=1) readonly buffer BPairs { uint bp[]; };

vec2 unpackBF(uint x) {
    return uintBitsToFloat(uvec2(x << 16u, x & 0xffff0000u));
}

void main() {
    uint batch = gl_WorkGroupID.z;
    uint a0 = (baseA + batch * strideA) >> 1u;
    uint b0 = (baseB + batch * strideB) >> 1u;
    uint c0 = baseC + batch * strideC;
    for (uint col = gl_WorkGroupID.x * 4u + gl_SubgroupID; col < n;
         col += gl_NumWorkGroups.x * 4u) {
        vec4 sum = vec4(0);
        for (uint p = gl_SubgroupInvocationID; p < k / 2u; p += 32u) {
            vec2 w = unpackBF(bp[b0 + col * (ldb / 2u) + p]);
            for (uint i = 0u; i < 4u; i++) {
                vec2 x = unpackBF(ap[a0 + i * (lda / 2u) + p]);
                sum[i] = fma(w.y, x.y, fma(w.x, x.x, sum[i]));
            }
        }
        sum = subgroupAdd(sum);
        if (gl_SubgroupInvocationID == 0u)
            for (uint i = 0u; i < 4u; i++) writeC(c0, i, col, sum[i]);
    }
}
"""


# Normalize skinny-N as C^T = B^T A^T in the launcher. B holds the weights.
# Map the low lane bits to whichever axis is contiguous, then distribute
# the final reductions across every (row, column) pair.
SKINNY = GUARDED + r'''
shared float partial[ROWS][128];
void main() {
    uint tid = gl_LocalInvocationIndex;
    uint batch = gl_WorkGroupID.z;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + batch * strideC;
    uint r = gl_WorkGroupID.y * ROWS;
#if TB
    uint j = tid % COLS, q = tid / COLS;
#else
    uint j = tid / (128 / COLS), q = tid % (128 / COLS);
#endif
    uint ar = transA != 0 ? lda : 1, ak = transA != 0 ? 1 : lda;
    uint colStep = gl_NumWorkGroups.x * uint(COLS);
    for (uint col0 = gl_WorkGroupID.x * uint(COLS); col0 < n; col0 += colStep) {
        uint col = col0 + j;
        float acc[ROWS];
        for (uint i = 0; i < ROWS; ++i) acc[i] = 0.0;
        if (col < n) {
            for (uint p = q; p < k; p += 128 / COLS) {
#if TB
                float w = READ(b[b0 + p * ldb + col]);
#else
                float w = READ(b[b0 + col * ldb + p]);
#endif
                // Duplicate the last activation for surplus rows. writeC skips
                // their stores, keeping per-row branches out of the K loop.
                for (uint i = 0; i < ROWS; ++i) {
                    uint ix = a0 + min(r + i, m - 1) * ar + p * ak;
                    acc[i] = fma(w, READ(a[ix]), acc[i]);
                }
            }
        }
        for (uint i = 0; i < ROWS; ++i) partial[i][q * COLS + j] = acc[i];
        barrier();
#if COLS == 1
        // A single dot product spans the whole group. Reduce in two stages.
        if (tid < 16) {
            float v = partial[0][tid];
            for (uint l = 16; l < 128; l += 16) v += partial[0][tid + l];
            partial[0][tid] = v;
        }
        barrier();
#define END 16
#else
#define END 128
#endif
        for (uint t = tid; t < ROWS * COLS; t += 128) {
            uint row = t / COLS, cidx = t % COLS;
            float sum = partial[row][cidx];
            for (uint l = COLS; l < END; l += COLS) sum += partial[row][cidx + l];
            writeC(c0, r + row, col0 + cidx, sum);
        }
        if (col0 + colStep < n) barrier();
    }
}
'''

# Deterministic Stage-2 reduction epilogue for Split-K GEMM.
# Sums FP32 partial slices in fixed ascending order, applies alpha/beta,
# and writes FP32, FP16, or BF16 (packed uint2 or scalar uint16_t) output.
SPLITK_REDUCE = r'''#version 460
#if HALF
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#define OUTPUT float16_t
#elif C_BF16 && !VEC2
#extension GL_EXT_shader_16bit_storage : require
#define OUTPUT uint16_t
#elif C_BF16 && VEC2
#define OUTPUT uint
#else
#define OUTPUT float
#endif

#if C_BF16
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#endif

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Scratch { float scratch[]; };
layout(binding=1) buffer C { OUTPUT c[]; };
layout(push_constant) uniform Params {
    uint m;
    uint n;
    uint ldc;
    uint baseC;
    uint strideC;
    uint lds;
    uint sliceStride;
    uint splitK;
    uint batches;
    float alpha;
    float beta;
};

void main() {
    uint batch = gl_WorkGroupID.z;
    uint scratchBatchBase = batch * splitK * sliceStride;
    uint tid = gl_GlobalInvocationID.x;
    uint step = gl_NumWorkGroups.x * gl_WorkGroupSize.x;
#if C_BF16 && VEC2
    uint m2 = m >> 1u;
    uint ldc2 = ldc >> 1u;
    uint cBatchBase2 = (baseC + batch * strideC) >> 1u;
    uint total2 = m2 * n;
    for (uint idx = tid; idx < total2; idx += step) {
        uint col = idx / m2;
        uint row2 = idx - col * m2;
        uint sOff = scratchBatchBase + col * lds + (row2 << 1u);
        float sum0 = scratch[sOff];
        float sum1 = scratch[sOff + 1u];
        for (uint s = 1u; s < splitK; ++s) {
            uint off = sOff + s * sliceStride;
            sum0 += scratch[off];
            sum1 += scratch[off + 1u];
        }
        vec2 val = alpha * vec2(sum0, sum1);
        uint cOff2 = cBatchBase2 + col * ldc2 + row2;
        if (beta != 0.0) {
            uint old = c[cOff2];
            val += beta * uintBitsToFloat(uvec2(old << 16u, old & 0xffff0000u));
        }
        c[cOff2] = f32_to_bf16_bits(val.x) | (f32_to_bf16_bits(val.y) << 16u);
    }
#else
    uint cBatchBase = baseC + batch * strideC;
    uint total = m * n;
    for (uint idx = tid; idx < total; idx += step) {
        uint col = idx / m;
        uint row = idx - col * m;
        uint sOff = scratchBatchBase + col * lds + row;
        float sum = scratch[sOff];
        for (uint s = 1u; s < splitK; ++s) {
            sum += scratch[sOff + s * sliceStride];
        }
        float val = alpha * sum;
        uint cOff = cBatchBase + col * ldc + row;
        if (beta != 0.0) {
#if C_BF16
            val += beta * uintBitsToFloat(uint(c[cOff]) << 16u);
#elif HALF
            val += beta * float(c[cOff]);
#else
            val += beta * c[cOff];
#endif
        }
#if C_BF16
        c[cOff] = uint16_t(f32_to_bf16_bits(val));
#elif HALF
        c[cOff] = float16_t(val);
#else
        c[cOff] = val;
#endif
    }
#endif
}
'''

def compile_glsl(glslc: str, source: str, env: str, defines: dict, validate: bool = False) -> str:
    cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O', '-o', '-']
    for k, v in defines.items():
        cmd.append(f'-D{k}={v}')
    cmd.append('-')
    res = subprocess.run(cmd, input=source.encode(), stdout=subprocess.PIPE, check=True)
    binary = res.stdout
    if validate:
        subprocess.run(['spirv-val', '--target-env', env, '-'], input=binary, check=True)
    import struct
    return ', '.join(str(x) for x, in struct.iter_unpack('<I', binary))

def main() -> None:
    args = sys.argv[1:]
    validate = False
    if '--validate' in args:
        validate = True
        args.remove('--validate')
    if len(args) != 2:
        sys.exit(f"usage: {sys.argv[0]} [--validate] <glslc> <output.hpp>")
    glslc, out_path = args[0], Path(args[1])

    specs = []
    # Direct cooperative-matrix tile suite (16x16x16 FP16/BF16 -> FP16/BF16/FP32):
    # - 64x64: 2-subgroup (64 threads) for Wave32 (M5 Max), 1-subgroup for Wave64 (RDNA3/3.5)
    # - 64x32, 64x16, 32x64, 16x64: 2-subgroup (Wave32) & 1-subgroup (Wave64/fallback), all with PREFETCH=1
    coop_dir_tiles = [
        ('4x2_2sg',   1, 2, 4, 2, 1),
        ('4x4_1sg',   1, 1, 4, 4, 0),
        ('2x2_2sg_m', 2, 1, 2, 2, 1),
        ('2x1_2sg',   2, 1, 2, 1, 1),
        ('2x2_2sg_n', 1, 2, 2, 2, 1),
        ('1x2_2sg',   1, 2, 1, 2, 1),
        ('4x2_1sg',   1, 1, 4, 2, 1),
        ('4x1_1sg',   1, 1, 4, 1, 1),
        ('2x4_1sg',   1, 1, 2, 4, 1),
        ('1x4_1sg',   1, 1, 1, 4, 1),
    ]
    for c_f32, ctag in [(0, 'h'), (1, 'hf')]:
        for ta in (0, 1):
            for tb in (0, 1):
                mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
                for tname, sgm, sgn, rm, rn, pref in coop_dir_tiles:
                    specs.append((f"{ctag}_coop_dir_{tname}_{mt}", H_COOP_DIR, 'vulkan1.2',
                                  dict(SG_M=sgm, SG_N=sgn, RM=rm, RN=rn, TA=ta, TB=tb, C_F32=c_f32, PREFETCH=pref)))
                    if c_f32 == 1:
                        specs.append((f"hf_coop_dir_{tname}_splitk_{mt}", H_COOP_DIR, 'vulkan1.2',
                                      dict(SG_M=sgm, SG_N=sgn, RM=rm, RN=rn, TA=ta, TB=tb, C_F32=1, PREFETCH=pref, SPLITK=1)))
                specs.append((f"{ctag}_coop_sm_{mt}", H_COOP_SM, 'vulkan1.2',
                              dict(SG_M=2, SG_N=2, RM=1, RN=2, BK=32, PAD=8, TA=ta, TB=tb, C_F32=c_f32)))

    # Keep the base 64x64 prefetch tile. Only the BF16 LoRA shaders
    # carry extra bindings and a rank-16 epilogue.
    for ta, direction in ((1, 'fwd'), (0, 'dx')):
        specs.append((f"bfb_lora16_{direction}", H_COOP_DIR, 'vulkan1.2',
                      dict(BF=1, C_F32=0, C_BF16=1, SG_M=1, SG_N=2, RM=4, RN=2,
                           TA=ta, TB=0, PREFETCH=1, LORA16=1)))

    # Dedicated TN (TA=1, TB=0) direct NAX tiles for SG32/CoopMat2 (Apple M5):
    # - 2x2_4sg_k4 (64x64, 4 subgroups) accelerates tiny-K LoRA up-projections (k <= 64);
    #   large-K 64x64 TN stays on 4x2_2sg to preserve full register occupancy.
    # - Skinny 2-subgroup tiles (16x64, 32x64, 64x16, 64x32) accelerate LoRA down/dA TN GEMMs.
    # Large BF16 projections walk output features first without lookahead loads.
    specs.append(("bfb_coop_dir_4x2_2sg_linear_tn", H_COOP_DIR, 'vulkan1.2',
                  dict(BF=1, C_F32=0, C_BF16=1, SG_M=1, SG_N=2, RM=4, RN=2,
                       TA=1, TB=0, PREFETCH=0, LINEAR_GRID=1)))

    coop_dir_tn_k4_tiles = [
        ('2x2_4sg_k4',   2, 2, 2, 2),
        ('2x2_2sg_m_k4', 2, 1, 2, 2),
        ('2x1_2sg_k4',   2, 1, 2, 1),
        ('2x2_2sg_n_k4', 1, 2, 2, 2),
        ('1x2_2sg_k4',   1, 2, 1, 2),
    ]
    for ctag, cdefs in [
        ('h',   dict(BF=0, C_F32=0, C_BF16=0)),
        ('hf',  dict(BF=0, C_F32=1, C_BF16=0)),
        ('bf',  dict(BF=1, C_F32=1, C_BF16=0)),
        ('bfb', dict(BF=1, C_F32=0, C_BF16=1)),
    ]:
        for tname, sgm, sgn, rm, rn in coop_dir_tn_k4_tiles:
            specs.append((f"{ctag}_coop_dir_{tname}_tn", H_COOP_DIR, 'vulkan1.2',
                          dict(cdefs, SG_M=sgm, SG_N=sgn, RM=rm, RN=rn, TA=1, TB=0, PREFETCH=0, K4=1)))
            if ctag in ('hf', 'bf') and tname != '2x2_4sg_k4':
                specs.append((f"{ctag}_coop_dir_{tname}_splitk_tn", H_COOP_DIR, 'vulkan1.2',
                              dict(cdefs, SG_M=sgm, SG_N=sgn, RM=rm, RN=rn, TA=1, TB=0, PREFETCH=0, K4=1, SPLITK=1)))

    # FP32->FP32 8x8x8 cooperative matrix:
    # - Direct swizzled + register-prefetched 64x32 (4x2x4sg for M5)
    # - Shared-memory 32x32 fallback when M % 64 != 0
    for ta in (0, 1):
        for tb in (0, 1):
            mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
            specs.append((f"s_coop_dir_4x2_4sg_{mt}", S_COOP_DIR, 'vulkan1.2',
                          dict(SG_M=2, SG_N=2, RM=4, RN=2, TA=ta, TB=tb)))
            specs.append((f"s_coop_dir_4x2_4sg_splitk_{mt}", S_COOP_DIR, 'vulkan1.2',
                          dict(SG_M=2, SG_N=2, RM=4, RN=2, TA=ta, TB=tb, SPLITK=1)))
            specs.append((f"s_coop_sm_{mt}", S_COOP_SM, 'vulkan1.2',
                          dict(SG_M=2, SG_N=1, RM=2, RN=4, BK=16, PAD=4, TA=ta, TB=tb)))

    # Portable Vulkan 1.1 shared-memory 64x64 SGEMM (16x16 threads, BK=16)
    for ta in (0, 1):
        for tb in (0, 1):
            mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
            specs.append((f"s_port_sm_{mt}", S_PORT_SM, 'vulkan1.1', dict(TA=ta, TB=tb)))

    for ta in (0, 1):
        specs.append((f"s_syrk_{ta}", S_PORT_SM, 'vulkan1.1',
                      dict(TA=ta, TB=1-ta, SYRK=1)))

    for tag in ('s', 'h', 'hf', 'bf', 'bfb'):
        types = dict(HALF=int(tag in ('h', 'hf')), BF=int(tag in ('bf', 'bfb')),
                     C_F32=int(tag in ('s', 'hf', 'bf')), C_BF16=int(tag == 'bfb'))
        if tag == 'bfb':
            specs.append(("bfb_decode4", DECODE4, 'vulkan1.1', dict(types, ROWS=4, DECODE4=1)))
        for rows, cols in ((1, 1), (8, 2), (16, 8)):
            for tb in (0, 1):
                specs.append((f"{tag}_skinny_{rows}{'t' if tb else 'n'}", SKINNY, 'vulkan1.1',
                              dict(types, ROWS=rows, COLS=16 if tb else cols, TB=tb)))
        for ta in (0, 1):
            for tb in (0, 1):
                mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
                mode = dict(types, TA=ta, TB=tb)
                if tag == 's':
                    specs.append((f"s_tensor_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=8, SG_M=2, SG_N=2, RM=4, RN=2, WG_SIZE=128)))
                    specs.append((f"s_tensor_16x64_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=8, SG_M=1, SG_N=2, RM=2, RN=4, WG_SIZE=64)))
                    specs.append((f"s_tensor_64x16_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=8, SG_M=2, SG_N=1, RM=4, RN=2, WG_SIZE=64)))
                    specs.append((f"s_tensor_splitk_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=8, SG_M=2, SG_N=2, RM=4, RN=2, WG_SIZE=128)))
                    specs.append((f"s_tensor_16x64_splitk_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=8, SG_M=1, SG_N=2, RM=2, RN=4, WG_SIZE=64)))
                    specs.append((f"s_tensor_64x16_splitk_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=8, SG_M=2, SG_N=1, RM=4, RN=2, WG_SIZE=64)))
                else:
                    if tag != 'bfb':
                        specs.append((f"{tag}_coop_edge_{mt}", H_COOP_DIR, 'vulkan1.2',
                                      dict(mode, SG_M=1, SG_N=1, RM=4, RN=4, EDGE=1, PREFETCH=0)))
                    specs.append((f"{tag}_tensor_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=16, SG_M=2, SG_N=1, RM=2, RN=2, WG_SIZE=64)))
                    specs.append((f"{tag}_tensor64_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=16, SG_M=1, SG_N=2, RM=4, RN=2, WG_SIZE=64)))
                    specs.append((f"{tag}_tensor_32x64_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=16, SG_M=1, SG_N=2, RM=2, RN=2, WG_SIZE=64)))
                    specs.append((f"{tag}_tensor_16x64_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=16, SG_M=1, SG_N=2, RM=1, RN=2, WG_SIZE=64)))
                    specs.append((f"{tag}_tensor_64x16_{mt}", TENSOR, 'vulkan1.3',
                                  dict(mode, COOP=1, TENSOR=1, D=16, SG_M=2, SG_N=1, RM=2, RN=1, WG_SIZE=64)))
                    if tag in ('hf', 'bf'):
                        specs.append((f"{tag}_tensor_splitk_{mt}", TENSOR, 'vulkan1.3',
                                      dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=16, SG_M=2, SG_N=1, RM=2, RN=2, WG_SIZE=64)))
                        specs.append((f"{tag}_tensor64_splitk_{mt}", TENSOR, 'vulkan1.3',
                                      dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=16, SG_M=1, SG_N=2, RM=4, RN=2, WG_SIZE=64)))
                        specs.append((f"{tag}_tensor_32x64_splitk_{mt}", TENSOR, 'vulkan1.3',
                                      dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=16, SG_M=1, SG_N=2, RM=2, RN=2, WG_SIZE=64)))
                        specs.append((f"{tag}_tensor_16x64_splitk_{mt}", TENSOR, 'vulkan1.3',
                                      dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=16, SG_M=1, SG_N=2, RM=1, RN=2, WG_SIZE=64)))
                        specs.append((f"{tag}_tensor_64x16_splitk_{mt}", TENSOR, 'vulkan1.3',
                                      dict(mode, COOP=1, TENSOR=1, SPLITK=1, D=16, SG_M=2, SG_N=1, RM=2, RN=1, WG_SIZE=64)))
                if tag == 'bfb':
                    specs.append((f"bfb_direct_{mt}", H_COOP_DIR, 'vulkan1.2',
                                  dict(mode, SG_M=1, SG_N=2, RM=4, RN=2, PREFETCH=1, DIRECT_BF16=1)))
                    for tname, sgm, sgn, rm, rn, pref in coop_dir_tiles:
                        specs.append((f"bfb_coop_dir_{tname}_{mt}", H_COOP_DIR, 'vulkan1.2',
                                      dict(mode, SG_M=sgm, SG_N=sgn, RM=rm, RN=rn, PREFETCH=pref)))
                if tag == 'bf':
                    for tname, sgm, sgn, rm, rn, pref in coop_dir_tiles:
                        specs.append((f"bf_coop_dir_{tname}_{mt}", H_COOP_DIR, 'vulkan1.2',
                                      dict(mode, SG_M=sgm, SG_N=sgn, RM=rm, RN=rn, PREFETCH=pref)))
                        specs.append((f"bf_coop_dir_{tname}_splitk_{mt}", H_COOP_DIR, 'vulkan1.2',
                                      dict(mode, SG_M=sgm, SG_N=sgn, RM=rm, RN=rn, PREFETCH=pref, SPLITK=1)))
                if tag == 's':
                    tail_tile = dict(D=8, BM=32, BN=32, BK=16, SG_M=2, RM=2, RN=4, PAD=4)
                    fused_tile = tail_tile
                    specs.append((f"s_coop_tail_splitk_{mt}", TAIL, 'vulkan1.2',
                                  dict(mode, COOP=1, SPLITK=1, **tail_tile)))
                    specs.append((f"s_port_tail_splitk_{mt}", TAIL, 'vulkan1.1',
                                  dict(mode, COOP=0, SPLITK=1, BM=64, BN=64, BK=16, PAD=4)))
                else:
                    tail_tile = dict(D=16, BM=64, BN=64, BK=16, SG_M=1, RM=4, RN=2, PAD=8)
                    fused_tile = dict(D=16, BM=32, BN=64, BK=32, SG_M=2, RM=1, RN=2, PAD=8)
                    specs.append((f"{tag}_coop_tail_64x32_{mt}", TAIL, 'vulkan1.2',
                                  dict(mode, COOP=1, D=16, BM=64, BN=32, BK=16, SG_M=2, RM=2, RN=2, PAD=8)))
                    if tag in ('hf', 'bf'):
                        specs.append((f"{tag}_coop_tail_splitk_{mt}", TAIL, 'vulkan1.2',
                                      dict(mode, COOP=1, SPLITK=1, **tail_tile)))
                        specs.append((f"{tag}_coop_tail_64x32_splitk_{mt}", TAIL, 'vulkan1.2',
                                      dict(mode, COOP=1, SPLITK=1, D=16, BM=64, BN=32, BK=16, SG_M=2, RM=2, RN=2, PAD=8)))
                        specs.append((f"{tag}_coop_tail_64x16_splitk_{mt}", TAIL, 'vulkan1.2',
                                      dict(mode, COOP=1, SPLITK=1, D=16, BM=64, BN=16, BK=16, SG_M=2, RM=2, RN=1, PAD=8)))
                        specs.append((f"{tag}_coop_tail_16x64_splitk_{mt}", TAIL, 'vulkan1.2',
                                      dict(mode, COOP=1, SPLITK=1, D=16, BM=16, BN=64, BK=16, SG_M=1, RM=1, RN=2, PAD=8)))
                specs.append((f"{tag}_coop_tail_{mt}", TAIL, 'vulkan1.2',
                              dict(mode, COOP=1, **tail_tile)))
                specs.append((f"{tag}_port_tail_{mt}", TAIL, 'vulkan1.1',
                              dict(mode, COOP=0, BM=64, BN=64, BK=16, PAD=4)))

                if tag == 's':
                    specs.append((f"s_block_{mt}", TAIL, 'vulkan1.1',
                                  dict(mode, BLOCK_UPDATE=1, COOP=0, BM=64, BN=32, BK=16, PAD=4)))
                    specs.append((f"s_fused_dir_{mt}", S_COOP_DIR, 'vulkan1.2',
                                  dict(mode, FUSED=1, SG_M=2, SG_N=2, RM=4, RN=2)))
                    specs.append((f"s_fused_sm_{mt}", S_PORT_SM, 'vulkan1.1',
                                  dict(mode, FUSED=1)))
                elif tag != 'bfb':
                    specs.append((f"{tag}_fused_dir_{mt}", H_COOP_DIR, 'vulkan1.2',
                                  dict(mode, FUSED=1, SG_M=1, SG_N=2, RM=4, RN=2, PREFETCH=1)))
                    specs.append((f"{tag}_fused_wave64_{mt}", H_COOP_DIR, 'vulkan1.2',
                                  dict(mode, FUSED=1, SG_M=1, SG_N=1, RM=4, RN=4, PREFETCH=0)))
                specs.append((f"{tag}_fused_coop_{mt}", TAIL, 'vulkan1.2',
                              dict(mode, FUSED=1, COOP=1, **fused_tile)))
                specs.append((f"{tag}_fused_port_{mt}", TAIL, 'vulkan1.1',
                              dict(mode, FUSED=1, COOP=0, BM=64, BN=32, BK=16, PAD=4)))
                if tag != 's':
                    specs.append((f"{tag}_coop_m8_{mt}", H_COOP_M8, 'vulkan1.2', mode))
                    specs.append((f"{tag}_coop_m8_s16_{mt}", H_COOP_M8_SMALL, 'vulkan1.2', mode))
                    specs.append((f"{tag}_coop_m8_n16_{mt}", H_COOP_M8_N16, 'vulkan1.2', mode))

    for ta in (0, 1):
        for tb in (0, 1):
            mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
            mode = dict(I8=1, TA=ta, TB=tb)
            specs.append((f"i8_coop_dir_{mt}", I8_DIRECT, 'vulkan1.2', dict(mode, COOP=1, RN=2)))
            if not ta and not tb:
                specs.append(("i8_coop_wave64", I8_DIRECT, 'vulkan1.2', dict(mode, COOP=1, RN=4)))
            specs.append((f"i8_coop_tail_{mt}", TAIL, 'vulkan1.2',
                          dict(mode, COOP=1, D=16, BM=32, BN=64, BK=32, SG_M=2, RM=1, RN=2, PAD=16)))
            specs.append((f"i8_port_tail_{mt}", TAIL, 'vulkan1.1',
                          dict(mode, COOP=0, BM=64, BN=32, BK=16, PAD=4)))

    specs.append(("splitk_reduce_f32", SPLITK_REDUCE, 'vulkan1.1', dict()))
    specs.append(("splitk_reduce_f16", SPLITK_REDUCE, 'vulkan1.1', dict(HALF=1)))
    specs.append(("splitk_reduce_bf16", SPLITK_REDUCE, 'vulkan1.1', dict(C_BF16=1)))
    specs.append(("splitk_reduce_bf16_vec2", SPLITK_REDUCE, 'vulkan1.1', dict(C_BF16=1, VEC2=1)))

    for name, eager in (("bfb_swiglu_dx", 0), ("bfb_eager_swiglu_dx", 1)):
        specs.append((name, H_COOP_DIR, 'vulkan1.2',
                      dict(BF=1, C_BF16=1, DIRECT_BF16=1, SWIGLU_DX=1, EAGER_SILU=eager,
                           TA=0, TB=0, SG_M=1, SG_N=2, RM=4, RN=2, PREFETCH=1, LINEAR_GRID=1)))

    lines = [
        "// Generated by tools/gemm_shaders.py. Do not edit by hand.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace aurora::gemm_spv {",
        "struct Shader { const uint32_t* words; size_t bytes; };",
    ]
    workers = min(len(specs), max(1, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        compiled = list(pool.map(
            lambda item: (item[0], compile_glsl(glslc, item[1], item[2], item[3], validate=validate)),
            specs))
    for name, words in compiled:
        lines.append(f"static constexpr uint32_t k_{name}[] = {{{words}}};")
        lines.append(f"static constexpr Shader {name} = {{k_{name}, sizeof(k_{name})}};")
    # Keep the dispatch geometry paired with each skinny specialization.
    lines.append("struct Projection { Shader shader; unsigned rows, cols; };")
    for tag in ('s', 'h', 'hf', 'bf', 'bfb'):
        lines.append(f"static constexpr Projection {tag}_skinny[] = {{")
        for name, _, _, defs in specs:
            if name.startswith(tag + '_skinny_'):
                lines.append(f"    {{{name}, {defs['ROWS']}, {defs['COLS']}}},")
        lines.append("};")
    # Dispatch indexes transpose variants by (TA << 1) | TB.
    for name, *_ in specs:
        if name.endswith('_nn'):
            prefix = name[:-3]
            variants = ', '.join(f'{prefix}_{suffix}' for suffix in ('nn', 'nt', 'tn', 'tt'))
            lines.append(f"static constexpr Shader {prefix}[] = {{{variants}}};")
    lines.append("} // namespace aurora::gemm_spv")
    lines.append("")

    content = '\n'.join(lines)
    if not out_path.exists() or out_path.read_text() != content:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content)

if __name__ == '__main__':
    main()
