#!/usr/bin/env python3
"""Compile specialized Vulkan compute shaders for hipBLAS GEMM into a C++ header."""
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

# Direct 16x16x16 FP16->FP32 cooperative matrix GEMM with 8-wide L2 tile swizzle
# and register-pipelined K prefetch (zero shared memory, zero barriers).
# Supports all four transpose modes (TA, TB), FP16 or FP32 output, and batching.
H_COOP_DIR = r'''#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { float16_t a[]; };
layout(binding=1) readonly buffer B { float16_t b[]; };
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

#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MH coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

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
    uint batch = gl_WorkGroupID.z;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + batch * strideC;

    uint row = (wgx * SG_M + sg_m) * (16u * RM);
    uint col = (wgy * SG_N + sg_n) * (16u * RN);
    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

#if PREFETCH
    MA x0[RM];
    MB y0[RN];
    for (int i = 0; i < RM; ++i) {
#if TA
        coopMatLoad(x0[i], a, a0 + (row + i * 16u) * lda, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(x0[i], a, a0 + row + i * 16u, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
    }
    for (int j = 0; j < RN; ++j) {
#if TB
        coopMatLoad(y0[j], b, b0 + col + j * 16u, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(y0[j], b, b0 + (col + j * 16u) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
    }
    for (uint p = 16u; p < k; p += 16u) {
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
#else
    for (uint p = 0u; p < k; p += 16u) {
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

    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            uint off = c0 + row + i * 16u + (col + j * 16u) * ldc;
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

# Direct 8x8x8 FP32->FP32 cooperative matrix GEMM with 8-wide L2 tile swizzle
# and register-pipelined K prefetch (zero shared memory, zero barriers).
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
};

#define MA coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define MB coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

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
    uint batch = gl_WorkGroupID.z;
    uint a0 = baseA + batch * strideA;
    uint b0 = baseB + batch * strideB;
    uint c0 = baseC + batch * strideC;

    uint row = (wgx * SG_M + sg_m) * (8u * RM);
    uint col = (wgy * SG_N + sg_n) * (8u * RN);
    MC acc[RM * RN];
    for (int i = 0; i < RM * RN; ++i) acc[i] = MC(0.0);

    MA x0[RM];
    MB y0[RN];
    for (int i = 0; i < RM; ++i) {
#if TA
        coopMatLoad(x0[i], a, a0 + (row + i * 8u) * lda, lda, gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(x0[i], a, a0 + row + i * 8u, lda, gl_CooperativeMatrixLayoutColumnMajor);
#endif
    }
    for (int j = 0; j < RN; ++j) {
#if TB
        coopMatLoad(y0[j], b, b0 + col + j * 8u, ldb, gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(y0[j], b, b0 + (col + j * 8u) * ldb, ldb, gl_CooperativeMatrixLayoutColumnMajor);
#endif
    }
    for (uint p = 8u; p < k; p += 8u) {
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

    for (int j = 0; j < RN; ++j) {
        for (int i = 0; i < RM; ++i) {
            uint off = c0 + row + i * 8u + (col + j * 8u) * ldc;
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
};

shared float As[16][68];
shared float Bs[64][20];

void main() {
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * 16 + tx;
    uint batch = gl_WorkGroupID.z;
    uint a04 = (baseA + batch * strideA) >> 2;
    uint b04 = (baseB + batch * strideB) >> 2;
    uint c0 = baseC + batch * strideC;

    uint row0 = gl_WorkGroupID.x * 64;
    uint col0 = gl_WorkGroupID.y * 64;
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
        if (beta != 0.0) {
            v += beta * vec4(c[ci], c[ci + 1], c[ci + 2], c[ci + 3]);
        }
        c[ci + 0] = v.x; c[ci + 1] = v.y; c[ci + 2] = v.z; c[ci + 3] = v.w;
    }
}
'''

def compile_glsl(glslc: str, source: str, env: str, defines: dict) -> str:
    cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O', '-mfmt=num', '-o', '-']
    for k, v in defines.items():
        cmd.append(f'-D{k}={v}')
    cmd.append('-')
    res = subprocess.run(cmd, input=source.encode(), capture_output=True, check=True)
    return res.stdout.decode().strip()

def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <glslc> <output.hpp>")
    glslc, out_path = sys.argv[1], Path(sys.argv[2])

    specs = []
    # FP16->FP16 and FP16->FP32 cooperative matrix:
    # - Direct swizzled + register-prefetched 64x64 (4x2x2sg for Wave32 M5; 4x4x1sg for Wave64 RDNA3.5)
    # - Shared-memory 32x64 fallback when M % 64 != 0
    for c_f32, ctag in [(0, 'h'), (1, 'hf')]:
        for ta in (0, 1):
            for tb in (0, 1):
                mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
                specs.append((f"{ctag}_coop_dir_4x2_2sg_{mt}", H_COOP_DIR, 'vulkan1.2',
                              dict(SG_M=1, SG_N=2, RM=4, RN=2, TA=ta, TB=tb, C_F32=c_f32, PREFETCH=1)))
                specs.append((f"{ctag}_coop_dir_4x4_1sg_{mt}", H_COOP_DIR, 'vulkan1.2',
                              dict(SG_M=1, SG_N=1, RM=4, RN=4, TA=ta, TB=tb, C_F32=c_f32, PREFETCH=0)))
                specs.append((f"{ctag}_coop_sm_{mt}", H_COOP_SM, 'vulkan1.2',
                              dict(SG_M=2, SG_N=2, RM=1, RN=2, BK=32, PAD=8, TA=ta, TB=tb, C_F32=c_f32)))

    # FP32->FP32 8x8x8 cooperative matrix:
    # - Direct swizzled + register-prefetched 64x32 (4x2x4sg for M5)
    # - Shared-memory 32x32 fallback when M % 64 != 0
    for ta in (0, 1):
        for tb in (0, 1):
            mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
            specs.append((f"s_coop_dir_4x2_4sg_{mt}", S_COOP_DIR, 'vulkan1.2',
                          dict(SG_M=2, SG_N=2, RM=4, RN=2, TA=ta, TB=tb)))
            specs.append((f"s_coop_sm_{mt}", S_COOP_SM, 'vulkan1.2',
                          dict(SG_M=2, SG_N=1, RM=2, RN=4, BK=16, PAD=4, TA=ta, TB=tb)))

    # Portable Vulkan 1.1 shared-memory 64x64 SGEMM (16x16 threads, BK=16)
    for ta in (0, 1):
        for tb in (0, 1):
            mt = f"{'t' if ta else 'n'}{'t' if tb else 'n'}"
            specs.append((f"s_port_sm_{mt}", S_PORT_SM, 'vulkan1.1', dict(TA=ta, TB=tb)))

    lines = [
        "// Generated by tools/gemm_shaders.py. Do not edit by hand.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace aurora::gemm_spv {",
        "struct Shader { const uint32_t* words; size_t bytes; };",
    ]
    for name, src, env, defs in specs:
        words = compile_glsl(glslc, src, env, defs)
        lines.append(f"static constexpr uint32_t k_{name}[] = {{{words}}};")
        lines.append(f"static constexpr Shader {name} = {{k_{name}, sizeof(k_{name})}};")
    lines.append("} // namespace aurora::gemm_spv")
    lines.append("")

    content = '\n'.join(lines)
    if not out_path.exists() or out_path.read_text() != content:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content)

if __name__ == '__main__':
    main()
