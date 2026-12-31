#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate Vulkan compute shaders for Aurora Lily quantized NAX and sorted MoE kernels.

Generates `quant_nax_shaders.hpp` (`namespace aurora::quant_nax_spv`):
  - affine_quant_{q4,q8}_{f32,f16,bf16}
  - affine_dequant_{q4,q8}_{f32,f16,bf16}
  - skinny_cmat_{q4,q8}_{bf16,f16}
  - affine_linear_port_{q4,q8}_{f32,f16,bf16}
  - quant_i8_sym_{f32,f16,bf16}
  - linear_i8_nax_{f32,f16,bf16}
  - linear_i8_port_{f32,f16,bf16}
  - moe_classify_buckets
  - moe_sorted_small_{f32,f16,bf16}
  - moe_sorted_wide_{f32,f16,bf16}
  - moe_sorted_wide_nax_{f16,bf16}
  - moe_affine_small_{q4,q8}_{f32,f16,bf16}
  - moe_affine_wide_{q4,q8}_{f32,f16,bf16}
  - moe_affine_wide_nax_{q4,q8}_{f16,bf16}
"""
import concurrent.futures
import os
import struct
import subprocess
import sys
from pathlib import Path


# Common dtype storage/conversion macros.
# Portable shaders use uint16_t storage for BF16 so zero GL_EXT_bfloat16 is required.
# NAX cooperative-matrix shaders enable GL_EXT_bfloat16 when BF=1.
DTYPE_DEFS = r"""
#if DT == 0
#define T_STORE float
#define T_READ(x) (x)
#define T_WRITE(x) (x)
#elif DT == 1
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#define T_STORE float16_t
#define T_READ(x) float(x)
#define T_WRITE(x) float16_t(x)
#elif DT == 2
#extension GL_EXT_shader_16bit_storage : require
#define T_STORE uint16_t
#define T_READ(x) uintBitsToFloat(uint(x) << 16u)
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#define T_WRITE(x) uint16_t(f32_to_bf16_bits(x))
#endif
"""

INT8_RULE = r"""
#define I8A_MIN_AMAX  uintBitsToFloat(0x0d800000u) // 2^-100 exact binary power
#define I8A_QNAN_BITS 0x7fc00000u

bool i8a_not_finite(float x) {
    return (floatBitsToUint(x) & 0x7f800000u) == 0x7f800000u;
}

float i8a_div(float a, float b) {
    precise float r = a / b;
    return r;
}

void i8a_block(float amax, out float scale, out float inv) {
    bool coded = (amax > I8A_MIN_AMAX) && !i8a_not_finite(amax);
    scale = coded ? i8a_div(amax, 127.0) : 0.0;
    inv = coded ? i8a_div(127.0, amax) : 0.0;
}

int i8a_code(float x, float inv) {
    return int(roundEven(clamp(x * inv, -127.0, 127.0)));
}
"""


# ---------------------------------------------------------------------------
# 1. Affine unsigned quantization (Q4 / Q8, groupSize 32 / 64, LSB-first u32)
# ---------------------------------------------------------------------------
AFFINE_QUANT = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Src { T_STORE src[]; };
layout(binding=1) writeonly buffer Packed { uint packedWords[]; };
layout(binding=2) writeonly buffer Scales { float scales[]; };
layout(binding=3) writeonly buffer Biases { float biases[]; };
layout(push_constant) uniform Params {
    uint rows, cols, groupSize;
    uint src0, p0, s0, b0;
};

#define CPW (32u / BITS)
shared float sh_min[64];
shared float sh_max[64];
shared float sh_vals[64];
shared uint sh_nonfinite[64];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint nGroups = cols / groupSize;
    uint totalGroups = rows * nGroups;
    uint gIdx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (gIdx >= totalGroups) return;

    uint row = gIdx / nGroups;
    uint grp = gIdx - row * nGroups;
    uint colBase = grp * groupSize;
    uint srcBase = src0 + row * cols + colBase;

    float v = 0.0;
    bool isActive = tid < groupSize;
    bool nonfinite = false;
    if (isActive) {
        v = T_READ(src[srcBase + tid]);
        nonfinite = (floatBitsToUint(v) & 0x7f800000u) == 0x7f800000u;
    }
    sh_vals[tid] = nonfinite ? 0.0 : v;
    sh_min[tid] = (isActive && !nonfinite) ? v : 3.40282346e38;
    sh_max[tid] = (isActive && !nonfinite) ? v : -3.40282346e38;
    sh_nonfinite[tid] = nonfinite ? 1u : 0u;
    barrier();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sh_min[tid] = min(sh_min[tid], sh_min[tid + stride]);
            sh_max[tid] = max(sh_max[tid], sh_max[tid + stride]);
            sh_nonfinite[tid] |= sh_nonfinite[tid + stride];
        }
        barrier();
    }

    bool has_nonfinite = sh_nonfinite[0] != 0u;
    float vmin = sh_min[0];
    float vmax = sh_max[0];
    float span = vmax - vmin;
    float qmax = float((1u << BITS) - 1u);
    bool finite_span = (floatBitsToUint(span) & 0x7f800000u) != 0x7f800000u;
    bool finite_min = (floatBitsToUint(vmin) & 0x7f800000u) != 0x7f800000u;
    bool ok = !has_nonfinite && finite_span && finite_min;
    float sc = (ok && span > 0.0) ? (span / qmax) : 0.0;
    float bi = ok ? vmin : 0.0;
    float inv = (sc > 0.0) ? (qmax / span) : 0.0;

    if (tid == 0u) {
        scales[s0 + gIdx] = sc;
        biases[b0 + gIdx] = bi;
    }

    uint wordsPerGroup = groupSize / CPW;
    uint wordBase = p0 + row * (cols / CPW) + grp * wordsPerGroup;
    uint mask = (1u << BITS) - 1u;
    for (uint w = tid; w < wordsPerGroup; w += 64u) {
        uint word = 0u;
        for (uint i = 0u; i < CPW; ++i) {
            float x = sh_vals[w * CPW + i];
            uint q = (sc > 0.0) ? uint(roundEven(clamp((x - bi) * inv, 0.0, qmax))) : 0u;
            word |= (q & mask) << (i * BITS);
        }
        packedWords[wordBase + w] = word;
    }
}
"""


AFFINE_DEQUANT = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Packed { uint packedWords[]; };
layout(binding=1) readonly buffer Scales { float scales[]; };
layout(binding=2) readonly buffer Biases { float biases[]; };
layout(binding=3) writeonly buffer Dst { T_STORE dst[]; };
layout(push_constant) uniform Params {
    uint rows, cols, groupSize;
    uint p0, s0, b0, dst0;
};

#define CPW (32u / BITS)

void main() {
    uint total = rows * cols;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint maxWg = (total >> 7u) + (((total & 127u) != 0u) ? 1u : 0u);
    if (wg >= maxWg) return;
    uint idx = wg * 128u + gl_LocalInvocationIndex;
    if (idx >= total) return;

    uint row = idx / cols;
    uint col = idx - row * cols;
    uint nGroups = cols / groupSize;
    uint grp = col / groupSize;
    uint wordsPerRow = cols / CPW;
    uint word = packedWords[p0 + row * wordsPerRow + col / CPW];
    uint shift = (col % CPW) * BITS;
    uint mask = (1u << BITS) - 1u;
    uint q = (word >> shift) & mask;
    float sc = scales[s0 + row * nGroups + grp];
    float bi = biases[b0 + row * nGroups + grp];
    dst[dst0 + idx] = T_WRITE(fma(float(q), sc, bi));
}
"""


# ---------------------------------------------------------------------------
# 2. Small-M NAX cooperative-matrix direct quantized GEMM (`skinny_cmat`)
#    Zero global dequant slab! Every unsigned Q4/Q8 code 0..255 is exact in
#    both bfloat16_t and float16_t. Subgroups split K across quant groups,
#    accumulate raw dot(x, q) into FP32 coopmat per group, and fold scale/bias
#    once per group. Driver-independent shared-memory staging layout.
# ---------------------------------------------------------------------------
SKINNY_CMAT = r"""#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_16bit_storage : require
#if BF
#extension GL_EXT_bfloat16 : require
#define T_MAT bfloat16_t
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define T_MAT float16_t
#endif
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer XBuf { T_MAT x[]; };
layout(binding=1) readonly buffer WPacked { uint wPacked[]; };
layout(binding=2) readonly buffer WScales { float wScales[]; };
layout(binding=3) readonly buffer WBiases { float wBiases[]; };
layout(binding=4) readonly buffer OutBias { T_MAT outBias[]; };
layout(binding=5) writeonly buffer YBuf { T_MAT y[]; };
layout(push_constant) uniform Params {
    uint m, n, k, groupSize, hasBias;
    uint x0, w0, ws0, wb0, ob0, y0;
};

#define CPW (32u / BITS)
#define MASK ((1u << BITS) - 1u)
#define MatA coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

shared T_MAT sm_a[4][256];
shared T_MAT sm_b[4][256];
shared float sm_c[4][256];
shared float sm_acc[4][256];
shared float sm_sx[4][16];

void main() {
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint sgSize = gl_SubgroupSize;
    uint numSg = gl_NumSubgroups;
    uint tid = gl_LocalInvocationIndex;
    uint nThreads = gl_WorkGroupSize.x;

    uint nGroups = k / groupSize;
    uint wordsPerRow = k / CPW;
    uint kSteps = groupSize >> 4u;

    for (uint col0 = gl_WorkGroupID.x * 16u; col0 < n; col0 += gl_NumWorkGroups.x * 16u) {
        if (sg < 4u) {
            for (uint i = lane; i < 256u; i += sgSize) {
                sm_acc[sg][i] = 0.0;
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);

            for (uint g = sg; g < nGroups; g += numSg) {
                uint kBase = g * groupSize;
                for (uint r = lane; r < 16u; r += sgSize) {
                    float sx = 0.0;
                    if (r < m) {
                        uint xb = x0 + r * k + kBase;
                        for (uint kk = 0u; kk < groupSize; ++kk) {
                            sx += float(x[xb + kk]);
                        }
                    }
                    sm_sx[sg][r] = sx;
                }

                MatC blk = MatC(0.0);
                for (uint ks = 0u; ks < kSteps; ++ks) {
                    uint kSub = kBase + ks * 16u;
                    for (uint i = lane; i < 256u; i += sgSize) {
                        uint r = i >> 4u;
                        uint kk = i & 15u;
                        sm_a[sg][i] = (r < m) ? x[x0 + r * k + kSub + kk] : T_MAT(0.0);

                        uint c = i & 15u;
                        uint kw = i >> 4u;
                        uint col = col0 + c;
                        float qf = 0.0;
                        if (col < n) {
                            uint kg = kSub + kw;
                            uint word = wPacked[w0 + col * wordsPerRow + kg / CPW];
                            uint q = (word >> ((kg % CPW) * BITS)) & MASK;
                            qf = float(q);
                        }
                        // Store B column-major in logical layout (row=kw, col=c) at [kw*16+c].
                        sm_b[sg][kw * 16u + c] = T_MAT(qf);
                    }
                    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                                   gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                    MatA ma;
                    MatB mb;
                    coopMatLoad(ma, sm_a[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(mb, sm_b[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                    blk = coopMatMulAdd(ma, mb, blk);
                    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                                   gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                }

                coopMatStore(blk, sm_c[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                               gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                for (uint i = lane; i < 256u; i += sgSize) {
                    uint r = i >> 4u;
                    uint c = i & 15u;
                    uint col = col0 + c;
                    if (r < m && col < n) {
                        uint sIdx = col * nGroups + g;
                        float sc = wScales[ws0 + sIdx];
                        float bi = wBiases[wb0 + sIdx];
                        sm_acc[sg][i] = fma(sc, sm_c[sg][i], fma(bi, sm_sx[sg][r], sm_acc[sg][i]));
                    }
                }
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                               gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            }
        }
        barrier();

        uint totalOut = m * 16u;
        for (uint i = tid; i < totalOut; i += nThreads) {
            uint r = i >> 4u;
            uint c = i & 15u;
            uint col = col0 + c;
            if (col < n) {
                float sum = 0.0;
                if (numSg == 4u) {
                    float s01 = sm_acc[0][i] + sm_acc[1][i];
                    float s23 = sm_acc[2][i] + sm_acc[3][i];
                    sum = s01 + s23;
                } else {
                    for (uint s = 0u; s < numSg && s < 4u; ++s) sum += sm_acc[s][i];
                }
                if (hasBias != 0u) sum += float(outBias[ob0 + col]);
                y[y0 + r * n + col] = T_MAT(sum);
            }
        }
        if (col0 + gl_NumWorkGroups.x * 16u < n) barrier();
    }
}
"""


# ---------------------------------------------------------------------------
# 3. Portable affine linear fallback (Vulkan 1.1, zero coopmat / subgroups)
#    4 logical warps of 32 threads per WG; each warp owns 1 output column and
#    reuses each packed weight word + scale/bias across up to 8 rows of X.
# ---------------------------------------------------------------------------
AFFINE_LINEAR_PORT = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer XBuf { T_STORE x[]; };
layout(binding=1) readonly buffer WPacked { uint wPacked[]; };
layout(binding=2) readonly buffer WScales { float wScales[]; };
layout(binding=3) readonly buffer WBiases { float wBiases[]; };
layout(binding=4) readonly buffer OutBias { T_STORE outBias[]; };
layout(binding=5) writeonly buffer YBuf { T_STORE y[]; };
layout(push_constant) uniform Params {
    uint m, n, k, groupSize, hasBias;
    uint x0, w0, ws0, wb0, ob0, y0;
};

#define CPW (32u / BITS)
#define MASK ((1u << BITS) - 1u)
shared float sm_red[4][32];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint w = tid >> 5u;
    uint l = tid & 31u;
    uint col = gl_WorkGroupID.x * 4u + w;
    uint m0 = gl_WorkGroupID.y * 8u;
    uint tileM = (m0 < m) ? min(8u, m - m0) : 0u;

    uint nGroups = k / groupSize;
    uint wordsPerRow = k / CPW;
    bool validCol = (col < n) && (tileM > 0u);

    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0;

    if (validCol) {
        uint wBase = w0 + col * wordsPerRow;
        uint sBase = col * nGroups;
        for (uint wi = l; wi < wordsPerRow; wi += 32u) {
            uint word = wPacked[wBase + wi];
            uint kBase = wi * CPW;
            uint grp = kBase / groupSize;
            float sc = wScales[ws0 + sBase + grp];
            float bi = wBiases[wb0 + sBase + grp];
            float wv[CPW];
            for (uint i = 0u; i < CPW; ++i) {
                uint q = (word >> (i * BITS)) & MASK;
                wv[i] = fma(float(q), sc, bi);
            }
            for (uint r = 0u; r < tileM; ++r) {
                uint xb = x0 + (m0 + r) * k + kBase;
                float s = 0.0;
                for (uint i = 0u; i < CPW; ++i) {
                    s = fma(wv[i], T_READ(x[xb + i]), s);
                }
                acc[r] += s;
            }
        }
    }

    float bias = (validCol && hasBias != 0u) ? T_READ(outBias[ob0 + col]) : 0.0;
    for (uint r = 0u; r < 8u; ++r) {
        sm_red[w][l] = acc[r];
        barrier();
        if (l < 16u) sm_red[w][l] += sm_red[w][l + 16u];
        barrier();
        if (l < 8u) sm_red[w][l] += sm_red[w][l + 8u];
        barrier();
        if (l < 4u) sm_red[w][l] += sm_red[w][l + 4u];
        barrier();
        if (l < 2u) sm_red[w][l] += sm_red[w][l + 2u];
        barrier();
        if (l == 0u && validCol && r < tileM) {
            y[y0 + (m0 + r) * n + col] = T_WRITE(sm_red[w][0] + sm_red[w][1] + bias);
        }
        barrier();
    }
}
"""


# ---------------------------------------------------------------------------
# 4. Dynamic per-group symmetric INT8 quantization (Vulkan 1.1, packed u32)
# ---------------------------------------------------------------------------
QUANT_I8_SYM = r"""#version 450
""" + DTYPE_DEFS + INT8_RULE + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Src { T_STORE src[]; };
layout(binding=1) writeonly buffer DstI8 { uint dstWords[]; };
layout(binding=2) writeonly buffer Scales { float scales[]; };
layout(push_constant) uniform Params {
    uint rows, cols, groupSize;
    uint src0, d0, s0;
};

shared float sh_vals[64];
shared float sh_amax[64];
shared uint sh_fault[64];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint nGroups = cols / groupSize;
    uint totalGroups = rows * nGroups;
    uint gIdx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (gIdx >= totalGroups) return;

    uint row = gIdx / nGroups;
    uint grp = gIdx - row * nGroups;
    uint colBase = grp * groupSize;
    uint srcBase = src0 + row * cols + colBase;

    float v = 0.0;
    bool fault = false;
    if (tid < groupSize) {
        v = T_READ(src[srcBase + tid]);
        fault = i8a_not_finite(v);
        if (fault) v = 0.0;
    }
    sh_vals[tid] = v;
    sh_amax[tid] = abs(v);
    sh_fault[tid] = fault ? 1u : 0u;
    barrier();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sh_amax[tid] = max(sh_amax[tid], sh_amax[tid + stride]);
            sh_fault[tid] |= sh_fault[tid + stride];
        }
        barrier();
    }

    bool anyFault = sh_fault[0] != 0u;
    float sc = 0.0, inv = 0.0;
    if (!anyFault) i8a_block(sh_amax[0], sc, inv);

    if (tid == 0u) {
        scales[s0 + gIdx] = anyFault ? uintBitsToFloat(I8A_QNAN_BITS) : sc;
    }

    uint wordsPerGroup = groupSize >> 2u;
    uint wordBase = d0 + row * (cols >> 2u) + grp * wordsPerGroup;
    for (uint w = tid; w < wordsPerGroup; w += 64u) {
        uint word = 0u;
        if (!anyFault) {
            for (uint i = 0u; i < 4u; ++i) {
                int q = i8a_code(sh_vals[w * 4u + i], inv);
                word |= (uint(q) & 0xffu) << (i * 8u);
            }
        }
        dstWords[wordBase + w] = word;
    }
}
"""


# ---------------------------------------------------------------------------
# 5. INT8-activation NAX 16x16x16 SINT8 x SINT8 -> SINT32 GEMM (`iGeMM16x16x16`)
#    Zero global scratch: dynamically quantizes each activation group into
#    shared memory on the fly, runs hardware SINT8 coopMatMulAdd, and folds
#    per-group FP32 activation * weight scales vendor-independently.
# ---------------------------------------------------------------------------
LINEAR_I8_NAX = r"""#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
#pragma use_vulkan_memory_model
""" + DTYPE_DEFS + INT8_RULE + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer XBuf { T_STORE x[]; };
layout(binding=1) readonly buffer WI8 { int8_t wI8[]; };
layout(binding=2) readonly buffer WScales { float wScales[]; };
layout(binding=3) readonly buffer OutBias { T_STORE outBias[]; };
layout(binding=4) writeonly buffer YBuf { T_STORE y[]; };
layout(push_constant) uniform Params {
    uint m, n, k, groupSize, hasBias;
    uint x0, w0, ws0, ob0, y0;
};

#define MatA_i8  coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB_i8  coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC_i32 coopmat<int,    gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

#define BM 32u
#define BN 64u

shared int8_t sm_a[BM * 64u];
shared int8_t sm_b[BN * 64u];
shared float  sm_sx[BM];
shared float  sm_sw[BN];
shared int    sm_c[4][256];
shared float  sm_acc[BM * BN];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint nThreads = gl_WorkGroupSize.x;
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint sgSize = gl_SubgroupSize;

    uint m0 = gl_WorkGroupID.y * BM;
    uint n0 = gl_WorkGroupID.x * BN;
    if (m0 >= m || n0 >= n) return;

    uint nGroups = k / groupSize;
    uint kSteps = groupSize >> 4u;
    uint sgM = (sg >> 1u) * 16u;
    uint sgN = (sg & 1u) * 32u;

    for (uint i = tid; i < BM * BN; i += nThreads) sm_acc[i] = 0.0;
    barrier();

    for (uint g = 0u; g < nGroups; ++g) {
        uint kBase = g * groupSize;

        // Cooperatively quantize up to BM activation rows for group g.
        for (uint r = tid; r < BM; r += nThreads) {
            uint row = m0 + r;
            float amax = 0.0;
            bool fault = false;
            if (row < m) {
                uint xb = x0 + row * k + kBase;
                for (uint kk = 0u; kk < groupSize; ++kk) {
                    float v = T_READ(x[xb + kk]);
                    if (i8a_not_finite(v)) { fault = true; }
                    else { amax = max(amax, abs(v)); }
                }
            }
            float sc = 0.0, inv = 0.0;
            if (!fault) i8a_block(amax, sc, inv);
            sm_sx[r] = fault ? uintBitsToFloat(I8A_QNAN_BITS) : sc;
            for (uint kk = 0u; kk < groupSize; ++kk) {
                int q = 0;
                if (row < m && !fault) {
                    float v = T_READ(x[x0 + row * k + kBase + kk]);
                    q = i8a_code(v, inv);
                }
                sm_a[r * 64u + kk] = int8_t(q);
            }
        }

        // Load quantized weights W[n0..n0+BN, kBase..kBase+groupSize] and scales.
        for (uint c = tid; c < BN; c += nThreads) {
            uint col = n0 + c;
            sm_sw[c] = (col < n) ? wScales[ws0 + col * nGroups + g] : 0.0;
        }
        uint wElems = BN * groupSize;
        for (uint i = tid; i < wElems; i += nThreads) {
            uint c = i / groupSize;
            uint kk = i - c * groupSize;
            uint col = n0 + c;
            sm_b[c * 64u + kk] = (col < n) ? wI8[(w0 << 2u) + col * k + kBase + kk] : int8_t(0);
        }
        barrier();

        if (sg < 4u) {
            MatC_i32 iacc0 = MatC_i32(0);
            MatC_i32 iacc1 = MatC_i32(0);
            for (uint ks = 0u; ks < kSteps; ++ks) {
                uint kOff = ks * 16u;
                MatA_i8 ma;
                MatB_i8 mb0, mb1;
                coopMatLoad(ma, sm_a, sgM * 64u + kOff, 64u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(mb0, sm_b, sgN * 64u + kOff, 64u, gl_CooperativeMatrixLayoutColumnMajor);
                coopMatLoad(mb1, sm_b, (sgN + 16u) * 64u + kOff, 64u, gl_CooperativeMatrixLayoutColumnMajor);
                iacc0 = coopMatMulAdd(ma, mb0, iacc0);
                iacc1 = coopMatMulAdd(ma, mb1, iacc1);
            }
            for (uint t = 0u; t < 2u; ++t) {
                uint cBase = sgN + t * 16u;
                if (t == 0u) coopMatStore(iacc0, sm_c[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                else         coopMatStore(iacc1, sm_c[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                               gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
                for (uint i = lane; i < 256u; i += sgSize) {
                    uint lr = i >> 4u;
                    uint lc = i & 15u;
                    uint gr = sgM + lr;
                    uint gc = cBase + lc;
                    if (m0 + gr < m && n0 + gc < n) {
                        float sx = sm_sx[gr];
                        float sw = sm_sw[gc];
                        float term = i8a_not_finite(sx)
                            ? uintBitsToFloat(I8A_QNAN_BITS)
                            : float(sm_c[sg][i]) * (sx * sw);
                        sm_acc[gr * BN + gc] += term;
                    }
                }
                controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                               gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            }
        }
        barrier();
    }

    for (uint i = tid; i < BM * BN; i += nThreads) {
        uint gr = i / BN;
        uint gc = i - gr * BN;
        uint row = m0 + gr;
        uint col = n0 + gc;
        if (row < m && col < n) {
            float v = sm_acc[i];
            if (hasBias != 0u) v += T_READ(outBias[ob0 + col]);
            y[y0 + row * n + col] = T_WRITE(v);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 6. INT8-activation portable fallback (Vulkan 1.1, zero coopmat / 8-bit)
# ---------------------------------------------------------------------------
LINEAR_I8_PORT = r"""#version 450
""" + DTYPE_DEFS + INT8_RULE + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer XBuf { T_STORE x[]; };
layout(binding=1) readonly buffer WI8Words { uint wWords[]; };
layout(binding=2) readonly buffer WScales { float wScales[]; };
layout(binding=3) readonly buffer OutBias { T_STORE outBias[]; };
layout(binding=4) writeonly buffer YBuf { T_STORE y[]; };
layout(push_constant) uniform Params {
    uint m, n, k, groupSize, hasBias;
    uint x0, w0, ws0, ob0, y0;
};

shared float sm_red[4][32];
shared float sm_sx[8];
shared int   sm_xq[8][64];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint w = tid >> 5u;
    uint l = tid & 31u;
    uint m0 = gl_WorkGroupID.y * 8u;
    uint tileM = (m0 < m) ? min(8u, m - m0) : 0u;
    uint col = gl_WorkGroupID.x * 4u + w;
    bool validCol = (col < n) && (tileM > 0u);

    uint nGroups = k / groupSize;
    uint wordsPerRow = k >> 2u;
    uint wordsPerGroup = groupSize >> 2u;

    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0;

    for (uint g = 0u; g < nGroups; ++g) {
        uint kBase = g * groupSize;
        // Dynamically quantize the tile's activation rows for group g.
        if (tid < tileM) {
            uint row = m0 + tid;
            float amax = 0.0;
            bool fault = false;
            uint xb = x0 + row * k + kBase;
            for (uint kk = 0u; kk < groupSize; ++kk) {
                float v = T_READ(x[xb + kk]);
                if (i8a_not_finite(v)) fault = true;
                else amax = max(amax, abs(v));
            }
            float sc = 0.0, inv = 0.0;
            if (!fault) i8a_block(amax, sc, inv);
            sm_sx[tid] = fault ? uintBitsToFloat(I8A_QNAN_BITS) : sc;
            for (uint kk = 0u; kk < groupSize; ++kk) {
                int q = fault ? 0 : i8a_code(T_READ(x[xb + kk]), inv);
                sm_xq[tid][kk] = q;
            }
        }
        barrier();

        if (validCol) {
            uint wBase = w0 + col * wordsPerRow + g * wordsPerGroup;
            float sw = wScales[ws0 + col * nGroups + g];
            int dotAcc[8];
            for (uint r = 0u; r < 8u; ++r) dotAcc[r] = 0;

            for (uint wi = l; wi < wordsPerGroup; wi += 32u) {
                int word = int(wWords[wBase + wi]);
                int w0b = bitfieldExtract(word, 0, 8);
                int w1b = bitfieldExtract(word, 8, 8);
                int w2b = bitfieldExtract(word, 16, 8);
                int w3b = bitfieldExtract(word, 24, 8);
                uint kb = wi * 4u;
                for (uint r = 0u; r < tileM; ++r) {
                    dotAcc[r] += sm_xq[r][kb + 0u] * w0b
                               + sm_xq[r][kb + 1u] * w1b
                               + sm_xq[r][kb + 2u] * w2b
                               + sm_xq[r][kb + 3u] * w3b;
                }
            }
            for (uint r = 0u; r < tileM; ++r) {
                float sx = sm_sx[r];
                acc[r] += i8a_not_finite(sx)
                    ? uintBitsToFloat(I8A_QNAN_BITS)
                    : float(dotAcc[r]) * (sx * sw);
            }
        }
        barrier();
    }

    float bias = (validCol && hasBias != 0u) ? T_READ(outBias[ob0 + col]) : 0.0;
    for (uint r = 0u; r < 8u; ++r) {
        sm_red[w][l] = acc[r];
        barrier();
        if (l < 16u) sm_red[w][l] += sm_red[w][l + 16u];
        barrier();
        if (l < 8u) sm_red[w][l] += sm_red[w][l + 8u];
        barrier();
        if (l < 4u) sm_red[w][l] += sm_red[w][l + 4u];
        barrier();
        if (l < 2u) sm_red[w][l] += sm_red[w][l + 2u];
        barrier();
        if (l == 0u && validCol && r < tileM) {
            y[y0 + (m0 + r) * n + col] = T_WRITE(sm_red[w][0] + sm_red[w][1] + bias);
        }
        barrier();
    }
}
"""


# ---------------------------------------------------------------------------
# 7. Two-bucket GPU classifier for sorted grouped MoE (zero host sync!)
#    Layout of bucket buffer `meta` (uvec4[]):
#      meta[0]        = uvec4(nSmall, nWide, valid, 0)
#      meta[1..3]     = reserved for 64-byte header alignment
#      meta[4..259]   = smallList[i] = uvec4(m0, expert, m_end, 0)
#      meta[260..515] = wideList[i]  = uvec4(m0, expert, m_end, 0)
# ---------------------------------------------------------------------------
MOE_CLASSIFY = r"""#version 450
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Offsets { int offsets[]; };
layout(binding=1) writeonly buffer Meta { uvec4 meta[]; };
layout(push_constant) uniform Params {
    uint numExperts, smallThreshold, maxTokens;
    uint o0, m0;
};

shared uint sh_small[256];
shared uint sh_wide[256];
shared uint sh_begin[256];
shared uint sh_end[256];
shared uint sh_valid;

void main() {
    uint tid = gl_LocalInvocationIndex;
    if (tid == 0u) sh_valid = (offsets[o0] == 0) ? 1u : 0u;
    barrier();

    uint isS = 0u, isW = 0u, b = 0u, e = 0u;
    if (tid < numExperts && sh_valid != 0u) {
        int bi = offsets[o0 + tid];
        int ei = offsets[o0 + tid + 1u];
        if (bi < 0 || ei < bi || uint(ei) > maxTokens) {
            atomicAnd(sh_valid, 0u);
        } else {
            b = uint(bi);
            e = uint(ei);
            uint cnt = e - b;
            if (cnt > 0u) {
                if (cnt <= smallThreshold) isS = 1u;
                else isW = 1u;
            }
        }
    }
    sh_begin[tid] = b;
    sh_end[tid] = e;
    sh_small[tid] = isS;
    sh_wide[tid] = isW;
    barrier();

    // Deterministic inclusive scan in shared memory (256 threads).
    for (uint step = 1u; step < 256u; step <<= 1u) {
        uint addS = (tid >= step) ? sh_small[tid - step] : 0u;
        uint addW = (tid >= step) ? sh_wide[tid - step] : 0u;
        barrier();
        sh_small[tid] += addS;
        sh_wide[tid] += addW;
        barrier();
    }

    uint valid = sh_valid;
    if (valid != 0u && tid < numExperts) {
        if (isS != 0u) {
            uint dst = sh_small[tid] - 1u;
            meta[m0 + 4u + dst] = uvec4(sh_begin[tid], tid, sh_end[tid], 0u);
        }
        if (isW != 0u) {
            uint dst = sh_wide[tid] - 1u;
            meta[m0 + 260u + dst] = uvec4(sh_begin[tid], tid, sh_end[tid], 0u);
        }
    }
    if (tid == 0u) {
        uint nS = (valid != 0u) ? sh_small[255] : 0u;
        uint nW = (valid != 0u) ? sh_wide[255] : 0u;
        meta[m0 + 0u] = uvec4(nS, nW, valid, 0u);
    }
}
"""


# ---------------------------------------------------------------------------
# 8. Dense sorted MoE — small-M bucket (portable, weight reuse across rows)
# ---------------------------------------------------------------------------
MOE_SORTED_SMALL = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { T_STORE a[]; };
layout(binding=1) readonly buffer B { T_STORE b[]; };
layout(binding=2) buffer C { T_STORE c[]; };
layout(binding=3) readonly buffer Meta { uvec4 meta[]; };
layout(push_constant) uniform Params {
    uint k, n;
    float alpha, beta;
    uint a0, b0, c0, m0;
};

shared float sm_red[4][32];

void main() {
    uvec4 counts = meta[m0 + 0u];
    uint bucketIdx = gl_WorkGroupID.y;
    if (counts.z == 0u || bucketIdx >= counts.x) return;

    uvec4 tile = meta[m0 + 4u + bucketIdx];
    uint rowStart = tile.x;
    uint expert = tile.y;
    uint rowEnd = tile.z;
    if (rowStart >= rowEnd) return;

    uint tid = gl_LocalInvocationIndex;
    uint w = tid >> 5u;
    uint l = tid & 31u;
    uint col = gl_WorkGroupID.x * 4u + w;
    bool validCol = col < n;
    uint bBase = b0 + (expert * n + col) * k;

    for (uint rBase = rowStart; rBase < rowEnd; rBase += 8u) {
        uint chunk = min(8u, rowEnd - rBase);
        float acc[8];
        for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0;

        if (validCol) {
            for (uint p = l; p < k; p += 32u) {
                float wv = T_READ(b[bBase + p]);
                for (uint r = 0u; r < chunk; ++r) {
                    acc[r] = fma(wv, T_READ(a[a0 + (rBase + r) * k + p]), acc[r]);
                }
            }
        }
        for (uint r = 0u; r < 8u; ++r) {
            sm_red[w][l] = acc[r];
            barrier();
            if (l < 16u) sm_red[w][l] += sm_red[w][l + 16u];
            barrier();
            if (l < 8u) sm_red[w][l] += sm_red[w][l + 8u];
            barrier();
            if (l < 4u) sm_red[w][l] += sm_red[w][l + 4u];
            barrier();
            if (l < 2u) sm_red[w][l] += sm_red[w][l + 2u];
            barrier();
            if (l == 0u && validCol && r < chunk) {
                uint idx = c0 + (rBase + r) * n + col;
                float v = alpha * (sm_red[w][0] + sm_red[w][1]);
                if (beta != 0.0) v += beta * T_READ(c[idx]);
                c[idx] = T_WRITE(v);
            }
            barrier();
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 9. Dense sorted MoE — wide-M bucket (portable 32x32 shared-memory tiled)
# ---------------------------------------------------------------------------
MOE_SORTED_WIDE_PORT = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { T_STORE a[]; };
layout(binding=1) readonly buffer B { T_STORE b[]; };
layout(binding=2) buffer C { T_STORE c[]; };
layout(binding=3) readonly buffer Meta { uvec4 meta[]; };
layout(push_constant) uniform Params {
    uint k, n;
    float alpha, beta;
    uint a0, b0, c0, m0;
};

shared float sm_a[32][20];
shared float sm_b[32][20];

void main() {
    uvec4 counts = meta[m0 + 0u];
    uint bucketIdx = gl_WorkGroupID.y;
    if (counts.z == 0u || bucketIdx >= counts.y) return;

    uvec4 tile = meta[m0 + 260u + bucketIdx];
    uint rowStart = tile.x;
    uint expert = tile.y;
    uint rowEnd = tile.z;
    uint rows = (rowEnd > rowStart) ? (rowEnd - rowStart) : 0u;
    if (rows == 0u) return;

    uint tid = gl_LocalInvocationIndex;
    uint tx = tid & 15u;
    uint ty = tid >> 4u;
    uint col0 = gl_WorkGroupID.x * 32u;
    uint expertB = b0 + expert * n * k;

    for (uint rm = gl_WorkGroupID.z * 32u; rm < rows; rm += gl_NumWorkGroups.z * 32u) {
        vec4 acc = vec4(0.0);
        for (uint p = 0u; p < k; p += 16u) {
            for (uint i = tid; i < 512u; i += 256u) {
                uint r = i >> 4u;
                uint kk = i & 15u;
                uint gr = rm + r;
                uint gk = p + kk;
                sm_a[r][kk] = (gr < rows && gk < k) ? T_READ(a[a0 + (rowStart + gr) * k + gk]) : 0.0;
                uint gc = col0 + r;
                sm_b[r][kk] = (gc < n && gk < k) ? T_READ(b[expertB + gc * k + gk]) : 0.0;
            }
            barrier();
            for (uint kk = 0u; kk < 16u; ++kk) {
                float a0v = sm_a[ty * 2u + 0u][kk];
                float a1v = sm_a[ty * 2u + 1u][kk];
                float b0v = sm_b[tx * 2u + 0u][kk];
                float b1v = sm_b[tx * 2u + 1u][kk];
                acc.x = fma(a0v, b0v, acc.x);
                acc.y = fma(a0v, b1v, acc.y);
                acc.z = fma(a1v, b0v, acc.z);
                acc.w = fma(a1v, b1v, acc.w);
            }
            barrier();
        }
        for (uint dr = 0u; dr < 2u; ++dr) {
            uint gr = rm + ty * 2u + dr;
            if (gr >= rows) continue;
            for (uint dc = 0u; dc < 2u; ++dc) {
                uint gc = col0 + tx * 2u + dc;
                if (gc >= n) continue;
                uint idx = c0 + (rowStart + gr) * n + gc;
                float v = alpha * acc[dr * 2u + dc];
                if (beta != 0.0) v += beta * T_READ(c[idx]);
                c[idx] = T_WRITE(v);
            }
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 10. Dense sorted MoE — wide-M NAX 16x16x16 cooperative matrix (FP16 / BF16)
# ---------------------------------------------------------------------------
MOE_SORTED_WIDE_NAX = r"""#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_16bit_storage : require
#if BF
#extension GL_EXT_bfloat16 : require
#define T_MAT bfloat16_t
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define T_MAT float16_t
#endif
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { T_MAT a[]; };
layout(binding=1) readonly buffer B { T_MAT b[]; };
layout(binding=2) buffer C { T_MAT c[]; };
layout(binding=3) readonly buffer Meta { uvec4 meta[]; };
layout(push_constant) uniform Params {
    uint k, n;
    float alpha, beta;
    uint a0, b0, c0, m0;
};

#define MatA coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

shared T_MAT sm_a[32 * 24];
shared T_MAT sm_b[32 * 24];
shared float sm_c[32 * 32];

void main() {
    uvec4 counts = meta[m0 + 0u];
    uint bucketIdx = gl_WorkGroupID.y;
    if (counts.z == 0u || bucketIdx >= counts.y) return;

    uvec4 tile = meta[m0 + 260u + bucketIdx];
    uint rowStart = tile.x;
    uint expert = tile.y;
    uint rowEnd = tile.z;
    uint rows = (rowEnd > rowStart) ? (rowEnd - rowStart) : 0u;
    if (rows == 0u) return;

    uint tid = gl_LocalInvocationIndex;
    uint nThreads = gl_WorkGroupSize.x;
    uint sg = gl_SubgroupID;
    uint sgM = (sg >> 1u) * 16u;
    uint sgN = (sg & 1u) * 16u;
    uint col0 = gl_WorkGroupID.x * 32u;
    uint expertB = b0 + expert * n * k;

    for (uint rm = gl_WorkGroupID.z * 32u; rm < rows; rm += gl_NumWorkGroups.z * 32u) {
        MatC acc = MatC(0.0);
        for (uint p = 0u; p < k; p += 16u) {
            for (uint i = tid; i < 512u; i += nThreads) {
                uint r = i >> 4u;
                uint kk = i & 15u;
                uint gr = rm + r;
                uint gk = p + kk;
                sm_a[r * 24u + kk] = (gr < rows && gk < k)
                    ? a[a0 + (rowStart + gr) * k + gk] : T_MAT(0.0);
                uint gc = col0 + r;
                sm_b[r * 24u + kk] = (gc < n && gk < k)
                    ? b[expertB + gc * k + gk] : T_MAT(0.0);
            }
            barrier();
            if (sg < 4u) {
                MatA ma;
                MatB mb;
                coopMatLoad(ma, sm_a, sgM * 24u, 24u, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(mb, sm_b, sgN * 24u, 24u, gl_CooperativeMatrixLayoutColumnMajor);
                acc = coopMatMulAdd(ma, mb, acc);
            }
            barrier();
        }
        if (sg < 4u) {
            coopMatStore(acc, sm_c, sgM * 32u + sgN, 32u, gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();
        for (uint i = tid; i < 1024u; i += nThreads) {
            uint r = i >> 5u;
            uint col = i & 31u;
            uint gr = rm + r;
            uint gc = col0 + col;
            if (gr < rows && gc < n) {
                uint idx = c0 + (rowStart + gr) * n + gc;
                float v = alpha * sm_c[i];
                if (beta != 0.0) v += beta * float(c[idx]);
                c[idx] = T_MAT(v);
            }
        }
        barrier();
    }
}
"""


# ---------------------------------------------------------------------------
# 11. Affine quantized grouped MoE — small-M bucket (portable, weight reuse)
# ---------------------------------------------------------------------------
MOE_AFFINE_SMALL = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { T_STORE a[]; };
layout(binding=1) readonly buffer WPacked { uint wPacked[]; };
layout(binding=2) readonly buffer WScales { float wScales[]; };
layout(binding=3) readonly buffer WBiases { float wBiases[]; };
layout(binding=4) writeonly buffer C { T_STORE c[]; };
layout(binding=5) readonly buffer Meta { uvec4 meta[]; };
layout(push_constant) uniform Params {
    uint k, n, groupSize;
    uint a0, w0, ws0, wb0, c0, m0;
};

#define CPW (32u / BITS)
#define MASK ((1u << BITS) - 1u)
shared float sm_red[4][32];

void main() {
    uvec4 counts = meta[m0 + 0u];
    uint bucketIdx = gl_WorkGroupID.y;
    if (counts.z == 0u || bucketIdx >= counts.x) return;

    uvec4 tile = meta[m0 + 4u + bucketIdx];
    uint rowStart = tile.x;
    uint expert = tile.y;
    uint rowEnd = tile.z;
    if (rowStart >= rowEnd) return;

    uint tid = gl_LocalInvocationIndex;
    uint w = tid >> 5u;
    uint l = tid & 31u;
    uint col = gl_WorkGroupID.x * 4u + w;
    bool validCol = col < n;
    uint nGroups = k / groupSize;
    uint wordsPerRow = k / CPW;
    uint wBase = w0 + (expert * n + col) * wordsPerRow;
    uint sBase = (expert * n + col) * nGroups;

    for (uint rBase = rowStart; rBase < rowEnd; rBase += 8u) {
        uint chunk = min(8u, rowEnd - rBase);
        float acc[8];
        for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0;

        if (validCol) {
            for (uint wi = l; wi < wordsPerRow; wi += 32u) {
                uint word = wPacked[wBase + wi];
                uint kBase = wi * CPW;
                uint grp = kBase / groupSize;
                float sc = wScales[ws0 + sBase + grp];
                float bi = wBiases[wb0 + sBase + grp];
                float wv[CPW];
                for (uint i = 0u; i < CPW; ++i) {
                    uint q = (word >> (i * BITS)) & MASK;
                    wv[i] = fma(float(q), sc, bi);
                }
                for (uint r = 0u; r < chunk; ++r) {
                    uint ab = a0 + (rBase + r) * k + kBase;
                    float s = 0.0;
                    for (uint i = 0u; i < CPW; ++i) s = fma(wv[i], T_READ(a[ab + i]), s);
                    acc[r] += s;
                }
            }
        }
        for (uint r = 0u; r < 8u; ++r) {
            sm_red[w][l] = acc[r];
            barrier();
            if (l < 16u) sm_red[w][l] += sm_red[w][l + 16u];
            barrier();
            if (l < 8u) sm_red[w][l] += sm_red[w][l + 8u];
            barrier();
            if (l < 4u) sm_red[w][l] += sm_red[w][l + 4u];
            barrier();
            if (l < 2u) sm_red[w][l] += sm_red[w][l + 2u];
            barrier();
            if (l == 0u && validCol && r < chunk) {
                c[c0 + (rBase + r) * n + col] = T_WRITE(sm_red[w][0] + sm_red[w][1]);
            }
            barrier();
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 12. Affine quantized grouped MoE — wide-M bucket (portable 32x32 tiled)
# ---------------------------------------------------------------------------
MOE_AFFINE_WIDE_PORT = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { T_STORE a[]; };
layout(binding=1) readonly buffer WPacked { uint wPacked[]; };
layout(binding=2) readonly buffer WScales { float wScales[]; };
layout(binding=3) readonly buffer WBiases { float wBiases[]; };
layout(binding=4) writeonly buffer C { T_STORE c[]; };
layout(binding=5) readonly buffer Meta { uvec4 meta[]; };
layout(push_constant) uniform Params {
    uint k, n, groupSize;
    uint a0, w0, ws0, wb0, c0, m0;
};

#define CPW (32u / BITS)
#define MASK ((1u << BITS) - 1u)
shared float sm_a[32][20];
shared float sm_b[32][20];

void main() {
    uvec4 counts = meta[m0 + 0u];
    uint bucketIdx = gl_WorkGroupID.y;
    if (counts.z == 0u || bucketIdx >= counts.y) return;

    uvec4 tile = meta[m0 + 260u + bucketIdx];
    uint rowStart = tile.x;
    uint expert = tile.y;
    uint rowEnd = tile.z;
    uint rows = (rowEnd > rowStart) ? (rowEnd - rowStart) : 0u;
    if (rows == 0u) return;

    uint tid = gl_LocalInvocationIndex;
    uint tx = tid & 15u;
    uint ty = tid >> 4u;
    uint col0 = gl_WorkGroupID.x * 32u;
    uint nGroups = k / groupSize;
    uint wordsPerRow = k / CPW;
    uint expRow = expert * n;

    for (uint rm = gl_WorkGroupID.z * 32u; rm < rows; rm += gl_NumWorkGroups.z * 32u) {
        vec4 acc = vec4(0.0);
        for (uint p = 0u; p < k; p += 16u) {
            uint grp = p / groupSize;
            for (uint i = tid; i < 512u; i += 256u) {
                uint r = i >> 4u;
                uint kk = i & 15u;
                uint gr = rm + r;
                uint gk = p + kk;
                sm_a[r][kk] = (gr < rows) ? T_READ(a[a0 + (rowStart + gr) * k + gk]) : 0.0;
                uint gc = col0 + r;
                float bv = 0.0;
                if (gc < n) {
                    uint wRow = expRow + gc;
                    uint word = wPacked[w0 + wRow * wordsPerRow + gk / CPW];
                    uint q = (word >> ((gk % CPW) * BITS)) & MASK;
                    float sc = wScales[ws0 + wRow * nGroups + grp];
                    float bi = wBiases[wb0 + wRow * nGroups + grp];
                    bv = fma(float(q), sc, bi);
                }
                sm_b[r][kk] = bv;
            }
            barrier();
            for (uint kk = 0u; kk < 16u; ++kk) {
                float a0v = sm_a[ty * 2u + 0u][kk];
                float a1v = sm_a[ty * 2u + 1u][kk];
                float b0v = sm_b[tx * 2u + 0u][kk];
                float b1v = sm_b[tx * 2u + 1u][kk];
                acc.x = fma(a0v, b0v, acc.x);
                acc.y = fma(a0v, b1v, acc.y);
                acc.z = fma(a1v, b0v, acc.z);
                acc.w = fma(a1v, b1v, acc.w);
            }
            barrier();
        }
        for (uint dr = 0u; dr < 2u; ++dr) {
            uint gr = rm + ty * 2u + dr;
            if (gr >= rows) continue;
            for (uint dc = 0u; dc < 2u; ++dc) {
                uint gc = col0 + tx * 2u + dc;
                if (gc >= n) continue;
                c[c0 + (rowStart + gr) * n + gc] = T_WRITE(acc[dr * 2u + dc]);
            }
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 13. Affine quantized grouped MoE — wide-M NAX 16x16x16 (zero dequant slab!)
#     Every unsigned Q4/Q8 code 0..255 is exact in BF16/FP16; accumulates raw
#     dot(a, q) per group into FP32 coopmat and folds scale/bias once per group.
# ---------------------------------------------------------------------------
MOE_AFFINE_WIDE_NAX = r"""#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_16bit_storage : require
#if BF
#extension GL_EXT_bfloat16 : require
#define T_MAT bfloat16_t
#else
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define T_MAT float16_t
#endif
#pragma use_vulkan_memory_model

layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer A { T_MAT a[]; };
layout(binding=1) readonly buffer WPacked { uint wPacked[]; };
layout(binding=2) readonly buffer WScales { float wScales[]; };
layout(binding=3) readonly buffer WBiases { float wBiases[]; };
layout(binding=4) writeonly buffer C { T_MAT c[]; };
layout(binding=5) readonly buffer Meta { uvec4 meta[]; };
layout(push_constant) uniform Params {
    uint k, n, groupSize;
    uint a0, w0, ws0, wb0, c0, m0;
};

#define CPW (32u / BITS)
#define MASK ((1u << BITS) - 1u)
#define MatA coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

shared T_MAT sm_a[32 * 24];
shared T_MAT sm_b[32 * 24];
shared float sm_sx[32];
shared float sm_c[32 * 32];
shared float sm_acc[32 * 32];

void main() {
    uvec4 counts = meta[m0 + 0u];
    uint bucketIdx = gl_WorkGroupID.y;
    if (counts.z == 0u || bucketIdx >= counts.y) return;

    uvec4 tile = meta[m0 + 260u + bucketIdx];
    uint rowStart = tile.x;
    uint expert = tile.y;
    uint rowEnd = tile.z;
    uint rows = (rowEnd > rowStart) ? (rowEnd - rowStart) : 0u;
    if (rows == 0u) return;

    uint tid = gl_LocalInvocationIndex;
    uint nThreads = gl_WorkGroupSize.x;
    uint sg = gl_SubgroupID;
    uint sgM = (sg >> 1u) * 16u;
    uint sgN = (sg & 1u) * 16u;
    uint col0 = gl_WorkGroupID.x * 32u;
    uint nGroups = k / groupSize;
    uint wordsPerRow = k / CPW;
    uint kSteps = groupSize >> 4u;
    uint expRow = expert * n;

    for (uint rm = gl_WorkGroupID.z * 32u; rm < rows; rm += gl_NumWorkGroups.z * 32u) {
        for (uint i = tid; i < 1024u; i += nThreads) sm_acc[i] = 0.0;
        barrier();

        for (uint g = 0u; g < nGroups; ++g) {
            uint kBase = g * groupSize;
            for (uint r = tid; r < 32u; r += nThreads) {
                float sx = 0.0;
                uint gr = rm + r;
                if (gr < rows) {
                    uint ab = a0 + (rowStart + gr) * k + kBase;
                    for (uint kk = 0u; kk < groupSize; ++kk) sx += float(a[ab + kk]);
                }
                sm_sx[r] = sx;
            }
            MatC blk = MatC(0.0);
            for (uint ks = 0u; ks < kSteps; ++ks) {
                uint p = kBase + ks * 16u;
                for (uint i = tid; i < 512u; i += nThreads) {
                    uint r = i >> 4u;
                    uint kk = i & 15u;
                    uint gr = rm + r;
                    uint gk = p + kk;
                    sm_a[r * 24u + kk] = (gr < rows)
                        ? a[a0 + (rowStart + gr) * k + gk] : T_MAT(0.0);
                    uint gc = col0 + r;
                    float qf = 0.0;
                    if (gc < n) {
                        uint wRow = expRow + gc;
                        uint word = wPacked[w0 + wRow * wordsPerRow + gk / CPW];
                        qf = float((word >> ((gk % CPW) * BITS)) & MASK);
                    }
                    sm_b[r * 24u + kk] = T_MAT(qf);
                }
                barrier();
                if (sg < 4u) {
                    MatA ma;
                    MatB mb;
                    coopMatLoad(ma, sm_a, sgM * 24u, 24u, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(mb, sm_b, sgN * 24u, 24u, gl_CooperativeMatrixLayoutColumnMajor);
                    blk = coopMatMulAdd(ma, mb, blk);
                }
                barrier();
            }
            if (sg < 4u) {
                coopMatStore(blk, sm_c, sgM * 32u + sgN, 32u, gl_CooperativeMatrixLayoutRowMajor);
            }
            barrier();
            for (uint i = tid; i < 1024u; i += nThreads) {
                uint r = i >> 5u;
                uint col = i & 31u;
                uint gr = rm + r;
                uint gc = col0 + col;
                if (gr < rows && gc < n) {
                    uint sIdx = (expRow + gc) * nGroups + g;
                    float sc = wScales[ws0 + sIdx];
                    float bi = wBiases[wb0 + sIdx];
                    sm_acc[i] = fma(sc, sm_c[i], fma(bi, sm_sx[r], sm_acc[i]));
                }
            }
            barrier();
        }
        for (uint i = tid; i < 1024u; i += nThreads) {
            uint r = i >> 5u;
            uint col = i & 31u;
            uint gr = rm + r;
            uint gc = col0 + col;
            if (gr < rows && gc < n) {
                c[c0 + (rowStart + gr) * n + gc] = T_MAT(sm_acc[i]);
            }
        }
        barrier();
    }
}
"""


def compile_glsl(glslc: str, source: str, env: str, defines: dict, validate: bool = False) -> bytes:
    cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O', '-o', '-']
    for k, v in defines.items():
        cmd.append(f'-D{k}={v}')
    cmd.append('-')
    res = subprocess.run(cmd, input=source.encode(), stdout=subprocess.PIPE, check=True)
    binary = res.stdout
    if validate:
        subprocess.run(['spirv-val', '--target-env', env, '-'], input=binary, check=True)
    return binary


def workgroup_bytes(binary: bytes) -> int:
    words = struct.unpack(f'<{len(binary)//4}I', binary)
    sizes, constants = {}, {}
    total, pos = 0, 5
    while pos < len(words):
        size, op = divmod(words[pos], 65536)
        args = words[pos + 1:pos + size]
        if op in (21, 22):
            sizes[args[0]] = args[1] // 8
        elif op == 23:
            sizes[args[0]] = sizes[args[1]] * args[2]
        elif op == 43:
            constants[args[1]] = args[2]
        elif op == 28 and args[1] in sizes and args[2] in constants:
            sizes[args[0]] = sizes[args[1]] * constants[args[2]]
        elif op == 32 and args[1] == 4:
            sizes[args[0]] = sizes[args[2]]
        elif op == 59 and args[2] == 4:
            total += sizes[args[0]]
        pos += size
    return total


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
    dtypes = [('f32', 0), ('f16', 1), ('bf16', 2)]

    # 1. Affine quant / dequant
    for bits in (4, 8):
        for dname, dt in dtypes:
            specs.append((f'affine_quant_q{bits}_{dname}', AFFINE_QUANT, 'vulkan1.1',
                          dict(BITS=bits, DT=dt)))
    for bits in (4, 8):
        for dname, dt in dtypes:
            specs.append((f'affine_dequant_q{bits}_{dname}', AFFINE_DEQUANT, 'vulkan1.1',
                          dict(BITS=bits, DT=dt)))

    # 2. Small-M NAX skinny_cmat
    for bits in (4, 8):
        for dname, bf in (('bf16', 1), ('f16', 0)):
            specs.append((f'skinny_cmat_q{bits}_{dname}', SKINNY_CMAT, 'vulkan1.2',
                          dict(BITS=bits, BF=bf)))

    # 3. Portable affine linear fallback
    for bits in (4, 8):
        for dname, dt in dtypes:
            specs.append((f'affine_linear_port_q{bits}_{dname}', AFFINE_LINEAR_PORT, 'vulkan1.1',
                          dict(BITS=bits, DT=dt)))

    # 4. Symmetric INT8 quantizer
    for dname, dt in dtypes:
        specs.append((f'quant_i8_sym_{dname}', QUANT_I8_SYM, 'vulkan1.1', dict(DT=dt)))

    # 5. INT8-activation NAX 16x16x16 + portable fallback
    for dname, dt in dtypes:
        specs.append((f'linear_i8_nax_{dname}', LINEAR_I8_NAX, 'vulkan1.2', dict(DT=dt)))
    for dname, dt in dtypes:
        specs.append((f'linear_i8_port_{dname}', LINEAR_I8_PORT, 'vulkan1.1', dict(DT=dt)))

    # 6. Two-bucket sorted & affine grouped MoE
    specs.append(('moe_classify_buckets', MOE_CLASSIFY, 'vulkan1.1', dict()))
    for dname, dt in dtypes:
        specs.append((f'moe_sorted_small_{dname}', MOE_SORTED_SMALL, 'vulkan1.1', dict(DT=dt)))
    for dname, dt in dtypes:
        specs.append((f'moe_sorted_wide_{dname}', MOE_SORTED_WIDE_PORT, 'vulkan1.1', dict(DT=dt)))
    for dname, bf in (('f16', 0), ('bf16', 1)):
        specs.append((f'moe_sorted_wide_nax_{dname}', MOE_SORTED_WIDE_NAX, 'vulkan1.2', dict(BF=bf)))
    for bits in (4, 8):
        for dname, dt in dtypes:
            specs.append((f'moe_affine_small_q{bits}_{dname}', MOE_AFFINE_SMALL, 'vulkan1.1',
                          dict(BITS=bits, DT=dt)))
    for bits in (4, 8):
        for dname, dt in dtypes:
            specs.append((f'moe_affine_wide_q{bits}_{dname}', MOE_AFFINE_WIDE_PORT, 'vulkan1.1',
                          dict(BITS=bits, DT=dt)))
    for bits in (4, 8):
        for dname, bf in (('f16', 0), ('bf16', 1)):
            specs.append((f'moe_affine_wide_nax_q{bits}_{dname}', MOE_AFFINE_WIDE_NAX, 'vulkan1.2',
                          dict(BITS=bits, BF=bf)))

    workers = min(len(specs), max(1, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        compiled = list(pool.map(
            lambda item: (item[0], compile_glsl(glslc, item[1], item[2], item[3], validate=validate)),
            specs))

    lines = [
        "// Generated by tools/quant_nax_shaders.py. Do not edit by hand.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace aurora::quant_nax_spv {",
        "struct Shader { const uint32_t* words; size_t bytes, shared; };",
    ]
    for name, binary in compiled:
        shared = workgroup_bytes(binary)
        if shared > 32768:
            sys.exit(f"{name} uses {shared} bytes of shared memory (> 32768)")
        words = ', '.join(f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary))
        lines.append(f"static constexpr uint32_t k_{name}[] = {{{words}}};")
        lines.append(f"static constexpr Shader {name} = {{k_{name}, sizeof(k_{name}), {shared}}};")

    # Lookup tables indexed by dt: 0=f32, 1=f16, 2=bf16.
    def emit_table(tname, names):
        lines.append(f"static constexpr Shader {tname}[] = {{{', '.join(names)}}};")

    emit_table('affine_quant_q4', [f'affine_quant_q4_{d}' for d, _ in dtypes])
    emit_table('affine_quant_q8', [f'affine_quant_q8_{d}' for d, _ in dtypes])
    emit_table('affine_dequant_q4', [f'affine_dequant_q4_{d}' for d, _ in dtypes])
    emit_table('affine_dequant_q8', [f'affine_dequant_q8_{d}' for d, _ in dtypes])
    emit_table('affine_linear_port_q4', [f'affine_linear_port_q4_{d}' for d, _ in dtypes])
    emit_table('affine_linear_port_q8', [f'affine_linear_port_q8_{d}' for d, _ in dtypes])
    emit_table('quant_i8_sym', [f'quant_i8_sym_{d}' for d, _ in dtypes])
    emit_table('linear_i8_nax', [f'linear_i8_nax_{d}' for d, _ in dtypes])
    emit_table('linear_i8_port', [f'linear_i8_port_{d}' for d, _ in dtypes])
    emit_table('moe_sorted_small', [f'moe_sorted_small_{d}' for d, _ in dtypes])
    emit_table('moe_sorted_wide', [f'moe_sorted_wide_{d}' for d, _ in dtypes])
    emit_table('moe_affine_small_q4', [f'moe_affine_small_q4_{d}' for d, _ in dtypes])
    emit_table('moe_affine_small_q8', [f'moe_affine_small_q8_{d}' for d, _ in dtypes])
    emit_table('moe_affine_wide_q4', [f'moe_affine_wide_q4_{d}' for d, _ in dtypes])
    emit_table('moe_affine_wide_q8', [f'moe_affine_wide_q8_{d}' for d, _ in dtypes])

    lines.append("} // namespace aurora::quant_nax_spv")
    lines.append("")

    content = '\n'.join(lines)
    if not out_path.exists() or out_path.read_text() != content:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content)


if __name__ == '__main__':
    main()
