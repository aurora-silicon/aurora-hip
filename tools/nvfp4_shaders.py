#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate Vulkan compute shaders for Aurora Lily NVFP4 block-16 quantization,
256-point orthonormal Walsh-Hadamard hardened NVFP4, and NVFP4 linear GEMM.

Generates `nvfp4_shaders.hpp` (`namespace aurora::nvfp4_spv`):
  - nvfp4_quant_{f32,f16,bf16}
  - nvfp4_dequant_{f32,f16,bf16}
  - nvfp4_dequant_vec8_{f32,f16,bf16}
  - nvfp4_add_bias_{f32,f16,bf16}
  - nvfp4_wht_quant_{f32,f16,bf16}
  - nvfp4_wht_dequant_{f32,f16,bf16}
  - linear_nvfp4_nax_{f16,bf16}
  - linear_nvfp4_port_{f32,f16,bf16}

Storage uses 32-bit SSBO words for both `packedWords` (`uint32_t[rows, cols/8]`,
8 E2M1 nibbles packed LSB-first) and `scales` (`uint8_t[rows, cols/16]`, 4
unsigned E4M3FN bytes packed little-endian per uint32) so zero `shaderInt8` /
`GL_EXT_shader_8bit_storage` dependency is required.
"""
import concurrent.futures
import os
import struct
import subprocess
import sys
from pathlib import Path


# Common dtype storage/conversion macros.
# Portable shaders use uint16_t storage for BF16 so zero GL_EXT_bfloat16 is required.
DTYPE_DEFS = r"""
#if DT == 0
#define T_STORE float
#define T_READ(x) (x)
#define T_WRITE(x) (x)
#define T_LOAD(expr, v, nf) { \
    uint _u = floatBitsToUint(expr); \
    (nf) = ((_u & 0x7f800000u) == 0x7f800000u); \
    (v) = (nf) ? 0.0 : uintBitsToFloat(_u); \
}
#elif DT == 1
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#define T_STORE float16_t
#define T_READ(x) float(x)
#define T_WRITE(x) float16_t(x)
#define T_LOAD(expr, v, nf) { \
    float _f = float(expr); \
    (nf) = ((floatBitsToUint(_f) & 0x7f800000u) == 0x7f800000u); \
    (v) = (nf) ? 0.0 : _f; \
}
#elif DT == 2
#extension GL_EXT_shader_16bit_storage : require
#define T_STORE uint16_t
#define T_READ(x) uintBitsToFloat(uint(x) << 16u)
#define T_LOAD(expr, v, nf) { \
    uint _u = uint(expr); \
    (nf) = ((_u & 0x7f80u) == 0x7f80u); \
    (v) = (nf) ? 0.0 : uintBitsToFloat(_u << 16u); \
}
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#define T_WRITE(x) uint16_t(f32_to_bf16_bits(x))
#endif
"""

# Exact bit-level NVFP4 block-16 (E2M1 + unsigned E4M3FN) arithmetic matching
# aurora-lily's `src/kernels/vulkan/nvfp4_common.glsl`.
NVFP4_COMMON = r"""
#define NVFP4_GROUP 16u
#define NVFP4_NAN_SCALE 0x7Fu
#define NVFP4_QNAN_BITS 0x7FC00000u

// E4M3FN scale = clamp(amax / 6.0, 2^-9, 448.0) rounded to nearest-even.
float nvfp4_scale(float amax) {
    float y = clamp(amax * (1.0 / 6.0), 0.001953125, 448.0);
    uint exponent = max(floatBitsToUint(y) >> 23u, 121u) - 3u;
    float quantum = uintBitsToFloat(exponent << 23u);
    float inverse = uintBitsToFloat((254u - exponent) << 23u);
    return roundEven(y * inverse) * quantum;
}

// Convert a rounded E4M3FN scale float in [2^-9, 448.0] to byte [0x01, 0x7E].
uint nvfp4_scale_byte(float scale) {
    uint u = floatBitsToUint(scale);
    if (u < (121u << 23u)) {
        return uint(roundEven(scale * 512.0));
    }
    uint e = (u >> 23u) - 120u;
    uint m = (u >> 20u) & 7u;
    return (e << 3u) | m;
}

// Exact E2M1 code for float `v` at `scale`, round-to-nearest-even at midpoints
// {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} * scale. Canonical +0 for code 0.
uint nvfp4_code(float v, float scale) {
    uint bits = floatBitsToUint(v);
    float mag = abs(v);
    uint code = 0u;
    code += uint(mag >  0.25 * scale);
    code += uint(mag >= 0.75 * scale);
    code += uint(mag >  1.25 * scale);
    code += uint(mag >= 1.75 * scale);
    code += uint(mag >  2.50 * scale);
    code += uint(mag >= 3.50 * scale);
    code += uint(mag >  5.00 * scale);
    return (code != 0u && (bits & 0x80000000u) != 0u) ? (code | 8u) : code;
}

// Decode unsigned E4M3FN scale byte to FP32; 0x7F maps to quiet NaN.
float nvfp4_e4m3_to_f32(uint byte) {
    uint b = byte & 0x7Fu;
    if (b == NVFP4_NAN_SCALE) return uintBitsToFloat(NVFP4_QNAN_BITS);
    uint e = b >> 3u;
    uint m = b & 7u;
    if (e == 0u) return float(m) * 0.001953125; // 2^-9
    return uintBitsToFloat(((e + 120u) << 23u) | (m << 20u));
}

// Branchless exact E2M1 code * scale.
float nvfp4_decode_code(uint c, float scale) {
    uint m = c & 7u;
    uint bits = (m == 0u) ? 0u
        : (m == 1u) ? 0x3F000000u
        : ((((m >> 1u) + 126u) << 23u) | ((m & 1u) << 22u));
    bits |= (c & 8u) << 28u;
    return uintBitsToFloat(bits) * scale;
}
"""


# ---------------------------------------------------------------------------
# 1. Block-16 NVFP4 Quantize (Vulkan 1.1, 64 threads = 4 blocks = 1 scale u32)
#    Each workgroup owns one complete uint32 scale word (4 consecutive blocks).
#    Interior/full words write non-atomically; a partial final word (when
#    totalBlocks % 4 != 0) updates only its valid bytes via atomicAnd/atomicOr.
# ---------------------------------------------------------------------------
NVFP4_QUANT = r"""#version 450
""" + DTYPE_DEFS + NVFP4_COMMON + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Src { T_STORE src[]; };
layout(binding=1) writeonly buffer Packed { uint packedWords[]; };
layout(binding=2) buffer Scales { uint scalesWords[]; };
layout(push_constant) uniform Params {
    uint rows, cols;
    uint src0, p0, sc0;
};

shared float sh_amax[64];
shared uint sh_nf[64];
shared float sh_scale[4];
shared uint sh_scale_byte[4];
shared uint sh_codes[64];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint lb = tid >> 4u;   // local block in [0, 3]
    uint l = tid & 15u;    // element in block in [0, 15]
    uint totalBlocks = rows * (cols >> 4u);
    uint totalWords = (totalBlocks + 3u) >> 2u;
    uint wIdx = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (wIdx >= totalWords) return;

    uint bBase = wIdx << 2u;
    uint b = bBase + lb;
    bool isActive = b < totalBlocks;

    float v = 0.0;
    bool nf = false;
    if (isActive) {
        T_LOAD(src[src0 + (b << 4u) + l], v, nf);
    }

    sh_amax[tid] = (isActive && !nf) ? abs(v) : 0.0;
    sh_nf[tid] = nf ? 1u : 0u;
    barrier();

    for (uint s = 8u; s > 0u; s >>= 1u) {
        if (l < s) {
            sh_amax[tid] = max(sh_amax[tid], sh_amax[tid + s]);
            sh_nf[tid] |= sh_nf[tid + s];
        }
        barrier();
    }

    if (l == 0u) {
        if (sh_nf[tid] != 0u) {
            sh_scale[lb] = 1.0;
            sh_scale_byte[lb] = NVFP4_NAN_SCALE;
        } else {
            float sc = nvfp4_scale(sh_amax[tid]);
            sh_scale[lb] = sc;
            sh_scale_byte[lb] = nvfp4_scale_byte(sc);
        }
    }
    barrier();

    uint code = 0u;
    if (isActive && sh_nf[lb << 4u] == 0u) {
        code = nvfp4_code(v, sh_scale[lb]);
    }
    sh_codes[tid] = code;
    barrier();

    if (tid < 8u) {
        uint outBlock = bBase + (tid >> 1u);
        if (outBlock < totalBlocks) {
            uint base = tid << 3u;
            uint w = (sh_codes[base + 0u] <<  0u)
                   | (sh_codes[base + 1u] <<  4u)
                   | (sh_codes[base + 2u] <<  8u)
                   | (sh_codes[base + 3u] << 12u)
                   | (sh_codes[base + 4u] << 16u)
                   | (sh_codes[base + 5u] << 20u)
                   | (sh_codes[base + 6u] << 24u)
                   | (sh_codes[base + 7u] << 28u);
            packedWords[p0 + (bBase << 1u) + tid] = w;
        }
    }

    if (tid == 0u) {
        uint packed = (sh_scale_byte[0] <<  0u)
                    | (sh_scale_byte[1] <<  8u)
                    | (sh_scale_byte[2] << 16u)
                    | (sh_scale_byte[3] << 24u);
        if (bBase + 4u <= totalBlocks) {
            scalesWords[sc0 + wIdx] = packed;
        } else {
            uint rem = totalBlocks - bBase;
            uint mask = (1u << (rem << 3u)) - 1u;
            atomicAnd(scalesWords[sc0 + wIdx], ~mask);
            atomicOr(scalesWords[sc0 + wIdx], packed & mask);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 2. Block-16 NVFP4 Dequantize (Vulkan 1.1, 128 threads, 1 elem/thread)
# ---------------------------------------------------------------------------
NVFP4_DEQUANT = r"""#version 450
""" + DTYPE_DEFS + NVFP4_COMMON + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Packed { uint packedWords[]; };
layout(binding=1) readonly buffer Scales { uint scalesWords[]; };
layout(binding=2) writeonly buffer Dst { T_STORE dst[]; };
layout(push_constant) uniform Params {
    uint rows, cols;
    uint p0, sc0, dst0;
};

void main() {
    uint total = rows * cols;
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint maxWg = ((total - 1u) >> 7u) + 1u;
    if (wg >= maxWg) return;
    uint idx = (wg << 7u) + gl_LocalInvocationIndex;
    if (idx >= total) return;

    uint b = idx >> 4u;
    uint sb = (scalesWords[sc0 + (b >> 2u)] >> ((b & 3u) << 3u)) & 0xFFu;
    float outVal;
    if ((sb & 0x7Fu) == NVFP4_NAN_SCALE) {
        outVal = uintBitsToFloat(NVFP4_QNAN_BITS);
    } else {
        uint word = packedWords[p0 + (idx >> 3u)];
        uint code = (word >> ((idx & 7u) << 2u)) & 0xFu;
        outVal = nvfp4_decode_code(code, nvfp4_e4m3_to_f32(sb));
    }
    dst[dst0 + idx] = T_WRITE(outVal);
}
"""


# ---------------------------------------------------------------------------
# 2b. Vectorized Block-16 NVFP4 Dequantize (Vulkan 1.1, 128 threads, 8 elems/thread)
#     Requires 16-byte aligned `dst` (`vec4Mask = 1 << 2`). Each thread decodes
#     one packed uint32 word (8 elements from a single 16-element block) and
#     emits one 128-bit store (FP16/BF16) or two 128-bit stores (FP32).
# ---------------------------------------------------------------------------
NVFP4_DEQUANT_VEC8 = r"""#version 450
""" + NVFP4_COMMON + r"""
#if DT == 2
uint f32_to_bf16_bits(float v) {
    uint u = floatBitsToUint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16u) | 0x0040u;
    u += 0x7fffu + ((u >> 16u) & 1u);
    return u >> 16u;
}
#endif
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Packed { uint packedWords[]; };
layout(binding=1) readonly buffer Scales { uint scalesWords[]; };
#if DT == 0
layout(binding=2) writeonly buffer Dst4 { vec4 dst4[]; };
#else
layout(binding=2) writeonly buffer Dst4 { uvec4 dst4[]; };
#endif
layout(push_constant) uniform Params {
    uint rows, cols;
    uint p0, sc0, dst0;
};

void main() {
    uint totalWords = rows * (cols >> 3u);
    uint wg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint maxWg = ((totalWords - 1u) >> 7u) + 1u;
    if (wg >= maxWg) return;
    uint w = (wg << 7u) + gl_LocalInvocationIndex;
    if (w >= totalWords) return;

    uint b = w >> 1u;
    uint sb = (scalesWords[sc0 + (b >> 2u)] >> ((b & 3u) << 3u)) & 0xFFu;
    if ((sb & 0x7Fu) == NVFP4_NAN_SCALE) {
#if DT == 0
        vec4 qn = vec4(uintBitsToFloat(NVFP4_QNAN_BITS));
        dst4[dst0 + (w << 1u)] = qn;
        dst4[dst0 + (w << 1u) + 1u] = qn;
#elif DT == 1
        dst4[dst0 + w] = uvec4(0x7E007E00u);
#else
        dst4[dst0 + w] = uvec4(0x7FC07FC0u);
#endif
        return;
    }

    float scale = nvfp4_e4m3_to_f32(sb);
    uint word = packedWords[p0 + w];
    float v0 = nvfp4_decode_code((word >>  0u) & 0xFu, scale);
    float v1 = nvfp4_decode_code((word >>  4u) & 0xFu, scale);
    float v2 = nvfp4_decode_code((word >>  8u) & 0xFu, scale);
    float v3 = nvfp4_decode_code((word >> 12u) & 0xFu, scale);
    float v4 = nvfp4_decode_code((word >> 16u) & 0xFu, scale);
    float v5 = nvfp4_decode_code((word >> 20u) & 0xFu, scale);
    float v6 = nvfp4_decode_code((word >> 24u) & 0xFu, scale);
    float v7 = nvfp4_decode_code((word >> 28u) & 0xFu, scale);
#if DT == 0
    dst4[dst0 + (w << 1u)] = vec4(v0, v1, v2, v3);
    dst4[dst0 + (w << 1u) + 1u] = vec4(v4, v5, v6, v7);
#elif DT == 1
    dst4[dst0 + w] = uvec4(
        packHalf2x16(vec2(v0, v1)),
        packHalf2x16(vec2(v2, v3)),
        packHalf2x16(vec2(v4, v5)),
        packHalf2x16(vec2(v6, v7)));
#else
    dst4[dst0 + w] = uvec4(
        f32_to_bf16_bits(v0) | (f32_to_bf16_bits(v1) << 16u),
        f32_to_bf16_bits(v2) | (f32_to_bf16_bits(v3) << 16u),
        f32_to_bf16_bits(v4) | (f32_to_bf16_bits(v5) << 16u),
        f32_to_bf16_bits(v6) | (f32_to_bf16_bits(v7) << 16u));
#endif
}
"""


# ---------------------------------------------------------------------------
# 2c. Single-pass row-broadcast bias add: Y[m, n] += bias[n] (Vulkan 1.1)
# ---------------------------------------------------------------------------
NVFP4_ADD_BIAS = r"""#version 450
""" + DTYPE_DEFS + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) buffer YBuf { T_STORE y[]; };
layout(binding=1) readonly buffer BiasBuf { T_STORE bias[]; };
layout(push_constant) uniform Params {
    uint m, n;
    uint y0, b0;
};

void main() {
    uint tid = gl_LocalInvocationIndex;
    for (uint row = gl_WorkGroupID.y; row < m; row += gl_NumWorkGroups.y) {
        uint rowOff = y0 + row * n;
        for (uint col = gl_WorkGroupID.x * 128u + tid; col < n; col += gl_NumWorkGroups.x * 128u) {
            float v = T_READ(y[rowOff + col]) + T_READ(bias[b0 + col]);
            y[rowOff + col] = T_WRITE(v);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 3. Hardened 256-point orthonormal WHT + NVFP4 Block-16 Quantize
#    256 threads per 256-element segment (16 blocks = 4 scale u32 words).
#    Uses shared-memory iterative butterflies so zero subgroup-size assumption.
# ---------------------------------------------------------------------------
NVFP4_WHT_QUANT = r"""#version 450
""" + DTYPE_DEFS + NVFP4_COMMON + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Src { T_STORE src[]; };
layout(binding=1) writeonly buffer Packed { uint packedWords[]; };
layout(binding=2) writeonly buffer Scales { uint scalesWords[]; };
layout(push_constant) uniform Params {
    uint rows, cols;
    uint src0, p0, sc0;
};

shared float sh_wht[256];
shared uint sh_nf[256];
shared float sh_scale[16];
shared uint sh_scale_byte[16];
shared uint sh_codes[256];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint totalSegs = rows * (cols >> 8u);
    uint seg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (seg >= totalSegs) return;

    float val = 0.0;
    bool inNf = false;
    T_LOAD(src[src0 + (seg << 8u) + tid], val, inNf);
    if (inNf) val = uintBitsToFloat(NVFP4_QNAN_BITS);
    sh_wht[tid] = val;
    barrier();

    for (uint step = 1u; step < 256u; step <<= 1u) {
        float other = sh_wht[tid ^ step];
        barrier();
        val = ((tid & step) == 0u) ? (val + other) : (other - val);
        sh_wht[tid] = val;
        barrier();
    }
    val *= 0.0625; // 1 / sqrt(256)

    uint lb = tid >> 4u;  // block within segment in [0, 15]
    uint l = tid & 15u;   // element within block in [0, 15]
    bool nf = (floatBitsToUint(val) & 0x7f800000u) == 0x7f800000u;
    sh_wht[tid] = nf ? 0.0 : abs(val);
    sh_nf[tid] = nf ? 1u : 0u;
    barrier();

    for (uint s = 8u; s > 0u; s >>= 1u) {
        if (l < s) {
            sh_wht[tid] = max(sh_wht[tid], sh_wht[tid + s]);
            sh_nf[tid] |= sh_nf[tid + s];
        }
        barrier();
    }

    if (l == 0u) {
        if (sh_nf[tid] != 0u) {
            sh_scale[lb] = 1.0;
            sh_scale_byte[lb] = NVFP4_NAN_SCALE;
        } else {
            float sc = nvfp4_scale(sh_wht[tid]);
            sh_scale[lb] = sc;
            sh_scale_byte[lb] = nvfp4_scale_byte(sc);
        }
    }
    barrier();

    uint code = 0u;
    if (sh_nf[lb << 4u] == 0u) {
        code = nvfp4_code(val, sh_scale[lb]);
    }
    sh_codes[tid] = code;
    barrier();

    if (tid < 32u) {
        uint base = tid << 3u;
        uint w = (sh_codes[base + 0u] <<  0u)
               | (sh_codes[base + 1u] <<  4u)
               | (sh_codes[base + 2u] <<  8u)
               | (sh_codes[base + 3u] << 12u)
               | (sh_codes[base + 4u] << 16u)
               | (sh_codes[base + 5u] << 20u)
               | (sh_codes[base + 6u] << 24u)
               | (sh_codes[base + 7u] << 28u);
        packedWords[p0 + (seg << 5u) + tid] = w;
    }

    if (tid < 4u) {
        uint base = tid << 2u;
        uint packed = (sh_scale_byte[base + 0u] <<  0u)
                    | (sh_scale_byte[base + 1u] <<  8u)
                    | (sh_scale_byte[base + 2u] << 16u)
                    | (sh_scale_byte[base + 3u] << 24u);
        scalesWords[sc0 + (seg << 2u) + tid] = packed;
    }
}
"""


# ---------------------------------------------------------------------------
# 4. Hardened NVFP4 Block-16 Dequantize + Inverse 256-point orthonormal WHT
# ---------------------------------------------------------------------------
NVFP4_WHT_DEQUANT = r"""#version 450
""" + DTYPE_DEFS + NVFP4_COMMON + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Packed { uint packedWords[]; };
layout(binding=1) readonly buffer Scales { uint scalesWords[]; };
layout(binding=2) writeonly buffer Dst { T_STORE dst[]; };
layout(push_constant) uniform Params {
    uint rows, cols;
    uint p0, sc0, dst0;
};

shared float sh_wht[256];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint totalSegs = rows * (cols >> 8u);
    uint seg = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (seg >= totalSegs) return;

    uint lb = tid >> 4u;
    uint sb = (scalesWords[sc0 + (seg << 2u) + (lb >> 2u)] >> ((lb & 3u) << 3u)) & 0xFFu;
    float val;
    if ((sb & 0x7Fu) == NVFP4_NAN_SCALE) {
        val = uintBitsToFloat(NVFP4_QNAN_BITS);
    } else {
        uint word = packedWords[p0 + (seg << 5u) + (tid >> 3u)];
        uint code = (word >> ((tid & 7u) << 2u)) & 0xFu;
        val = nvfp4_decode_code(code, nvfp4_e4m3_to_f32(sb));
    }

    sh_wht[tid] = val;
    barrier();

    for (uint step = 1u; step < 256u; step <<= 1u) {
        float other = sh_wht[tid ^ step];
        barrier();
        val = ((tid & step) == 0u) ? (val + other) : (other - val);
        sh_wht[tid] = val;
        barrier();
    }
    val *= 0.0625; // 1 / sqrt(256)
    dst[dst0 + (seg << 8u) + tid] = T_WRITE(val);
}
"""


# ---------------------------------------------------------------------------
# 5. NAX 16x16x16 cooperative-matrix NVFP4 linear GEMM
#    Y[M, N] = X[M, K] @ dequant_nvfp4(W[N, K])^T (+ optional outBias[N]).
#    Every finite dequantized NVFP4 value (at most 6 significant bits, range
#    [2^-10, 2688]) is BIT-EXACT in both float16_t and bfloat16_t, so weights
#    dequantize directly into shared memory with zero global scratch buffer.
# ---------------------------------------------------------------------------
LINEAR_NVFP4_NAX = r"""#version 460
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
""" + NVFP4_COMMON + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer XBuf { T_MAT x[]; };
layout(binding=1) readonly buffer WPacked { uint wPacked[]; };
layout(binding=2) readonly buffer WScales { uint wScales[]; };
layout(binding=3) readonly buffer OutBias { T_MAT outBias[]; };
layout(binding=4) writeonly buffer YBuf { T_MAT y[]; };
layout(push_constant) uniform Params {
    uint m, n, k, hasBias;
    uint x0, w0, ws0, ob0, y0;
};

#define MatA coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<T_MAT, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

shared T_MAT sm_a[4][256];
shared T_MAT sm_b[4][256];
shared float sm_c[4][256];

void main() {
    uint sg = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint sgSize = gl_SubgroupSize;
    uint numSg = gl_NumSubgroups;
    uint tid = gl_LocalInvocationIndex;
    uint nThreads = gl_WorkGroupSize.x;

    uint col0 = gl_WorkGroupID.x * 16u;
    uint row0 = gl_WorkGroupID.y * 16u;
    if (col0 >= n || row0 >= m) return;

    uint tileM = min(16u, m - row0);
    uint nBlocks = k >> 4u;
    uint wordsPerRow = k >> 3u;

    uint usedSg = min(numSg, 4u);
    if (sg < 4u) {
        MatC acc = MatC(0.0);
        for (uint g = sg; g < nBlocks; g += usedSg) {
            uint kBase = g << 4u;
            for (uint i = lane; i < 256u; i += sgSize) {
                uint r = i >> 4u;
                uint kw = i & 15u;
                sm_a[sg][i] = (r < tileM) ? x[x0 + (row0 + r) * k + kBase + kw] : T_MAT(0.0);
            }
            // 32 packed words per 16x16 weight tile (16 output cols x 2 u32/block).
            for (uint j = lane; j < 32u; j += sgSize) {
                uint c = j >> 1u;
                uint wHalf = j & 1u;
                uint col = col0 + c;
                uint kwBase = wHalf << 3u;
                if (col < n) {
                    uint byteIdx = col * nBlocks + g;
                    uint sb = (wScales[ws0 + (byteIdx >> 2u)] >> ((byteIdx & 3u) << 3u)) & 0xFFu;
                    if ((sb & 0x7Fu) == NVFP4_NAN_SCALE) {
                        T_MAT nanv = T_MAT(uintBitsToFloat(NVFP4_QNAN_BITS));
                        for (uint e = 0u; e < 8u; ++e) {
                            sm_b[sg][(kwBase + e) * 16u + c] = nanv;
                        }
                    } else {
                        float scale = nvfp4_e4m3_to_f32(sb);
                        uint word = wPacked[w0 + col * wordsPerRow + (g << 1u) + wHalf];
                        for (uint e = 0u; e < 8u; ++e) {
                            uint code = (word >> (e << 2u)) & 0xFu;
                            sm_b[sg][(kwBase + e) * 16u + c] = T_MAT(nvfp4_decode_code(code, scale));
                        }
                    }
                } else {
                    for (uint e = 0u; e < 8u; ++e) {
                        sm_b[sg][(kwBase + e) * 16u + c] = T_MAT(0.0);
                    }
                }
            }
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
            MatA ma;
            MatB mb;
            coopMatLoad(ma, sm_a[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(mb, sm_b[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            acc = coopMatMulAdd(ma, mb, acc);
            controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup,
                           gl_StorageSemanticsShared, gl_SemanticsAcquireRelease);
        }
        coopMatStore(acc, sm_c[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();

    uint totalOut = tileM << 4u;
    for (uint i = tid; i < totalOut; i += nThreads) {
        uint r = i >> 4u;
        uint c = i & 15u;
        uint col = col0 + c;
        if (col < n) {
            float sum = 0.0;
            if (usedSg == 4u) {
                sum = (sm_c[0][i] + sm_c[1][i]) + (sm_c[2][i] + sm_c[3][i]);
            } else {
                for (uint s = 0u; s < usedSg; ++s) sum += sm_c[s][i];
            }
            if (hasBias != 0u) sum += float(outBias[ob0 + col]);
            y[y0 + (row0 + r) * n + col] = T_MAT(sum);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# 6. Portable NVFP4 linear fallback (Vulkan 1.1, zero coopmat / subgroups)
#    4 logical warps of 32 threads; each warp owns 1 output column and reuses
#    every packed NVFP4 word + E4M3FN scale across up to 8 rows of X.
# ---------------------------------------------------------------------------
LINEAR_NVFP4_PORT = r"""#version 450
""" + DTYPE_DEFS + NVFP4_COMMON + r"""
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer XBuf { T_STORE x[]; };
layout(binding=1) readonly buffer WPacked { uint wPacked[]; };
layout(binding=2) readonly buffer WScales { uint wScales[]; };
layout(binding=3) readonly buffer OutBias { T_STORE outBias[]; };
layout(binding=4) writeonly buffer YBuf { T_STORE y[]; };
layout(push_constant) uniform Params {
    uint m, n, k, hasBias;
    uint x0, w0, ws0, ob0, y0;
};

shared float sm_red[4][32];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint w = tid >> 5u;
    uint l = tid & 31u;
    uint col = gl_WorkGroupID.x * 4u + w;
    uint m0 = gl_WorkGroupID.y * 8u;
    uint tileM = (m0 < m) ? min(8u, m - m0) : 0u;

    uint nBlocks = k >> 4u;
    uint wordsPerRow = k >> 3u;
    bool validCol = (col < n) && (tileM > 0u);

    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0;

    if (validCol) {
        uint wBase = w0 + col * wordsPerRow;
        uint sBase = col * nBlocks;
        for (uint wi = l; wi < wordsPerRow; wi += 32u) {
            uint word = wPacked[wBase + wi];
            uint b = wi >> 1u;
            uint byteIdx = sBase + b;
            uint sb = (wScales[ws0 + (byteIdx >> 2u)] >> ((byteIdx & 3u) << 3u)) & 0xFFu;
            uint kBase = wi << 3u;
            if ((sb & 0x7Fu) == NVFP4_NAN_SCALE) {
                float nanv = uintBitsToFloat(NVFP4_QNAN_BITS);
                for (uint r = 0u; r < tileM; ++r) acc[r] += nanv;
            } else {
                float scale = nvfp4_e4m3_to_f32(sb);
                float wv[8];
                for (uint e = 0u; e < 8u; ++e) {
                    wv[e] = nvfp4_decode_code((word >> (e << 2u)) & 0xFu, scale);
                }
                for (uint r = 0u; r < tileM; ++r) {
                    uint xb = x0 + (m0 + r) * k + kBase;
                    float s = 0.0;
                    for (uint e = 0u; e < 8u; ++e) {
                        s = fma(wv[e], T_READ(x[xb + e]), s);
                    }
                    acc[r] += s;
                }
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

    dtypes = [('f32', 0), ('f16', 1), ('bf16', 2)]
    specs = []

    for dname, dt in dtypes:
        specs.append((f'nvfp4_quant_{dname}', NVFP4_QUANT, 'vulkan1.1', dict(DT=dt)))
    for dname, dt in dtypes:
        specs.append((f'nvfp4_dequant_{dname}', NVFP4_DEQUANT, 'vulkan1.1', dict(DT=dt)))
    for dname, dt in dtypes:
        specs.append((f'nvfp4_dequant_vec8_{dname}', NVFP4_DEQUANT_VEC8, 'vulkan1.1', dict(DT=dt)))
    for dname, dt in dtypes:
        specs.append((f'nvfp4_add_bias_{dname}', NVFP4_ADD_BIAS, 'vulkan1.1', dict(DT=dt)))
    for dname, dt in dtypes:
        specs.append((f'nvfp4_wht_quant_{dname}', NVFP4_WHT_QUANT, 'vulkan1.1', dict(DT=dt)))
    for dname, dt in dtypes:
        specs.append((f'nvfp4_wht_dequant_{dname}', NVFP4_WHT_DEQUANT, 'vulkan1.1', dict(DT=dt)))
    for dname, bf in (('f16', 0), ('bf16', 1)):
        specs.append((f'linear_nvfp4_nax_{dname}', LINEAR_NVFP4_NAX, 'vulkan1.2', dict(BF=bf)))
    for dname, dt in dtypes:
        specs.append((f'linear_nvfp4_port_{dname}', LINEAR_NVFP4_PORT, 'vulkan1.1', dict(DT=dt)))

    workers = min(len(specs), max(1, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        compiled = list(pool.map(
            lambda item: (item[0], compile_glsl(glslc, item[1], item[2], item[3], validate=validate)),
            specs))

    lines = [
        "// Generated by tools/nvfp4_shaders.py. Do not edit by hand.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace aurora::nvfp4_spv {",
        "struct Shader { const uint32_t* words; size_t bytes, shared; };",
    ]
    for name, binary in compiled:
        shared = workgroup_bytes(binary)
        if shared > 32768:
            sys.exit(f"{name} uses {shared} bytes of shared memory (> 32768)")
        words = ', '.join(f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary))
        lines.append(f"static constexpr uint32_t k_{name}[] = {{{words}}};")
        lines.append(f"static constexpr Shader {name} = {{k_{name}, sizeof(k_{name}), {shared}}};")

    def emit_table(tname, names):
        lines.append(f"static constexpr Shader {tname}[] = {{{', '.join(names)}}};")

    emit_table('nvfp4_quant', [f'nvfp4_quant_{d}' for d, _ in dtypes])
    emit_table('nvfp4_dequant', [f'nvfp4_dequant_{d}' for d, _ in dtypes])
    emit_table('nvfp4_dequant_vec8', [f'nvfp4_dequant_vec8_{d}' for d, _ in dtypes])
    emit_table('nvfp4_add_bias', [f'nvfp4_add_bias_{d}' for d, _ in dtypes])
    emit_table('nvfp4_wht_quant', [f'nvfp4_wht_quant_{d}' for d, _ in dtypes])
    emit_table('nvfp4_wht_dequant', [f'nvfp4_wht_dequant_{d}' for d, _ in dtypes])
    emit_table('linear_nvfp4_port', [f'linear_nvfp4_port_{d}' for d, _ in dtypes])

    lines.append("} // namespace aurora::nvfp4_spv")
    lines.append("")

    content = '\n'.join(lines)
    if not out_path.exists() or out_path.read_text() != content:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content)


if __name__ == '__main__':
    main()
