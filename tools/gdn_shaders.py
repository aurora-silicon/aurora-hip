#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate portable Vulkan compute shaders for libaurora_gdn.

Every shader targets Vulkan 1.2 with zero GL_EXT_bfloat16 or cooperative-matrix
requirements and zero subgroup-extension requirements, using exact IEEE-754
round-to-nearest-even BF16<->FP32 bit conversions and deterministic shared-memory
reductions so all kernels run identically on Apple M1-M5 (Borealis) and RADV.
"""
import concurrent.futures
import os
from pathlib import Path
import sys

from gemm_shaders import compile_glsl


def dtype_prelude(dtype: str) -> str:
    if dtype == "f32":
        return """#version 460
#define T float
#define READ(v) (v)
#define WRITE(v) (v)
"""
    if dtype == "f16":
        return """#version 460
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define T float16_t
#define READ(v) float(v)
#define WRITE(v) float16_t(v)
"""
    if dtype == "bf16":
        return """#version 460
#extension GL_EXT_shader_16bit_storage : require
#define T uint16_t
float read_bf16(uint v) {
    return uintBitsToFloat(v << 16);
}
uint write_bf16(float f) {
    uint u = floatBitsToUint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    uint r = u + 0x7FFFu + ((u >> 16) & 1u);
    return r >> 16;
}
#define READ(v) read_bf16(uint(v))
#define WRITE(v) uint16_t(write_bf16(v))
"""
    raise ValueError(f"unsupported dtype: {dtype}")


GDN_CAUSAL_CONV1D = r"""
layout(local_size_x = 128) in;

layout(binding = 0) readonly buffer XBuf { T x[]; };
layout(binding = 1) readonly buffer WeightBuf { float weight[]; };
layout(binding = 2) readonly buffer BiasBuf { float bias[]; };
// StateIn and StateOut intentionally omit readonly/restrict so exact in-place
// aliasing (stateOut == stateIn) is legal; every thread caches its entire old
// state column in registers before writing any element of stateOut.
layout(binding = 3) buffer StateInBuf { float state_in[]; };
layout(binding = 4) buffer StateOutBuf { float state_out[]; };
layout(binding = 5) buffer OutBuf { T out_buf[]; };

layout(push_constant) uniform Params {
    uint seqLen;
    uint channels;
    uint kernelSize;
    uint applySilu;
    uint hasBias;
    uint hasStateIn;
    uint hasStateOut;
    uint xOff;
    uint wOff;
    uint bOff;
    uint sInOff;
    uint sOutOff;
    uint outOff;
};

float silu(float v) {
    if (v >= 0.0) {
        return v / (1.0 + exp(-v));
    }
    float e = exp(v);
    return v * e / (1.0 + e);
}

void main() {
    uint c = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 128u + gl_LocalInvocationID.x;
    if (c >= channels) return;

    float w[16];
    float win[15];
    for (uint tap = 0u; tap < kernelSize; ++tap) {
        w[tap] = weight[wOff + c * kernelSize + tap];
    }
    uint state_len = kernelSize - 1u;
    for (uint tap = 0u; tap < state_len; ++tap) {
        win[tap] = (hasStateIn != 0u) ? state_in[sInOff + tap * channels + c] : 0.0;
    }
    float b = (hasBias != 0u) ? bias[bOff + c] : 0.0;

    for (uint t = 0u; t < seqLen; ++t) {
        uint idx = t * channels + c;
        float xv = READ(x[xOff + idx]);
        float acc = b;
        for (uint tap = 0u; tap < state_len; ++tap) {
            acc += win[tap] * w[tap];
        }
        acc += xv * w[state_len];
        out_buf[outOff + idx] = WRITE(applySilu != 0u ? silu(acc) : acc);
        if (state_len > 0u) {
            for (uint tap = 0u; tap + 1u < state_len; ++tap) {
                win[tap] = win[tap + 1u];
            }
            win[state_len - 1u] = xv;
        }
    }

    if (hasStateOut != 0u) {
        for (uint tap = 0u; tap < state_len; ++tap) {
            state_out[sOutOff + tap * channels + c] = win[tap];
        }
    }
}
"""


GDN_GATED_RMSNORM = r"""
layout(local_size_x = 128) in;

layout(binding = 0) buffer XBuf { T x[]; };
layout(binding = 1) buffer ZBuf { T z[]; };
layout(binding = 2) readonly buffer WeightBuf { float weight[]; };
layout(binding = 3) buffer OutBuf { T out_buf[]; };

layout(push_constant) uniform Params {
    uint rows;
    uint dim;
    float eps;
    uint xOff;
    uint zOff;
    uint wOff;
    uint outOff;
};

shared float s_sum[128];

float silu(float v) {
    if (v >= 0.0) {
        return v / (1.0 + exp(-v));
    }
    float e = exp(v);
    return v * e / (1.0 + e);
}

void main() {
    uint row = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (row >= rows) return;

    uint row_x = xOff + row * dim;
    uint row_z = zOff + row * dim;
    uint row_o = outOff + row * dim;

    float ss = 0.0;
    for (uint c = tid; c < dim; c += 128u) {
        float xv = READ(x[row_x + c]);
        ss += xv * xv;
    }
    s_sum[tid] = ss;
    barrier();
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        barrier();
    }
    float inv_rms = inversesqrt(s_sum[0] / float(dim) + eps);

    // Every thread writes the exact same indices it read before the barrier,
    // so in-place aliasing (out == x or out == z) is race-free.
    for (uint c = tid; c < dim; c += 128u) {
        float xv = READ(x[row_x + c]);
        float zv = READ(z[row_z + c]);
        float wv = weight[wOff + c];
        out_buf[row_o + c] = WRITE(xv * inv_rms * wv * silu(zv));
    }
}
"""


GDN_RECURRENCE = r"""
layout(local_size_x = 64) in;

layout(binding = 0) readonly buffer QBuf { T q[]; };
layout(binding = 1) readonly buffer KBuf { T k[]; };
layout(binding = 2) buffer VBuf { T v[]; };
layout(binding = 3) readonly buffer DecayBuf { float decay[]; };
layout(binding = 4) readonly buffer BetaBuf { float beta[]; };
layout(binding = 5) buffer StateBuf { float state[]; };
layout(binding = 6) buffer OutBuf { T out_buf[]; };

layout(push_constant) uniform Params {
    uint seqLen;
    uint numKHeads;
    uint numHeads;
    uint dk;
    uint dv;
    float scale;
    uint l2NormQk;
    uint qOff;
    uint kOff;
    uint vOff;
    uint decayOff;
    uint betaOff;
    uint stateOff;
    uint outOff;
};

shared float s_q[256];
shared float s_k[256];
shared float s_rq[64];
shared float s_rk[64];

// Both gdn_step (PREFILL=0) and gdn_prefill (PREFILL=1) execute the exact same
// deterministic tree reduction for L2 normalization (eps = 1e-6f matching
// Qwen3.5/Qwen4/lily) and the exact same FP32 state recurrence order per column
// so prefill matches looped single-step decode bit-for-bit.
void main() {
    uint h = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    uint col = gl_WorkGroupID.y * 64u + tid;
    if (h >= numHeads) return;

    uint gqa = numHeads / numKHeads;
    uint hk = h / gqa;
    bool use_sh = (dk <= 256u);
    uint s_base = stateOff + h * dk * dv + col;
    uint steps = PREFILL != 0 ? seqLen : 1u;

#if PREFILL
    bool cache_state = (col < dv) && (dk <= 64u);
    float reg_s[64];
    if (cache_state) {
        for (uint i = 0u; i < 64u; ++i) {
            reg_s[i] = (i < dk) ? state[s_base + i * dv] : 0.0;
        }
    }
#endif

    for (uint t = 0u; t < steps; ++t) {
        uint q_base = qOff + (t * numKHeads + hk) * dk;
        uint k_base = kOff + (t * numKHeads + hk) * dk;

        precise float sq = 0.0;
        precise float sk = 0.0;
        for (uint i = tid; i < dk; i += 64u) {
            float qv = READ(q[q_base + i]);
            float kv = READ(k[k_base + i]);
            if (use_sh) {
                s_q[i] = qv;
                s_k[i] = kv;
            }
            if (l2NormQk != 0u) {
                sq = fma(qv, qv, sq);
                sk = fma(kv, kv, sk);
            }
        }

        precise float inv_q = scale;
        precise float inv_k = 1.0;
        if (l2NormQk != 0u) {
            s_rq[tid] = sq;
            s_rk[tid] = sk;
            barrier();
            for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    s_rq[tid] += s_rq[tid + stride];
                    s_rk[tid] += s_rk[tid + stride];
                }
                barrier();
            }
            inv_q = inversesqrt(s_rq[0] + 1e-6) * scale;
            inv_k = inversesqrt(s_rk[0] + 1e-6);
        } else if (use_sh) {
            barrier();
        }

        if (col < dv) {
            float dec = decay[decayOff + t * numHeads + h];
            float bet = beta[betaOff + t * numHeads + h];
            uint vo_idx = (t * numHeads + h) * dv + col;
            float vv = READ(v[vOff + vo_idx]);

#if PREFILL
            if (cache_state) {
                precise float kv_pred = 0.0;
                for (uint i = 0u; i < 64u; ++i) {
                    if (i < dk) {
                        precise float ki = s_k[i] * inv_k;
                        precise float sv = reg_s[i] * dec;
                        reg_s[i] = sv;
                        kv_pred = fma(sv, ki, kv_pred);
                    }
                }
                precise float delta = bet * (vv - kv_pred);
                precise float acc_out = 0.0;
                for (uint i = 0u; i < 64u; ++i) {
                    if (i < dk) {
                        precise float ki = s_k[i] * inv_k;
                        precise float qi = s_q[i] * inv_q;
                        precise float sv = fma(ki, delta, reg_s[i]);
                        reg_s[i] = sv;
                        acc_out = fma(sv, qi, acc_out);
                    }
                }
                out_buf[outOff + vo_idx] = WRITE(acc_out);
            } else {
                precise float kv_pred = 0.0;
                for (uint i = 0u; i < dk; ++i) {
                    precise float ki = (use_sh ? s_k[i] : READ(k[k_base + i])) * inv_k;
                    precise float sv = state[s_base + i * dv] * dec;
                    state[s_base + i * dv] = sv;
                    kv_pred = fma(sv, ki, kv_pred);
                }
                precise float delta = bet * (vv - kv_pred);
                precise float acc_out = 0.0;
                for (uint i = 0u; i < dk; ++i) {
                    precise float ki = (use_sh ? s_k[i] : READ(k[k_base + i])) * inv_k;
                    precise float qi = (use_sh ? s_q[i] : READ(q[q_base + i])) * inv_q;
                    precise float sv = fma(ki, delta, state[s_base + i * dv]);
                    state[s_base + i * dv] = sv;
                    acc_out = fma(sv, qi, acc_out);
                }
                out_buf[outOff + vo_idx] = WRITE(acc_out);
            }
#else
            precise float kv_pred = 0.0;
            for (uint i = 0u; i < dk; ++i) {
                precise float ki = (use_sh ? s_k[i] : READ(k[k_base + i])) * inv_k;
                precise float sv = state[s_base + i * dv] * dec;
                state[s_base + i * dv] = sv;
                kv_pred = fma(sv, ki, kv_pred);
            }
            precise float delta = bet * (vv - kv_pred);
            precise float acc_out = 0.0;
            for (uint i = 0u; i < dk; ++i) {
                precise float ki = (use_sh ? s_k[i] : READ(k[k_base + i])) * inv_k;
                precise float qi = (use_sh ? s_q[i] : READ(q[q_base + i])) * inv_q;
                precise float sv = fma(ki, delta, state[s_base + i * dv]);
                state[s_base + i * dv] = sv;
                acc_out = fma(sv, qi, acc_out);
            }
            out_buf[outOff + vo_idx] = WRITE(acc_out);
#endif
        }

#if PREFILL
        if (t + 1u < steps) {
            barrier();
        }
#endif
    }

#if PREFILL
    if (cache_state) {
        for (uint i = 0u; i < 64u; ++i) {
            if (i < dk) state[s_base + i * dv] = reg_s[i];
        }
    }
#endif
}
"""


STATE_CODEC_ENCODE = r"""#version 460
#extension GL_EXT_shader_16bit_storage : require

layout(local_size_x = 128) in;

layout(binding = 0) readonly buffer SrcBuf { float src[]; };
layout(binding = 1) buffer CodesBuf { uint codes[]; };
layout(binding = 2) buffer ScalesBuf { uint16_t scales[]; };

layout(push_constant) uniform Params {
    uint totalBlocks;
    uint srcOff;
    uint codesOff;
    uint scalesOff;
};

shared uint s_amax[128];

uint bf16_from_f32(float f) {
    uint u = floatBitsToUint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    uint r = u + 0x7FFFu + ((u >> 16) & 1u);
    return r >> 16;
}

// Multiply finite FP32 by 2^24 without losing subnormals on FTZ GPUs.
float scale_up_2p24(float f) {
    uint u = floatBitsToUint(f);
    uint sign = u & 0x80000000u;
    uint mag = u & 0x7FFFFFFFu;
    if (mag == 0u) return uintBitsToFloat(sign);
    if (mag < 0x00800000u) {
        // Subnormal: mag * 2^-149 * 2^24 = mag * 2^-125 (normal in FP32).
        float scaled = float(mag) * uintBitsToFloat(0x01000000u);
        return uintBitsToFloat(sign | floatBitsToUint(scaled));
    }
    return uintBitsToFloat(u + 0x0C000000u);
}

// Convert a positive normal FP32 value `v_scaled = true_val * 2^24` to BF16
// bits with exact IEEE round-to-nearest-even, including BF16 subnormals.
uint bf16_from_scaled_2p24(float v_scaled) {
    uint v = floatBitsToUint(v_scaled);
    if ((v & 0x7FFFFFFFu) == 0u) return 0u;
    int e_true = int((v >> 23) & 0xFFu) - 127 - 24;
    if (e_true >= -126) {
        uint u = v - 0x0C000000u;
        uint r = u + 0x7FFFu + ((u >> 16) & 1u);
        return r >> 16;
    }
    uint sh = uint(-126 - e_true) + 16u;
    if (sh >= 25u) return 0u;
    uint sig = 0x00800000u | (v & 0x007FFFFFu);
    uint q = sig >> sh;
    uint rem = sig & ((1u << sh) - 1u);
    uint half_bit = 1u << (sh - 1u);
    if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
        q += 1u;
    }
    return q;
}

// Exact port of Aurora Lily state_codec.comp `nearest_codes`. Because a BF16
// scale has 8 significant bits and a code has 7, FP32 holds `x - q * scale`
// exactly and resolves midpoint ties to even identically to the CPU encoder.
vec4 nearest_codes(vec4 x, float scale) {
    const vec4 q = roundEven(x / scale);
    precise const vec4 rest = x - q * scale;
    const vec4 twice = 2.0 * abs(rest);
    const bvec4 odd = notEqual(ivec4(q) & 1, ivec4(0));
    const bvec4 off = bvec4(uvec4(greaterThan(twice, vec4(scale)))
        | (uvec4(equal(twice, vec4(scale))) & uvec4(odd)));
    return clamp(q + mix(vec4(0.0), sign(rest), off), vec4(-127.0), vec4(127.0));
}

uint pack_i8x4(vec4 q) {
    uint b0 = uint(int(q.x)) & 0xFFu;
    uint b1 = uint(int(q.y)) & 0xFFu;
    uint b2 = uint(int(q.z)) & 0xFFu;
    uint b3 = uint(int(q.w)) & 0xFFu;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint half_idx = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 128u + tid;
    uint total_halves = totalBlocks * 2u;
    bool is_active = half_idx < total_halves;

    vec4 arr[4];
    uint amax = 0u;
    if (is_active) {
        uint val_base = srcOff + half_idx * 16u;
        for (uint g = 0u; g < 4u; ++g) {
            uint b = val_base + g * 4u;
            vec4 v = vec4(src[b + 0u], src[b + 1u], src[b + 2u], src[b + 3u]);
            arr[g] = v;
            amax = max(amax, max(max(floatBitsToUint(v.x) & 0x7FFFFFFFu,
                                     floatBitsToUint(v.y) & 0x7FFFFFFFu),
                                 max(floatBitsToUint(v.z) & 0x7FFFFFFFu,
                                     floatBitsToUint(v.w) & 0x7FFFFFFFu)));
        }
    }

    s_amax[tid] = amax;
    barrier();
    if (!is_active) return;

    amax = max(amax, s_amax[tid ^ 1u]);
    bool tiny = amax < 0x04000000u;
    uint scale_bits;
    if (amax >= 0x7F800000u) {
        scale_bits = 0x7FC0u;
    } else if (tiny) {
        float amax_scaled = scale_up_2p24(uintBitsToFloat(amax));
        scale_bits = bf16_from_scaled_2p24(amax_scaled * (1.0 / 127.0));
    } else {
        scale_bits = bf16_from_f32(uintBitsToFloat(amax) * (1.0 / 127.0));
    }
    bool valid = (amax < 0x7F800000u) && (scale_bits != 0u);

    uint code_base = codesOff + half_idx * 4u;
    if (valid) {
        if (tiny) {
            float wide_scaled = (scale_bits < 0x0080u)
                ? (float(scale_bits) * uintBitsToFloat(0x09000000u))
                : uintBitsToFloat((scale_bits << 16) + 0x0C000000u);
            for (uint g = 0u; g < 4u; ++g) {
                vec4 xs = vec4(scale_up_2p24(arr[g].x), scale_up_2p24(arr[g].y),
                               scale_up_2p24(arr[g].z), scale_up_2p24(arr[g].w));
                codes[code_base + g] = pack_i8x4(nearest_codes(xs, wide_scaled));
            }
        } else {
            float wide = uintBitsToFloat(scale_bits << 16);
            for (uint g = 0u; g < 4u; ++g) {
                codes[code_base + g] = pack_i8x4(nearest_codes(arr[g], wide));
            }
        }
    } else {
        for (uint g = 0u; g < 4u; ++g) {
            codes[code_base + g] = 0u;
        }
    }

    if ((tid & 1u) == 0u) {
        scales[scalesOff + (half_idx >> 1u)] = uint16_t(scale_bits);
    }
}
"""


STATE_CODEC_DECODE = r"""#version 460
#extension GL_EXT_shader_16bit_storage : require

layout(local_size_x = 128) in;

layout(binding = 0) readonly buffer CodesBuf { uint codes[]; };
layout(binding = 1) readonly buffer ScalesBuf { uint16_t scales[]; };
layout(binding = 2) buffer DstBuf { float dst[]; };

layout(push_constant) uniform Params {
    uint totalBlocks;
    uint codesOff;
    uint scalesOff;
    uint dstOff;
};

// Exact FP32 product `code * (m_s * 2^-133)` for BF16 subnormal scales without FTZ.
float decode_subnormal_prod(int code, uint m_s) {
    int prod = code * int(m_s);
    if (prod == 0) return 0.0;
    uint sign = (prod < 0) ? 0x80000000u : 0u;
    uint mag = uint(abs(prod));
    if (mag < 128u) {
        return uintBitsToFloat(sign | (mag << 16));
    }
    uint bits = floatBitsToUint(float(mag) * uintBitsToFloat(0x09000000u));
    return uintBitsToFloat(sign | (bits - 0x0C000000u));
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint half_idx = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 128u + tid;
    if (half_idx >= totalBlocks * 2u) return;

    uint scale_bits = uint(scales[scalesOff + (half_idx >> 1u)]);
    uint dst_base = dstOff + half_idx * 16u;
    if ((scale_bits & 0x7F80u) == 0x7F80u) {
        float qnan = uintBitsToFloat(0x7FC00000u);
        for (uint i = 0u; i < 16u; ++i) {
            dst[dst_base + i] = qnan;
        }
        return;
    }

    uint code_base = codesOff + half_idx * 4u;
    if (scale_bits < 0x0080u) {
        uint m_s = scale_bits;
        for (uint g = 0u; g < 4u; ++g) {
            uint p = codes[code_base + g];
            uint b = dst_base + g * 4u;
            dst[b + 0u] = decode_subnormal_prod(bitfieldExtract(int(p), 0, 8), m_s);
            dst[b + 1u] = decode_subnormal_prod(bitfieldExtract(int(p), 8, 8), m_s);
            dst[b + 2u] = decode_subnormal_prod(bitfieldExtract(int(p), 16, 8), m_s);
            dst[b + 3u] = decode_subnormal_prod(bitfieldExtract(int(p), 24, 8), m_s);
        }
        return;
    }

    float scale = uintBitsToFloat(scale_bits << 16);
    for (uint g = 0u; g < 4u; ++g) {
        uint p = codes[code_base + g];
        uint b = dst_base + g * 4u;
        dst[b + 0u] = float(bitfieldExtract(int(p), 0, 8)) * scale;
        dst[b + 1u] = float(bitfieldExtract(int(p), 8, 8)) * scale;
        dst[b + 2u] = float(bitfieldExtract(int(p), 16, 8)) * scale;
        dst[b + 3u] = float(bitfieldExtract(int(p), 24, 8)) * scale;
    }
}
"""


LORA_PROJ_A = r"""
layout(local_size_x = 32) in;

layout(binding = 0) readonly buffer XBuf { T x[]; };
layout(binding = 1) readonly buffer ABuf { T loraA[]; };
layout(binding = 2) buffer HBuf { float h[]; };

layout(push_constant) uniform Params {
    uint m;
    uint inDim;
    uint rank;
    uint xOff;
    uint aOff;
    uint hOff;
};

shared float s_acc[32];

// Position-invariant per-row dot product: every (row, r) uses the identical
// lane->k stride and 32-element tree reduction regardless of batch size m.
void main() {
    uint r = gl_WorkGroupID.x;
    uint row = gl_WorkGroupID.y;
    uint tid = gl_LocalInvocationID.x;
    if (r >= rank || row >= m) return;

    uint x_base = xOff + row * inDim;
    uint a_base = aOff + r * inDim;
    float acc = 0.0;
    for (uint k = tid; k < inDim; k += 32u) {
        acc = fma(READ(x[x_base + k]), READ(loraA[a_base + k]), acc);
    }
    s_acc[tid] = acc;
    barrier();
    for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        if (tid < stride) s_acc[tid] += s_acc[tid + stride];
        barrier();
    }
    if (tid == 0u) {
        h[hOff + row * rank + r] = s_acc[0];
    }
}
"""


LORA_PROJ_B = r"""
layout(local_size_x = 128) in;

layout(binding = 0) readonly buffer HBuf { float h[]; };
layout(binding = 1) readonly buffer BBuf { T loraB[]; };
layout(binding = 2) buffer YBuf { T y[]; };

layout(push_constant) uniform Params {
    uint m;
    uint outDim;
    uint rank;
    uint yStride;
    uint yColOffset;
    float scale;
    uint hOff;
    uint bOff;
    uint yOff;
};

shared float s_h[1024];

// Position-invariant per-row update: Y[row, yColOffset + n] += scale * dot(H[row, :], B[n, :]).
// Leaves Y untouched when delta == 0.0 so zero-initialized B preserves base output bit-for-bit.
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.y;
    uint n = gl_WorkGroupID.x * 128u + tid;
    if (row >= m) return;

    uint h_base = hOff + row * rank;
    uint sh_lim = min(rank, 1024u);
    for (uint r = tid; r < sh_lim; r += 128u) {
        s_h[r] = h[h_base + r];
    }
    barrier();
    if (n >= outDim) return;

    uint b_base = bOff + n * rank;
    float acc = 0.0;
    for (uint r = 0u; r < sh_lim; ++r) {
        acc = fma(s_h[r], READ(loraB[b_base + r]), acc);
    }
    for (uint r = sh_lim; r < rank; ++r) {
        acc = fma(h[h_base + r], READ(loraB[b_base + r]), acc);
    }
    float delta = scale * acc;
    if (delta != 0.0) {
        uint y_idx = yOff + row * yStride + yColOffset + n;
        y[y_idx] = WRITE(READ(y[y_idx]) + delta);
    }
}
"""


def build_specs():
    dtypes = ("f32", "f16", "bf16")
    specs = []
    for dt in dtypes:
        pre = dtype_prelude(dt)
        specs.append((f"gdn_causal_conv1d_{dt}", pre + GDN_CAUSAL_CONV1D, "vulkan1.2", {}))
    for dt in dtypes:
        pre = dtype_prelude(dt)
        specs.append((f"gdn_gated_rmsnorm_{dt}", pre + GDN_GATED_RMSNORM, "vulkan1.2", {}))
    for dt in dtypes:
        pre = dtype_prelude(dt)
        specs.append((f"gdn_step_{dt}", pre + GDN_RECURRENCE, "vulkan1.2", {"PREFILL": 0}))
    for dt in dtypes:
        pre = dtype_prelude(dt)
        specs.append((f"gdn_prefill_{dt}", pre + GDN_RECURRENCE, "vulkan1.2", {"PREFILL": 1}))
    specs.append(("state_codec_encode", STATE_CODEC_ENCODE, "vulkan1.2", {}))
    specs.append(("state_codec_decode", STATE_CODEC_DECODE, "vulkan1.2", {}))
    for dt in dtypes:
        pre = dtype_prelude(dt)
        specs.append((f"lora_proj_a_{dt}", pre + LORA_PROJ_A, "vulkan1.2", {}))
    for dt in dtypes:
        pre = dtype_prelude(dt)
        specs.append((f"lora_proj_b_{dt}", pre + LORA_PROJ_B, "vulkan1.2", {}))
    return specs


def main() -> None:
    args = sys.argv[1:]
    validate = False
    if "--validate" in args:
        validate = True
        args.remove("--validate")
    if len(args) != 2:
        sys.exit(f"usage: {sys.argv[0]} [--validate] <glslc> <output.hpp>")
    glslc, out_path = args[0], Path(args[1])

    specs = build_specs()
    workers = min(len(specs), max(1, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        compiled = list(pool.map(
            lambda item: (item[0], compile_glsl(glslc, item[1], item[2], item[3], validate=validate)),
            specs))

    lines = [
        "// Generated by tools/gdn_shaders.py. Do not edit by hand.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace aurora::gdn_spv {",
        "struct Shader { const uint32_t* words; size_t bytes; };",
    ]
    for name, words in compiled:
        lines.append(f"static constexpr uint32_t k_{name}[] = {{{words}}};")
        lines.append(f"static constexpr Shader {name} = {{k_{name}, sizeof(k_{name})}};")

    for family in ("gdn_causal_conv1d", "gdn_gated_rmsnorm", "gdn_step", "gdn_prefill",
                   "lora_proj_a", "lora_proj_b"):
        lines.append(
            f"static constexpr Shader {family}[] = "
            f"{{{family}_f32, {family}_f16, {family}_bf16}};"
        )

    lines.append("} // namespace aurora::gdn_spv")
    lines.append("")

    content = "\n".join(lines)
    if not out_path.exists() or out_path.read_text() != content:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content)


if __name__ == "__main__":
    main()
