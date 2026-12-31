#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile portable Vulkan 1.2 compute shaders for Aurora ANE surface interop."""
import concurrent.futures
import os
import struct
import subprocess
import sys
from pathlib import Path

COMMON_HELPERS = r"""
float16_t ane_clamp_f16(float v) {
    // Clamp finite outliers and infinities to FP16 max while preserving NaN
    // explicitly (GLSL clamp/SPIR-V FClamp is implementation-defined on NaN).
    if (!isnan(v)) {
        v = clamp(v, -65504.0, 65504.0);
    }
    return float16_t(v);
}

float bf16_bits_to_f32(uint16_t b) {
    return uintBitsToFloat(uint(b) << 16u);
}

uint16_t f32_to_bf16_bits(float f) {
    uint u = floatBitsToUint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16u) | 0x0040u);
    }
    uint r = u + 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(r >> 16u);
}
"""

# ---------------------------------------------------------------------------
# 32x32 shared-memory tiled transpose pack shaders:
#   row-major [m, C] (F32 / BF16 / FP16) -> ANE 64B-row-strided FP16 [C, rowStrideU16].
# Block: (8, 32, 1), 4 elements per thread, bank-conflict-free tile[32][33].
# Grid: (ceil(C / 32), ceil(m / 32), 1).
# ---------------------------------------------------------------------------
PACK_SHADER = r"""#version 460
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

#if SRC_FMT == 0
layout(binding = 0) readonly buffer Src { float src[]; };
#elif SRC_FMT == 1
layout(binding = 0) readonly buffer Src { uint16_t src[]; };
#else
layout(binding = 0) readonly buffer Src { float16_t src[]; };
#endif
layout(binding = 1) writeonly buffer Dst { float16_t dst[]; };

layout(push_constant) uniform Params {
    uint m;
    uint C;
    uint rowStrideU16;
    uint base0;
    uint base1;
};

shared float16_t tile[32][33];
""" + COMMON_HELPERS + r"""
float16_t load_and_convert(uint idx) {
#if SRC_FMT == 0
    return ane_clamp_f16(src[idx]);
#elif SRC_FMT == 1
    return ane_clamp_f16(bf16_bits_to_f32(src[idx]));
#else
    return src[idx];
#endif
}

void main() {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint bx = gl_WorkGroupID.x * 32u;
    uint by = gl_WorkGroupID.y * 32u;

    uint r = by + ly;
    uint c_in = lx * 4u;
    uint c0 = bx + c_in;
    if (r < m) {
        uint srcRow = base0 + r * C;
        if (c0 + 4u <= C) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                tile[ly][c_in + k] = load_and_convert(srcRow + c0 + k);
            }
        } else {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                uint c = c0 + k;
                if (c < C) {
                    tile[ly][c_in + k] = load_and_convert(srcRow + c);
                }
            }
        }
    }
    barrier();

    uint c2 = bx + ly;
    uint r_in = lx * 4u;
    uint r2_0 = by + r_in;
    if (c2 < C) {
        uint dstRow = base1 + c2 * rowStrideU16;
        if (r2_0 + 4u <= m) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                dst[dstRow + r2_0 + k] = tile[r_in + k][ly];
            }
        } else {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                uint r2 = r2_0 + k;
                if (r2 < m) {
                    dst[dstRow + r2] = tile[r_in + k][ly];
                }
            }
        }
    }
}
"""

# ---------------------------------------------------------------------------
# 32x32 shared-memory tiled transpose unpack shaders:
#   ANE 64B-row-strided FP16 [C, rowStrideU16] -> row-major [m, C] (F32 / BF16 / FP16).
# When accumulate != 0, adds dst[r, c] += src[c, r] in FP32 before storing.
# Block: (8, 32, 1), 4 elements per thread, bank-conflict-free tile[32][33].
# Grid: (ceil(m / 32), ceil(C / 32), 1).
# ---------------------------------------------------------------------------
UNPACK_SHADER = r"""#version 460
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_control_flow_attributes : require

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

layout(binding = 0) readonly buffer Src { float16_t src[]; };
#if DST_FMT == 0
layout(binding = 1) buffer Dst { float dst[]; };
#elif DST_FMT == 1
layout(binding = 1) buffer Dst { uint16_t dst[]; };
#else
layout(binding = 1) buffer Dst { float16_t dst[]; };
#endif

layout(push_constant) uniform Params {
    uint m;
    uint C;
    uint rowStrideU16;
    uint accumulate;
    uint base0;
    uint base1;
};

shared float16_t tile[32][33];
""" + COMMON_HELPERS + r"""
void store_elem(uint idx, float16_t val) {
#if DST_FMT == 0
    float v = float(val);
    if (accumulate != 0u) {
        v += dst[idx];
    }
    dst[idx] = v;
#elif DST_FMT == 1
    float v = float(val);
    if (accumulate != 0u) {
        v += bf16_bits_to_f32(dst[idx]);
    }
    dst[idx] = f32_to_bf16_bits(v);
#else
    if (accumulate != 0u) {
        dst[idx] = ane_clamp_f16(float(dst[idx]) + float(val));
    } else {
        dst[idx] = val;
    }
#endif
}

void main() {
    uint lx = gl_LocalInvocationID.x;
    uint ly = gl_LocalInvocationID.y;
    uint br = gl_WorkGroupID.x * 32u;
    uint bc = gl_WorkGroupID.y * 32u;

    uint r_in = lx * 4u;
    uint r0 = br + r_in;
    uint c = bc + ly;
    if (c < C) {
        uint srcRow = base0 + c * rowStrideU16;
        if (r0 + 4u <= m) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                tile[ly][r_in + k] = src[srcRow + r0 + k];
            }
        } else {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                uint r = r0 + k;
                if (r < m) {
                    tile[ly][r_in + k] = src[srcRow + r];
                }
            }
        }
    }
    barrier();

    uint c_in = lx * 4u;
    uint c2_0 = bc + c_in;
    uint r2 = br + ly;
    if (r2 < m) {
        uint dstRow = base1 + r2 * C;
        if (c2_0 + 4u <= C) {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                store_elem(dstRow + c2_0 + k, tile[c_in + k][ly]);
            }
        } else {
            [[unroll]] for (uint k = 0u; k < 4u; ++k) {
                uint c2 = c2_0 + k;
                if (c2 < C) {
                    store_elem(dstRow + c2, tile[c_in + k][ly]);
                }
            }
        }
    }
}
"""

# ---------------------------------------------------------------------------
# Zero-transpose gated activation shaders directly between ANE FP16 surfaces:
#   SwiGLU: dst[c, r] = f16(silu(f32(gate[c, r])) * f32(up[upChOff + c, r]))
#   GeGLU:  dst[c, r] = f16(gelu_tanh(f32(gate[c, r])) * f32(up[upChOff + c, r]))
# Block: (32, 8, 1). Grid: (ceil(m / 32), ceil(C / 8), 1).
# ---------------------------------------------------------------------------
GATED_ACT_SHADER = r"""#version 460
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

layout(binding = 0) readonly buffer Gate { float16_t gate[]; };
layout(binding = 1) readonly buffer Up { float16_t up[]; };
layout(binding = 2) writeonly buffer Dst { float16_t dst[]; };

layout(push_constant) uniform Params {
    uint m;
    uint C;
    uint gateStrideU16;
    uint upStrideU16;
    uint upChOff;
    uint dstStrideU16;
    uint base0;
    uint base1;
    uint base2;
};

void main() {
    uint r = gl_GlobalInvocationID.x;
    uint c = gl_GlobalInvocationID.y;
    if (r >= m || c >= C) {
        return;
    }
    float g = float(gate[base0 + c * gateStrideU16 + r]);
    float u = float(up[base1 + (upChOff + c) * upStrideU16 + r]);
#if ACT_MODE == 0
    float act = g / (1.0 + exp(-g));
#else
    float inner = 0.7978845608028654 * g * (1.0 + 0.044715 * g * g);
    if (!isnan(inner)) {
        inner = clamp(inner, -15.0, 15.0);
    }
    float act = 0.5 * g * (1.0 + tanh(inner));
#endif
    dst[base2 + c * dstStrideU16 + r] = float16_t(act * u);
}
"""

# ---------------------------------------------------------------------------
# Zero-transpose GELU-ERF directly between ANE FP16 surfaces:
#   dst[c, r] = f16(0.5 * x * (1 + erf(x / sqrt(2))))
# Uses the Abramowitz & Stegun rational approximation (max error < 1.5e-7).
# Block: (32, 8, 1). Grid: (ceil(m / 32), ceil(C / 8), 1).
# ---------------------------------------------------------------------------
GELU_ERF_SHADER = r"""#version 460
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

layout(binding = 0) readonly buffer Src { float16_t src[]; };
layout(binding = 1) writeonly buffer Dst { float16_t dst[]; };

layout(push_constant) uniform Params {
    uint m;
    uint C;
    uint srcStrideU16;
    uint dstStrideU16;
    uint base0;
    uint base1;
};

void main() {
    uint r = gl_GlobalInvocationID.x;
    uint c = gl_GlobalInvocationID.y;
    if (r >= m || c >= C) {
        return;
    }
    float x = float(src[base0 + c * srcStrideU16 + r]);
    float z = x * 0.7071067811865475;
    float sgn = (z < 0.0) ? -1.0 : 1.0;
    float a = abs(z);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float poly = t * (0.254829592
        + t * (-0.284496736
        + t * (1.421413741
        + t * (-1.453152027 + t * 1.061405429))));
    float erf_val = sgn * (1.0 - poly * exp(-a * a));
    float y = 0.5 * x * (1.0 + erf_val);
    dst[base1 + c * dstStrideU16 + r] = float16_t(y);
}
"""


# ---------------------------------------------------------------------------
# Row-major bias-add shaders: dst[r, c] += bias[c] (F32 / BF16 / FP16).
# Block: (32, 8, 1). Grid: (ceil(C / 32), min(ceil(m / 8), 65535), 1).
# ---------------------------------------------------------------------------
ADD_BIAS_SHADER = r"""#version 460
#if DST_FMT == 1
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#elif DST_FMT == 2
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif

layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z_id = 2) in;

#if DST_FMT == 0
layout(binding = 0) buffer Dst { float dst[]; };
layout(binding = 1) readonly buffer Bias { float bias[]; };
#elif DST_FMT == 1
layout(binding = 0) buffer Dst { uint16_t dst[]; };
layout(binding = 1) readonly buffer Bias { uint16_t bias[]; };
#else
layout(binding = 0) buffer Dst { float16_t dst[]; };
layout(binding = 1) readonly buffer Bias { float16_t bias[]; };
#endif

layout(push_constant) uniform Params {
    uint m;
    uint C;
    uint base0;
    uint base1;
};

void main() {
    uint c = gl_GlobalInvocationID.x;
    if (c >= C) {
        return;
    }
#if DST_FMT == 0
    float b = bias[base1 + c];
#elif DST_FMT == 1
    float b = uintBitsToFloat(uint(bias[base1 + c]) << 16u);
#else
    float b = float(bias[base1 + c]);
#endif
    uint stride = gl_NumWorkGroups.y * gl_WorkGroupSize.y;
    for (uint r = gl_GlobalInvocationID.y; r < m; r += stride) {
        uint idx = base0 + r * C + c;
#if DST_FMT == 0
        dst[idx] = dst[idx] + b;
#elif DST_FMT == 1
        float d = uintBitsToFloat(uint(dst[idx]) << 16u);
        uint u = floatBitsToUint(d + b);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[idx] = uint16_t((u >> 16u) | 0x0040u);
        } else {
            dst[idx] = uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
        }
#else
        float sum = float(dst[idx]) + b;
        if (!isnan(sum)) {
            sum = clamp(sum, -65504.0, 65504.0);
        }
        dst[idx] = float16_t(sum);
#endif
    }
}
"""


def compile_glsl(glslc: str, source: str, env: str, defines: dict, validate: bool = False) -> str:
    cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O', '-o', '-']
    for k, v in defines.items():
        cmd.append(f'-D{k}={v}')
    cmd.append('-')
    res = subprocess.run(cmd, input=source.encode(), stdout=subprocess.PIPE, check=True)
    binary = res.stdout
    if validate:
        subprocess.run(['spirv-val', '--target-env', env, '-'], input=binary, check=True)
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

    specs = [
        ("ane_pack_f32_to_f16", PACK_SHADER, {"SRC_FMT": 0}),
        ("ane_pack_bf16_to_f16", PACK_SHADER, {"SRC_FMT": 1}),
        ("ane_pack_f16_to_f16", PACK_SHADER, {"SRC_FMT": 2}),
        ("ane_unpack_f16_to_f32", UNPACK_SHADER, {"DST_FMT": 0}),
        ("ane_unpack_f16_to_bf16", UNPACK_SHADER, {"DST_FMT": 1}),
        ("ane_unpack_f16_to_f16", UNPACK_SHADER, {"DST_FMT": 2}),
        ("ane_swiglu_f16", GATED_ACT_SHADER, {"ACT_MODE": 0}),
        ("ane_geglu_f16", GATED_ACT_SHADER, {"ACT_MODE": 1}),
        ("ane_gelu_erf_f16", GELU_ERF_SHADER, {}),
        ("ane_add_bias_f32", ADD_BIAS_SHADER, {"DST_FMT": 0}),
        ("ane_add_bias_bf16", ADD_BIAS_SHADER, {"DST_FMT": 1}),
        ("ane_add_bias_f16", ADD_BIAS_SHADER, {"DST_FMT": 2}),
    ]

    workers = min(len(specs), max(1, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        compiled = list(pool.map(
            lambda item: (item[0], compile_glsl(glslc, item[1], 'vulkan1.2', item[2], validate)),
            specs,
        ))

    lines = [
        "// Generated by tools/ane_shaders.py. Do not edit by hand.",
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "namespace aurora::ane_spv {",
        "struct Shader { const uint32_t* words; size_t bytes; };",
    ]
    for name, words in compiled:
        lines.append(f"static constexpr uint32_t k_{name}[] = {{{words}}};")
        lines.append(f"static constexpr Shader {name} = {{k_{name}, sizeof(k_{name})}};")
    lines.append("} // namespace aurora::ane_spv")
    lines.append("")

    content = '\n'.join(lines)
    if not out_path.exists() or out_path.read_text() != content:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content)


if __name__ == '__main__':
    main()
