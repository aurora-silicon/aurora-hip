#!/usr/bin/env python3
"""Generate and validate Vulkan FlashAttention-2 prefill kernels."""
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
#define Input uvec4
#else
#define Input float16_t
#endif
layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;
layout(binding=0) readonly buffer Q { Input q[]; };
layout(binding=1) readonly buffer K { Input k[]; };
layout(binding=2) readonly buffer V { Input v[]; };
layout(binding=3) writeonly buffer O { float16_t o[]; };
layout(push_constant) uniform Params {
    uint n, groupSize, causal;
    float scale;
    uint tiles, total;
    uint q0, k0, v0, o0; // Descriptor prefixes appended by aurora::launch.
};
const float masked = -3.40282346e38;
"""

COOP = r"""
#define A coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define B coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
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
shared float16_t tile[max(BQ * STRIDE, D * VSTRIDE)];
shared float scratch[BQ * BK];
shared float16_t prob[BQ * (BK+8)];
shared float rebase[BQ];

void stage(uint i, uvec4 data, bool transpose) {
    uint y = i / (D/8), x = (i % (D/8)) * 8;
    for (int b = 0; b < 4; ++b) {
        f16vec2 pair = unpackFloat2x16(data[b]);
        for (int m = 0; m < 2; ++m) {
            uint col = x + 2*b + m;
            tile[transpose ? col * VSTRIDE + y : y * STRIDE + col] = pair[m];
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
    uint qbase = (head * n + first) * D;
    uint kvbase = (head / groupSize) * n * (D / 8);
    uint end = causal != 0 ? min(n, first + BQ) : n;
    uint limit = causal != 0 ? min(n, first + row + 1) : n;
    for (uint i = t; i < BQ * (D/8); i += NT)
        stage(i, q[q0 + qbase/8 + min(i, (n-first)*(D/8)-1)], false);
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
    uint last = n * (D/8) - 1;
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
            prob[row * (BK+8) + i * LANES + lane / 16] = float16_t(p);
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
    if (lane < 16) rebase[row] = 1.0 / mass;
    subgroupBarrier();
    for (int base = 0; base < D; base += BK) {
        for (int b = 0; b < BK/16; ++b)
            coopMatStore(result[base/16 + b], scratch, r * BK + b * 16, BK, ROW);
        subgroupBarrier();
        for (uint i = lane; i < 16 * BK; i += SG) {
            uint y = r + i / BK;
            if (first + y < n)
                o[o0 + qbase + y * D + base + i % BK] =
                    float16_t(scratch[r * BK + i] * rebase[y]);
        }
        subgroupBarrier();
    }
}
"""

PORTABLE = r"""
// No subgroup operations. Eight lanes share a query, two keys per lane.
// Store half vectors in shared memory and accumulate in FP32.
#define NT (BQ * 8)
shared f16vec4 qt[BQ * (D/4)], kt[BK * (D/4)], vt[BK * (D/4)];
shared float score[BQ * BK];

void main() {
    uint t = gl_LocalInvocationIndex;
    uint row = t / 8, lane = t % 8;
    uint index = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (index >= total) return;
    uint head = index / tiles;
    uint first = (index % tiles) * BQ;
    uint qbase = (head * n + first) * D;
    uint kvbase = (head / groupSize) * n * D;
    uint end = causal != 0 ? min(n, first + BQ) : n;
    uint limit = causal != 0 ? min(n, first + row + 1) : n;
    for (uint i = t; i < BQ * (D/4); i += NT) {
        uint x = q0 + qbase + i * 4;
        qt[i] = first + i / (D/4) < n ?
            f16vec4(q[x], q[x+1], q[x+2], q[x+3]) : f16vec4(0);
    }
    vec4 acc[D/32];
    for (int d = 0; d < D/32; ++d) acc[d] = vec4(0);
    float peak = masked, mass = 0;
    for (uint j = 0; j < end; j += BK) {
        for (uint i = t; i < BK * (D/4); i += NT) {
            uint x = k0 + kvbase + j * D + i * 4;
            uint y = v0 + kvbase + j * D + i * 4;
            bool valid = j + i / (D/4) < n;
            kt[i] = valid ? f16vec4(k[x], k[x+1], k[x+2], k[x+3]) : f16vec4(0);
            vt[i] = valid ? f16vec4(v[y], v[y+1], v[y+2], v[y+3]) : f16vec4(0);
        }
        barrier();
        vec2 s = vec2(0);
        for (int d = 0; d < D/4; ++d) {
            vec4 x = vec4(qt[row * (D/4) + d]);
            s.x += dot(x, vec4(kt[lane * (D/4) + d]));
            s.y += dot(x, vec4(kt[(lane+8) * (D/4) + d]));
        }
        score[row*BK + lane] = j+lane < limit ? s.x * scale : masked;
        score[row*BK + lane+8] = j+lane+8 < limit ? s.y * scale : masked;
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
    if (first + row < n)
        for (int d = 0; d < D/32; ++d)
            for (int i = 0; i < 4; ++i)
                o[o0 + qbase + row * D + 32*d + 4*lane + i] = float16_t(acc[d][i]/mass);
}
"""


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <glslc> <output.hpp>")
    glslc, path = sys.argv[1], Path(sys.argv[2])
    lines = ["// Generated by tools/flash_attn_shaders.py.", "#pragma once",
             "#include <cstdint>", "#include <cstddef>", "namespace aurora::flash_spv {",
             "struct Shader { const uint32_t* words; size_t bytes, shared; unsigned rows, threads; };"]
    for d in (64, 128):
        for sg in (0, 32, 64):
            if sg:
                bq, bk = 64, 32
                threads = sg * (bq // 16)
                tile = max(bq * (d + 8), d * (bk + 8)) * 2
                shared = tile + bq * (bk * 4 + (bk + 8) * 2 + 4)
                env = 'vulkan1.2'
            else:
                bq, bk = 16, 16
                threads = bq * 8
                shared = (bq + 2*bk) * d * 2 + bq * bk * 4
                env = 'vulkan1.1'
            if shared > 32768:
                sys.exit(f"D={d} SG={sg} uses {shared} bytes of shared memory")
            cmd = [glslc, '-fshader-stage=compute', f'--target-env={env}', '-O',
                   f'-DD={d}', f'-DSG={sg}', f'-DBQ={bq}', f'-DBK={bk}', '-o', '-', '-']
            source = HEADER + (COOP if sg else PORTABLE)
            binary = subprocess.check_output(cmd, input=source.encode())
            subprocess.run(['spirv-val', '--target-env', env, '-'], input=binary, check=True)
            name = f'd{d}_sg{sg}'
            words = [f'0x{x:08x}' for x, in struct.iter_unpack('<I', binary)]
            lines.append(f'static constexpr uint32_t code_{name}[] = {{')
            for start in range(0, len(words), 8):
                lines.append('    ' + ', '.join(words[start:start+8]) + ',')
            lines += ['};', f'static constexpr Shader {name} = {{code_{name}, '
                      f'sizeof(code_{name}), {shared}, {bq}, {threads}}};']
    lines.append('} // namespace aurora::flash_spv\n')
    text = '\n'.join(lines)
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


if __name__ == '__main__':
    main()
