#!/usr/bin/env python3
"""Lower a small subset of HIP kernels to Vulkan, preserving the host C++."""

import argparse
from dataclasses import dataclass, replace
import json
import math
import os
import operator
from pathlib import Path
import re
import struct
import subprocess


# Mask comments and literals without changing offsets in the source. The host
# compiler still sees the original spelling of everything outside the kernels.
NON_CODE = re.compile(
    r'//[^\n]*|/\*.*?\*/|R"(?P<tag>[^ ()\\\s]{0,16})\(.*?\)(?P=tag)"'
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S
)
IDENT = r'[a-zA-Z_]\w*'
# Keep grouping local to the attribute so matching a malformed declaration
# cannot consume a following kernel. Arithmetic is checked by integer_constant.
BOUND_EXPR = r'[^(){};]*'
for _ in range(4):
    BOUND_EXPR = rf'(?:[^(){{}};]|\({BOUND_EXPR}\))*'
BOUNDS = rf'__launch_bounds__\s*\({BOUND_EXPR}\)\s*'
SIGNATURE = re.compile(rf'__global__\s+(?:{BOUNDS})?void\s+(?:{BOUNDS})?'
                       rf'({IDENT})\s*\(([^()]*)\)\s*\{{')
FIXED_WIDTH = r'(?:std\s*::\s*)?u?int32_t'
INTEGER_TYPE = rf'int|unsigned(?:\s+int)?|{FIXED_WIDTH}'
TYPE = rf'float|{INTEGER_TYPE}'
# These source spellings denote *indices*, never 64-bit shader storage.
INDEX_TYPE = r'(?:(?:std\s*::\s*)?(?:size_t|u?int64_t)|(?:unsigned\s+)?long\s+long(?:\s+int)?)'
INDEX_WORD = re.compile(rf'\b{INDEX_TYPE}\b')
SCALAR_TYPES = {
    'float': 'float', 'int': 'int', 'int32_t': 'int', 'std::int32_t': 'int',
    'unsigned': 'unsigned', 'unsigned int': 'unsigned',
    'uint32_t': 'unsigned', 'std::uint32_t': 'unsigned',
}
COMPLEX_TYPES = ('hipFloatComplex', 'hipComplex', 'cuFloatComplex', 'cuComplex')
VECTORS = {
    **{name: 'vec2' for name in COMPLEX_TYPES},
    'half2': 'f16vec2', '__half2': 'f16vec2',
    'float2': 'vec2', 'float4': 'vec4', 'int2': 'ivec2',
    'int4': 'ivec4', 'uint2': 'uvec2', 'uint4': 'uvec4',
}
VECTOR_TYPE = '|'.join(VECTORS)
# AMD HIP represents x + iy as float2(x, y). Keep these as functions
# so a component formula never evaluates the caller's indices twice.
COMPLEX_OPS = {
    'hipCrealf': ('float', 1, 'a.x'),
    'hipCimagf': ('float', 1, 'a.y'),
    'hipConjf': ('float2', 1, 'vec2(a.x, -a.y)'),
    'hipCsqabsf': ('float', 1, 'dot(a, a)'),
    'hipCabsf': ('float', 1, 'sqrt(dot(a, a))'),
    'hipCaddf': ('float2', 2, 'a + b'),
    'hipCsubf': ('float2', 2, 'a - b'),
    'hipCmulf': ('float2', 2, 'vec2(a.x*b.x - a.y*b.y, a.y*b.x + a.x*b.y)'),
    'hipCdivf': ('float2', 2, 'vec2(dot(a, b), a.y*b.x - a.x*b.y) / dot(b, b)'),
    'hipCfmaf': ('float2', 3, 'vec2(-a.y*b.y + (a.x*b.x + c.x), a.x*b.y + (b.x*a.y + c.y))'),
}
COMPLEX_OPS.update({'cu' + op[3:]: spec for op, spec in COMPLEX_OPS.items()
                    if op != 'hipCsqabsf'})
# Packed half2 has the same four-byte stride as a scalar float.
MASKED_VECTOR_TYPES = set(VECTORS.values()) - {'f16vec2'}
HALF = ('half', '__half')
BFLOAT = ('hip_bfloat16', '__hip_bfloat16')
BFLOAT_TYPE = '|'.join(BFLOAT)
# Only storage accesses use 16-bit integers. Locals hold raw bits inside
# a struct so arithmetic requires an explicit conversion to float.
BFLOAT_GLSL = '''struct hipvk_bf { uint bits; };
hipvk_bf hipvk_bf_rn(float x) {
    uint u = floatBitsToUint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return hipvk_bf((u >> 16u) | 0x40u);
    return hipvk_bf((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}
float hipvk_bf_float(hipvk_bf x) { return uintBitsToFloat(x.bits << 16u); }
float hipvk_bf_float(int x) { return float(x); }
float hipvk_bf_float(uint x) { return float(x); }
float hipvk_bf_float(bool x) { return float(x); }
float hipvk_bf_float(float x) { return x; }'''
HALF_CONVERSIONS = {
    '__half2float': 'float', '__float2half': 'hipvk_half_rn', '__float2half_rn': 'hipvk_half_rn',
}
# An FP32 -> FP16 -> FP32 pair can fold to the original FP32 value. On
# RADV, packHalf2x16 also rounded towards zero. Construct the binary16
# bits for explicit narrowing, keeping ordinary half arithmetic native.
HALF_RN = '''float16_t hipvk_half_rn(float x) {
    uint bits = floatBitsToUint(x);
    uint sign_bit = (bits >> 16u) & 0x8000u;
    uint mag = bits & 0x7fffffffu;
    uint rounded;
    if (mag >= 0x47800000u) {
        // Infinity, overflow or a quiet NaN.
        rounded = mag > 0x7f800000u ? 0x7e00u : 0x7c00u;
    } else if (mag >= 0x38800000u) {
        // Normal numbers drop 13 fraction bits. Exactly halfway cases
        // round up only if the retained low bit is odd.
        rounded = (mag - 0x38000000u + 0xfffu + ((mag >> 13u) & 1u)) >> 13u;
    } else if (mag >= 0x33000000u) {
        // Subnormal results have a fixed exponent and no hidden bit.
        uint shift = 126u - (mag >> 23u);
        uint significand = 0x800000u | (mag & 0x7fffffu);
        uint bias = (1u << (shift - 1u)) - 1u;
        rounded = (significand + bias + ((significand >> shift) & 1u)) >> shift;
    } else {
        rounded = 0u;
    }
    return unpackFloat2x16(sign_bit | rounded).x;
}'''
# Keep operands as function parameters so a conversion or lane shuffle
# evaluates the source expression only once. Narrowing uses the same
# nearest-even conversion as scalar half.
PACKED_OPS = {
    '__hadd2': ('half2', ('half2', 'half2'), 'a + b'),
    '__hsub2': ('half2', ('half2', 'half2'), 'a - b'),
    '__hmul2': ('half2', ('half2', 'half2'), 'a * b'),
    '__h2div': ('half2', ('half2', 'half2'), 'a / b'),
    '__hneg2': ('half2', ('half2',), '-a'),
    '__hfma2': ('half2', ('half2', 'half2', 'half2'), 'fma(a, b, c)'),
    '__low2half': ('half', ('half2',), 'a.x'),
    '__high2half': ('half', ('half2',), 'a.y'),
    '__low2float': ('float', ('half2',), 'float(a.x)'),
    '__high2float': ('float', ('half2',), 'float(a.y)'),
    '__low2half2': ('half2', ('half2',), 'a.xx'),
    '__high2half2': ('half2', ('half2',), 'a.yy'),
    '__lows2half2': ('half2', ('half2', 'half2'), 'f16vec2(a.x, b.x)'),
    '__highs2half2': ('half2', ('half2', 'half2'), 'f16vec2(a.y, b.y)'),
    '__lowhigh2highlow': ('half2', ('half2',), 'a.yx'),
    '__halves2half2': ('half2', ('half', 'half'), 'f16vec2(a, b)'),
    '__half2half2': ('half2', ('half',), 'f16vec2(a)'),
    '__float2half2_rn': ('half2', ('float',), 'f16vec2(hipvk_half_rn(a))'),
    '__floats2half2_rn': ('half2', ('float', 'float'), 'f16vec2(hipvk_half_rn(a), hipvk_half_rn(b))'),
    '__float22half2_rn': ('half2', ('float2',), 'f16vec2(hipvk_half_rn(a.x), hipvk_half_rn(a.y))'),
    '__half22float2': ('float2', ('half2',), 'vec2(a)'),
}
DEVICE_MARKER = r'(?:(?:inline|static|__forceinline__)\s+)*__device__'
DEVICE_SIGNATURE = re.compile(
    rf'{DEVICE_MARKER}\s+(?:(?:inline|static|__forceinline__)\s+)*'
    rf'({TYPE}|{INDEX_TYPE}|{IDENT})\s+({IDENT})\s*\(([^()]*)\)\s*\{{'
)
SHARED = re.compile(
    rf'\b(extern\s+)?__shared__\s+({TYPE}|{IDENT})\s+({IDENT})'
    r'((?:\s*\[[^\[\];{}]*\])+)\s*;'
)
# Discard at most eight low bits before converting to binary32. The
# retained magnitude and its successor are exactly representable, even
# when rounding UINT_MAX up to 2^32. No FP64 or 64-bit integer needed.
INTEGER_TO_FLOAT = """
float hipvk_integer_float(uint bits, bool signedInput, uint mode) {
    bool negative = signedInput && (bits & 0x80000000u) != 0u;
    uint mag = negative ? 0u - bits : bits;
    if (mag < 0x1000000u) return negative ? -float(mag) : float(mag);
    uint shift = uint(findMSB(mag)) - 23u;
    uint unit = 1u << shift;
    uint tail = mag & (unit - 1u);
    uint high = mag >> shift;
    bool up = mode == 0u ? (2u * tail > unit || (2u * tail == unit && (high & 1u) != 0u))
                         : (tail != 0u && mode == (negative ? 1u : 2u));
    float value = float(high + uint(up)) * float(unit);
    return negative ? -value : value;
}
"""

# HIP's first-set position is one-based. GLSL returns -1 for zero in
# both bit searches. Always search unsigned bits for the highest set bit.
UNARY_OPS = {
    **{f'__{source}2float_{mode}': ('float', arg, f'hipvk_integer_float(uint({{}}), {signed}, {index}u)')
       for source, arg, signed in (('int', 'int', 'true'), ('uint', 'unsigned', 'false'))
       for index, mode in enumerate(('rn', 'rd', 'ru', 'rz'))},
    **{f'__float2{target}_{mode}': (result, 'float', f'{target}({op}({{}}))')
       for target, result in (('int', 'int'), ('uint', 'unsigned'))
       for mode, op in (('rn', 'roundEven'), ('rd', 'floor'), ('ru', 'ceil'), ('rz', 'trunc'))},
    'isnan': ('bool', 'float', '((floatBitsToUint({}) & 0x7fffffffu) > 0x7f800000u)'),
    'isinf': ('bool', 'float', '((floatBitsToUint({}) & 0x7fffffffu) == 0x7f800000u)'),
    'isfinite': ('bool', 'float', '((floatBitsToUint({}) & 0x7fffffffu) < 0x7f800000u)'),
    '__popc': ('unsigned', 'unsigned', 'uint(bitCount(uint({})))'),
    '__clz': ('int', 'int', '(31 - findMSB(uint({})))'),
    '__ffs': ('int', 'int', '(findLSB(uint({})) + 1)'),
    '__brev': ('unsigned', 'unsigned', 'bitfieldReverse(uint({}))'),
    '__float_as_int': ('int', 'float', 'floatBitsToInt({})'),
    '__float_as_uint': ('unsigned', 'float', 'floatBitsToUint({})'),
    '__int_as_float': ('float', 'int', 'intBitsToFloat({})'),
    '__uint_as_float': ('float', 'unsigned', 'uintBitsToFloat({})'),
}
# The AMD HIP SDK returns int for both low-word 24-bit products. Use
# unsigned multiplication after extraction to retain the low 32 bits even
# when a signed product would overflow. bitfieldExtract extends the sign
# of bit 23 when its first argument is a signed integer.
MULTIPLIES = {
    '__mulhi': ('int', 'int', 'int hi, lo; imulExtended(a, b, hi, lo); return hi;'),
    '__umulhi': ('unsigned', 'unsigned', 'uint hi, lo; umulExtended(a, b, hi, lo); return hi;'),
    '__mul24': ('int', 'int', 'return int(uint(bitfieldExtract(a, 0, 24)) * '
                             'uint(bitfieldExtract(b, 0, 24)));'),
    '__umul24': ('int', 'unsigned', 'return int((a & 0xffffffu) * (b & 0xffffffu));'),
}
# AMD's scalar amd_mixed_dot overloads pair eight four-bit lanes.
# The dot itself fits in 32 bits. Add the accumulator as unsigned bits
# so even the non-saturating signed operation wraps without overflow.
MIXED_DOT = """int hipvk_dot_sum(int delta, int acc, bool saturate) {
    int result = int(uint(acc) + uint(delta));
    if (saturate && delta > 0 && result < acc) return 2147483647;
    if (saturate && delta < 0 && result > acc) return int(0x80000000u);
    return result;
}
uint hipvk_dot_sum(uint delta, uint acc, bool saturate) {
    uint result = acc + delta;
    return saturate && result < acc ? 0xffffffffu : result;
}
int hipvk_mixed_dot(int a, int b, int acc, bool saturate) {
    int delta = 0;
    for (int bit = 0; bit < 32; bit += 4)
        delta += bitfieldExtract(a, bit, 4) * bitfieldExtract(b, bit, 4);
    return hipvk_dot_sum(delta, acc, saturate);
}
uint hipvk_mixed_dot(uint a, uint b, uint acc, bool saturate) {
    uint delta = 0u;
    for (int bit = 0; bit < 32; bit += 4)
        delta += bitfieldExtract(a, bit, 4) * bitfieldExtract(b, bit, 4);
    return hipvk_dot_sum(delta, acc, saturate);
}"""
# Distinct local types keep the packed vector overloads separate from
# ordinary int2/int4 vectors without requiring shaderInt8 or shaderInt16.
DOT_VECTORS = {
    'char4': ('signed char', 'int', 'ivec4', 8),
    'uchar4': ('unsigned char', 'unsigned', 'uvec4', 8),
    'short2': ('short', 'int', 'ivec2', 16),
    'ushort2': ('unsigned short', 'unsigned', 'uvec2', 16),
}


def dot_vector_glsl(name):
    _, kind, vec, bits = DOT_VECTORS[name]
    result = shader_type(kind)
    # The gfx11 OCKL implementation adds the two products as a 32-bit
    # word before applying saturation to the accumulator addition.
    if name == 'short2':
        delta = 'int(uint(p.x) + uint(p.y))'
    elif name == 'ushort2':
        delta = 'p.x + p.y'
    else:
        delta = 'p.x + p.y + p.z + p.w'
    return f"""
struct hipvk_{name} {{ {vec} lanes; }};
hipvk_{name} hipvk_make_{name}({vec} v) {{
    return hipvk_{name}(bitfieldExtract(v, 0, {bits}));
}}
{result} hipvk_mixed_dot(hipvk_{name} a, hipvk_{name} b, {result} acc, bool saturate) {{
    {vec} p = a.lanes * b.lanes;
    return hipvk_dot_sum({delta}, acc, saturate);
}}"""


# Average identities avoid both overflowing the sum and requiring Int64.
# Compare signed SAD operands before computing their distance modulo 2^32.
INTEGER_INTRINSICS = {
    **{name: (result, (kind, kind), expr) for name, (result, kind, expr) in MULTIPLIES.items()},
    '__hadd': ('int', ('int', 'int'), 'return (a & b) + ((a ^ b) >> 1);'),
    '__rhadd': ('int', ('int', 'int'), 'return (a | b) - ((a ^ b) >> 1);'),
    '__uhadd': ('unsigned', ('unsigned', 'unsigned'), 'return (a & b) + ((a ^ b) >> 1);'),
    '__urhadd': ('unsigned', ('unsigned', 'unsigned'), 'return (a | b) - ((a ^ b) >> 1);'),
    '__sad': ('unsigned', ('int', 'int', 'unsigned'),
              'return (a > b ? uint(a) - uint(b) : uint(b) - uint(a)) + c;'),
    '__usad': ('unsigned', ('unsigned', 'unsigned', 'unsigned'),
               'return (a > b ? a - b : b - a) + c;'),
    # HIP masks both controls independently. Keep GLSL's offset + count
    # within the word even when the requested field crosses its top bit.
    '__bitextract_u32': ('unsigned', ('unsigned',) * 3,
                         'uint offset = b & 31u; uint width = min(c & 31u, 32u - offset); '
                         'return bitfieldExtract(a, int(offset), int(width));'),
    '__bitinsert_u32': ('unsigned', ('unsigned',) * 4,
                        'uint offset = c & 31u; uint width = min(d & 31u, 32u - offset); '
                        'return bitfieldInsert(a, b, int(offset), int(width));'),
    # a is the low word and b the high word. Return the endpoints
    # separately so neither 32-bit shift can have a count of 32.
    '__funnelshift_l': ('unsigned', ('unsigned', 'unsigned', 'unsigned'),
                        'c &= 31u; if (c == 0u) return b; return (b << c) | (a >> (32u - c));'),
    '__funnelshift_lc': ('unsigned', ('unsigned', 'unsigned', 'unsigned'),
                         'if (c >= 32u) return a; if (c == 0u) return b; '
                         'return (b << c) | (a >> (32u - c));'),
    '__funnelshift_r': ('unsigned', ('unsigned', 'unsigned', 'unsigned'),
                        'c &= 31u; if (c == 0u) return a; return (a >> c) | (b << (32u - c));'),
    '__funnelshift_rc': ('unsigned', ('unsigned', 'unsigned', 'unsigned'),
                         'if (c >= 32u) return b; if (c == 0u) return a; '
                         'return (a >> c) | (b << (32u - c));'),
    '__byte_perm': ('unsigned', ('unsigned', 'unsigned', 'unsigned'), """
    uint result = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        uint index = (c >> (4u * i)) & 7u;
        uint word = index < 4u ? a : b;
        uint octet = (word >> (8u * (index & 3u))) & 255u;
        result |= octet << (8u * i);
    }
    return result;
"""),
}
# Above 2^23 every finite binary32 value is already integral. Keep
# infinity and NaN out of the arithmetic and preserve signed zero even
# on implementations that return +0 from trunc or roundEven.
ROUNDING = {
    'truncf': 'float result = trunc(mag);',
    'nearbyintf': 'float result = roundEven(mag);',
    'roundf': 'float result = trunc(mag); if (mag - result >= 0.5) result += 1.0;',
}
# Avoid subtracting nearly equal floats around zero. The degree-nine
# exponential series and the odd log series through z^15 both have
# truncation error below FP32 precision on the selected interval.
SPECIAL_MATH = {
    'expm1f': """float hipvk_expm1f(float x) {
    uint mag = floatBitsToUint(x) & 0x7fffffffu;
    if (mag < 0x33000000u || mag > 0x7f800000u) return x;
    if (mag == 0x7f800000u) return x < 0.0 ? -1.0 : x;
    if (mag > 0x3f000000u) return exp(x) - 1.0;
    float p = 1.0 / 362880.0;
    p = fma(x, p, 1.0 / 40320.0);
    p = fma(x, p, 1.0 / 5040.0);
    p = fma(x, p, 1.0 / 720.0);
    p = fma(x, p, 1.0 / 120.0);
    p = fma(x, p, 1.0 / 24.0);
    p = fma(x, p, 1.0 / 6.0);
    p = fma(x, p, 0.5);
    return fma(x * x, p, x);
}""",
    'log1pf': """float hipvk_log1pf(float x) {
    uint mag = floatBitsToUint(x) & 0x7fffffffu;
    if (mag < 0x33000000u || mag > 0x7f800000u) return x;
    if (x < -1.0) return uintBitsToFloat(0x7fc00000u);
    if (x == -1.0) return uintBitsToFloat(0xff800000u);
    if (mag == 0x7f800000u) return x;
    if (mag > 0x3f000000u) return log(1.0 + x);
    float z = x / (2.0 + x);
    float u = z * z;
    float p = 1.0 / 15.0;
    p = fma(u, p, 1.0 / 13.0);
    p = fma(u, p, 1.0 / 11.0);
    p = fma(u, p, 1.0 / 9.0);
    p = fma(u, p, 1.0 / 7.0);
    p = fma(u, p, 1.0 / 5.0);
    p = fma(u, p, 1.0 / 3.0);
    return (2.0 * z) * fma(u, p, 1.0);
}""",
    'sincosf': """void hipvk_sincosf(float x, out float s, out float c) {
    uint mag = floatBitsToUint(x) & 0x7fffffffu;
    if (mag >= 0x7f800000u) {
        s = uintBitsToFloat(0x7fc00000u);
        c = s;
    } else {
        // Reduce only nonnegative angles. Some devices round a tiny
        // negative input to a full turn, losing the entire sine.
        precise float reduced = x;
        if (abs(x) > 3.14159265 && abs(x) <= 262144.0) {
            // Split 2*pi into two dyadic terms and a small remainder.
            // Both leading products are exact for this range of turns.
            float turns = roundEven(x * 0.15915494309189535);
            reduced = x - turns * 6.28125;
            reduced = reduced - turns * 0.001953125;
            reduced = reduced + turns * 0.00001781782041352307;
        }
        float angle = abs(reduced);
        float value = angle < 0.000244140625 ? angle : sin(angle);
        s = uintBitsToFloat(floatBitsToUint(value) ^ (floatBitsToUint(reduced) & 0x80000000u));
        c = cos(angle);
    }
}""",
    'copysignf': """float hipvk_copysignf(float x, float y) {
    return uintBitsToFloat((floatBitsToUint(x) & 0x7fffffffu) |
                           (floatBitsToUint(y) & 0x80000000u));
}""",
}
# Keep the shader's floating-point mode intact. Typed helper arguments
# evaluate each operand once, even for the multi-step trig operations.
FAST_MATH = {
    '__saturatef': (1, """uint bits = floatBitsToUint(x);
    uint mag = bits & 0x7fffffffu;
    if (mag == 0u || mag > 0x7f800000u) return x;
    if ((bits & 0x80000000u) != 0u) return 0.0;
    return bits > 0x3f800000u ? 1.0 : x;"""),
    '__expf': (1, 'return exp(x);'),
    '__exp10f': (1, 'return exp2(x * 3.3219280948873623);'),
    '__logf': (1, 'return log(x);'),
    '__log2f': (1, 'return log2(x);'),
    '__log10f': (1, 'return log2(x) * 0.3010299956639812;'),
    '__fdividef': (2, 'return x / y;'),
    '__powf': (2, 'return pow(x, y);'),
    '__sinf': (1, 'float s, c; hipvk_sincosf(x, s, c); return s;'),
    '__cosf': (1, 'float s, c; hipvk_sincosf(x, s, c); return c;'),
    '__tanf': (1, 'float s, c; hipvk_sincosf(x, s, c); return s / c;'),
}
MATH = {
    **{name: 'hipvk_fast_' + name[2:] for name in FAST_MATH},
    '__sincosf': 'hipvk_sincosf',
    **{name: 'hipvk_' + name for name in SPECIAL_MATH},
    **{name: 'hipvk_' + name for name in ROUNDING},
    '__fsub_rn': 'hipvk_fsub_rn',
    'sqrtf': 'sqrt', 'rsqrtf': 'inversesqrt', 'sinf': 'sin', 'cosf': 'cos',
    'tanf': 'tan', 'fabsf': 'abs', 'expf': 'exp', 'exp2f': 'exp2',
    'logf': 'log', 'log2f': 'log2', 'powf': 'pow', 'floorf': 'floor',
    'ceilf': 'ceil', 'fminf': 'min', 'fmaxf': 'max', 'fmaf': 'fma',
}
RESTRICT = r'__restrict(?:__)?'


def argument_pattern(types):
    # Match template formals with the same grammar as concrete arguments.
    return re.compile(
        rf'(?:(const)\s+)?({types})\b\s*(?:(const)\b\s*)?(?P<qualifier>[*&])?\s*'
        rf'(?:({RESTRICT})\s+)?({IDENT})(?P<array>\s*\[\s*(?:[1-9][0-9]*[uU]?)?\s*\])?')


ARG_TYPES = rf'{TYPE}|{INDEX_TYPE}|half|__half|{BFLOAT_TYPE}|{VECTOR_TYPE}'
ARGUMENT = argument_pattern(ARG_TYPES)
COUNTER_OPS = {
    'atomicInc': 'expected >= limit ? 0u : expected + 1u',
    'atomicDec': '(expected == 0u || expected > limit) ? limit : expected - 1u',
}
# On a mixed dynamic array the backing word is unsigned. Compare its
# signed interpretation, but preserve every bit in the CAS itself.
SIGNED_EXTREMA = {
    'atomicMin': 'uint(min(int(expected), int(limit)))',
    'atomicMax': 'uint(max(int(expected), int(limit)))',
}
CAS_UPDATES = {**COUNTER_OPS, **SIGNED_EXTREMA}
ATOMICS = {
    **{name: 'hipvk_' + name for name in COUNTER_OPS},
    'atomicAdd': 'atomicAdd', 'atomicSub': 'atomicAdd',
    'atomicMin': 'atomicMin', 'atomicMax': 'atomicMax',
    'atomicAnd': 'atomicAnd', 'atomicOr': 'atomicOr', 'atomicXor': 'atomicXor',
    'atomicExch': 'atomicExchange', 'atomicCAS': 'atomicCompSwap',
}
# Keep the two device-scope memory classes in one call so a conditional
# fence never orders one class unconditionally. Neither is a rendezvous.
FENCES = {'__threadfence_block': 'groupMemoryBarrier', '__threadfence': 'hipvk_device_fence'}
DEVICE_FENCE = """void hipvk_device_fence() {
    memoryBarrierBuffer();
    memoryBarrierShared();
}"""
BLOCK_VOTES = ('__syncthreads_count', '__syncthreads_and', '__syncthreads_or')
# The predicate is a function argument, evaluated exactly once before any
# thread can enter the vote. The final barrier protects late readers from
# the next vote resetting the same counter, including in a loop.
BLOCK_COUNT = """shared uint hipvk_vote_total;
uint hipvk_block_count(bool predicate) {
    if (gl_LocalInvocationIndex == 0u)
        hipvk_vote_total = 0u;
    groupMemoryBarrier();
    barrier();
    if (predicate)
        atomicAdd(hipvk_vote_total, 1u);
    barrier();
    uint result = hipvk_vote_total;
    barrier();
    return result;
}"""
VOTES = {'__all': 'subgroupAll', '__any': 'subgroupAny', '__ballot': 'subgroupBallot'}
BALLOT_LOCAL = re.compile(
    rf'\b(?:uint64_t|unsigned\s+long\s+long|auto)\s+({IDENT})\s*=\s*(?=__ballot\s*\()')
SHUFFLES = {'__shfl': 'index', '__shfl_xor': 'xor', '__shfl_up': 'up', '__shfl_down': 'down'}
BUILTINS = {
    'blockIdx': 'gl_WorkGroupID',
    'blockDim': 'gl_WorkGroupSize',
    'threadIdx': 'gl_LocalInvocationID',
    'gridDim': 'gl_NumWorkGroups',
}


@dataclass(frozen=True)
class Argument:
    declaration: str
    name: str
    shader_type: str
    pointer: bool
    readonly: bool
    reference: bool = False
    wide: bool = False


@dataclass(frozen=True)
class DeviceHelper:
    args: tuple
    code: str
    body: str = ''  # Pointer helpers are lowered after the kernel binds descriptors.
    result: str = ''


@dataclass(frozen=True)
class Storage:
    shader_type: str
    offset: str = ''  # Absolute element offset including the launch subview.
    readonly: bool = False
    buffer: str = ''  # GLSL descriptor member shared by all derived pointers.
    alias: bool = False
    extents: tuple = (None,)  # Descriptors and dynamic arrays have no static bound.
    float_atomic: bool = False
    shared_name: str = ''  # Dynamic aliases share one GLSL workgroup array.
    encoded_shared: bool = False  # Mixed-type aliases store raw uint bits.

    @property
    def rank(self):
        return len(self.extents)


@dataclass(frozen=True)
class KernelInfo:
    static_bytes: int
    dynamic: bool
    half_mask: int
    needs_half: bool
    subgroup_ops: int
    min_warp_size: int
    vec2_mask: int
    vec4_mask: int
    max_threads: int = 0


def type_spelling(kind):
    return re.sub(r'\s*::\s*', '::', ' '.join(kind.split()))


def index_type(kind):
    spelling = type_spelling(kind).removeprefix('std::')
    return 'int' if spelling in ('int64_t', 'long long', 'long long int') else 'unsigned'


def shader_type(kind):
    if kind in VECTORS:
        return VECTORS[kind]
    if kind in BFLOAT:
        return 'uint16_t'
    if kind in HALF:
        return 'float16_t'
    scalar = SCALAR_TYPES[type_spelling(kind)]
    return 'uint' if scalar == 'unsigned' else scalar


def arguments(params, *, helper=False, structs=()):
    if helper and not params.strip():
        return []
    result = []
    pattern = argument_pattern(rf'{ARG_TYPES}|{"|".join(structs)}') if helper and structs else ARGUMENT
    for declaration in params.split(','):
        declaration = declaration.strip()
        match = pattern.fullmatch(declaration)
        if not match:
            raise ValueError(f'unsupported kernel argument {declaration!r}')
        leading, kind, trailing, qualifier, restrict, name, array = match.groups()
        const = leading or trailing
        if (leading and trailing) or name == 'const' or re.fullmatch(RESTRICT, name):
            raise ValueError(f'invalid argument qualifiers in {declaration!r}')
        if restrict and qualifier != '*':
            raise ValueError('__restrict__ must follow the pointer star')
        if array:
            if helper:
                raise ValueError('use explicit pointers or scalar arguments in device helpers')
            if qualifier:
                raise ValueError('arrays of pointers and references are unsupported')
            # HIP function parameters declared as T a[] or T a[N] decay
            # to T*. A written bound adds no storage or launch arguments.
            qualifier = '*'
            declaration = ('const ' if const else '') + f'{kind}* {name}'
        pointer, reference = qualifier == '*', qualifier == '&'
        if reference and (not helper or const):
            raise ValueError('only writable device helper references are supported')
        if kind in BFLOAT and not pointer:
            raise ValueError('bfloat16 parameters must be pointers')
        if kind in HALF and not pointer:
            raise ValueError('half parameters must be pointers')
        if kind in VECTORS and not pointer:
            raise ValueError('vector parameters must be pointers')
        if (name == 'warpSize' or name in HALF + BFLOAT or name in VECTORS or name in BUILTINS or
                name.startswith('hipvk_') or any(a.name == name for a in result)):
            raise ValueError(f'duplicate or reserved argument name {name!r}')
        wide = bool(INDEX_WORD.fullmatch(kind))
        if (wide or kind in structs) and qualifier:
            raise ValueError('indices and structs must be passed by value')
        target = 'v_' + kind if kind in structs else shader_type(index_type(kind) if wide else kind)
        result.append(Argument(declaration, name, target, pointer, bool(const), reference, wide))
    if not helper and not any(a.pointer for a in result):
        raise ValueError('a kernel needs at least one buffer')
    return result


def validate_source(prefix, kernel):
    """Reject code whose meaning depends on a preprocessing step we skip."""
    if '#' in kernel or '\\\n' in kernel:
        raise ValueError('preprocessing inside a kernel is unsupported')
    if re.search(r'\b(?:(?:dynamic|const|reinterpret)_cast|sizeof|alignof|decltype|new|delete)\b', kernel):
        raise ValueError('unsupported kernel expression or named cast')

    # Handle the conventional file-wide include guard separately. Other #if
    # blocks around a kernel could select a different definition on the host.
    prefix = re.sub(r'\\\r?\n', '', prefix)
    guard = re.match(
        rf'\s*(?:#\s*pragma\s+once\s+)?#\s*(?:ifndef\s+|if\s*!\s*defined\s*\(?\s*)'
        rf'({IDENT})[ \t]*\)?\s*#\s*define\s+\1\b[^\n]*\n', prefix)
    nesting = 0
    macros = set()
    if guard:
        macros.add(guard[1])
        prefix = prefix[guard.end():]
    for directive in re.finditer(rf'^[ \t]*#\s*(\w+)[ \t]*({IDENT})?[^\n]*', prefix, re.M):
        op, name = directive.groups()
        if directive.end() == len(prefix):
            raise ValueError('kernel in a preprocessor directive')
        if op in ('if', 'ifdef', 'ifndef'):
            nesting += 1
        elif op in ('else', 'elif') and not nesting:
            raise ValueError('kernel inside conditional compilation')
        elif op == 'endif':
            nesting = max(0, nesting - 1)
        elif op == 'define':
            macros.add(name)
        elif op == 'undef' and not nesting:
            macros.discard(name)
    if nesting:
        raise ValueError('kernel inside conditional compilation')
    for token in re.findall(IDENT, kernel):
        if token in macros:
            raise ValueError(f'kernel references preprocessor macro {token}')


def clang_preamble():
    # Keep the validation independent of AMD headers and device libraries.
    lines = [
        '#define __global__ __attribute__((global))',
        '#define __launch_bounds__(...)',
        '#define __shared__ __attribute__((shared))',
        '#define __device__ __attribute__((device))',
        '#define __forceinline__ inline',
        'using int32_t = int;',
        'using uint32_t = unsigned int;',
        'using size_t = __SIZE_TYPE__;',
        'using int64_t = __INT64_TYPE__;',
        'using uint64_t = __UINT64_TYPE__;',
        'namespace std { using ::int32_t; using ::uint32_t; using ::size_t; using ::int64_t; using ::uint64_t; }',
        'template<class P> __device__ unsigned long long __ballot(P);',
        'template<class P> __device__ int __any(P);',
        'template<class P> __device__ int __all(P);',
        'using __half = _Float16;',
        'using half = __half;',
        'using __hip_bfloat16 = __bf16;',
        'using hip_bfloat16 = __hip_bfloat16;',
        '__device__ float __bfloat162float(__hip_bfloat16);',
        '__device__ __hip_bfloat16 __float2bfloat16(float);',
        '__device__ __hip_bfloat16 __float2bfloat16_rn(float);',
        '__device__ float __half2float(__half);',
        '__device__ __half __float2half(float);',
        '__device__ __half __float2half_rn(float);',
        'struct hipvk_dim { unsigned x, y, z; };',
        'extern __device__ const hipvk_dim threadIdx, blockIdx, blockDim, gridDim;',
        'extern __device__ const int warpSize;',
        '__device__ void __syncthreads();',
        *(f'__device__ void {name}();' for name in FENCES),
        '__device__ float atomicAdd(float*, float);',
        '__device__ float atomicExch(float*, float);',
    ]
    for kind in ('float', 'int', 'unsigned'):
        lines.append(f'__device__ {kind} __ldg(const {kind}*);')
    for name in BLOCK_VOTES:
        lines.append(f'template<class P> __device__ int {name}(P);')
    # Clang's extended vector type supports the same xyzw component
    # selections as the GLSL generated for device code.
    for name in VECTORS:
        if name in COMPLEX_TYPES:
            continue
        if name == '__half2':
            continue
        kind = 'unsigned' if name.startswith('uint') else name[:-1]
        count = int(name[-1])
        lines.append(f'typedef {kind} {name} __attribute__((ext_vector_type({count})));')
        lines.append(f'__device__ {name} make_{name}({", ".join([kind] * count)});')
    for name in COMPLEX_TYPES:
        lines.append(f'using {name} = float2;')
        lines.append(f'__device__ {name} make_{name}(float, float);')
    for name, (result, arity, _) in COMPLEX_OPS.items():
        lines.append(f'__device__ {result} {name}({", ".join(["float2"] * arity)});')
    # Clang extended vectors have no two-argument C++ constructor. In
    # expressions the HIP constructor has the signature of make_half2.
    lines.extend(['using __half2 = half2;',
                  '#define __half2(...) make_half2(__VA_ARGS__)',
                  '#define half2(...) make_half2(__VA_ARGS__)'])
    for name, (result, params, _) in PACKED_OPS.items():
        lines.append(f'__device__ {result} {name}({", ".join(params)});')
    for name, (lane, kind, _, bits) in DOT_VECTORS.items():
        count = 32 // bits
        lines.append(f'typedef {lane} {name} __attribute__((ext_vector_type({count})));')
        lines.append(f'__device__ {name} make_{name}({", ".join([kind] * count)});')
        lines.append(f'__device__ {kind} amd_mixed_dot({name}, {name}, {kind}, bool);')
    lines.append('__device__ float amd_mixed_dot(half2, half2, float, bool);')
    for kind in ('int', 'unsigned'):
        lines.append(f'__device__ {kind} amd_mixed_dot({kind}, {kind}, {kind}, bool);')
    for name in ATOMICS:
        kinds = ('unsigned',) if name in COUNTER_OPS else ('int', 'unsigned')
        for kind in kinds:
            values = f'{kind}, {kind}' if name == 'atomicCAS' else kind
            lines.append(f'__device__ {kind} {name}({kind}*, {values});')
    for name in SHUFFLES:
        for kind in ('float', 'int', 'unsigned'):
            lines.append(f'template<class I> __device__ {kind} {name}({kind}, I);')
            lines.append(f'template<class I, class W> __device__ {kind} {name}({kind}, I, W);')
    for name, (result, arg, _) in UNARY_OPS.items():
        lines.append(f'__device__ {result} {name}({arg});')
    for name, (result, params, _) in INTEGER_INTRINSICS.items():
        lines.append(f'__device__ {result} {name}({", ".join(params)});')
    lines.append('__device__ int __ffs(unsigned);')
    for name in MATH:
        if name in ('sincosf', '__sincosf'):
            lines.append(f'__device__ void {name}(float, float*, float*);')
            continue
        if name in FAST_MATH:
            arity = FAST_MATH[name][0]
        else:
            arity = {'copysignf': 2, '__fsub_rn': 2, 'fmaf': 3,
                     'powf': 2, 'fminf': 2, 'fmaxf': 2}.get(name, 1)
        lines.append(f'__device__ float {name}({", ".join(["float"] * arity)});')
    return '\n'.join(lines) + '\n'


def check_ast(node, array_element=False, constants=None, pointer_context=False, structs=()):
    if constants is None:
        constants = set()
    if node.get('kind') in ('TypeAliasDecl', 'TypedefDecl'):
        # resolve_aliases checks scope, names and the complete type spelling.
        return
    if node.get('kind') == 'VarDecl' and node.get('constexpr'):
        # fold_constants validates the whole initializer and limits both
        # signed and unsigned values to the range shared by int and uint.
        constants.add(node['id'])
        return
    kind = node.get('kind')
    children = node.get('inner', [])
    typ = node.get('type', {}).get('qualType', '')
    pod = typ.removeprefix('const ').split('[')[0] in structs
    if not (pod and kind in ('CXXConstructExpr', 'CXXOperatorCallExpr', 'CXXTemporaryObjectExpr',
                             'MaterializeTemporaryExpr', 'CXXBindTemporaryExpr', 'ExprWithCleanups')) and kind not in {
        None, 'FunctionDecl', 'ParmVarDecl', 'CompoundStmt', 'DeclStmt', 'VarDecl',
        'CUDAGlobalAttr', 'CUDADeviceAttr', 'CUDASharedAttr', 'NoDebugAttr', 'ImplicitCastExpr',
        'CXXFunctionalCastExpr', 'CStyleCastExpr', 'CXXStaticCastExpr',
        'ArraySubscriptExpr', 'DeclRefExpr', 'MemberExpr',
        'ExtVectorElementExpr',
        'UnaryOperator', 'BinaryOperator', 'CompoundAssignOperator', 'ParenExpr',
        'IntegerLiteral', 'FloatingLiteral', 'ConditionalOperator', 'CallExpr',
        'IfStmt', 'ForStmt', 'WhileStmt', 'DoStmt', 'BreakStmt', 'ContinueStmt',
        'CXXBoolLiteralExpr', 'ReturnStmt', 'NullStmt', 'InitListExpr', 'ImplicitValueInitExpr',
    }:
        raise ValueError(f'unsupported HIP AST expression {kind} ({typ})')
    if kind == 'InitListExpr' and not pod and not typ.endswith(']'):
        raise ValueError('initializer lists are only supported for local arrays')
    if kind in ('IntegerLiteral', 'FloatingLiteral') and typ not in ('int', 'unsigned int', 'float'):
        raise ValueError(f'unsupported {typ} literal, use 32-bit values and an f suffix for floats')
    if kind == 'BinaryOperator' and node.get('opcode') == ',':
        raise ValueError('comma expressions are unsupported')
    if kind in ('BinaryOperator', 'UnaryOperator', 'CompoundAssignOperator'):
        if '*' in typ and node.get('opcode') != '&' and not (
                node.get('opcode') in ('=', '+=') or
                pointer_context and kind == 'BinaryOperator' and node.get('opcode') == '+'):
            raise ValueError('pointer arithmetic is unsupported')
    if kind == 'ImplicitCastExpr' and not node.get('isPartOfExplicitCast'):
        cast = node['castKind']
        operand = children[0]
        while operand.get('kind') == 'ParenExpr' or operand.get('castKind') == 'LValueToRValue':
            operand = operand['inner'][0]
        literal = cast == 'IntegralCast' and (operand.get('kind') == 'IntegerLiteral'
                                              or operand.get('referencedDecl', {}).get('id') in constants)
        # Clang already rejects narrowing list initializers. Accept the
        # standard float array idiom {0} without relaxing ordinary casts.
        if array_element and cast in ('IntegralToFloating', 'IntegralCast'):
            literal = True
        if cast == 'IntegralCast' and (INDEX_WORD.fullmatch(typ) or
                                       INDEX_WORD.fullmatch(operand.get('type', {}).get('qualType', ''))):
            literal = True
        if not literal and cast not in ('LValueToRValue', 'ArrayToPointerDecay',
                                        'FunctionToPointerDecay', 'NoOp', 'VectorSplat'):
            raise ValueError(f'unsupported implicit {cast}, use an explicit constructor conversion')
    # Pointer sums are legal only as arguments or initializers/updates.
    # The lowering pass checks the descriptor, type and operation at each use.
    pointer = kind == 'CallExpr' or ('*' in typ and (kind == 'VarDecl' or node.get('opcode') == '='))
    # For partially initialized arrays Clang puts the explicit elements
    # alongside the implicit filler in array_filler instead of inner.
    for child in children + node.get('array_filler', []):
        check_ast(child, kind == 'InitListExpr', constants, pointer, structs)


def validate_clang(kernel, name, previous, helper, structs=()):
    # Parsing each definition with only its predecessors in scope also
    # enforces C++ declaration order for nested calls.
    prefix = clang_preamble() + '\n'.join(previous) + '\n#line 1 "kernel.hip"\n'
    attr = 'CUDADeviceAttr' if helper else 'CUDAGlobalAttr'
    result = subprocess.run(
        ['clang++', '-std=c++17', '-x', 'hip', '--cuda-host-only', '-nogpuinc',
         '-nogpulib', '-Werror=return-type', '-fsyntax-only', '-Xclang', '-ast-dump=json', '-'],
        input=prefix + kernel, capture_output=True, text=True)
    if result.returncode:
        raise ValueError('Clang rejected HIP kernel\n' + result.stderr.strip())
    ast = json.loads(result.stdout)
    for node in ast['inner']:
        if node.get('kind') == 'FunctionDecl' and node.get('name') == name and any(
                item.get('kind') == attr for item in node.get('inner', [])):
            check_ast(node, structs=structs)
            return
    raise ValueError('Clang did not find a HIP kernel definition')


def call_arguments(body, start, name):
    # Split only at commas belonging to this call. A value or selector may
    # contain pointer indexing, helper calls or another shuffle.
    opening = re.compile(r'\s*\(').match(body, start)
    if not opening:
        raise ValueError(f'{name} requires a call')
    first = opening.end()
    depth = 0
    args = []
    for pos in range(first, len(body)):
        ch = body[pos]
        if not depth and ch in ',)':
            args.append(body[first:pos].strip())
            if ch == ')':
                break
            first = pos + 1
        elif ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth -= 1
    else:
        raise ValueError(f'unterminated {name} call')
    return args, pos + 1


def atomic_address(text, storage):
    # Bare array pointers address their first element. All other addresses
    # must index a complete element, including every shared array dimension.
    if text in storage and storage[text].rank == 1:
        return text + '[0]', storage[text]
    address = re.match(rf'&\s*({IDENT})\s*(?=\[)', text)
    if not address or address[1] not in storage:
        raise ValueError('expected a buffer pointer or &array[index]')
    target = storage[address[1]]
    depth = rank = 0
    for char in text[address.end():]:
        if char == '[':
            if depth == 0:
                rank += 1
            depth += 1
        elif depth == 0 and not char.isspace():
            raise ValueError('unexpected expression after atomic address')
        elif char == ']':
            depth -= 1
    if depth or rank != target.rank or re.search(r'\[\s*\]', text):
        raise ValueError('atomic address must index one complete element')
    return text[1:].strip(), target


def ldg_call(body, start, storage, helpers, masks):
    args, end = call_arguments(body, start, '__ldg')
    error = '__ldg expects ptr, &ptr[index] or ptr + offset'
    if len(args) != 1:
        raise ValueError(error)
    address = args[0]
    direct = re.fullmatch(rf'({IDENT})(?:\s*\+(?!\+)\s*(.+))?', address, re.S)
    indexed = re.match(rf'&\s*({IDENT})\s*(?=\[)', address)
    if direct:
        name, index = direct[1], direct[2] or '0'
        # Pointer addition binds more tightly than shifts, comparisons
        # and bitwise operators. Require parentheses for compound offsets.
        depth = 0
        for ch in index:
            depth += (ch in '([') - (ch in ')]')
            if depth < 0 or (not depth and ch in '+-<>=&|^?:,'):
                raise ValueError('__ldg: parenthesize a compound pointer offset')
        if depth or not index.strip():
            raise ValueError(error)
    elif indexed:
        name = indexed[1]
        if cast_group(address, indexed.end(), label='__ldg') != len(address):
            raise ValueError(error)
        index = address[indexed.end() + 1:-1]
    else:
        raise ValueError(error)
    target = storage.get(name)
    if (not target or not target.offset or not target.readonly
            or target.shader_type not in ('float', 'int', 'uint')):
        raise ValueError('__ldg requires a const float, int or unsigned kernel buffer')
    if (body[:start - len('__ldg')].rstrip().endswith(('++', '--'))
            or re.match(r'\s*(?:\+\+|--|=(?!=)|(?:[+*/%&|^-]|<<|>>)=)', body[end:])):
        raise ValueError('__ldg returns a value and cannot be assigned to')
    # Reuse ordinary descriptor indexing, including for nested gathers.
    return lower_body(f'{name}[{index}]', storage, helpers, masks), end


def float_atomic_helper(name, offset, rank=1):
    # Pass each axis by value so retries do not repeat index side effects.
    extra = [f'i{axis}' for axis in range(1, rank)]
    parameters = ''.join(f', uint {axis}' for axis in extra)
    address = f'v_{name}[index]' + ''.join(f'[{axis}]' for axis in extra)
    # Start by expecting +0, so the common zero-initialized case takes
    # one atomic and no racing plain load. Compare bits, never floats:
    # NaNs must terminate and signed zeros must remain distinguishable.
    return f"""float hipvk_atomic_add_{name}(uint element{parameters}, float delta) {{
    uint index = {offset} + element;
    uint observed = 0u;
    uint expected;
    do {{
        expected = observed;
        uint desired = floatBitsToUint(uintBitsToFloat(expected) + delta);
        observed = atomicCompSwap({address}, expected, desired);
    }} while (observed != expected);
    return uintBitsToFloat(expected);
}}"""


def cas_update_helper(operation, name, target):
    # GLSL atomics need an actual buffer or shared lvalue. A function with
    # an inout parameter would operate on a private copy instead. Pass the
    # indices by value so retries never repeat caller-side effects.
    indices = [f'i{axis}' for axis in range(target.rank)]
    parameters = ', '.join('uint ' + index for index in indices)
    if target.offset:
        indices[0] = f'{target.offset} + {indices[0]}'
    base = target.buffer or f'v_{target.shared_name or name}'
    address = base + ''.join(f'[{index}]' for index in indices)
    return f"""uint hipvk_{operation}_{name}({parameters}, uint limit) {{
    uint observed = 0u;
    uint expected;
    do {{
        expected = observed;
        uint desired = {CAS_UPDATES[operation]};
        observed = atomicCompSwap({address}, expected, desired);
    }} while (observed != expected);
    return expected;
}}"""


def atomic_call(body, start, name, storage, helpers, masks):
    args, end = call_arguments(body, start, name)
    arity = 3 if name == 'atomicCAS' else 2
    if len(args) != arity or not all(args):
        raise ValueError(f'{name} requires {arity} arguments')
    address, target = atomic_address(args[0], storage)
    if target.alias:
        raise ValueError('atomics require the original kernel buffer')
    if name in COUNTER_OPS:
        if target.readonly or target.shader_type != 'uint':
            raise ValueError(f'{name} requires a writable unsigned 32-bit address')
        pointer = address.split('[', 1)[0].strip()
        indices = checked_indices(address, len(pointer), pointer, target)
        operands = [f'uint({lower_body(expr, storage, helpers, masks)})'
                    for expr in [*indices, args[1]]]
        return f'{ATOMICS[name]}_{pointer}({", ".join(operands)})', end
    if target.shader_type == 'float':
        if name not in ('atomicAdd', 'atomicExch') or not target.float_atomic or target.readonly:
            raise ValueError(f'{name}: expected atomicAdd or atomicExch on a writable float buffer or shared array')
        pointer = address.split('[', 1)[0].strip()
        indices = checked_indices(address, len(pointer), pointer, target)
        axes = [f'uint({lower_body(index, storage, helpers, masks)})' for index in indices]
        delta = lower_body(args[1], storage, helpers, masks)
        base = target.shared_name or pointer
        if name == 'atomicExch':
            if target.offset:
                axes[0] = f'{target.offset} + {axes[0]}'
            raw = f'v_{base}' + ''.join(f'[{axis}]' for axis in axes)
            return f'uintBitsToFloat(atomicExchange({raw}, floatBitsToUint(float({delta}))))', end
        return f'hipvk_atomic_add_{base}({", ".join(axes)}, float({delta}))', end
    if target.readonly or target.shader_type not in ('int', 'uint'):
        raise ValueError(f'{name} requires a writable 32-bit integer address')
    if target.encoded_shared:
        # Signed add/sub and bitwise operations have identical low bits
        # in unsigned arithmetic. Only extrema require signed comparisons.
        pointer = address.split('[', 1)[0].strip()
        index, = checked_indices(address, len(pointer), pointer, target)
        index = lower_body(index, storage, helpers, masks)
        values = [f'uint({lower_body(arg, storage, helpers, masks)})' for arg in args[1:]]
        if name in SIGNED_EXTREMA:
            return f'int(hipvk_{name}_{pointer}(uint({index}), {values[0]}))', end
        if name == 'atomicSub':
            values[0] = '0u - ' + values[0]
        raw = f'v_{target.shared_name}[{index}]'
        return f'int({ATOMICS[name]}({raw}, {", ".join(values)}))', end
    args[0] = address
    operands = [lower_body(arg, storage, helpers, masks) for arg in args]
    if name == 'atomicSub':
        # Negate in unsigned arithmetic, including when subtracting INT_MIN.
        delta = f'0u - uint({operands[1]})'
        operands[1] = f'int({delta})' if target.shader_type == 'int' else delta
    return f'{ATOMICS[name]}({", ".join(operands)})', end


def shuffle_call(body, start, name, storage, helpers, masks):
    args, end = call_arguments(body, start, name)
    if len(args) not in (2, 3) or not all(args):
        raise ValueError(f'expected {name}(value, selector[, width])')
    width = args[2] if len(args) == 3 else 'warpSize'
    if width == 'warpSize':
        width = 'native'
    elif re.fullmatch(r'(?:1|2|4|8|16|32|64|128)[uU]?', width):
        width = width.rstrip('uU')
    else:
        raise ValueError(f'{name} width must be warpSize or a power-of-two literal from 1 to 128')
    value, selector = (lower_body(expr, storage, helpers, masks) for expr in args[:2])
    lane = f'hipvk_lane_{SHUFFLES[name]}_{width}(uint({selector}))'
    return f'subgroupShuffle({value}, {lane})', end


def shuffle_lane(mode, width):
    # Compute a valid source before the collective. Lanes at an up/down
    # boundary still participate so other invocations can read their values.
    size = 'gl_SubgroupSize' if width == 'native' else width + 'u'
    source = {
        'index': '(lane - local_lane) + (selector & (width - 1u))',
        'xor': 'selector < width ? lane ^ selector : lane',
        'up': 'selector <= local_lane ? lane - selector : lane',
        'down': 'selector < width - local_lane ? lane + selector : lane',
    }[mode]
    return f"""uint hipvk_lane_{mode}_{width}(uint selector) {{
    uint lane = gl_SubgroupInvocationID;
    uint width = {size};
    uint local_lane = lane & (width - 1u);
    return {source};
}}"""


def vote_call(body, start, name, storage, helpers, masks):
    args, end = call_arguments(body, start, name)
    if len(args) != 1 or not args[0]:
        raise ValueError(f'expected {name}(predicate)')
    predicate = lower_body(args[0], storage, helpers, masks)
    if name in BLOCK_VOTES:
        # HIP takes an int predicate. Count failures for AND, so neither
        # operation needs the (potentially multidimensional) workgroup size.
        test = f'bool(int({predicate}))'
        if name == '__syncthreads_and':
            return f'int(hipvk_block_count(!{test}) == 0u)', end
        if name == '__syncthreads_or':
            return f'int(hipvk_block_count({test}) != 0u)', end
        return f'int(hipvk_block_count({test}))', end
    vote = f'{VOTES[name]}(bool({predicate}))'
    if name == '__ballot':
        # Vulkan returns 128 bits. HIP exposes up to 64, ordered low word
        # first. The runtime excludes subgroup widths above 64 for ballots.
        return f'{vote}.xy', end
    return f'int({vote})', end


def ballot_word(body, start, cast, storage, helpers, masks):
    # Support unsigned(mask), unsigned(mask >> 32) and the equivalent
    # nested __ballot(...) spelling without enabling general 64-bit math.
    prefix = re.compile(rf'\s*\(\s*({IDENT})\b').match(body, start)
    if not prefix:
        return None
    name = prefix[1]
    if name == '__ballot':
        value, end = vote_call(body, prefix.end(), name, storage, helpers, masks)
    elif name in masks:
        value, end = 'v_' + name, prefix.end()
    else:
        return None
    tail = re.compile(r'\s*(>>\s*32[uU]?)?\s*\)').match(body, end)
    if not tail:
        raise ValueError('use unsigned(mask) or unsigned(mask >> 32) to extract ballot words')
    field = 'y' if tail[1] else 'x'
    kind = 'int' if cast == 'int' else 'uint'
    return f'{kind}({value}.{field})', tail.end()


# Use C++ precedence and integer division. Restrict every intermediate to
# nonnegative signed range so signedness never changes the folded result.
INTEGER_OPS = {
    '<<': (1, operator.lshift), '>>': (1, operator.rshift),
    '+': (2, operator.add), '-': (2, operator.sub),
    '*': (3, operator.mul), '/': (3, operator.floordiv), '%': (3, operator.mod),
}


def integer_constant(text, label, constants=None):
    tokens = iter(re.findall(rf'\b[0-9]+[uU]?\b|{IDENT}|<<|>>|\+\+|--|\S', text))
    current = next(tokens, '')
    error = f'{label}: invalid integer constant expression {text!r}'

    def advance():
        nonlocal current
        token, current = current, next(tokens, '')
        return token

    def expression(minimum=1, depth=0):
        if depth > 64:
            raise ValueError(error)
        token = advance()
        if token == '(':
            value = expression(1, depth + 1)
            if advance() != ')':
                raise ValueError(error)
        elif constants and token in constants:
            value = constants[token][0]
        elif re.fullmatch(r'(?:0|[1-9][0-9]{0,9})[uU]?', token):
            value = int(token.rstrip('uU'))
        else:
            raise ValueError(error)
        if value > 0x7fffffff:
            raise ValueError(error)
        while current in INTEGER_OPS and INTEGER_OPS[current][0] >= minimum:
            op = advance()
            precedence, combine = INTEGER_OPS[op]
            rhs = expression(precedence + 1, depth + 1)
            if (op in ('/', '%') and not rhs) or (op in ('<<', '>>') and rhs >= 32):
                raise ValueError(error)
            value = combine(value, rhs)
            if not 0 <= value <= 0x7fffffff:
                raise ValueError(error)
        return value

    result = expression()
    if current:
        raise ValueError(error)
    return result


# Keep the declaration grammar identical at file and function scope.
# Capture unsupported target spellings too, so a referenced host-only
# alias produces a diagnostic instead of resolving to a different type.
ALIAS_DECL = re.compile(
    rf'\b(?:using\s+({IDENT})\s*=\s*([^;{{}}]+)|typedef\s+([^;{{}}]+?)\s+({IDENT}))\s*;')


def alias_binding(declaration):
    name, target, typedef_target, typedef_name = declaration.groups()
    return name or typedef_name, type_spelling(target or typedef_target)


def resolve_aliases(body, args):
    """Resolve local scalar type aliases after template specialization."""
    if not re.search(r'\b(?:using|typedef)\b', body):
        return body
    tokens = re.compile(rf'[{{}}]|\.\s*{IDENT}|\b{IDENT}\b')
    used = {arg.name for arg in args}
    aliases = {}
    parts = []
    depth = start = 0
    for token in tokens.finditer(body):
        if token.start() < start:
            continue
        word = token[0]
        depth += (word == '{') - (word == '}')
        if word in ('using', 'typedef'):
            decl = ALIAS_DECL.match(body, token.start())
            prefix = body[:token.start()].rstrip()
            if not decl or depth or (prefix and prefix[-1] not in ';}'):
                raise ValueError('expected a function-scope scalar using or typedef alias')
            name, target = alias_binding(decl)
            if (name in used or name in aliases or name in BUILTINS or name in VECTORS
                    or name in HALF + BFLOAT or name in TEMPLATE_TYPES
                    or name in ('warpSize', 'bool', 'void', 'const', 'using', 'typedef', 'constexpr',
                                'auto', 'short', 'long', 'double', 'char', 'signed', 'volatile',
                                'return', 'if', 'else', 'for', 'while', 'do', 'break', 'continue',
                                'true', 'false', 'static_cast', 'class', 'struct', 'template')
                    or name.startswith(('__', 'hipvk_'))):
                raise ValueError(f'duplicate, reserved or previously used alias {name}')
            target = aliases.get(target, target)
            if not re.fullmatch(TYPE, target):
                raise ValueError(f'{name}: expected a 32-bit scalar alias target')
            aliases[name] = SCALAR_TYPES[target]
            parts.append(body[start:token.start()])
            start = decl.end()
        elif word in aliases:
            # Names are valid as type specifiers, constructors or cast
            # targets. Reject shadowing instead of rewriting an inner value.
            if not re.match(rf'\s*(?:{IDENT}|[()>])', body[token.end():]):
                raise ValueError(f'unsupported use or shadowing of type alias {word}')
            parts.extend((body[start:token.start()], aliases[word]))
            start = token.end()
        else:
            used.add(word)
    return ''.join(parts) + body[start:]


def member_name(name):
    # Keep vector swizzles intact. Prefix other fields, including GLSL
    # keywords, just as we do for local variables.
    return name if re.fullmatch('[xyzw]{1,4}', name) else 'v_' + name


@dataclass(frozen=True)
class DeviceStruct:
    fields: tuple
    size: int
    alignment: int

    def declaration(self, name):
        fields = ' '.join(f'{shader_type(kind)} {member_name(field)};' for kind, field in self.fields)
        return f'struct v_{name} {{ {fields} }};'


def file_structs(masked):
    """Find simple file-scope aggregates without interpreting unrelated host classes."""
    scan = re.sub(r'^[ \t]*#(?:\\\n|[^\n])*', lambda m: ' ' * len(m[0]), masked, flags=re.M)
    events = re.compile(rf'\bstruct\s+({IDENT})\s*\{{([^{{}}]+)\}}\s*;|[{{}}]')
    depth = 0
    for event in events.finditer(scan):
        if not event[1]:
            depth += 1 if event[0] == '{' else -1
            continue
        if depth or event[1] in VECTORS or event[1] in HALF + BFLOAT:
            continue
        fields = []
        size, alignment = 0, 4
        for part in event[2].strip().removesuffix(';').split(';'):
            field = re.fullmatch(rf'\s*({TYPE}|{VECTOR_TYPE})\s+({IDENT})\s*', part)
            if not field or shader_type(field[1]) == 'f16vec2':
                break
            fields.append(field.groups())
            width = 4 * int(shader_type(field[1])[-1]) if field[1] in VECTORS else 4
            alignment = max(alignment, width)
            size = (size + width - 1) // width * width + width
        else:
            size = (size + alignment - 1) // alignment * alignment
            yield event, DeviceStruct(tuple(fields), size, alignment)


def struct_initializers(body, structs, result):
    # Emit separate stores for locals to preserve initializer evaluation order.
    names = '|'.join(structs)
    pattern = re.compile(rf'\b(?:({names})\s+({IDENT})\s*(?:=\s*)?|({names})\s*|'
                         rf'(return)\s*)\{{([^{{}};]*)\}}')

    def initialize(match):
        kind, local, temporary, ret, items = match.groups()
        kind = kind or temporary or result
        if kind not in structs:
            raise ValueError('expected a struct initializer')
        values = []
        if items.strip():
            values, _ = call_arguments('(' + items.strip().removesuffix(',') + ')', 0, kind)
        fields = structs[kind].fields
        if not all(values) or len(values) > len(fields):
            raise ValueError(f'{kind}: invalid struct initializer')
        for field_type, _ in fields[len(values):]:
            typ = shader_type(field_type)
            if field_type in VECTORS:
                zero = '0.0f' if typ.startswith('vec') else '0u' if typ.startswith('u') else '0'
                values.append(f'make_{field_type}(' + ', '.join([zero] * int(typ[-1])) + ')')
            else:
                values.append({'float': '0.0f', 'uint': '0u', 'int': '0'}[typ])
        if local:
            stores = [f'{local}.{field} = {value}' for (_, field), value in zip(fields, values)]
            return f'{kind} {local}; ' + '; '.join(stores)
        return ('return ' if ret else '') + kind + '(' + ', '.join(values) + ')'

    return pattern.sub(initialize, body)


def prepare_body(body, args, structs=(), result=None):
    body = resolve_aliases(body, args)
    if INDEX_WORD.search(body):
        # Preserve the special two-word ballot path. Narrow integer indices
        # before the existing cast pass so precedence and nesting stay intact.
        floats = {a.name for a in args if a.shader_type == 'float'}
        floats.update(re.findall(rf'\bfloat\s+({IDENT})\b', body))
        for cast in re.finditer(rf'\(\s*{INDEX_TYPE}\s*\)\s*({IDENT})\b', body):
            if cast[1] in floats:
                raise ValueError('wide index casts require integer operands')

        # In C++ an unsigned thread ID widens to a signed int64_t. GLSL
        # requires an explicit conversion once both have the same width.
        signed_init = re.compile(rf'\b({INDEX_TYPE})\s+({IDENT})\s*=(?!=)\s*([^;{{}}]+);')
        body = signed_init.sub(lambda m: f'int {m[2]} = int({m[3]});'
                               if index_type(m[1]) == 'int' else m[0], body)

        def narrow(match):
            if BALLOT_LOCAL.match(body, match.start()):
                return match[0]
            if re.match(rf'\s+{IDENT}\s*\[', body[match.end():]):
                raise ValueError('wide index types cannot be used for array storage')
            return index_type(match[0])

        body = INDEX_WORD.sub(narrow, body)
    body = scalar_casts(fold_constants(body, args))
    return struct_initializers(body, structs, result) if structs else body


def fold_constants(body, args):
    if not re.search(r'\bconstexpr\b', body):
        return body
    constants = {}
    names = {a.name for a in args}
    decl = re.compile(rf'constexpr\s+({INTEGER_TYPE})\s+([^;{{}}]+);')
    tokens = re.compile(rf'[{{}}]|\.\s*{IDENT}|\b{IDENT}\b')
    depth = start = 0
    out = []
    for token in tokens.finditer(body):
        if token.start() < start:
            continue
        word = token[0]
        depth += (word == '{') - (word == '}')
        if word == 'constexpr':
            match = decl.match(body, token.start())
            prefix = body[:token.start()].rstrip()
            if not match or depth or (prefix and prefix[-1] not in ';}'):
                raise ValueError('expected a function-scope constexpr integer declaration')
            out.append(body[start:token.start()])
            for item in match[2].split(','):
                binding = re.fullmatch(rf'\s*({IDENT})\s*=\s*(.+)', item, re.S)
                if not binding:
                    raise ValueError('expected constexpr name = integer expression')
                name, expr = binding.groups()
                if (name in names or name in BUILTINS or name == 'warpSize'
                        or name.startswith(('__', 'hipvk_'))):
                    raise ValueError(f'duplicate or reserved constexpr name {name}')
                value = integer_constant(expr, f'constexpr {name}', constants)
                constants[name] = value, '' if shader_type(match[1]) == 'int' else 'u'
                names.add(name)
            start = match.end()
        elif word in constants:
            # Preserve member names such as threadIdx.x. Refuse writes and
            # shadowing rather than silently changing the meaning of a use.
            prefix = body[:token.start()].rstrip()
            if (re.search(rf'\b(?:{TYPE}|bool|half|__half|{VECTOR_TYPE})$|\+\+$|--$', prefix)
                    or re.match(r'\s*(?:\+\+|--|=(?!=)|(?:[+*/%&|^-]|<<|>>)=)', body[token.end():])):
                raise ValueError(f'cannot modify or shadow constexpr {word}')
            value, suffix = constants[word]
            out.extend((body[start:token.start()], str(value) + suffix))
            start = token.end()
        else:
            names.add(word)
    return ''.join(out) + body[start:]


LOCAL_ARRAY = re.compile(
    rf'(?:(const)\s+)?({TYPE}|bool|half|__half|{BFLOAT_TYPE}|{VECTOR_TYPE})\s+({IDENT})\s*\['
)


def local_array(body, declaration, storage, helpers, masks):
    const, kind, name = declaration.groups()
    if not re.fullmatch(TYPE, kind):
        raise ValueError(f'{name}: local arrays require 32-bit float or integer elements')
    prefix = body[:declaration.start()].rstrip()
    if prefix and prefix[-1] not in ';{}':
        raise ValueError(f'{name}: local arrays require a standalone declaration in a block')
    suffix = re.compile(
        r'([^\[\];{}]*)\]\s*(?:(?:=\s*)?\{([^{};]*)\}\s*)?;'
    ).match(body, declaration.end())
    if not suffix:
        raise ValueError(f'{name}: expected a one-dimensional local array with a positive '
                         'constant length and optional brace initializer')
    elements = suffix[2]
    items = []
    if elements is not None and elements.strip():
        # Split before inferring the extent so nested calls count once.
        items, _ = call_arguments('(' + elements.strip().removesuffix(',') + ')', 0, name)
    size = integer_constant(suffix[1], f'{name}: local array') if suffix[1].strip() else len(items)
    if not size or not all(items) or len(items) > size:
        raise ValueError(f'{name}: invalid or excess local array initializers')
    target = shader_type(kind)
    lines = [f'{target} v_{name}[{size}];']
    if elements is None:
        if const:
            raise ValueError(f'{name}: const local array requires an initializer')
        return lines[0], suffix.end()
    # Separate assignments impose C++ left-to-right evaluation even if two
    # initializers update the same variable. The loop keeps source size
    # proportional to the number of explicit elements, not the array bound.
    for index, item in enumerate(items):
        expr = lower_body(item, storage, helpers, masks)
        lines.append(f'v_{name}[{index}] = {target}({expr});')
    if len(items) < size:
        lines.append(f'for (int hipvk_fill = {len(items)}; hipvk_fill < {size}; ++hipvk_fill) '
                     f'v_{name}[hipvk_fill] = {target}(0);')
    return '\n'.join(lines), suffix.end()


def shared_extent(name, text):
    size = integer_constant(text, f'{name}: shared dimension')
    if not size:
        raise ValueError(f'{name}: expected a positive shared dimension')
    return size


def checked_indices(body, pos, name, storage):
    # Leave lowering of the indices to the normal expression pass so
    # nested descriptor lookups retain their own subview offsets.
    opening = re.compile(r'\s*\[')
    message = f'{name}: shared array requires {storage.rank} complete indices'
    indices = []
    for axis, extent in enumerate(storage.extents, 1):
        bracket = opening.match(body, pos)
        if not bracket:
            raise ValueError(message)
        first = pos = bracket.end()
        depth = 1
        while pos < len(body) and depth:
            depth += (body[pos] == '[') - (body[pos] == ']')
            pos += 1
        index = body[first:pos - 1].strip()
        if depth or not index:
            raise ValueError(message)
        literal = re.fullmatch(r'([+-]?)\s*(0|[1-9][0-9]*|0[xX][0-9a-fA-F]+)[uU]?', index)
        if literal:
            value = int(literal[1] + literal[2], 0)
            if value < 0 or (extent is not None and value >= extent):
                raise ValueError(f'{name}: index {value} out of bounds on dimension {axis}')
        indices.append(index)
    if opening.match(body, pos):
        raise ValueError(message)
    return indices


def writable_locals(prefix, references):
    # GLSL inout copies through a temporary. Only scalar locals and incoming
    # references have a unique, stable destination for the whole call.
    scopes = [dict(references)]
    declaration = re.compile(
        rf'[{{}}]|(?:^|(?<=[;{{}}]))\s*(const\s+)?({TYPE})\s+([^;{{}}]+);')
    for decl in declaration.finditer(prefix):
        if decl[0] == '{':
            scopes.append({})
        elif decl[0] == '}':
            scopes.pop()
        else:
            items, _ = call_arguments('(' + decl[3] + ')', 0, 'local declaration')
            for item in items:
                local = re.fullmatch(rf'({IDENT})\s*(?:=.*)?', item, re.S)
                if local:
                    scopes[-1][local[1]] = None if decl[1] else shader_type(decl[2])
    return {name: kind for scope in scopes for name, kind in scope.items()}


def validate_reference_calls(body, helpers, references):
    for name, helper in helpers.items():
        if not any(arg.reference for arg in helper.args):
            continue
        for call in re.finditer(rf'\b{name}\s*(?=\()', body):
            args, end = call_arguments(body, call.end(), name)
            prefix = body[:call.start()].rstrip()
            if (prefix and prefix[-1] not in ';{}') or not body[end:].lstrip().startswith(';'):
                raise ValueError(f'{name}: reference calls require a standalone statement')
            if len(args) != len(helper.args) or not all(args):
                raise ValueError(f'{name}: expected {len(helper.args)} arguments')
            declared = writable_locals(prefix, references)
            outputs = set()
            for formal, value in zip(helper.args, args):
                if formal.reference:
                    if declared.get(value) != formal.shader_type:
                        raise ValueError(f'{name}: expected writable {formal.shader_type} local reference')
                    if value in outputs:
                        raise ValueError(f'{name}: reference arguments must be distinct')
                    outputs.add(value)
                elif re.search(r'\+\+|--|<<=|>>=|(?<![=!<>])=(?!=)|\batomic\w*\s*\(', value):
                    raise ValueError(f'{name}: reference calls require side-effect-free inputs')


def sincos_call(body, start, name, storage, helpers, masks, references):
    args, end = call_arguments(body, start, name)
    if len(args) != 3 or not args[0]:
        raise ValueError(f'expected {name}(angle, &sine, &cosine)')
    declared = writable_locals(body[:start], references)
    outputs = []
    for arg in args[1:]:
        address = re.fullmatch(rf'&\s*({IDENT})', arg)
        if not address or declared.get(address[1]) != 'float' or address[1] in storage:
            raise ValueError(f'{name} outputs must be addresses of writable local float variables')
        outputs.append('v_' + address[1])
    if outputs[0] == outputs[1]:
        raise ValueError(f'{name} outputs must be distinct')
    angle = lower_body(args[0], storage, helpers, masks)
    return f'hipvk_sincosf({angle}, {outputs[0]}, {outputs[1]})', end


CAST = re.compile(
    rf'\(\s*((?:(?:const|volatile)\s+)*(?:{TYPE}|half|__half|{BFLOAT_TYPE}|{VECTOR_TYPE}|'
    r'bool|double|short|long|char|size_t|uint64_t|int64_t|void|signed)'
    r'(?:\s+(?:short|long|int|char|double|const|volatile)|\s*[*&]\s*(?:const|volatile)?)*)\s*\)')
CAST_PREFIX = re.compile(r'\s*(?:(?:\+\+|--|[+!~-])\s*)*')
CAST_POSTFIX = re.compile(rf'\s*(\(|\[|\.\s*{IDENT}\b|\+\+|--)')
CAST_PRIMARY = re.compile(
    rf'{IDENT}|0[xX][0-9a-fA-F]+[uU]?|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[uUfF]?')


def cast_group(body, pos, *, call=False, label='C-style cast'):
    stack = []
    previous = ''
    for i in range(pos, len(body)):
        ch = body[i]
        if ch.isspace():
            continue
        if ch in '([':
            # Only ordinary function calls can separate arguments with a
            # comma. A comma inside grouping parentheses is an expression.
            arguments = call if i == pos else previous.isalnum() or previous == '_'
            stack.append((')', arguments) if ch == '(' else (']', False))
        elif ch in ')]':
            if stack.pop()[0] != ch:
                break
            if not stack:
                if not call and not body[pos + 1:i].strip():
                    raise ValueError(f'empty {label} operand')
                return i + 1
        elif ch in ';{}' or (ch == ',' and not stack[-1][1]):
            break
        previous = ch
    raise ValueError(f'invalid parenthesized expression in {label}')


STATIC_CAST = re.compile(rf'\s*<\s*({TYPE})\s*>\s*(?=\()')


def scalar_casts(body):
    # Canonicalize complete device type names before parsing constructor
    # and chained cast operands. Host identifiers and signatures stay intact.
    body = re.sub(rf'\b{FIXED_WIDTH}\b', lambda m: SCALAR_TYPES[type_spelling(m[0])], body)
    # Template substitution is already complete. Keep the original operand
    # parentheses and rewrite just the header, even for nested static casts.
    parts = []
    start = 0
    for token in re.finditer(r'\bstatic_cast\b', body):
        header = STATIC_CAST.match(body, token.end())
        if not header:
            raise ValueError('expected static_cast<32-bit scalar type>(expression)')
        end = cast_group(body, header.end(), label='static_cast')
        if body[header.end() + 1:end - 1].lstrip().startswith(('*', '&')):
            raise ValueError('static_cast requires a scalar operand')
        dest = 'unsigned' if shader_type(header[1]) == 'uint' else header[1]
        parts.extend((body[start:token.start()], dest))
        start = header.end()
    if parts:
        body = ''.join(parts) + body[start:]

    # A C-style cast takes one unary expression, including all postfix calls,
    # subscripts and components. Rewrite rightmost first so a nested cast
    # is already a single constructor call when its enclosing cast is read.
    for match in reversed(list(CAST.finditer(body))):
        kind = match[1].strip()
        if not re.fullmatch(TYPE, kind):
            raise ValueError(f'unsupported C-style cast to {kind}')
        pos = CAST_PREFIX.match(body, match.end()).end()
        primary = CAST_PRIMARY.match(body, pos)
        if primary:
            pos = primary.end()
        elif body.startswith('(', pos):
            pos = cast_group(body, pos)
        else:
            raise ValueError('expected scalar operand after C-style cast')
        while True:
            postfix = CAST_POSTFIX.match(body, pos)
            if not postfix:
                break
            if postfix[1] in ('(', '['):
                pos = cast_group(body, postfix.start(1), call=postfix[1] == '(')
            else:
                pos = postfix.end()
        dest = 'unsigned' if shader_type(kind) == 'uint' else kind
        if match.start() and body[match.start() - 1].isalnum():
            dest = ' ' + dest
        operand = body[match.end():pos].strip()
        body = body[:match.start()] + dest + '(' + operand + ')' + body[pos:]
    return body


LOCAL_POINTER = re.compile(
    rf'(?:(const)\s+)?({TYPE}|{VECTOR_TYPE}|half|__half|{BFLOAT_TYPE})\s*(const\b)?\s*'
    rf'\*\s*(?:{RESTRICT}\s+)?({IDENT})\s*=(?!=)\s*([^;{{}}]+);')


def pointer_value(expr, kind, readonly, storage, helpers, masks):
    """Resolve the descriptor statically and compute the absolute element offset once."""
    pointer = re.fullmatch(rf'({IDENT})(?:\s*\+(?!\+)\s*(.+))?', expr.strip(), re.S)
    source = storage.get(pointer[1]) if pointer else None
    if not source or not source.offset or source.shader_type != kind:
        raise ValueError(f'expected a matching {kind} buffer pointer with optional offset')
    if source.readonly and not readonly:
        raise ValueError('cannot discard const from a buffer pointer')
    offset = source.offset
    if pointer[2]:
        index = lower_body(pointer[2], storage, helpers, masks)
        offset += f' + uint({index})'
    return source, offset


def pointer_call(body, start, name, storage, helpers, masks):
    # Specialize only the descriptor identities. Calls with different offsets
    # into the same buffers share a function and pass the offsets by value.
    helper = helpers[name]
    actual, end = call_arguments(body, start, name)
    if len(actual) != len(helper.args) or not all(actual):
        raise ValueError(f'{name}: expected {len(helper.args)} arguments')
    bound = {}
    operands = []
    for arg, expr in zip(helper.args, actual):
        if arg.pointer:
            source, offset = pointer_value(expr, arg.shader_type, arg.readonly, storage, helpers, masks)
            if source.float_atomic:
                raise ValueError('cannot pass an atomic target to a pointer helper')
            bound[arg.name] = Storage(arg.shader_type, f'v_{arg.name}', arg.readonly, source.buffer)
            operands.append(offset)
        else:
            operands.append(lower_body(expr, storage, helpers, masks))
    suffix = '_'.join(item.buffer for item in bound.values())
    key = f'hipvk_bound_{name}_{suffix}'
    if key not in helpers:
        code = helper_code(key, helper.result, helper.args, helper.body, helpers, bound)
        helpers[key] = DeviceHelper(helper.args, code)
    return f'hipvk_fn_{key}({", ".join(operands)})', end


def lower_body(body, storage, helpers=(), masks=None, references=()):
    # Give user identifiers a prefix so GLSL keywords such as "out" are
    # available as ordinary HIP argument and variable names.
    body = re.sub(r'\bunsigned\s+int\b', 'unsigned', body)
    for local in re.findall(rf'\b(?:bool|float|int|unsigned|uint32_t|half|__half|{BFLOAT_TYPE}|{VECTOR_TYPE})\s+({IDENT})\b', body):
        if local in storage:
            raise ValueError(f'local variable shadows storage {local}')
    bracket_after = re.compile(r'\s*\[')
    token = re.compile(
        rf'\b({"|".join(BUILTINS)})\s*\.\s*([xyz])\b'
        rf'|\.\s*{IDENT}\b'
        rf'|0[xX][0-9a-fA-F]+[uU]?'
        rf'|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[uUfF]?'
        rf'|{IDENT}|\s+|[+*/%=!<>&|^~(){{}}\[\];,?:-]'
    )
    output = []
    masks = set() if masks is None else masks
    # Track every subscript, including local and shared arrays nested inside
    # pointer indices. Only close an offset expression where we opened one.
    subscripts = []
    pos = 0
    while pos < len(body):
        match = token.match(body, pos)
        if not match:
            raise ValueError(f'unsupported kernel syntax near {body[pos:pos+24]!r}')
        value = match[0]
        declaration = LOCAL_POINTER.match(body, pos)
        if declaration:
            leading, kind, trailing, name, expr = declaration.groups()
            if name in storage or name.startswith('hipvk_'):
                raise ValueError(f'duplicate or reserved pointer alias {name}')
            readonly = bool(leading or trailing)
            source, offset = pointer_value(expr, shader_type(kind), readonly, storage, helpers, masks)
            base = f'hipvk_base_{name}'
            storage[name] = replace(source, offset=base, readonly=readonly, alias=True)
            output.append(f'uint {base} = {offset};')
            pos = declaration.end()
            continue
        declaration = LOCAL_ARRAY.match(body, pos)
        if declaration:
            code, pos = local_array(body, declaration, storage, helpers, masks)
            output.append(code)
            continue
        if value in ('uint64_t', 'unsigned', 'auto'):
            declaration = BALLOT_LOCAL.match(body, pos)
            if declaration:
                name = declaration[1]
                if name in storage or name in masks:
                    raise ValueError(f'duplicate ballot local {name}')
                masks.add(name)
                vote, pos = vote_call(body, declaration.end() + len('__ballot'), '__ballot',
                                      storage, helpers, masks)
                if not body[pos:].lstrip().startswith(';'):
                    raise ValueError('expected a single ballot initializer')
                output.append(f'uvec2 v_{name} = {vote}')
                continue
        if value in ('unsigned', 'uint32_t', 'int') and (masks or '__ballot' in body):
            word = ballot_word(body, match.end(), value, storage, helpers, masks)
            if word:
                expression, pos = word
                output.append(expression)
                continue
        if match[1]:
            value = BUILTINS[match[1]] + '.' + match[2]
        elif value.startswith('.') and re.fullmatch(IDENT, value[1:].strip()):
            value = '.' + member_name(value[1:].strip())
        elif value == '__ldg':
            expression, pos = ldg_call(body, match.end(), storage, helpers, masks)
            output.append(expression)
            continue
        elif value in storage and storage[value].offset:
            bracket = bracket_after.match(body, match.end())
            target = storage[value]
            if not bracket:
                update = re.compile(r'\s*(\+?=)(?!=)\s*([^;{}]+);').match(body, match.end())
                if not target.alias or not update:
                    raise ValueError(f'kernel pointer {value} requires direct indexing')
                if update[1] == '=':
                    source, offset = pointer_value(update[2], target.shader_type, target.readonly,
                                                   storage, helpers, masks)
                    if source.buffer != target.buffer:
                        raise ValueError('a pointer alias cannot change its underlying buffer')
                else:
                    offset = 'uint(' + lower_body(update[2], storage, helpers, masks) + ')'
                output.append(f'{target.offset} {update[1]} {offset};')
                pos = update.end()
                continue
            subscripts.append((len(output), target, pos, 1))
            output.append(f'{target.buffer}[{target.offset} + (')
            pos = bracket.end()
            continue
        elif value in storage:
            target = storage[value]
            checked_indices(body, match.end(), value, target)
            if target.encoded_shared:
                bracket = bracket_after.match(body, match.end())
                subscripts.append((len(output), target, pos, target.rank))
                output.append(f'v_{target.shared_name}[(')
                pos = bracket.end()
                continue
            value = 'v_' + (target.shared_name or value)
        elif value == '[':
            subscripts.append(False)
        elif value == ']':
            if not subscripts:
                raise ValueError('unmatched closing subscript')
            pointer = subscripts.pop()
            if pointer:
                start, buffer, pointer_pos, remaining = pointer
                if remaining > 1:
                    # checked_indices verified that the next axis exists.
                    # Convert the word only after indexing the full element.
                    subscripts.append((start, buffer, pointer_pos, remaining - 1))
                    output.append(')][(')
                    pos = bracket_after.match(body, match.end()).end()
                    continue
                value = ')]'
                if buffer.readonly and (body[:pointer_pos].rstrip().endswith(('++', '--')) or
                        re.match(r'\s*(?:\.\s*\w+\s*)?(?:=(?!=)|[+*/%&|^-]=|<<=|>>=|\+\+|--)', body[match.end():])):
                    raise ValueError('expected a writable buffer pointer')
                if buffer.shader_type == 'uint16_t' or buffer.float_atomic or buffer.encoded_shared:
                    store = re.compile(r'\s*=(?!=)').match(body, match.end())
                    if store:
                        end = body.find(';', store.end())
                        if end < 0 or buffer.readonly:
                            raise ValueError('expected a writable buffer element assignment')
                        prefix = body[:pointer_pos].rstrip()
                        if prefix and not re.search(r'[;{}:)]$|\belse$', prefix):
                            raise ValueError('encoded buffer stores must be standalone assignments')
                        rhs = lower_body(body[store.end():end], storage, helpers, masks)
                        if buffer.encoded_shared:
                            bits = (f'floatBitsToUint(float({rhs}))' if buffer.shader_type == 'float'
                                    else f'uint(int({rhs}))')
                        else:
                            bits = (f'floatBitsToUint({rhs})' if buffer.float_atomic
                                    else f'uint16_t(({rhs}).bits)')
                        output.append(f')] = {bits}')
                        pos = end
                        continue
                    if buffer.encoded_shared:
                        if (body[:pointer_pos].rstrip().endswith(('++', '--')) or
                                re.match(r'\s*(?:[+*/%&|^-]=|<<=|>>=|\+\+|--)', body[match.end():])):
                            raise ValueError('compound stores on encoded shared arrays are unsupported')
                        decode = 'uintBitsToFloat' if buffer.shader_type == 'float' else 'int'
                        output[start] = decode + '(' + output[start]
                        value += ')'
                    elif buffer.float_atomic:
                        if re.match(r'\s*(?:[+*/%-]=|\+\+|--)', body[match.end():]):
                            raise ValueError('compound stores on float atomic buffers are unsupported')
                        output[start] = 'uintBitsToFloat(' + output[start]
                        value += ')'
                    else:
                        output[start] = 'hipvk_bf(uint(' + output[start]
                        value += '))'
        elif value in ATOMICS:
            expression, pos = atomic_call(body, match.end(), value, storage, helpers, masks)
            output.append(expression)
            continue
        elif (re.fullmatch(r'atomic[A-Z]\w*', value) and value not in helpers
              and re.match(r'\s*\(', body[match.end():])):
            raise ValueError(f'unsupported atomic operation {value}')
        elif value in masks or value == '__ballot':
            raise ValueError('use unsigned(mask) or unsigned(mask >> 32) to extract ballot words')
        elif value in VOTES or value in BLOCK_VOTES:
            expression, pos = vote_call(body, match.end(), value, storage, helpers, masks)
            output.append(expression)
            continue
        elif value in SHUFFLES:
            expression, pos = shuffle_call(body, match.end(), value, storage, helpers, masks)
            output.append(expression)
            continue
        elif value == 'warpSize':
            value = 'int(gl_SubgroupSize)'
        elif value == '__threadfence_system':
            raise ValueError('__threadfence_system cannot provide host or peer memory ordering')
        elif value in FENCES:
            args, pos = call_arguments(body, match.end(), value)
            if args != ['']:
                raise ValueError(f'{value} takes no arguments')
            output.append(FENCES[value] + '()')
            continue
        elif value == '__syncthreads':
            value = 'barrier'
        elif value in helpers and re.match(r'\s*\(', body[match.end():]):
            if helpers[value].result:
                expression, pos = pointer_call(body, match.end(), value, storage, helpers, masks)
                output.append(expression)
                continue
            value = 'hipvk_fn_' + value
        elif value == 'amd_mixed_dot':
            args, pos = call_arguments(body, match.end(), value)
            if len(args) != 4 or not all(args):
                raise ValueError('amd_mixed_dot requires two packed words, accumulator and saturation flag')
            operands = [lower_body(arg, storage, helpers, masks) for arg in args]
            operands[3] = f'bool({operands[3]})'
            output.append(f'hipvk_mixed_dot({", ".join(operands)})')
            continue
        elif value in INTEGER_INTRINSICS:
            args, pos = call_arguments(body, match.end(), value)
            params = INTEGER_INTRINSICS[value][1]
            if len(args) != len(params) or not all(args):
                count = {2: 'two', 3: 'three', 4: 'four'}[len(params)]
                raise ValueError(f'{value} requires {count} arguments')
            operands = [lower_body(arg, storage, helpers, masks) for arg in args]
            # Leave __hadd typed so unsupported FP16 overloads cannot
            # silently turn into signed integer averages.
            if value != '__hadd':
                operands = [f'{shader_type(kind)}({arg})' for kind, arg in zip(params, operands)]
            output.append(f'hipvk_{value[2:]}({", ".join(operands)})')
            continue
        elif value in UNARY_OPS:
            args, pos = call_arguments(body, match.end(), value)
            if len(args) != 1 or not args[0]:
                raise ValueError(f'{value} requires one argument')
            arg = lower_body(args[0], storage, helpers, masks)
            output.append(UNARY_OPS[value][2].format(arg))
            continue
        elif value in FAST_MATH:
            args, _ = call_arguments(body, match.end(), value)
            arity = FAST_MATH[value][0]
            if len(args) != arity or not all(args):
                raise ValueError(f'{value} expects {arity} float argument(s)')
            value = MATH[value]
        elif value in ('sincosf', '__sincosf'):
            expression, pos = sincos_call(body, match.end(), value, storage, helpers, masks, references)
            output.append(expression)
            continue
        elif value in MATH and re.match(r'\s*\(', body[match.end():]):
            value = MATH[value]
        elif value in PACKED_OPS and re.match(r'\s*\(', body[match.end():]):
            value = 'hipvk_pack_' + value[2:]
        elif value in COMPLEX_OPS and re.match(r'\s*\(', body[match.end():]):
            args, _ = call_arguments(body, match.end(), value)
            arity = COMPLEX_OPS[value][1]
            if len(args) != arity or not all(args):
                raise ValueError(f'{value} expects {arity} complex operand(s)')
            value = 'hipvk_complex_' + value
        elif value in DOT_VECTORS:
            value = 'hipvk_' + value
        elif value.startswith('make_') and value[5:] in DOT_VECTORS:
            args, pos = call_arguments(body, match.end(), value)
            _, _, vec, bits = DOT_VECTORS[value[5:]]
            if len(args) != 32 // bits or not all(args):
                expected = 'four byte' if bits == 8 else 'two short'
                raise ValueError(f'{value} requires {expected} components')
            fields = [lower_body(arg, storage, helpers, masks) for arg in args]
            output.append(f'hipvk_{value}({vec}({", ".join(fields)}))')
            continue
        elif value in VECTORS:
            value = VECTORS[value]
        elif value.startswith('make_') and value[5:] in VECTORS:
            args, pos = call_arguments(body, match.end(), value)
            count = int(VECTORS[value[5:]][-1])
            if len(args) != count or not all(args):
                raise ValueError(f'{value} requires {count} components')
            fields = [lower_body(arg, storage, helpers, masks) for arg in args]
            output.append(f'{VECTORS[value[5:]]}({", ".join(fields)})')
            continue
        elif value in BFLOAT:
            value = 'hipvk_bf_rn' if re.match(r'\s*\(', body[match.end():]) else 'hipvk_bf'
        elif value in ('__float2bfloat16', '__float2bfloat16_rn'):
            value = 'hipvk_bf_rn'
        elif value == '__bfloat162float':
            value = 'hipvk_bf_float'
        elif value in HALF:
            value = 'hipvk_half_rn' if re.match(r'\s*\(', body[match.end():]) else 'float16_t'
        elif value in HALF_CONVERSIONS and re.match(r'\s*\(', body[match.end():]):
            value = HALF_CONVERSIONS[value]
        elif value in ('unsigned', 'uint32_t'):
            value = 'uint'
        elif value == 'const':
            # A HIP local const may depend on a runtime invocation ID.
            value = ''
        elif value.startswith('__') or value in BUILTINS:
            raise ValueError(f'unsupported kernel builtin {value!r}')
        elif value not in ('float', 'int', 'bool', 'true', 'false', 'if', 'else', 'for', 'while',
                           'do', 'break', 'continue', 'return') and re.fullmatch(IDENT, value):
            value = 'v_' + value
        output.append(value)
        pos = match.end()
    if subscripts:
        raise ValueError('unterminated subscript')
    return ''.join(output)


def helper_code(name, kind, args, body, helpers, storage):
    refs = {a.name: a.shader_type for a in args if a.reference}
    parameters = ', '.join(('inout ' if arg.reference else 'const ' if arg.readonly and not arg.pointer else '') +
                           f'{"uint" if arg.pointer else arg.shader_type} v_{arg.name}' for arg in args)
    return (f'{kind} hipvk_fn_{name}({parameters}) {{\n'
            + lower_body(body, storage, helpers, references=refs) + '\n}')


def lower_helper(name, result, args, body, helpers, structs=()):
    if name in BUILTINS or name in MATH or name.startswith(('hipvk_', '__')) or name in ATOMICS:
        raise ValueError('reserved device helper name')
    if re.search(r'\b(?:__shared__|__syncthreads(?:_count|_and|_or)?)\b', body) or any(
            token in ATOMICS or token in FENCES for token in re.findall(IDENT, body)):
        raise ValueError('device helpers do not support shared memory, barriers or atomics')
    body = prepare_body(body, args, structs, result)
    pointers = any(a.pointer for a in args)
    refs = {a.name: a.shader_type for a in args if a.reference}
    if refs and result != 'void':
        raise ValueError('device helpers with references must return void')
    if result == 'void':
        if not (refs or pointers) or re.search(r'\breturn\b(?!\s*;)', body):
            raise ValueError('device helpers with outputs must return void')
        kind = 'void'
    elif not re.search(r'\breturn\b', body) or re.search(r'\breturn\s*;', body):
        raise ValueError('device helpers must return a value')
    elif result in structs:
        kind = 'v_' + result
    elif INDEX_WORD.fullmatch(result):
        kind = shader_type(index_type(result))
    elif re.fullmatch(TYPE, result):
        kind = shader_type(result)
    else:
        raise ValueError(f'unsupported device helper result {result}')
    validate_reference_calls(body, helpers, refs)
    if pointers:
        return DeviceHelper(tuple(args), '', body, kind)
    return DeviceHelper(tuple(args), helper_code(name, kind, args, body, helpers, {}))


def shader(args, body, helpers=None, structs=None):
    lines = ['#version 450',
             'layout(local_size_x_id=0, local_size_y_id=1, local_size_z_id=2) in;']
    helpers = dict(helpers or {})
    structs = structs or {}
    body = prepare_body(body, args, structs)
    # Give only float atomic targets a uint view. Every access to a given
    # argument then uses the same descriptor and subview offset.
    add_targets = set(re.findall(rf'\batomicAdd\s*\(\s*&?\s*({IDENT})\b', body))
    exchange_targets = set(re.findall(rf'\batomicExch\s*\(\s*&?\s*({IDENT})\b', body))
    atomic_targets = add_targets | exchange_targets
    block_votes = any(re.search(rf'\b{name}\b', body) for name in BLOCK_VOTES)
    fences = set(FENCES).intersection(re.findall(IDENT, body))
    if '__threadfence' in fences:
        lines.append(DEVICE_FENCE)
    half_mask = vec2_mask = vec4_mask = 0
    scalars = []
    storage = {}
    pointer_helpers = any(helper.result for helper in helpers.values())
    for arg in args:
        if arg.pointer:
            binding = len(storage)
            if arg.shader_type in ('float16_t', 'uint16_t') or arg.shader_type in MASKED_VECTOR_TYPES:
                if binding >= 32:
                    raise ValueError('typed buffer index exceeds the 32-bit pointer mask')
                if arg.shader_type in ('float16_t', 'uint16_t'):
                    half_mask |= 1 << binding
                elif arg.shader_type.endswith('2'):
                    vec2_mask |= 1 << binding
                else:
                    vec4_mask |= 1 << binding
            float_atomic = arg.shader_type == 'float' and arg.name in atomic_targets and not arg.readonly
            # A helper's locals can have the same names as kernel buffers.
            # Keep specialized descriptor references outside the v_ namespace.
            buffer = (f'hipvk_buffer_{binding}' if pointer_helpers and not float_atomic
                      else f'v_{arg.name}')
            storage[arg.name] = Storage(arg.shader_type, f'hipvk_offset_{binding}', arg.readonly,
                                        buffer, float_atomic=float_atomic)
            element = 'uint' if float_atomic else arg.shader_type
            access = 'readonly ' if arg.readonly else ''
            if block_votes or fences or float_atomic:
                access = 'coherent ' + access
            lines.append(f'layout(std430, set=0, binding={binding}) {access}buffer B{binding} '
                         f'{{ {element} {buffer}[]; }};')
        else:
            scalars.append(f'    {arg.shader_type} v_{arg.name};')
    # The launch ABI appends one element offset per descriptor after all
    # the source scalars. Different views may alias the same allocation.
    scalars.extend(f'    uint {item.offset};' for item in storage.values())
    lines.extend(['layout(push_constant, std430) uniform Params {', *scalars, '};'])
    for name, item in storage.items():
        if item.float_atomic and name in add_targets:
            lines.append(float_atomic_helper(name, item.offset))
    # Workgroup arrays are module-scoped in GLSL. Preserve their launch
    # requirements even if the shader compiler removes unused storage.
    static_bytes = 4 if block_votes else 0
    if block_votes:
        lines.append(BLOCK_COUNT)
    dynamic_names = []

    def declare_shared(match):
        nonlocal static_bytes
        external, kind, name, dimensions = match.groups()
        if kind not in structs and (INDEX_WORD.fullmatch(kind) or not re.fullmatch(ARG_TYPES, kind)):
            raise ValueError(f'unsupported shared type {kind}')
        if kind in structs and external:
            raise ValueError('struct arrays require static shared storage')
        if kind in BFLOAT:
            raise ValueError('bfloat16 shared arrays are unsupported')
        if kind in HALF:
            raise ValueError('half shared arrays are unsupported')
        if kind in VECTORS:
            raise ValueError('vector shared arrays are unsupported')
        if name in storage:
            raise ValueError(f'duplicate storage name {name}')
        sizes = [part.strip() for part in re.findall(r'\[([^\]]*)\]', dimensions)]
        if external:
            if sizes != ['']:
                raise ValueError('expected extern __shared__ array with empty brackets')
            if name in {arg.name for arg in args}:
                raise ValueError(f'duplicate storage name {name}')
            prefix = match.string[:match.start()]
            if prefix.count('{') != prefix.count('}'):
                raise ValueError('dynamic shared declarations require kernel scope')
            if re.search(rf'\b{name}\b', re.sub(rf'\.\s*{IDENT}', '', prefix)):
                raise ValueError(f'{name}: dynamic shared array used before declaration')
            dynamic_names.append(name)
            storage[name] = Storage(shader_type(kind))
            return ''
        if '' in sizes:
            raise ValueError('unsized shared array requires extern')
        extents = tuple(shared_extent(name, part) for part in sizes)
        dimensions = ''.join(f'[{size}]' for size in extents)
        pod = structs.get(kind)
        if pod:
            static_bytes = (static_bytes + pod.alignment - 1) // pod.alignment * pod.alignment
        static_bytes += (pod.size if pod else 4) * math.prod(extents)
        if static_bytes > 0xffffffff:
            raise ValueError('static shared storage exceeds 32-bit size')
        target = 'v_' + kind if pod else shader_type(kind)
        atomic = target == 'float' and name in atomic_targets
        storage[name] = Storage(target, extents=extents, float_atomic=atomic,
                                shared_name=name, encoded_shared=atomic)
        element = 'uint' if atomic else target
        lines.append(f'shared {element} v_{name}{dimensions};')
        if atomic and name in add_targets:
            lines.append(float_atomic_helper(name, '0u', len(extents)))
        return ''

    body = SHARED.sub(declare_shared, body)
    dynamic = bool(dynamic_names)
    if dynamic:
        # HIP gives every extern array the same byte base. Keep a typed
        # lvalue for homogeneous declarations, including signed atomics.
        kinds = {storage[name].shader_type for name in dynamic_names}
        atomic = any(name in atomic_targets and storage[name].shader_type == 'float'
                     for name in dynamic_names)
        kind = next(iter(kinds)) if len(kinds) == 1 and not atomic else 'uint'
        base = dynamic_names[0]
        # glslc bounds-checks literal subscripts against the default before
        # specialization. Allow up to 64 KiB here. Dispatch always supplies
        # the actual nonzero word count after checking device limits.
        lines.append('layout(constant_id=3) const uint hipvk_dynamic_words = 16384u;')
        lines.append(f'shared {kind} v_{base}[hipvk_dynamic_words];')
        if atomic and any(name in add_targets and storage[name].shader_type == 'float'
                          for name in dynamic_names):
            lines.append(float_atomic_helper(base, '0u'))
        for name in dynamic_names:
            storage[name] = replace(storage[name], shared_name=base,
                                    float_atomic=atomic and storage[name].shader_type == 'float',
                                    encoded_shared=storage[name].shader_type != kind)
    validate_reference_calls(body, helpers, {})
    main = lower_body(body, storage, helpers)
    for operation in CAS_UPDATES:
        pattern = rf'\bhipvk_{operation}_({IDENT})\('
        for name in sorted(set(re.findall(pattern, main))):
            lines.append(cas_update_helper(operation, name, storage[name]))
    # A half-using helper must not require FP16 on unrelated kernels. Calls
    # always point to earlier definitions, so one reverse pass suffices.
    calls = re.compile(rf'\bhipvk_fn_({IDENT})\s*\(')
    used = set(calls.findall(main))
    for name, definition in reversed(helpers.items()):
        if name in used:
            used.update(calls.findall(definition.code))
    # Only the bound specializations need descriptor visibility. Keep
    # ordinary helpers before bindings to prevent accidental capture.
    ordinary = []
    for name, helper in helpers.items():
        if name in used:
            target = lines if any(arg.pointer for arg in helper.args) else ordinary
            target.append(helper.code)
    lines[2:2] = ordinary
    lines[2:2] = [pod.declaration(name) for name, pod in structs.items()]
    lines.extend(['void main() {', main, '}'])
    if any('hipvk_bf' in line for line in lines):
        # Preserve ordinary float constructors in mixed expressions via overloads.
        lines = [re.sub(r'\bfloat\s*\(', 'hipvk_bf_float(', line) for line in lines]
        lines.insert(2, BFLOAT_GLSL)
    dot_vectors = {name for line in lines
                   for name in re.findall(r'\bhipvk_(?:make_)?(u?char4|u?short2)\b', line)}
    if dot_vectors or any('hipvk_mixed_dot(' in line for line in lines):
        lines.insert(2, MIXED_DOT + ''.join(dot_vector_glsl(name) for name in sorted(dot_vectors)))
    if any('hipvk_integer_float(' in line for line in lines):
        lines.insert(2, INTEGER_TO_FLOAT)
    for name, (result, params, expr) in INTEGER_INTRINSICS.items():
        function = 'hipvk_' + name[2:]
        if any(function + '(' in line for line in lines):
            fields = ', '.join(f'{shader_type(kind)} {var}' for kind, var in zip(params, 'abcd'))
            lines.insert(2, f'{shader_type(result)} {function}({fields}) {{ {expr} }}')
    complex_ops = {op for line in lines for op in re.findall(r'\bhipvk_complex_(\w+)\s*\(', line)}
    for op in sorted(complex_ops):
        result, arity, expr = COMPLEX_OPS[op]
        fields = ', '.join(f'vec2 {var}' for var in 'abc'[:arity])
        lines.insert(2, f'{shader_type(result)} hipvk_complex_{op}({fields}) {{ return {expr}; }}')
    packed = {op for line in lines for op in re.findall(r'\bhipvk_pack_(\w+)\s*\(', line)}
    for op in sorted(packed):
        result, params, expr = PACKED_OPS['__' + op]
        fields = ', '.join(f'{shader_type(kind)} {var}' for kind, var in zip(params, 'abc'))
        lines.insert(2, f'{shader_type(result)} hipvk_pack_{op}({fields}) {{ return {expr}; }}')
    if any(re.search(r'\bhipvk_half_rn\s*\(', line) for line in lines):
        lines.insert(2, HALF_RN)
    # Insert these before discovering special functions so the trigonometric
    # wrappers can depend on the shared range-reduction implementation.
    for name, (arity, implementation) in FAST_MATH.items():
        if any(re.search(rf'\b{MATH[name]}\s*\(', line) for line in lines):
            params = 'float x' if arity == 1 else 'float x, float y'
            lines.insert(2, f'float {MATH[name]}({params}) {{\n    {implementation}\n}}')
    for name, implementation in SPECIAL_MATH.items():
        if any(re.search(rf'\b{MATH[name]}\s*\(', line) for line in lines):
            lines.insert(2, implementation)
    for name, calculation in ROUNDING.items():
        if any(MATH[name] + '(' in line for line in lines):
            lines.insert(2, f'''float {MATH[name]}(float x) {{
    uint bits = floatBitsToUint(x);
    if ((bits & 0x7fffffffu) >= 0x4b000000u) return x;
    float mag = abs(x);
    {calculation}
    return uintBitsToFloat(floatBitsToUint(result) | (bits & 0x80000000u));
}}''')
    if any('hipvk_fsub_rn(' in line for line in lines):
        lines.insert(2, 'float hipvk_fsub_rn(float a, float b) { precise float d = a - b; return d; }')
    needs_half = any(re.search(r'\b(?:float16_t|f16vec2)\b', line) for line in lines)
    if needs_half and any('hipvk_mixed_dot(' in line for line in lines):
        # Match the native finite dot2 results with either flag. Keep
        # FP16 declarations out of integer-only shaders.
        lines.insert(2, '''float hipvk_mixed_dot(f16vec2 a, f16vec2 b, float acc, bool saturate) {
    return dot(vec2(a), vec2(b)) + acc;
}''')
    # Only reachable helper definitions contribute feature requirements.
    lanes = {pair for line in lines for pair in
             re.findall(r'\bhipvk_lane_(index|xor|up|down)_(native|\d+)\(', line)}
    min_warp = max((int(width) for _, width in lanes if width != 'native'), default=0)
    subgroup_ops = 0
    votes = any(re.search(r'\bsubgroup(?:Any|All)\(', line) for line in lines)
    ballots = any('subgroupBallot(' in line for line in lines)
    if lanes or votes or ballots or any('gl_SubgroupSize' in line for line in lines):
        subgroup_ops = 1  # VK_SUBGROUP_FEATURE_BASIC_BIT
        lines[2:2] = [shuffle_lane(*pair) for pair in sorted(lanes)]
        lines.insert(1, '#extension GL_KHR_shader_subgroup_basic : require')
        if votes:
            subgroup_ops |= 2  # VK_SUBGROUP_FEATURE_VOTE_BIT
            lines.insert(2, '#extension GL_KHR_shader_subgroup_vote : require')
        if ballots:
            subgroup_ops |= 8  # VK_SUBGROUP_FEATURE_BALLOT_BIT
            lines.insert(2, '#extension GL_KHR_shader_subgroup_ballot : require')
        if lanes:
            subgroup_ops |= 16  # VK_SUBGROUP_FEATURE_SHUFFLE_BIT
            lines.insert(2, '#extension GL_KHR_shader_subgroup_shuffle : require')
    if needs_half:
        lines.insert(1, '#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require')
    if needs_half or half_mask:
        lines.insert(1, '#extension GL_EXT_shader_16bit_storage : require')
        needs_half = True
    return '\n'.join(lines) + '\n', KernelInfo(
        static_bytes, dynamic, half_mask, needs_half, subgroup_ops, min_warp, vec2_mask, vec4_mask)


def compile_shader(source):
    result = subprocess.run(
        ['glslc', '--target-env=vulkan1.1', '-fshader-stage=compute', '-', '-o', '-'],
        input=source.encode(), capture_output=True,
    )
    if result.returncode:
        raise ValueError('glslc rejected translated kernel\n' + result.stderr.decode().strip())
    return [word for word, in struct.iter_unpack('<I', result.stdout)]


def wrapper(name, args, words, info):
    declarations = ', '.join(a.declaration for a in args)
    pointers = ', '.join(a.name for a in args if a.pointer)
    values = []
    for arg in args:
        if not arg.pointer:
            cast = 'uint32_t' if arg.shader_type == 'uint' else 'int32_t'
            value = f'static_cast<{cast}>({arg.name})' if arg.wide else arg.name
            values.append(f'aurora::bits({value})')
    values = ', '.join(values)
    code = '\n'.join('        ' + ', '.join(f'0x{w:08x}' for w in words[i:i+8]) + ','
                     for i in range(0, len(words), 8))
    guard = ''
    if info.max_threads:
        guard = (f'    if (!aurora::fitsLaunchBounds(hipvk_block, {info.max_threads}u))\n'
                 '        return aurora::recordError(hipErrorInvalidConfiguration);\n')
    for arg in args:
        if arg.wide:
            test = (f'{arg.name} > 4294967295u' if arg.shader_type == 'uint' else
                    f'{arg.name} < (-2147483647 - 1) || {arg.name} > 2147483647')
            guard += f'    if ({test}) return aurora::recordError(hipErrorInvalidValue);\n'
    layout = ''.join('p' if a.pointer else 's' for a in args)
    host = f"""auto {name}(dim3, dim3, size_t, hipStream_t, {declarations}) -> hipError_t;
static constexpr uint32_t hipvk_code_{name}[] = {{
{code}
}};
inline hipError_t {name}(dim3 hipvk_grid, dim3 hipvk_block,
    size_t hipvk_shared, hipStream_t hipvk_stream, {declarations}) {{
{guard}    return aurora::launch(hipvk_grid, hipvk_block, hipvk_shared, hipvk_stream,
                          hipvk_code_{name}, sizeof(hipvk_code_{name}), {{{pointers}}}, {{{values}}},
                          {info.static_bytes}, {str(info.dynamic).lower()}, true, {info.half_mask}u,
                          {str(info.needs_half).lower()}, {info.subgroup_ops}u, {info.min_warp_size}u,
                          {info.vec2_mask}u, {info.vec4_mask}u);
}}"""
    # The address-based ABI reads four bytes per scalar and cannot perform
    # the checks above. Never register a wrapper that would bypass them.
    if any(a.wide for a in args):
        return host
    return host + f"""
static aurora::KernelRegistration hipvk_registration_{name}(
    reinterpret_cast<const void*>(&{name}),
    {{hipvk_code_{name}, sizeof(hipvk_code_{name}), "{layout}", {info.static_bytes},
      {str(info.dynamic).lower()}, {str(info.needs_half).lower()}, {info.max_threads}u,
      {info.half_mask}u, {info.subgroup_ops}u, {info.min_warp_size}u,
      {info.vec2_mask}u, {info.vec4_mask}u, "{name}"}});"""


def host_launches(source, masked):
    """Insert the shared-memory and stream defaults for a direct launch."""
    parts = []
    start = 0
    for launch in re.finditer(rf'\b{IDENT}\s*<<<', masked):
        pos = launch.end()
        first = pos
        stack = []
        fields = []
        while pos < len(masked):
            ch = masked[pos]
            if not stack and (ch == ',' or masked.startswith('>>>', pos)):
                if not masked[first:pos].strip():
                    raise ValueError('empty launch configuration field')
                fields.append(source[first:pos])
                if ch == '>':
                    break
                first = pos + 1
            elif ch in '([{':
                stack.append({'(': ')', '[': ']', '{': '}'}[ch])
            elif ch in ')]}':
                if not stack or ch != stack.pop():
                    raise ValueError('unbalanced launch configuration')
            pos += 1
        after = re.compile(r'>>>\s*\(').match(masked, pos)
        if not after or not 2 <= len(fields) <= 4:
            raise ValueError('expected kernel<<<grid, block[, shared[, stream]]>>>(args)')
        fields += ['0'] * (4 - len(fields))
        parts.extend([source[start:launch.end()-3], '(', ','.join(fields), ', '])
        start = after.end()
    return ''.join(parts) + source[start:]


def body_end(masked, signature, name):
    depth = 1
    end = signature.end()
    while end < len(masked) and depth:
        depth += (masked[end] == '{') - (masked[end] == '}')
        end += 1
    if depth:
        raise ValueError(f'{name}: unterminated kernel body')
    return end


# Canonical spellings must also work as constructor expressions, e.g. T(i).
TEMPLATE_TYPES = {**SCALAR_TYPES, 'half': '__half', '__half': '__half'}


def template_parameters(text):
    parameters = {}
    for item in text.split(','):
        match = re.fullmatch(rf'(typename|class|{INTEGER_TYPE}) ({IDENT})', type_spelling(item))
        if not match:
            raise ValueError('expected template parameters such as typename T or int N')
        kind, name = match.groups()
        if name in parameters:
            raise ValueError(f'duplicate template parameter {name}')
        if kind in ('typename', 'class'):
            parameters[name] = 'type'
        else:
            parameters[name] = TEMPLATE_TYPES[kind]
    return parameters


def template_arguments(name, parameters, text, *, target='kernel'):
    items = text.split(',')
    if len(items) != len(parameters):
        raise ValueError(f'{name}: expected {len(parameters)} explicit template argument(s)')
    result = []
    for (param, kind), item in zip(parameters.items(), items):
        spelling = type_spelling(item)
        if kind == 'type':
            concrete = TEMPLATE_TYPES.get(spelling)
            if concrete is None:
                raise ValueError(f'{name}: unsupported {target} template type {spelling!r}')
            result.append(concrete)
        else:
            # The declared parameter determines signedness, even for <32u>
            # passed to an int parameter or <32> passed to unsigned.
            limit = 0xffffffff if kind == 'unsigned' else 0x7fffffff
            number = re.fullmatch(r'([1-9][0-9]{0,9})[uU]?', spelling)
            if not number or int(number[1]) > limit:
                raise ValueError(f'{name}: {param} requires a positive decimal {kind} '
                                 f'from 1 to {limit}, got {spelling!r}')
            result.append(number[1] + ('u' if kind == 'unsigned' else ''))
    return tuple(result)


def infer_launch(masked, call, sig, parameters):
    """Find shader candidates. The C++ compiler verifies deduction at the call."""
    name, params = sig.groups()
    error = f'{name}: launch requires explicit template arguments'
    if list(parameters.values()).count('type') > 1:
        raise ValueError(error + ' for multiple type parameters')
    if list(parameters.values()) != ['type']:
        raise ValueError(error + ' for integer parameters')
    param = next(iter(parameters))
    if call['macro']:
        start = call.start('macro') + len('hipLaunchKernelGGL')
        actual = call_arguments(masked, start, name)[0][5:]
    elif call['after'] == '<<<':
        config = re.compile(r'[^;]*?>>>\s*(?=\()').match(masked, call.end())
        if not config:
            raise ValueError(f'{name}: expected a triple-chevron launch')
        actual = call_arguments(masked, config.end(), name)[0]
    else:
        actual = call_arguments(masked, call.start('after'), name)[0][4:]
    formals = params.split(',')
    if len(formals) != len(actual):
        raise ValueError(f'{name}: expected {len(formals)} kernel arguments')
    pattern = argument_pattern(param)
    candidates = set()
    for formal, arg in zip(formals, actual):
        match = pattern.fullmatch(formal.strip())
        if not match or not (match['qualifier'] == '*' or match['array']) or not re.fullmatch(IDENT, arg):
            continue
        # Handle direct pointer declarations and simple comma-separated
        # declarators. No attempt to resolve arbitrary C++ expressions here.
        decl = re.compile(
            rf'\b({TYPE}|half|__half)\b\s*(?:const\b\s*)?'
            rf'(?:\*?\s*{IDENT}\s*(?:\[[^;{{}}\]]*\])?\s*(?:=\s*(?:nullptr|0)\s*)?,\s*)*'
            rf'\*\s*(?:const\s+)?(?:{RESTRICT}\s+)?{arg}\b')
        matches = decl.findall(masked, 0, call.start())
        if matches:
            candidates.add(TEMPLATE_TYPES[type_spelling(matches[-1])])
    if not candidates:
        raise ValueError(error + ' without a directly declared typed pointer')
    if len(candidates) != 1:
        raise ValueError(f'{name}: conflicting pointer types in template launch')
    return (candidates.pop(),)


def deduction_wrappers(name, param, params, inferred):
    # Never dispatch based solely on a textual declaration match. Let C++
    # deduce from the entire argument list, including any by-value T. A
    # shadowed pointer of another type cannot call a mismatched shader.
    config = 'dim3 hipvk_grid, dim3 hipvk_block, size_t hipvk_shared, hipStream_t hipvk_stream'
    fields = 'hipvk_grid, hipvk_block, hipvk_shared, hipvk_stream'
    result = [f'template<class {param}> hipError_t {name}({config}, {params}) = delete;']
    for kind, instance in inferred.items():
        concrete = re.sub(rf'\b{param}\b', kind, params)
        args = ', '.join(a.name for a in arguments(concrete))
        result.append(f'template<> inline hipError_t {name}<{kind}>({config}, {concrete}) {{\n'
                      f'    return {instance}({fields}, {args});\n}}')
    return result


def template_clones(source, masked, sig, end, name_group, parameters, instances):
    # Keep comments and literals intact so normal validation still sees
    # unsupported literals. Only replace whole tokens in the masked code.
    # A parameter named x must not replace the component in threadIdx.x.
    identifier = re.compile(rf'\.\s*{IDENT}|\b{IDENT}\b')
    tokens = [token for token in identifier.finditer(masked, sig.start(), end)
              if token[0] in parameters or token.start() == sig.start(name_group)]
    clones = []
    for values, instance in instances.items():
        bindings = dict(zip(parameters, values))
        bindings[sig[name_group]] = instance
        clone = []
        start = sig.start()
        for token in tokens:
            clone.extend([source[start:token.start()], bindings[token[0]]])
            start = token.end()
        clone.append(source[start:end])
        clones.append(''.join(clone))
    return clones


def specialize_templates(source, masked, preprocessed, expressions=None):
    """Resolve launch types before the normal kernel and host passes."""
    edits = []
    headers = re.compile(r'\btemplate\s*<([^;{}]*?)>\s*(?=__global__\b)')
    for header in headers.finditer(masked):
        parameters = template_parameters(header[1])
        sig = SIGNATURE.match(masked, header.end())
        if not sig:
            raise ValueError('expected __global__ void name(arguments) after template parameters')
        name = sig[1]
        if name in parameters or any(other[1] == name and other.start() != sig.start()
                                     for other in SIGNATURE.finditer(masked)):
            raise ValueError(f'{name}: duplicate or conflicting kernel template name')
        end = body_end(masked, sig, name)
        validate_source(masked[:header.start()], masked[header.start():end])
        instances = {}
        inferred = {}
        dispatcher = f'hipvk_deduce_{name}'
        # Preprocessing replaces hipLaunchKernelGGL with name<T>(grid, block, ...).
        calls = re.compile(
            rf'(?P<macro>\bhipLaunchKernelGGL\s*\(\s*)?'
            rf'(?P<target>(?P<wrapped>\bHIP_KERNEL_NAME\s*\(\s*)?'
            rf'\b{name}\b(?:\s*<(?!<)(?P<args>[^;{{}}<>]*)>)?'
            rf'(?(wrapped)\s*\)))\s*(?P<after><<<|\(|,)')
        for call in calls.finditer(masked):
            if call['after'] == ',' and not call['macro']:
                continue
            if call['after'] == '(':
                if call.start() <= sig.start(1) or call['args'] is None and not preprocessed:
                    continue
                if not preprocessed:
                    raise ValueError(f'{name}: use triple chevrons or hipLaunchKernelGGL')
            if call.start() < end:
                raise ValueError(f'{name}: template must be defined before launch')
            if call['args'] is None:
                values = infer_launch(masked, call, sig, parameters)
            else:
                values = template_arguments(name, parameters, call['args'])
            suffix = '_'.join(value.lstrip('_') for value in values)
            instance = instances.setdefault(values, f'hipvk_spec_{name}_{suffix}')
            if call['args'] is None:
                inferred[values[0]] = instance
                instance = dispatcher
            edits.append((*call.span('target'), instance))
        for expression in expressions or ():
            request = re.fullmatch(rf'{name}\s*<([^<>]*)>', expression)
            if request:
                values = template_arguments(name, parameters, request[1])
                suffix = '_'.join(value.lstrip('_') for value in values)
                expressions[expression] = instances.setdefault(values, f'hipvk_spec_{name}_{suffix}')
        if not instances and expressions:
            # Runtime compilation can include other, unrequested templates.
            edits.append((header.start(), end, ''))
            continue
        if not instances:
            raise ValueError(f'{name}: kernel template requires an explicit launch in the same file')
        clones = template_clones(source, masked, sig, end, 1, parameters, instances)
        if inferred:
            clones.extend(deduction_wrappers(dispatcher, next(iter(parameters)), sig[2], inferred))
        edits.append((header.start(), end, '\n'.join(clones)))
    if not edits:
        return source, masked
    result = []
    start = 0
    for left, right, replacement in sorted(edits):
        if left < start:
            raise ValueError('nested kernel templates and launches are unsupported')
        result.extend([source[start:left], replacement])
        start = right
    source = ''.join(result) + source[start:]
    return source, mask_source(source)


def infer_helper_type(name, parameters, formals, actual, caller, kernel, prefix):
    """Deduce one scalar type only from direct, typed arguments."""
    error = f'{name}: use explicit device helper template arguments'
    if list(parameters.values()) != ['type']:
        raise ValueError(error)
    param = next(iter(parameters))
    candidates = set()
    bindings = {a.name: a for a in arguments(caller[2 if kernel else 3], helper=not kernel)}
    for formal, expr in zip(formals, actual):
        if not re.fullmatch(rf'\s*(?:const\s+)?{param}\s+{IDENT}\s*', formal):
            continue
        ref = re.fullmatch(rf'({IDENT})\s*(\[[^\[\]]+\])?', expr)
        arg = bindings.get(ref[1]) if ref else None
        if not arg or arg.pointer != bool(ref[2]) or arg.shader_type not in ('int', 'uint', 'float'):
            raise ValueError(error)
        if re.search(rf'\b(?:{TYPE}|bool|half|__half|{BFLOAT_TYPE}|{VECTOR_TYPE})\s+{arg.name}\b', prefix):
            raise ValueError(error + ' (shadowed parameter)')
        candidates.add('unsigned' if arg.shader_type == 'uint' else arg.shader_type)
    if len(candidates) != 1:
        raise ValueError(error + ' (no unique deduced type)')
    return (candidates.pop(),)


def specialize_helpers(source, masked):
    # Work backwards. When a caller is itself a template, its concrete
    # clones supply all the types needed by earlier helper definitions.
    headers = re.compile(rf'\btemplate\s*<([^;{{}}]*?)>\s*(?={DEVICE_MARKER}\b)')
    generic = re.compile(
        rf'{DEVICE_MARKER}\s+(?:(?:inline|static|__forceinline__)\s+)*'
        rf'({TYPE}|{IDENT})\s+({IDENT})\s*\(([^()]*)\)\s*\{{')
    markers = re.compile(rf'\b(?:__global__|{DEVICE_MARKER})\b')
    for header in reversed(list(headers.finditer(masked))):
        parameters = template_parameters(header[1])
        sig = generic.match(masked, header.end())
        if not sig:
            raise ValueError('expected scalar __device__ template definition')
        result, name, params = sig.groups()
        if result != 'void' and not re.fullmatch(TYPE, result) and parameters.get(result) != 'type':
            raise ValueError(f'{name}: device helper requires a 32-bit scalar result')
        if (name in parameters or name.startswith(('hipvk_', '__')) or name in MATH
                or name in ATOMICS or name in BUILTINS or name in UNARY_OPS):
            raise ValueError(f'{name}: reserved device helper template name')
        end = body_end(masked, sig, name)
        validate_source(masked[:header.start()], masked[header.start():end])
        formals = params.split(',') if params.strip() else []
        calls = re.compile(rf'\b{name}\b(?:\s*<([^;{{}}<>]*)>)?\s*(?=\()')
        instances = {}
        edits = []
        # Scan device bodies only. A same-named call in host C++ must stay intact.
        for marker in markers.finditer(masked):
            kernel = marker[0] == '__global__'
            caller = (SIGNATURE if kernel else generic).match(masked, marker.start())
            if not caller:
                continue
            if caller[1 if kernel else 2] == name and caller.start() != sig.start():
                raise ValueError(f'{name}: duplicate device helper template name')
            stop = body_end(masked, caller, caller[1 if kernel else 2])
            for call in calls.finditer(masked, caller.end(), stop):
                if call.start() < end:
                    raise ValueError(f'device helper {name} must be defined before use')
                # An inner call such as scale<T, 3>(x) has a comma in
                # its template argument list, not in the outer call.
                text = re.sub(rf'\b{IDENT}\s*<[^()<>;{{}}]*>\s*(?=\()',
                              lambda m: m[0].replace(',', ' '), masked[call.end():stop])
                actual, _ = call_arguments(text, 0, name)
                if actual == ['']:
                    actual = []
                if len(actual) != len(formals) or not all(actual):
                    raise ValueError(f'{name}: expected {len(formals)} device helper arguments')
                if call[1] is None:
                    values = infer_helper_type(name, parameters, formals, actual, caller, kernel,
                                               masked[caller.end():call.start()])
                else:
                    values = template_arguments(name, parameters, call[1], target='device helper')
                if '__half' in values:
                    raise ValueError(f'{name}: device helper templates require 32-bit scalar types')
                suffix = '_'.join(values)
                instance = instances.setdefault(values, f'aurora_helper_{name}_{suffix}')
                edits.append((call.start(), call.end(), instance))
        clones = template_clones(source, masked, sig, end, 2, parameters, instances)
        parts = [source[:header.start()], '\n'.join(clones)]
        start = end
        for left, right, replacement in edits:
            parts.extend([source[start:left], replacement])
            start = right
        source = ''.join(parts) + source[start:]
        masked = mask_source(source)
    return source, masked


def mask_source(source):
    return NON_CODE.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), source)


def file_aliases(source, masked):
    """Expand earlier global aliases in device code, never in host C++."""
    if 'using' not in masked and 'typedef' not in masked:
        return source, masked
    # Braces or declarations in a macro body do not introduce C++ scopes.
    scan = re.sub(r'^[ \t]*#(?:\\\n|[^\n])*', lambda m: ' ' * len(m[0]), masked, flags=re.M)
    events = re.compile(
        ALIAS_DECL.pattern + r'|\b(?:__global__|__device__)\b[^;{}]*\{|[{}]')
    identifiers = re.compile(rf'\.\s*{IDENT}|\b{IDENT}\b')
    bindings = {}
    parts = []
    depth = start = 0

    def template_header(pos):
        # Limit the scan to the current declaration, even in a large
        # preprocessed translation unit containing many host aliases.
        begin = max(scan.rfind(';', 0, pos), scan.rfind('}', 0, pos)) + 1
        return re.search(r'\btemplate\s*<([^;{}]*)>\s*(?:(?:inline|static|__forceinline__)\s+)*$',
                         scan[begin:pos])

    for event in events.finditer(scan):
        if event.lastindex is not None:  # Only alias declarations capture groups.
            if depth:
                continue
            name, target = alias_binding(event)
            # Preprocessed runtime headers also define built-in HIP aliases.
            if (name in HALF + BFLOAT or name in VECTORS or name in TEMPLATE_TYPES
                    or INDEX_WORD.fullmatch(name)):
                continue
            if re.fullmatch(TYPE, target):
                kind, origins = TEMPLATE_TYPES[target], ()
            else:
                kind, origins = bindings.get(target, (None, ()))
            # Only validate declarations that actually feed a device use.
            # Unrelated C++ types and templates are the host compiler's job.
            if name in bindings or template_header(event.start()):
                kind = None
            bindings[name] = (kind, origins + (event,))
        elif event[0] in ('{', '}'):
            depth += 1 if event[0] == '{' else -1
        else:
            depth += 1
            if not bindings:
                continue
            end = body_end(scan, event, 'device function')
            checked = set()
            for token in identifiers.finditer(scan, event.start(), end):
                name = token[0]
                if name not in bindings:
                    continue
                kind, origins = bindings[name]
                if depth != 1 or not kind:
                    raise ValueError(f'{name}: unsupported or ambiguous file-scope type alias')
                if not checked:
                    validate_source(masked[:event.start()], masked[event.start():end])
                if name not in checked:
                    for origin in origins:
                        validate_source(masked[:origin.start()], masked[origin.start():origin.end()])
                    checked.add(name)
                    header = template_header(event.start())
                    if header and re.search(rf'\b{name}\b', header[1]):
                        raise ValueError(f'template parameter shadows file-scope alias {name}')
                before = scan[event.start():token.start()].rstrip()
                after = scan[token.end():end].lstrip()
                if (re.search(r'\busing$', before)
                        or not re.match(rf'(?:{IDENT}|[(*&>,);])', after)
                        or (after.startswith(';') and not before.endswith('='))
                        or (after.startswith(')') and not before.endswith('('))
                        or re.search(rf'\b(?:{TYPE}|bool)\s*[*&]?$', before)):
                    raise ValueError(f'unsupported use or shadowing of file-scope alias {name}')
                parts.extend((source[start:token.start()], kind))
                start = token.end()
    if not parts:
        return source, masked
    source = ''.join(parts) + source[start:]
    return source, mask_source(source)


def compile_kernels(source, emit_kernel, *, emit_host=None, validate=False, allow_host_only=False,
                    preprocessed=False, expressions=None):
    """Visit compiled kernels in source order, optionally retaining host spans."""
    validate = validate or os.environ.get('AURORA_HIP_VALIDATE_CLANG') == '1'
    source, masked = file_aliases(source, mask_source(source))
    source, masked = specialize_templates(source, masked, preprocessed, expressions)
    source, masked = specialize_helpers(source, masked)
    names = set()
    helpers = {}
    declarations = []
    structs = {}
    candidates = list(file_structs(masked)) if 'struct' in masked else []
    helper_names = {m[2] for m in DEVICE_SIGNATURE.finditer(masked)}
    start = 0
    for marker in re.finditer(rf'\b(?:__global__|{DEVICE_MARKER})\b', masked):
        helper = marker[0] != '__global__'
        pattern = DEVICE_SIGNATURE if helper else SIGNATURE
        signature = pattern.match(masked, marker.start())
        if not signature or marker.start() < start:
            if helper:
                raise ValueError('expected __device__ result name(scalar arguments) { ... }')
            raise ValueError('expected __global__ void name(arguments) { ... }')
        if helper:
            result, name, params = signature.groups()
            if re.search(r'(?:\b__host__|\bconstexpr|\btemplate\s*<[^;{}]*>)\s*$', masked[:marker.start()]):
                raise ValueError(f'{name}: unsupported device helper qualifier or template')
        else:
            name, params = signature.groups()
            bounds = re.findall(BOUNDS, masked[signature.start():signature.start(1)])
            max_threads = 0
            if bounds:
                attribute = bounds[0].strip()
                fields = attribute[attribute.index('(') + 1:-1].split(',')
                label = f'{name}: __launch_bounds__'
                if len(bounds) != 1 or len(fields) > 2:
                    raise ValueError(f'{label} expects one or two positive integer expressions')
                values = [integer_constant(field, label) for field in fields]
                if not all(values):
                    raise ValueError(f'{label} arguments must be positive')
                # The second value is an AMD occupancy hint. Vulkan has no
                # corresponding requirement on resident waves per EU.
                max_threads = values[0]
            if re.search(BOUNDS + '$', masked[:marker.start()]):
                raise ValueError(f'{name}: place __launch_bounds__ after __global__')
        if name in names or name in helpers:
            label = 'device helper' if helper else 'kernel name'
            raise ValueError(f'duplicate {label} {name}')
        end = body_end(masked, signature, name)
        try:
            for literal in NON_CODE.finditer(source, marker.start(), end):
                if not literal[0].startswith('/'):
                    raise ValueError('kernel strings and character constants are unsupported')
            kernel = masked[marker.start():end]
            validate_source(masked[:marker.start()], kernel)
            for definition, pod in candidates:
                tag = definition[1]
                if tag not in structs and definition.end() <= marker.start() and re.search(rf'\b{tag}\b', kernel):
                    validate_source(masked[:definition.start()], definition[0])
                    structs[tag] = pod
                    declarations.append(definition[0])
            args = arguments(params, helper=helper, structs=structs)
            if expressions is not None and any(a.wide for a in args):
                raise ValueError('wide scalar parameters require a typed host wrapper')
            body = masked[signature.end():end-1]
            for call in re.findall(rf'\b({IDENT})\s*\(', body):
                if call in helper_names and call not in helpers:
                    raise ValueError(f'device helper {call} must be defined before use')
            if validate:
                validate_clang(kernel, name, declarations, helper, structs)
            if helper:
                helpers[name] = lower_helper(name, result, args, body, helpers, structs)
                declarations.append(kernel)
            else:
                names.add(name)
                glsl, info = shader(args, body, helpers, structs)
                info = replace(info, max_threads=max_threads)
                words = compile_shader(glsl)
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from exc
        if emit_host:
            emit_host(source[start:marker.start()], masked[start:marker.start()])
        if not helper:
            emit_kernel(name, args, words, info)
        start = end
    if not names and (helpers or not allow_host_only):
        raise ValueError('no __global__ kernels found')
    if emit_host:
        emit_host(source[start:], masked[start:])


def translate(source, *, validate=False, allow_host_only=False, preprocessed=False):
    parts = [] if preprocessed else ['#include <hip/hip_runtime.h>\n']

    def emit_host(text, masked):
        parts.append(host_launches(text, masked))

    def emit_kernel(name, args, words, info):
        parts.append(wrapper(name, args, words, info))

    compile_kernels(source, emit_kernel, emit_host=emit_host, validate=validate,
                    allow_host_only=allow_host_only, preprocessed=preprocessed)
    return ''.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-clang', action='store_true',
                        help='check the HIP kernel AST with clang++ before translation')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    try:
        if options.input.resolve() == options.output.resolve():
            raise ValueError('input and output must be different files')
        options.output.write_text(translate(options.input.read_text(), validate=options.validate_clang))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'hipvk: {options.input}: {exc}\n')


if __name__ == '__main__':
    main()
