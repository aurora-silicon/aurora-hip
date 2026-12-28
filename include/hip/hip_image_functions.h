// SPDX-License-Identifier: MIT
#pragma once

// Software images for the Clang SPIR-V backend. A texture or surface handle
// is the device address of a descriptor in the same allocation as its texels.
// A kernel's ordinary buffer binding for the handle therefore covers both.
// Clang inlines the samplers below, so the translator only sees buffer loads,
// stores and arithmetic. The host fills the words in src/arrays.cpp.
namespace aurora {
namespace image {
enum Word : unsigned {
    Texels,   // byte offset of level zero from this descriptor
    Width,    // texels
    Height,   // at least one
    Depth,    // slices, layers or faces, at least one
    RowPitch, // bytes, level zero only
    SlicePitch,
    Element, // bytes per texel
    Bits,    // per channel
    Channels,
    Decode,
    Flags,
    Address,       // one hipTextureAddressMode per dimension
    Border = 14,   // four channels, already in the sampler's result format
    DataType = 18, // the HSA channel type and order that ROCm's headers query
    Order,
    Bias, // three floats
    MinLevel,
    MaxLevel,
    Levels,
    LevelOffset, // from this descriptor, one word per level
    MaxLevels = 32,
    Words = LevelOffset + MaxLevels
};
enum DecodeKind : unsigned { Unsigned, Signed, Float, UnsignedNorm, SignedNorm };
enum Flag : unsigned { Normalized = 1, Linear = 2, LinearLevels = 4, Srgb = 8 };
// Descriptors also have to satisfy the storage buffer offset alignment,
// which Vulkan bounds by 256 bytes.
constexpr unsigned slotBytes = 256;
static_assert(Words * 4 <= slotBytes, "an image descriptor must fit its slot");
} // namespace image
} // namespace aurora

#if defined(__HIP_DEVICE_COMPILE__) || (defined(__HIP__) && defined(__clang__) && !defined(__HIP_PLATFORM_AURORA__))
namespace aurora {
namespace image {
using Slot = const unsigned __attribute__((address_space(4)))*;
using Pixel = float4::Native_vec_;
#define AURORA_IMAGE static __device__ __forceinline__

AURORA_IMAGE float asFloat(unsigned x) { return __builtin_bit_cast(float, x); }
AURORA_IMAGE unsigned asBits(float x) { return __builtin_bit_cast(unsigned, x); }
AURORA_IMAGE int clampIndex(int x, int n) { return x < 0 ? 0 : x >= n ? n - 1 : x; }
AURORA_IMAGE int extent(Slot i, unsigned word, unsigned level) {
    unsigned n = i[word] >> level;
    return n ? int(n) : 1;
}

// Integer conversion keeps kernels usable on devices without shader FP16.
AURORA_IMAGE float fromHalf(unsigned h) {
    unsigned exponent = (h >> 10) & 31, mantissa = h & 1023;
    unsigned bits = exponent == 31  ? 0x7f800000u | (mantissa << 13)
                    : exponent != 0 ? ((exponent + 112) << 23) | (mantissa << 13)
                                    : asBits(float(mantissa) * 0x1p-24f);
    return asFloat(bits | ((h & 0x8000u) << 16));
}
AURORA_IMAGE unsigned toHalf(float x) {
    unsigned bits = asBits(x), sign = (bits >> 16) & 0x8000u;
    bits &= 0x7fffffffu;
    if (bits > 0x7f800000u)
        return sign | 0x7e00u;
    if (bits >= 0x477ff000u)
        return sign | 0x7c00u;
    if (bits < 0x38800000u)
        return sign | unsigned(__builtin_rintf(asFloat(bits) * 0x1p24f));
    // Round to nearest even. A carry correctly increments the exponent.
    unsigned h = (bits - 0x38000000u) >> 13, rest = bits & 0x1fffu;
    return sign | (h + (rest > 0x1000u || (rest == 0x1000u && (h & 1))));
}

// Image units round normalized integers correctly, but Vulkan's division may
// be off by 2.5 ulp and its fma need not be fused. Correct the quotient by
// its exact residual, from products of at most 8 by 16 bits. The explicitly
// rounded operations keep drivers from simplifying the correction away.
AURORA_IMAGE float normalize(float x, float limit) {
    const float inverse = 1.f / limit, q = x * inverse;
    float rest = q, residual = x;
#pragma clang loop unroll(full)
    for (int part = 0; part < 3; ++part) {
        const float bits = part == 2 ? rest : asFloat(asBits(rest) & 0xffff0000u);
        residual = __ocml_sub_rte_f32(residual, __ocml_mul_rte_f32(bits, limit));
        rest = __ocml_sub_rte_f32(rest, bits);
    }
    return __ocml_add_rte_f32(q, __ocml_mul_rte_f32(residual, inverse));
}
AURORA_IMAGE float decode(Slot i, unsigned raw, unsigned channel) {
    const unsigned kind = i[Decode], shift = 32 - i[Bits];
    if (channel >= i[Channels]) {
        if (channel != 3)
            return 0.f;
        return kind < Float ? asFloat(1u) : 1.f;
    }
    if (kind == Unsigned)
        return asFloat((raw << shift) >> shift);
    if (kind == Signed)
        return asFloat(unsigned(int(raw << shift) >> shift));
    if (kind == Float)
        return shift ? fromHalf(raw & 0xffffu) : asFloat(raw);
    if (kind == SignedNorm) {
        float x = normalize(float(int(raw << shift) >> shift), float(0x7fffffffu >> shift));
        return x < -1.f ? -1.f : x;
    }
    float x = normalize(float((raw << shift) >> shift), float(0xffffffffu >> shift));
    if ((i[Flags] & Srgb) && channel != 3)
        x = x <= 0.04045f ? x / 12.92f : __builtin_powf((x + 0.055f) / 1.055f, 2.4f);
    return x;
}

AURORA_IMAGE unsigned texelOffset(Slot i, int x, int y, int z, unsigned level) {
    const unsigned element = i[Element];
    unsigned row = i[RowPitch], slice = i[SlicePitch], base = i[Texels];
    if (level) {
        row = unsigned(extent(i, Width, level)) * element;
        slice = row * unsigned(extent(i, Height, level));
        base = i[LevelOffset + level];
    }
    return base + unsigned(z) * slice + unsigned(y) * row + unsigned(x) * element;
}

// Clang drops stores through the constant address space of a handle, and may
// move its loads across them. Volatile accesses keep a surface's order.
AURORA_IMAGE unsigned word(Slot i, unsigned at, bool surface) {
    return surface ? const_cast<const volatile unsigned*>((const unsigned*)i)[at] : i[at];
}
// Texels are naturally aligned, so one below a word never straddles two.
AURORA_IMAGE Pixel fetch(Slot i, int x, int y, int z, unsigned level, bool surface = false) {
    const unsigned offset = texelOffset(i, x, y, z, level), element = i[Element], bits = i[Bits];
    const unsigned at = offset / 4;
    unsigned a = word(i, at, surface) >> (offset % 4 * 8), b = 0, c = 0, d = 0;
    if (element > 4)
        b = word(i, at + 1, surface);
    if (element > 8) {
        c = word(i, at + 2, surface);
        d = word(i, at + 3, surface);
    }
    if (bits == 8) {
        d = a >> 24;
        c = a >> 16;
        b = a >> 8;
    } else if (bits == 16) {
        d = b >> 16;
        c = b;
        b = a >> 16;
    }
    return {decode(i, a, 0), decode(i, b, 1), decode(i, c, 2), decode(i, d, 3)};
}

AURORA_IMAGE bool inside(Slot i, int x, int y, int z, unsigned level) {
    return unsigned(x) < unsigned(extent(i, Width, level)) &&
           unsigned(y) < unsigned(extent(i, Height, level)) && unsigned(z) < i[Depth];
}
// Unfiltered loads outside the image return zero in every channel. Only
// tex1Dfetch reads a texture this way. All other shapes serve surfaces.
AURORA_IMAGE Pixel load(Slot i, int x, int y, int z, int level = 0, bool surface = true) {
    if (unsigned(level) >= i[Levels] || !inside(i, x, y, z, unsigned(level)))
        return {0.f, 0.f, 0.f, 0.f};
    return fetch(i, x, y, z, unsigned(level), surface);
}
AURORA_IMAGE void storeChannel(Slot i, volatile unsigned char* texel, unsigned c, float x) {
    const unsigned bits = i[Bits];
    if (bits == 8)
        texel[c] = (unsigned char)asBits(x);
    else if (bits == 16)
        ((volatile unsigned short*)texel)[c] =
            (unsigned short)(i[Decode] == Float ? toHalf(x) : asBits(x));
    else
        ((volatile unsigned*)texel)[c] = asBits(x);
}
AURORA_IMAGE void store(Slot i, int x, int y, int z, Pixel p, int level = 0) {
    if (unsigned(level) >= i[Levels] || !inside(i, x, y, z, unsigned(level)))
        return;
    auto* texel = (volatile unsigned char*)i + texelOffset(i, x, y, z, unsigned(level));
    const unsigned channels = i[Channels];
    storeChannel(i, texel, 0, p.x);
    if (channels > 1)
        storeChannel(i, texel, 1, p.y);
    if (channels > 2) {
        storeChannel(i, texel, 2, p.z);
        storeChannel(i, texel, 3, p.w);
    }
}

// Map an integer texel index into the image. A border access returns -1.
// Wrapping and mirroring require normalized coordinates, otherwise clamp.
AURORA_IMAGE int address(Slot i, unsigned dim, int x, int n) {
    const unsigned mode = i[Address + dim];
    if (unsigned(x) < unsigned(n))
        return x;
    if (mode == hipAddressModeBorder)
        return -1;
    if (mode == hipAddressModeClamp || !(i[Flags] & Normalized))
        return clampIndex(x, n);
    const int period = mode == hipAddressModeMirror ? 2 * n : n;
    x %= period;
    if (x < 0)
        x += period;
    return x < n ? x : period - 1 - x;
}

struct Axis {
    int index;
    float weight;
};
AURORA_IMAGE int toIndex(float x) {
    // NaN fails both comparisons and selects the first texel.
    return x > -0x1p30f ? (x < 0x1p30f ? int(x) : 1 << 30) : (x == x ? -(1 << 30) : 0);
}
AURORA_IMAGE Axis axis(float x, bool linear) {
    if (!linear)
        return {toIndex(__builtin_floorf(x)), 0.f};
    // Texture units interpolate with eight fractional bits.
    x = __builtin_floorf((x - 0.5f) * 256.f + 0.5f) / 256.f;
    float base = __builtin_floorf(x);
    return {toIndex(base), x - base};
}

struct Coord {
    float x, y, z;
};
// Dims counts the filtered axes. A layer or a face selects one whole slice.
template <unsigned Dims>
AURORA_IMAGE Pixel sampleLevel(Slot i, Coord p, int slice, unsigned level) {
    const int w = extent(i, Width, level), h = extent(i, Height, level);
    const int d = Dims == 3 ? extent(i, Depth, level) : 1;
    const unsigned flags = i[Flags];
    if (flags & Normalized) {
        p.x *= float(w);
        p.y *= float(h);
        p.z *= float(d);
    }
    const bool linear = (flags & Linear) != 0;
    const Axis x = axis(p.x, linear);
    const Axis y = Dims > 1 ? axis(p.y, linear) : Axis{0, 0.f};
    const Axis z = Dims > 2 ? axis(p.z, linear) : Axis{0, 0.f};
    float r = 0, g = 0, b = 0, a = 0;
    const unsigned corners = linear ? 1u << Dims : 1u;
#pragma clang loop unroll(disable)
    for (unsigned c = 0; c < corners; ++c) {
        const int dx = c & 1, dy = (c >> 1) & 1, dz = (c >> 2) & 1;
        const int tx = address(i, 0, x.index + dx, w);
        const int ty = Dims > 1 ? address(i, 1, y.index + dy, h) : 0;
        const int tz = Dims > 2 ? address(i, 2, z.index + dz, d) : slice;
        Pixel t = {asFloat(i[Border]), asFloat(i[Border + 1]), asFloat(i[Border + 2]),
                   asFloat(i[Border + 3])};
        if ((tx | ty | tz) >= 0)
            t = fetch(i, tx, ty, tz, level);
        // Integer results travel as raw bits and must never be scaled.
        if (!linear)
            return t;
        const float weight = (dx ? x.weight : 1 - x.weight) * (dy ? y.weight : 1 - y.weight) *
                             (dz ? z.weight : 1 - z.weight);
        r += weight * t.x;
        g += weight * t.y;
        b += weight * t.z;
        a += weight * t.w;
    }
    return {r, g, b, a};
}

template <unsigned Dims> AURORA_IMAGE Pixel sample(Slot i, Coord p, int slice, float lod = 0) {
    const unsigned levels = i[Levels];
    if (levels == 1)
        return sampleLevel<Dims>(i, p, slice, 0);
    lod = __builtin_fminf(__builtin_fmaxf(lod + asFloat(i[Bias]), asFloat(i[MinLevel])), asFloat(i[MaxLevel]));
    lod = __builtin_fminf(__builtin_fmaxf(lod, 0.f), float(levels - 1));
    if (!(i[Flags] & LinearLevels))
        return sampleLevel<Dims>(i, p, slice, unsigned(lod + 0.5f));
    const unsigned first = unsigned(lod);
    const float weight = lod - float(first);
    Pixel result = {0.f, 0.f, 0.f, 0.f};
#pragma clang loop unroll(disable)
    for (unsigned n = 0; n < 2; ++n) {
        const float scale = n ? weight : 1 - weight;
        if (scale == 0)
            continue;
        Pixel t = sampleLevel<Dims>(i, p, slice, first + n);
        // As above, preserve integer bits when only one level contributes.
        if (scale == 1)
            return t;
        result.x += scale * t.x;
        result.y += scale * t.y;
        result.z += scale * t.z;
        result.w += scale * t.w;
    }
    return result;
}

// Isotropic level of detail from the longer screen-space derivative.
AURORA_IMAGE float gradientLevel(Slot i, Coord dx, Coord dy) {
    if (i[Levels] == 1)
        return 0;
    const bool scale = i[Flags] & Normalized;
    const float w = scale ? float(i[Width]) : 1, h = scale ? float(i[Height]) : 1;
    const float d = scale ? float(i[Depth]) : 1;
    const float a = dx.x * w * dx.x * w + dx.y * h * dx.y * h + dx.z * d * dx.z * d;
    const float b = dy.x * w * dy.x * w + dy.y * h * dy.y * h + dy.z * d * dy.z * d;
    const float length = __builtin_fmaxf(a, b);
    return length > 0 ? 0.5f * __builtin_log2f(length) : -126.f;
}
AURORA_IMAGE int layerIndex(Slot i, float layer) {
    return clampIndex(toIndex(__builtin_rintf(layer)), int(i[Depth]));
}

// Select the major axis of a cube direction. Filtering clamps at face edges.
AURORA_IMAGE Pixel sampleCube(Slot i, Coord p, int layer, float lod = 0) {
    const float ax = __builtin_fabsf(p.x), ay = __builtin_fabsf(p.y), az = __builtin_fabsf(p.z);
    int face;
    float major, s, t;
    if (ax >= ay && ax >= az) {
        face = p.x < 0;
        major = ax;
        s = p.x < 0 ? p.z : -p.z;
        t = -p.y;
    } else if (ay >= az) {
        face = 2 + (p.y < 0);
        major = ay;
        s = p.x;
        t = p.y < 0 ? -p.z : p.z;
    } else {
        face = 4 + (p.z < 0);
        major = az;
        s = p.z < 0 ? -p.x : p.x;
        t = -p.y;
    }
    const bool normalized = i[Flags] & Normalized;
    const float scale = 0.5f / major * (normalized ? 1.f : float(i[Width]));
    const float half = normalized ? 0.5f : 0.5f * float(i[Width]);
    return sample<2>(i, {s * scale + half, t * scale + half, 0}, layer * 6 + face, lod);
}

// ROCm's image units select the footprint one texel, not half a texel,
// below the coordinate. Keep that behaviour for tex2Dgather.
AURORA_IMAGE Pixel gather(Slot i, float2::Native_vec_ p, unsigned channel) {
    const int w = int(i[Width]), h = int(i[Height]);
    if (i[Flags] & Normalized) {
        p.x *= float(w);
        p.y *= float(h);
    }
    const int x = axis(p.x - 0.5f, true).index, y = axis(p.y - 0.5f, true).index;
    // Read one channel per texel. ROCm's header calls this once per channel,
    // and all four copies have to stay small enough for Clang to inline.
    const unsigned bytes = i[Bits] / 8 * channel;
    float v[4];
#pragma clang loop unroll(disable)
    for (unsigned c = 0; c < 4; ++c) {
        // Counter-clockwise from the lower left, as in tex2Dgather.
        const int tx = address(i, 0, x + (c == 1 || c == 2), w);
        const int ty = address(i, 1, y + (c < 2), h);
        v[c] = asFloat(i[Border + channel]);
        if ((tx | ty) >= 0) {
            const unsigned at = texelOffset(i, tx, ty, 0, 0) + bytes;
            // A missing channel ignores the texel but must not read past it.
            const unsigned raw = channel < i[Channels] ? i[at / 4] >> (at % 4 * 8) : 0;
            v[c] = decode(i, raw, channel);
        }
    }
    return {v[0], v[1], v[2], v[3]};
}
} // namespace image
} // namespace aurora

// Definitions for the declarations in ROCm's ockl_image.h. The sampler state
// is part of the descriptor, so the separate sampler address is unused.
extern "C" {
#define AURORA_OCKL __device__ __forceinline__
#define AURORA_SLOT unsigned int __attribute__((address_space(4)))*
#define AURORA_F2 float2::Native_vec_
#define AURORA_F4 float4::Native_vec_
#define AURORA_I2 int2::Native_vec_
#define AURORA_I4 int4::Native_vec_

AURORA_OCKL AURORA_F4 __ockl_image_load_1D(AURORA_SLOT i, int c) {
    return aurora::image::load(i, c, 0, 0);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_1Db(AURORA_SLOT i, int c) {
    return aurora::image::load(i, c, 0, 0, 0, false);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_1Da(AURORA_SLOT i, AURORA_I2 c) {
    return aurora::image::load(i, c.x, 0, c.y);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_2D(AURORA_SLOT i, AURORA_I2 c) {
    return aurora::image::load(i, c.x, c.y, 0);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_2Da(AURORA_SLOT i, AURORA_I4 c) {
    return aurora::image::load(i, c.x, c.y, c.z);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_3D(AURORA_SLOT i, AURORA_I4 c) {
    return aurora::image::load(i, c.x, c.y, c.z);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_CM(AURORA_SLOT i, AURORA_I2 c, int face) {
    return aurora::image::load(i, c.x, c.y, face);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_CMa(AURORA_SLOT i, AURORA_I4 c, int face) {
    return aurora::image::load(i, c.x, c.y, c.z * 6 + face);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_lod_1D(AURORA_SLOT i, int c, int l) {
    return aurora::image::load(i, c, 0, 0, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_lod_1Da(AURORA_SLOT i, AURORA_I2 c, int l) {
    return aurora::image::load(i, c.x, 0, c.y, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_lod_2D(AURORA_SLOT i, AURORA_I2 c, int l) {
    return aurora::image::load(i, c.x, c.y, 0, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_lod_2Da(AURORA_SLOT i, AURORA_I4 c, int l) {
    return aurora::image::load(i, c.x, c.y, c.z, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_lod_3D(AURORA_SLOT i, AURORA_I4 c, int l) {
    return aurora::image::load(i, c.x, c.y, c.z, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_lod_CM(AURORA_SLOT i, AURORA_I2 c, int face, int l) {
    return aurora::image::load(i, c.x, c.y, face, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_load_lod_CMa(AURORA_SLOT i, AURORA_I4 c, int face, int l) {
    return aurora::image::load(i, c.x, c.y, c.z * 6 + face, l);
}

AURORA_OCKL void __ockl_image_store_1D(AURORA_SLOT i, int c, AURORA_F4 p) {
    aurora::image::store(i, c, 0, 0, p);
}
AURORA_OCKL void __ockl_image_store_1Da(AURORA_SLOT i, AURORA_I2 c, AURORA_F4 p) {
    aurora::image::store(i, c.x, 0, c.y, p);
}
AURORA_OCKL void __ockl_image_store_2D(AURORA_SLOT i, AURORA_I2 c, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, 0, p);
}
AURORA_OCKL void __ockl_image_store_2Da(AURORA_SLOT i, AURORA_I4 c, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, c.z, p);
}
AURORA_OCKL void __ockl_image_store_3D(AURORA_SLOT i, AURORA_I4 c, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, c.z, p);
}
AURORA_OCKL void __ockl_image_store_CM(AURORA_SLOT i, AURORA_I2 c, int face, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, face, p);
}
AURORA_OCKL void __ockl_image_store_CMa(AURORA_SLOT i, AURORA_I4 c, int face, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, c.z * 6 + face, p);
}
AURORA_OCKL void __ockl_image_store_lod_1D(AURORA_SLOT i, int c, int l, AURORA_F4 p) {
    aurora::image::store(i, c, 0, 0, p, l);
}
AURORA_OCKL void __ockl_image_store_lod_1Da(AURORA_SLOT i, AURORA_I2 c, int l, AURORA_F4 p) {
    aurora::image::store(i, c.x, 0, c.y, p, l);
}
AURORA_OCKL void __ockl_image_store_lod_2D(AURORA_SLOT i, AURORA_I2 c, int l, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, 0, p, l);
}
AURORA_OCKL void __ockl_image_store_lod_2Da(AURORA_SLOT i, AURORA_I4 c, int l, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, c.z, p, l);
}
AURORA_OCKL void __ockl_image_store_lod_3D(AURORA_SLOT i, AURORA_I4 c, int l, AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, c.z, p, l);
}
AURORA_OCKL void __ockl_image_store_lod_CM(AURORA_SLOT i, AURORA_I2 c, int face, int l,
                                           AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, face, p, l);
}
AURORA_OCKL void __ockl_image_store_lod_CMa(AURORA_SLOT i, AURORA_I4 c, int face, int l,
                                            AURORA_F4 p) {
    aurora::image::store(i, c.x, c.y, c.z * 6 + face, p, l);
}

AURORA_OCKL AURORA_F4 __ockl_image_sample_1D(AURORA_SLOT i, AURORA_SLOT, float c) {
    return aurora::image::sample<1>(i, {c, 0, 0}, 0);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_1Da(AURORA_SLOT i, AURORA_SLOT, AURORA_F2 c) {
    return aurora::image::sample<1>(i, {c.x, 0, 0}, aurora::image::layerIndex(i, c.y));
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_2D(AURORA_SLOT i, AURORA_SLOT, AURORA_F2 c) {
    return aurora::image::sample<2>(i, {c.x, c.y, 0}, 0);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_2Da(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c) {
    return aurora::image::sample<2>(i, {c.x, c.y, 0}, aurora::image::layerIndex(i, c.z));
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_3D(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c) {
    return aurora::image::sample<3>(i, {c.x, c.y, c.z}, 0);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_CM(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c) {
    return aurora::image::sampleCube(i, {c.x, c.y, c.z}, 0);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_CMa(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c) {
    return aurora::image::sampleCube(i, {c.x, c.y, c.z}, aurora::image::layerIndex(i, c.w * 6) / 6);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_lod_1D(AURORA_SLOT i, AURORA_SLOT, float c, float l) {
    return aurora::image::sample<1>(i, {c, 0, 0}, 0, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_lod_1Da(AURORA_SLOT i, AURORA_SLOT, AURORA_F2 c,
                                                  float l) {
    return aurora::image::sample<1>(i, {c.x, 0, 0}, aurora::image::layerIndex(i, c.y), l);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_lod_2D(AURORA_SLOT i, AURORA_SLOT, AURORA_F2 c, float l) {
    return aurora::image::sample<2>(i, {c.x, c.y, 0}, 0, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_lod_2Da(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c,
                                                  float l) {
    return aurora::image::sample<2>(i, {c.x, c.y, 0}, aurora::image::layerIndex(i, c.z), l);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_lod_3D(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c, float l) {
    return aurora::image::sample<3>(i, {c.x, c.y, c.z}, 0, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_lod_CM(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c, float l) {
    return aurora::image::sampleCube(i, {c.x, c.y, c.z}, 0, l);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_lod_CMa(AURORA_SLOT i, AURORA_SLOT, AURORA_F4 c,
                                                  float l) {
    return aurora::image::sampleCube(i, {c.x, c.y, c.z}, aurora::image::layerIndex(i, c.w * 6) / 6,
                                     l);
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_grad_1D(AURORA_SLOT i, AURORA_SLOT s, float c, float dx,
                                                  float dy) {
    return __ockl_image_sample_lod_1D(i, s, c,
                                      aurora::image::gradientLevel(i, {dx, 0, 0}, {dy, 0, 0}));
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_grad_1Da(AURORA_SLOT i, AURORA_SLOT s, AURORA_F2 c,
                                                   float dx, float dy) {
    return __ockl_image_sample_lod_1Da(i, s, c,
                                       aurora::image::gradientLevel(i, {dx, 0, 0}, {dy, 0, 0}));
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_grad_2D(AURORA_SLOT i, AURORA_SLOT s, AURORA_F2 c,
                                                  AURORA_F2 dx, AURORA_F2 dy) {
    return __ockl_image_sample_lod_2D(
        i, s, c, aurora::image::gradientLevel(i, {dx.x, dx.y, 0}, {dy.x, dy.y, 0}));
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_grad_2Da(AURORA_SLOT i, AURORA_SLOT s, AURORA_F4 c,
                                                   AURORA_F2 dx, AURORA_F2 dy) {
    return __ockl_image_sample_lod_2Da(
        i, s, c, aurora::image::gradientLevel(i, {dx.x, dx.y, 0}, {dy.x, dy.y, 0}));
}
AURORA_OCKL AURORA_F4 __ockl_image_sample_grad_3D(AURORA_SLOT i, AURORA_SLOT s, AURORA_F4 c,
                                                  AURORA_F4 dx, AURORA_F4 dy) {
    return __ockl_image_sample_lod_3D(
        i, s, c, aurora::image::gradientLevel(i, {dx.x, dx.y, dx.z}, {dy.x, dy.y, dy.z}));
}
#define AURORA_GATHER(name, channel)                                                               \
    AURORA_OCKL AURORA_F4 __ockl_image_gather4##name##_2D(AURORA_SLOT i, AURORA_SLOT,              \
                                                          AURORA_F2 c) {                           \
        return aurora::image::gather(i, c, channel);                                               \
    }
AURORA_GATHER(r, 0)
AURORA_GATHER(g, 1)
AURORA_GATHER(b, 2)
AURORA_GATHER(a, 3)
#undef AURORA_GATHER
#define AURORA_QUERY(shape)                                                                        \
    AURORA_OCKL int __ockl_image_channel_data_type_##shape(AURORA_SLOT i) {                        \
        return int(i[aurora::image::DataType]);                                                    \
    }                                                                                              \
    AURORA_OCKL int __ockl_image_channel_order_##shape(AURORA_SLOT i) {                            \
        return int(i[aurora::image::Order]);                                                       \
    }
AURORA_QUERY(1D)
AURORA_QUERY(1Da)
AURORA_QUERY(1Db)
AURORA_QUERY(2D)
AURORA_QUERY(2Da)
AURORA_QUERY(2Dad)
AURORA_QUERY(2Dd)
AURORA_QUERY(3D)
AURORA_QUERY(CM)
AURORA_QUERY(CMa)
#undef AURORA_QUERY
#undef AURORA_OCKL
#undef AURORA_SLOT
#undef AURORA_F2
#undef AURORA_F4
#undef AURORA_I2
#undef AURORA_I4
}
#undef AURORA_IMAGE
#endif
