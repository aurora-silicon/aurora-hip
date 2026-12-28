#pragma once

// Match the std430 element layout used by our Vulkan storage buffers.
// Host aggregates expose the HIP component names and keep array strides
// independent of the host compiler's native SIMD ABI.
#define AURORA_VECTOR_TYPES(name, T) \
    struct name##1 { T x; }; \
    struct alignas(2 * sizeof(T)) name##2 { T x, y; }; \
    struct name##3 { T x, y, z; }; \
    struct alignas(sizeof(T) >= 4 ? 16 : 4 * sizeof(T)) name##4 { T x, y, z, w; }; \
    constexpr name##1 make_##name##1(T x) { return {x}; } \
    constexpr name##2 make_##name##2(T x, T y) { return {x, y}; } \
    constexpr name##3 make_##name##3(T x, T y, T z) { return {x, y, z}; } \
    constexpr name##4 make_##name##4(T x, T y, T z, T w) { return {x, y, z, w}; }
AURORA_VECTOR_TYPES(char, signed char)
AURORA_VECTOR_TYPES(uchar, unsigned char)
AURORA_VECTOR_TYPES(short, short)
AURORA_VECTOR_TYPES(ushort, unsigned short)
AURORA_VECTOR_TYPES(int, int)
AURORA_VECTOR_TYPES(uint, unsigned)
AURORA_VECTOR_TYPES(long, long)
AURORA_VECTOR_TYPES(ulong, unsigned long)
AURORA_VECTOR_TYPES(longlong, long long)
AURORA_VECTOR_TYPES(ulonglong, unsigned long long)
AURORA_VECTOR_TYPES(float, float)
AURORA_VECTOR_TYPES(double, double)
#undef AURORA_VECTOR_TYPES

static_assert(sizeof(float2) == 8 && sizeof(int2) == 8 && sizeof(uint2) == 8);
static_assert(sizeof(float4) == 16 && sizeof(int4) == 16 && sizeof(uint4) == 16);
