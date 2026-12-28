#pragma once

#include <hip/hip_vector_types.h>
#include <cmath>
#include <cstdint>
#include <cstring>

// The host toolchain and shader storage both use IEEE 754 binary16.
#if !defined(__FLT16_MANT_DIG__) || __FLT16_MANT_DIG__ != 11
#error "Aurora HIP half support requires compiler _Float16 support"
#endif
using __half = _Float16;
using half = __half;
static_assert(sizeof(__half) == 2);

struct __half_raw {
    unsigned short x;
    constexpr __half_raw() : x(0) {}
    constexpr __half_raw(unsigned short bits) : x(bits) {}
    constexpr __half_raw(__half h) : x(__builtin_bit_cast(unsigned short, h)) {}
    constexpr operator __half() const { return __builtin_bit_cast(__half, x); }
};
struct __half2_raw {
    unsigned short x, y;
};

inline float __half2float(__half value) { return static_cast<float>(value); }
inline __half __float2half(float value) { return static_cast<__half>(value); }
inline __half __float2half_rn(float value) { return static_cast<__half>(value); }
inline __half __float2half_rz(float value) { return static_cast<__half>(value); }
inline __half __float2half_rd(float value) { return static_cast<__half>(value); }
inline __half __float2half_ru(float value) { return static_cast<__half>(value); }
inline __half __double2half(double value) { return static_cast<__half>(value); }
inline short __half_as_short(__half h) { return __builtin_bit_cast(short, h); }
inline unsigned short __half_as_ushort(__half h) { return __builtin_bit_cast(unsigned short, h); }
inline __half __short_as_half(short v) { return __builtin_bit_cast(__half, v); }
inline __half __ushort_as_half(unsigned short v) { return __builtin_bit_cast(__half, v); }
inline bool __hisnan(__half h) { return std::isnan(static_cast<float>(h)); }
inline int __hisinf(__half h) {
    float f = static_cast<float>(h);
    return std::isinf(f) ? (f < 0.0f ? -1 : 1) : 0;
}
inline bool __heq(__half a, __half b) { return a == b; }
inline bool __hne(__half a, __half b) { return a != b; }
inline bool __hlt(__half a, __half b) { return a < b; }
inline bool __hle(__half a, __half b) { return a <= b; }
inline bool __hgt(__half a, __half b) { return a > b; }
inline bool __hge(__half a, __half b) { return a >= b; }

struct alignas(4) __half2 {
    __half x, y;
    __half2() = default;
    constexpr __half2(__half lo, __half hi) : x(lo), y(hi) {}
};
using half2 = __half2;
static_assert(sizeof(__half2) == 4 && alignof(__half2) == 4);

inline half2 make_half2(half x, half y) { return {x, y}; }
inline half2 __halves2half2(half x, half y) { return {x, y}; }
inline half2 __half2half2(half x) { return {x, x}; }
inline half __low2half(half2 v) { return v.x; }
inline half __high2half(half2 v) { return v.y; }
inline float __low2float(half2 v) { return float(v.x); }
inline float __high2float(half2 v) { return float(v.y); }
inline half2 __low2half2(half2 v) { return {v.x, v.x}; }
inline half2 __high2half2(half2 v) { return {v.y, v.y}; }
inline half2 __lows2half2(half2 a, half2 b) { return {a.x, b.x}; }
inline half2 __highs2half2(half2 a, half2 b) { return {a.y, b.y}; }
inline half2 __lowhigh2highlow(half2 v) { return {v.y, v.x}; }
inline half2 __float2half2_rn(float x) { return __half2half2(__float2half_rn(x)); }
inline half2 __floats2half2_rn(float x, float y) {
    return {__float2half_rn(x), __float2half_rn(y)};
}
inline half2 __float22half2_rn(float2 v) { return __floats2half2_rn(v.x, v.y); }
inline float2 __half22float2(half2 v) { return {float(v.x), float(v.y)}; }

inline half2 operator+(half2 a, half2 b) { return {half(a.x + b.x), half(a.y + b.y)}; }
inline half2 operator-(half2 a, half2 b) { return {half(a.x - b.x), half(a.y - b.y)}; }
inline half2 operator*(half2 a, half2 b) { return {half(a.x * b.x), half(a.y * b.y)}; }
inline half2 operator/(half2 a, half2 b) { return {half(a.x / b.x), half(a.y / b.y)}; }
inline half2 operator-(half2 a) { return {half(-a.x), half(-a.y)}; }
inline half2 __hadd2(half2 a, half2 b) { return a + b; }
inline half2 __hsub2(half2 a, half2 b) { return a - b; }
inline half2 __hmul2(half2 a, half2 b) { return a * b; }
inline half2 __h2div(half2 a, half2 b) { return a / b; }
inline half2 __hneg2(half2 a) { return -a; }
inline bool __hbeq2(half2 a, half2 b) { return a.x == b.x && a.y == b.y; }
inline bool __hbne2(half2 a, half2 b) { return a.x != b.x || a.y != b.y; }
inline half2 __hisnan2(half2 a) {
    return {__hisnan(a.x) ? __half(1.0f) : __half(0.0f),
            __hisnan(a.y) ? __half(1.0f) : __half(0.0f)};
}
inline half2 __hisinf2(half2 a) {
    return {__hisinf(a.x) ? __half(1.0f) : __half(0.0f),
            __hisinf(a.y) ? __half(1.0f) : __half(0.0f)};
}
