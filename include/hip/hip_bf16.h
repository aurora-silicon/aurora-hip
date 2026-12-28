#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_vector_types.h>

using __hip_bfloat16 = hip_bfloat16;

struct __hip_bfloat162_raw {
    unsigned short x, y;
};

struct alignas(4) __hip_bfloat162 {
    __hip_bfloat16 x, y;

    __hip_bfloat162() = default;
    constexpr __hip_bfloat162(__hip_bfloat16 lo, __hip_bfloat16 hi) : x(lo), y(hi) {}
    constexpr __hip_bfloat162(const __hip_bfloat162_raw& raw)
        : x(__hip_bfloat16_raw{raw.x}), y(__hip_bfloat16_raw{raw.y}) {}
    constexpr operator __hip_bfloat162_raw() const { return {x.data, y.data}; }
    constexpr operator float2() const { return {float(x), float(y)}; }

    constexpr __hip_bfloat162& operator+=(__hip_bfloat162 v) { return *this = {x + v.x, y + v.y}; }
    constexpr __hip_bfloat162& operator-=(__hip_bfloat162 v) { return *this = {x - v.x, y - v.y}; }
    constexpr __hip_bfloat162& operator*=(__hip_bfloat162 v) { return *this = {x * v.x, y * v.y}; }
    constexpr __hip_bfloat162& operator/=(__hip_bfloat162 v) { return *this = {x / v.x, y / v.y}; }
    constexpr __hip_bfloat162 operator-() const { return {-x, -y}; }

    // Templates leave precedence to a program's own operators.
#define AURORA_BF162_OP(op) \
    template <class T, std::enable_if_t<std::is_same_v<T, __hip_bfloat162>, int> = 0> \
    friend constexpr __hip_bfloat162 operator op(T a, T b) { return a op##= b; }
    AURORA_BF162_OP(+)
    AURORA_BF162_OP(-)
    AURORA_BF162_OP(*)
    AURORA_BF162_OP(/)
#undef AURORA_BF162_OP
    template <class T, std::enable_if_t<std::is_same_v<T, __hip_bfloat162>, int> = 0>
    friend constexpr bool operator==(T a, T b) { return a.x == b.x && a.y == b.y; }
    template <class T, std::enable_if_t<std::is_same_v<T, __hip_bfloat162>, int> = 0>
    friend constexpr bool operator!=(T a, T b) { return !(a == b); }
};
static_assert(sizeof(__hip_bfloat162) == 4 && alignof(__hip_bfloat162) == 4);
static_assert(std::is_trivially_copyable_v<__hip_bfloat162> && std::is_trivial_v<__hip_bfloat162>);

constexpr __hip_bfloat16 __float2bfloat16(float x) { return x; }
constexpr __hip_bfloat16 __float2bfloat16_rn(float x) { return x; }
constexpr __hip_bfloat16 __double2bfloat16(double x) { return x; }
constexpr __hip_bfloat16 __int2bfloat16_rn(int x) { return x; }
constexpr float __bfloat162float(__hip_bfloat16 x) { return x; }
constexpr unsigned short __bfloat16_as_ushort(__hip_bfloat16 x) { return x.data; }
constexpr short __bfloat16_as_short(__hip_bfloat16 x) { return static_cast<short>(x.data); }
constexpr __hip_bfloat16 __ushort_as_bfloat16(unsigned short x) { return __hip_bfloat16_raw{x}; }
constexpr __hip_bfloat16 __short_as_bfloat16(short x) {
    return __ushort_as_bfloat16(static_cast<unsigned short>(x));
}

constexpr __hip_bfloat162 __float22bfloat162_rn(float2 v) { return {v.x, v.y}; }
constexpr float2 __bfloat1622float2(__hip_bfloat162 v) { return v; }
constexpr __hip_bfloat162 __bfloat162bfloat162(__hip_bfloat16 x) { return {x, x}; }
constexpr __hip_bfloat162 __halves2bfloat162(__hip_bfloat16 x, __hip_bfloat16 y) { return {x, y}; }
constexpr __hip_bfloat16 __low2bfloat16(__hip_bfloat162 v) { return v.x; }
constexpr __hip_bfloat16 __high2bfloat16(__hip_bfloat162 v) { return v.y; }
constexpr float __low2float(__hip_bfloat162 v) { return v.x; }
constexpr float __high2float(__hip_bfloat162 v) { return v.y; }
constexpr __hip_bfloat162 __low2bfloat162(__hip_bfloat162 v) { return {v.x, v.x}; }
constexpr __hip_bfloat162 __high2bfloat162(__hip_bfloat162 v) { return {v.y, v.y}; }
constexpr __hip_bfloat162 __lows2bfloat162(__hip_bfloat162 a, __hip_bfloat162 b) {
    return {a.x, b.x};
}
constexpr __hip_bfloat162 __highs2bfloat162(__hip_bfloat162 a, __hip_bfloat162 b) {
    return {a.y, b.y};
}
constexpr __hip_bfloat162 __lowhigh2highlow(__hip_bfloat162 v) { return {v.y, v.x}; }

constexpr bool __hisnan(__hip_bfloat16 x) { return (x.data & 0x7fffu) > 0x7f80u; }
constexpr int __hisinf(__hip_bfloat16 x) {
    return x.data == 0x7f80u ? 1 : x.data == 0xff80u ? -1 : 0;
}
