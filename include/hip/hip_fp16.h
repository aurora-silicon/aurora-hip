#pragma once

#include <hip/hip_vector_types.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

// The host toolchain and shader storage both use IEEE 754 binary16.
#if !defined(__FLT16_MANT_DIG__) || __FLT16_MANT_DIG__ != 11
#error "Aurora HIP half support requires compiler _Float16 support"
#endif

// Unconverted storage, in the member order of ROCm's definition. Use the
// designated form __half_raw{.x = bits} to supply an encoding.
struct __half_raw {
    union {
        _Float16 data;
        unsigned short x;
    };
};
struct alignas(4) __half2_raw {
    __half_raw x, y;
};

struct __half;
struct __half2;

namespace aurora::fp16 {
template <class T>
inline constexpr bool scalar = std::is_arithmetic_v<T> || std::is_same_v<T, _Float16>;
// Mixed operations need at least one operand of the class type.
template <class H, class A, class B>
using operands = std::enable_if_t<(std::is_same_v<A, H> && (std::is_same_v<B, H> || scalar<B>)) ||
                                      (std::is_same_v<B, H> && scalar<A>), int>;
// Evaluate operators on the built-in type and return its results as __half.
template <class T>
using native = std::conditional_t<std::is_same_v<T, __half>, _Float16, T>;
template <class T>
using result = std::conditional_t<std::is_same_v<T, _Float16>, __half, T>;
} // namespace aurora::fp16

// A class rather than an alias of _Float16. Programs overload operators on
// __half and wrap it in types that also convert to float, which is ambiguous
// when half to float is itself a built-in conversion. The single conversion
// to float keeps calls such as std::isnan(half) unambiguous.
//
// The operators are templates so that a program's own non-template
// operator==(__half, __half) takes precedence. As hidden friends they are not
// considered for wrapper types merely convertible to __half.
struct __half {
    __half() = default;
    constexpr __half(const __half_raw& raw) : bits_(raw.x) {}
    template <class T, std::enable_if_t<aurora::fp16::scalar<T>, int> = 0>
    constexpr __half(T value)
        : bits_(__builtin_bit_cast(unsigned short, static_cast<_Float16>(value))) {}

    constexpr operator float() const { return __builtin_bit_cast(_Float16, bits_); }
    operator float() const volatile {
        unsigned short bits = bits_;
        return __builtin_bit_cast(_Float16, bits);
    }
    // Explicit, so that conversions to wider types always go through float.
    constexpr explicit operator _Float16() const { return __builtin_bit_cast(_Float16, bits_); }
    constexpr operator __half_raw() const { return __half_raw{.x = bits_}; }
    operator __half_raw() const volatile { return __half_raw{.x = bits_}; }

#define AURORA_HALF_OP(op) \
    template <class A, class B, aurora::fp16::operands<__half, A, B> = 0, \
              class X = aurora::fp16::native<A>, class Y = aurora::fp16::native<B>> \
    friend constexpr aurora::fp16::result<decltype(X() op Y())> operator op(A a, B b) { \
        return static_cast<X>(a) op static_cast<Y>(b); \
    }
    AURORA_HALF_OP(+)
    AURORA_HALF_OP(-)
    AURORA_HALF_OP(*)
    AURORA_HALF_OP(/)
    AURORA_HALF_OP(==)
    AURORA_HALF_OP(!=)
    AURORA_HALF_OP(<)
    AURORA_HALF_OP(<=)
    AURORA_HALF_OP(>)
    AURORA_HALF_OP(>=)
#undef AURORA_HALF_OP

    // Like the built-in type, evaluate mixed operands at the wider precision
    // and round once on assignment.
    template <class T> constexpr __half& operator+=(T x) { return *this = __half(*this + x); }
    template <class T> constexpr __half& operator-=(T x) { return *this = __half(*this - x); }
    template <class T> constexpr __half& operator*=(T x) { return *this = __half(*this * x); }
    template <class T> constexpr __half& operator/=(T x) { return *this = __half(*this / x); }
    constexpr __half& operator++() { return *this += 1; }
    constexpr __half& operator--() { return *this -= 1; }
    constexpr __half operator++(int) {
        __half old = *this;
        ++*this;
        return old;
    }
    constexpr __half operator--(int) {
        __half old = *this;
        --*this;
        return old;
    }
    constexpr __half operator+() const { return *this; }
    constexpr __half operator-() const {
        return __half_raw{.x = static_cast<unsigned short>(bits_ ^ 0x8000u)};
    }

  private:
    unsigned short bits_;
};
using half = __half;
static_assert(sizeof(__half) == 2 && alignof(__half) == 2);
static_assert(std::is_trivially_copyable_v<__half> && std::is_trivial_v<__half>);

constexpr float __half2float(__half value) { return value; }
constexpr __half __float2half(float value) { return value; }
constexpr __half __float2half_rn(float value) { return value; }
constexpr __half __double2half(double value) { return value; }
constexpr unsigned short __half_as_ushort(__half h) { return static_cast<__half_raw>(h).x; }
constexpr short __half_as_short(__half h) { return static_cast<short>(__half_as_ushort(h)); }
constexpr __half __ushort_as_half(unsigned short v) { return __half_raw{.x = v}; }
constexpr __half __short_as_half(short v) { return __ushort_as_half(static_cast<unsigned short>(v)); }

#define HIPRT_ZERO_FP16 __ushort_as_half(0x0000)
#define HIPRT_NEG_ZERO_FP16 __ushort_as_half(0x8000)
#define HIPRT_ONE_FP16 __ushort_as_half(0x3c00)
#define HIPRT_MIN_DENORM_FP16 __ushort_as_half(0x0001)
#define HIPRT_MAX_NORMAL_FP16 __ushort_as_half(0x7bff)
#define HIPRT_INF_FP16 __ushort_as_half(0x7c00)
#define HIPRT_NAN_FP16 __ushort_as_half(0x7fff)

// Correct the nearest value by one encoding when it lies on the wrong side.
// This also turns an overflow to infinity into the largest finite value.
constexpr __half __float2half_rd(float value) {
    __half h = value;
    if (!(__half2float(h) > value)) return h;
    unsigned short bits = __half_as_ushort(h);
    return __ushort_as_half(static_cast<unsigned short>(bits & 0x8000u ? bits + 1 : bits - 1));
}
constexpr __half __float2half_ru(float value) { return -__float2half_rd(-value); }
constexpr __half __float2half_rz(float value) {
    return value < 0.0f ? __float2half_ru(value) : __float2half_rd(value);
}

inline bool __hisnan(__half h) { return std::isnan(__half2float(h)); }
inline int __hisinf(__half h) {
    float f = h;
    return std::isinf(f) ? (f < 0.0f ? -1 : 1) : 0;
}
constexpr bool __heq(__half a, __half b) { return __half2float(a) == __half2float(b); }
constexpr bool __hne(__half a, __half b) { return __half2float(a) != __half2float(b); }
constexpr bool __hlt(__half a, __half b) { return __half2float(a) < __half2float(b); }
constexpr bool __hle(__half a, __half b) { return __half2float(a) <= __half2float(b); }
constexpr bool __hgt(__half a, __half b) { return __half2float(a) > __half2float(b); }
constexpr bool __hge(__half a, __half b) { return __half2float(a) >= __half2float(b); }

constexpr __half __habs(__half h) {
    return __ushort_as_half(static_cast<unsigned short>(__half_as_ushort(h) & 0x7fffu));
}
// The plain forms return the other operand for a NaN; the _nan forms return NaN.
constexpr __half __hmin(__half a, __half b) { return a < b || b != b ? a : b; }
constexpr __half __hmax(__half a, __half b) { return a > b || b != b ? a : b; }
constexpr __half __hmin_nan(__half a, __half b) { return a < b || a != a ? a : b; }
constexpr __half __hmax_nan(__half a, __half b) { return a > b || a != a ? a : b; }

struct alignas(4) __half2 {
#ifdef __clang__
    // ROCm also exposes the lanes as a Clang vector. GCC does not allow
    // members with constructors in an anonymous struct.
    union {
        struct { __half x, y; };
        _Float16 data __attribute__((ext_vector_type(2)));
    };
#else
    __half x, y;
#endif
    __half2() = default;
    constexpr __half2(__half lo, __half hi) : x(lo), y(hi) {}
    constexpr __half2(const __half2_raw& raw) : x(raw.x), y(raw.y) {}
    // A scalar fills both lanes, as with ROCm's native vector.
    template <class T, std::enable_if_t<aurora::fp16::scalar<T>, int> = 0>
    constexpr __half2(T value) : x(value), y(value) {}
    constexpr operator __half2_raw() const { return {x, y}; }

    constexpr __half2& operator+=(__half2 v) { return *this = {x + v.x, y + v.y}; }
    constexpr __half2& operator-=(__half2 v) { return *this = {x - v.x, y - v.y}; }
    constexpr __half2& operator*=(__half2 v) { return *this = {x * v.x, y * v.y}; }
    constexpr __half2& operator/=(__half2 v) { return *this = {x / v.x, y / v.y}; }
    constexpr __half2& operator++() { return *this += 1; }
    constexpr __half2& operator--() { return *this -= 1; }
    constexpr __half2 operator++(int) {
        __half2 old = *this;
        ++*this;
        return old;
    }
    constexpr __half2 operator--(int) {
        __half2 old = *this;
        --*this;
        return old;
    }
    constexpr __half2 operator+() const { return *this; }
    constexpr __half2 operator-() const { return {-x, -y}; }

#define AURORA_HALF2_OP(op) \
    template <class A, class B, aurora::fp16::operands<__half2, A, B> = 0> \
    friend constexpr __half2 operator op(A a, B b) { \
        __half2 v(a); \
        return v op##= __half2(b); \
    }
    AURORA_HALF2_OP(+)
    AURORA_HALF2_OP(-)
    AURORA_HALF2_OP(*)
    AURORA_HALF2_OP(/)
#undef AURORA_HALF2_OP
    // A comparison holds when it holds in both lanes.
#define AURORA_HALF2_COMPARE(op, compare) \
    template <class A, class B, aurora::fp16::operands<__half2, A, B> = 0> \
    friend constexpr bool operator op(A a, B b) { \
        __half2 v(a), w(b); \
        return compare(v.x, w.x) && compare(v.y, w.y); \
    }
    AURORA_HALF2_COMPARE(==, __heq)
    AURORA_HALF2_COMPARE(<, __hlt)
    AURORA_HALF2_COMPARE(>, __hgt)
#undef AURORA_HALF2_COMPARE
    template <class A, class B, aurora::fp16::operands<__half2, A, B> = 0>
    friend constexpr bool operator!=(A a, B b) { return !(a == b); }
};
using half2 = __half2;
static_assert(sizeof(__half2) == 4 && alignof(__half2) == 4);
static_assert(std::is_trivially_copyable_v<__half2> && std::is_trivial_v<__half2>);

constexpr half2 make_half2(half x, half y) { return {x, y}; }
constexpr half2 __halves2half2(half x, half y) { return {x, y}; }
constexpr half2 __half2half2(half x) { return {x, x}; }
constexpr half __low2half(half2 v) { return v.x; }
constexpr half __high2half(half2 v) { return v.y; }
constexpr float __low2float(half2 v) { return v.x; }
constexpr float __high2float(half2 v) { return v.y; }
constexpr half2 __low2half2(half2 v) { return {v.x, v.x}; }
constexpr half2 __high2half2(half2 v) { return {v.y, v.y}; }
constexpr half2 __lows2half2(half2 a, half2 b) { return {a.x, b.x}; }
constexpr half2 __highs2half2(half2 a, half2 b) { return {a.y, b.y}; }
constexpr half2 __lowhigh2highlow(half2 v) { return {v.y, v.x}; }
constexpr half2 __float2half2_rn(float x) { return __half2half2(__float2half_rn(x)); }
constexpr half2 __floats2half2_rn(float x, float y) {
    return {__float2half_rn(x), __float2half_rn(y)};
}
constexpr half2 __float22half2_rn(float2 v) { return __floats2half2_rn(v.x, v.y); }
constexpr float2 __half22float2(half2 v) { return {__half2float(v.x), __half2float(v.y)}; }

constexpr half2 __hadd2(half2 a, half2 b) { return a += b; }
constexpr half2 __hsub2(half2 a, half2 b) { return a -= b; }
constexpr half2 __hmul2(half2 a, half2 b) { return a *= b; }
constexpr half2 __h2div(half2 a, half2 b) { return a /= b; }
constexpr half2 __hneg2(half2 a) { return -a; }
constexpr half2 __habs2(half2 a) { return {__habs(a.x), __habs(a.y)}; }
constexpr bool __hbeq2(half2 a, half2 b) { return __heq(a.x, b.x) && __heq(a.y, b.y); }
constexpr bool __hbne2(half2 a, half2 b) { return __hne(a.x, b.x) || __hne(a.y, b.y); }
inline half2 __hisnan2(half2 a) { return {__half(__hisnan(a.x)), __half(__hisnan(a.y))}; }
inline half2 __hisinf2(half2 a) { return {__half(__hisinf(a.x) != 0), __half(__hisinf(a.y) != 0)}; }
