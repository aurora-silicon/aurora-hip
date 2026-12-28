#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_vector_types.h>
#include <algorithm>
#include <cmath>
#include <type_traits>

// Host conversions for HIP's eight-bit floating-point formats. Kernels use
// ROCm's device definitions, which share these names and encodings.
enum __hip_fp8_interpretation_t {
    __HIP_E4M3 = 0,
    __HIP_E5M2 = 1,
    __HIP_E4M3_FNUZ = 2,
    __HIP_E5M2_FNUZ = 3,
};
enum __hip_saturation_t {
    __HIP_NOSAT = 0,
    __HIP_SATFINITE = 1,
};
typedef unsigned char __hip_fp8_storage_t;
typedef unsigned short __hip_fp8x2_storage_t; // The first element is in the low byte.
typedef unsigned int __hip_fp8x4_storage_t;

namespace aurora::fp8 {
// The OCP formats keep signed zero and NaNs above the largest finite value,
// and E5M2 also has infinities. FNUZ formats have one NaN, 0x80, which takes
// negative zero's encoding.
struct Format {
    int mantissa, bias;
    unsigned char largest, infinity;
    bool fnuz;
};
constexpr Format format(__hip_fp8_interpretation_t type) {
    switch (type) {
    case __HIP_E4M3: return {3, 7, 0x7e, 0x7f, false};
    case __HIP_E5M2: return {2, 15, 0x7b, 0x7c, false};
    case __HIP_E4M3_FNUZ: return {3, 8, 0x7f, 0x80, true};
    default: return {2, 16, 0x7f, 0x80, true};
    }
}
// Every source format widens exactly to double, so this rounds only once,
// to nearest with ties to even.
inline __hip_fp8_storage_t encode(double value, __hip_saturation_t saturate,
                                  __hip_fp8_interpretation_t type) {
    const auto f = format(type);
    const int sign = std::signbit(value) ? 0x80 : 0;
    if (std::isnan(value)) return static_cast<__hip_fp8_storage_t>(f.fnuz ? 0x80 : sign | 0x7f);
    const double magnitude = std::fabs(value);
    int code = 0x100;
    if (!std::isinf(magnitude)) {
        // Subnormals share the smallest normal exponent.
        const int smallest = 1 - f.bias;
        const int exponent = magnitude == 0 ? smallest : std::max(std::ilogb(magnitude), smallest);
        const double scaled = std::ldexp(magnitude, f.mantissa - exponent);
        int digits = static_cast<int>(scaled);
        const double rest = scaled - digits;
        digits += rest > 0.5 || (rest == 0.5 && digits % 2);
        // The implicit leading bit, and any carry, increments the exponent.
        code = ((exponent - smallest) << f.mantissa) + digits;
    }
    if (code > f.largest) code = saturate == __HIP_SATFINITE ? f.largest : f.infinity;
    return static_cast<__hip_fp8_storage_t>(f.fnuz && !code ? 0 : code | sign);
}
inline float decode(__hip_fp8_storage_t bits, __hip_fp8_interpretation_t type) {
    const auto f = format(type);
    const int code = bits & 0x7f;
    float magnitude;
    if (f.fnuz ? bits == 0x80 : code > f.largest)
        magnitude = type == __HIP_E5M2 && code == f.infinity ? INFINITY : NAN;
    else {
        const int exponent = code >> f.mantissa, digits = code & ((1 << f.mantissa) - 1);
        magnitude = std::ldexp(static_cast<float>(digits + (exponent ? 1 << f.mantissa : 0)),
                               std::max(exponent, 1) - f.bias - f.mantissa);
    }
    return bits & 0x80 ? -magnitude : magnitude;
}
template <class T>
inline constexpr bool scalar = std::is_arithmetic_v<T> || std::is_same_v<T, __half> ||
                               std::is_same_v<T, __hip_bfloat16>;
// HIP converts integers through float.
template <class T> double widen(T value) {
    if constexpr (std::is_same_v<T, double>) return value;
    else return static_cast<float>(value);
}
template <class T, class = void> inline constexpr bool two = false;
template <class T> inline constexpr bool two<T, decltype(void(T::x), void(T::y))> = true;
template <class T, class = void> inline constexpr bool four = false;
template <class T> inline constexpr bool four<T, decltype(void(T::z), void(T::w))> = two<T>;

template <class T>
__hip_fp8x2_storage_t encode2(const T& v, __hip_saturation_t saturate, __hip_fp8_interpretation_t type) {
    return static_cast<__hip_fp8x2_storage_t>(encode(widen(v.x), saturate, type) |
                                              encode(widen(v.y), saturate, type) << 8);
}
template <class T>
__hip_fp8x4_storage_t encode4(const T& v, __hip_saturation_t saturate, __hip_fp8_interpretation_t type) {
    return encode2(float2{static_cast<float>(v.x), static_cast<float>(v.y)}, saturate, type) |
           static_cast<unsigned>(encode2(float2{static_cast<float>(v.z), static_cast<float>(v.w)},
                                         saturate, type)) << 16;
}
inline float2 decode2(unsigned bits, __hip_fp8_interpretation_t type) {
    return {decode(static_cast<__hip_fp8_storage_t>(bits), type),
            decode(static_cast<__hip_fp8_storage_t>(bits >> 8), type)};
}

template <__hip_fp8_interpretation_t type> struct Scalar {
    __hip_fp8_storage_t __x;
    Scalar() = default;
    template <class T, std::enable_if_t<scalar<T>, int> = 0>
    Scalar(T value) : __x(encode(widen(value), __HIP_SATFINITE, type)) {}
    template <class T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    operator T() const { return static_cast<T>(decode(__x, type)); }
    operator __half() const { return decode(__x, type); }
    operator __hip_bfloat16() const { return decode(__x, type); }
};
template <__hip_fp8_interpretation_t type> struct Pair {
    __hip_fp8x2_storage_t __x;
    Pair() = default;
    template <class T, std::enable_if_t<two<T> && !four<T>, int> = 0>
    Pair(const T& value) : __x(encode2(value, __HIP_SATFINITE, type)) {}
    operator float2() const { return decode2(__x, type); }
    operator __half2() const {
        const auto value = decode2(__x, type);
        return {value.x, value.y};
    }
};
template <__hip_fp8_interpretation_t type> struct Quad {
    __hip_fp8x4_storage_t __x;
    Quad() = default;
    template <class T, std::enable_if_t<four<T>, int> = 0>
    Quad(const T& value) : __x(encode4(value, __HIP_SATFINITE, type)) {}
    operator float4() const {
        const auto low = decode2(__x, type), high = decode2(__x >> 16, type);
        return {low.x, low.y, high.x, high.y};
    }
};
} // namespace aurora::fp8

#define AURORA_FP8_TYPES(name, type) \
    struct __hip_fp8_##name : aurora::fp8::Scalar<type> { using Scalar::Scalar; }; \
    struct __hip_fp8x2_##name : aurora::fp8::Pair<type> { using Pair::Pair; }; \
    struct __hip_fp8x4_##name : aurora::fp8::Quad<type> { using Quad::Quad; };
AURORA_FP8_TYPES(e4m3, __HIP_E4M3)
AURORA_FP8_TYPES(e5m2, __HIP_E5M2)
AURORA_FP8_TYPES(e4m3_fnuz, __HIP_E4M3_FNUZ)
AURORA_FP8_TYPES(e5m2_fnuz, __HIP_E5M2_FNUZ)
#undef AURORA_FP8_TYPES

inline __hip_fp8_storage_t __hip_cvt_float_to_fp8(float value, __hip_saturation_t saturate,
                                                  __hip_fp8_interpretation_t type) {
    return aurora::fp8::encode(value, saturate, type);
}
inline __hip_fp8_storage_t __hip_cvt_double_to_fp8(double value, __hip_saturation_t saturate,
                                                   __hip_fp8_interpretation_t type) {
    return aurora::fp8::encode(value, saturate, type);
}
inline __hip_fp8_storage_t __hip_cvt_halfraw_to_fp8(__half_raw value, __hip_saturation_t saturate,
                                                    __hip_fp8_interpretation_t type) {
    return aurora::fp8::encode(__half(value), saturate, type);
}
inline __hip_fp8_storage_t __hip_cvt_bfloat16raw_to_fp8(__hip_bfloat16_raw value,
                                                        __hip_saturation_t saturate,
                                                        __hip_fp8_interpretation_t type) {
    return aurora::fp8::encode(static_cast<float>(__hip_bfloat16(value)), saturate, type);
}
inline __hip_fp8x2_storage_t __hip_cvt_float2_to_fp8x2(float2 value, __hip_saturation_t saturate,
                                                       __hip_fp8_interpretation_t type) {
    return aurora::fp8::encode2(value, saturate, type);
}
inline __hip_fp8x2_storage_t __hip_cvt_double2_to_fp8x2(double2 value, __hip_saturation_t saturate,
                                                        __hip_fp8_interpretation_t type) {
    return aurora::fp8::encode2(value, saturate, type);
}
inline __hip_fp8x2_storage_t __hip_cvt_halfraw2_to_fp8x2(__half2_raw value, __hip_saturation_t saturate,
                                                         __hip_fp8_interpretation_t type) {
    return aurora::fp8::encode2(__half2(value), saturate, type);
}
inline __half_raw __hip_cvt_fp8_to_halfraw(__hip_fp8_storage_t value, __hip_fp8_interpretation_t type) {
    return __half(aurora::fp8::decode(value, type));
}
inline __half2_raw __hip_cvt_fp8x2_to_halfraw2(__hip_fp8x2_storage_t value,
                                               __hip_fp8_interpretation_t type) {
    const auto pair = aurora::fp8::decode2(value, type);
    return {__half(pair.x), __half(pair.y)};
}
