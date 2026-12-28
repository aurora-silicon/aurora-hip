#pragma once

// The host toolchain and shader storage both use IEEE 754 binary16.
#if !defined(__FLT16_MANT_DIG__) || __FLT16_MANT_DIG__ != 11
#error "Aurora HIP half support requires compiler _Float16 support"
#endif
using __half = _Float16;
using half = __half;
static_assert(sizeof(__half) == 2);

inline float __half2float(__half value) { return static_cast<float>(value); }
inline __half __float2half(float value) { return static_cast<__half>(value); }
inline __half __float2half_rn(float value) { return static_cast<__half>(value); }
