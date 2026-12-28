#pragma once

#include <hip/hip_bfloat16.h>

using __hip_bfloat16 = hip_bfloat16;

inline __hip_bfloat16 __float2bfloat16(float x) { return __hip_bfloat16(x); }
inline __hip_bfloat16 __float2bfloat16_rn(float x) { return __hip_bfloat16(x); }
inline float __bfloat162float(__hip_bfloat16 x) { return float(x); }
