#pragma once

#include <hip/hip_complex.h>

using cuFloatComplex = hipFloatComplex;
using cuComplex = cuFloatComplex;
constexpr cuComplex make_cuComplex(float x, float y) { return {x, y}; }
constexpr cuFloatComplex make_cuFloatComplex(float x, float y) { return {x, y}; }
constexpr float cuCrealf(cuComplex z) { return hipCrealf(z); }
constexpr float cuCimagf(cuComplex z) { return hipCimagf(z); }
constexpr cuComplex cuConjf(cuComplex z) { return hipConjf(z); }

constexpr cuComplex cuCaddf(cuComplex a, cuComplex b) { return hipCaddf(a, b); }
constexpr cuComplex cuCsubf(cuComplex a, cuComplex b) { return hipCsubf(a, b); }
constexpr cuComplex cuCmulf(cuComplex a, cuComplex b) { return hipCmulf(a, b); }
inline cuComplex cuCdivf(cuComplex a, cuComplex b) { return hipCdivf(a, b); }
inline float cuCabsf(cuComplex z) { return hipCabsf(z); }
inline cuComplex cuCfmaf(cuComplex a, cuComplex b, cuComplex c) { return hipCfmaf(a, b, c); }

#if defined(__HIP__) && defined(__clang__) && defined(__HIP_PLATFORM_AURORA__)
// Device code cannot call the host std::complex division implementation.
// Scale by the larger denominator component before forming the quotient.
__device__ inline cuComplex cuCdivf(cuComplex a, cuComplex b) {
    if (fabsf(b.x) >= fabsf(b.y)) {
        float r = b.y / b.x;
        float d = b.x + r * b.y;
        return {(a.x + r * a.y) / d, (a.y - r * a.x) / d};
    }
    float r = b.x / b.y;
    float d = b.y + r * b.x;
    return {(a.y + r * a.x) / d, (r * a.y - a.x) / d};
}
__device__ inline cuComplex cuCfmaf(cuComplex a, cuComplex b, cuComplex c) {
    return {fmaf(-a.y, b.y, fmaf(a.x, b.x, c.x)), fmaf(a.x, b.y, fmaf(a.y, b.x, c.y))};
}
#endif
