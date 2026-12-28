#pragma once

#include <hip/hip_vector_types.h>
#include <cmath>

// Interleaved FP32 real and imaginary parts, with HIP float2 alignment.
using hipFloatComplex = float2;
using hipComplex = hipFloatComplex;

constexpr hipFloatComplex make_hipFloatComplex(float x, float y) { return {x, y}; }
constexpr hipComplex make_hipComplex(float x, float y) { return {x, y}; }
constexpr float hipCrealf(hipFloatComplex z) { return z.x; }
constexpr float hipCimagf(hipFloatComplex z) { return z.y; }
constexpr hipFloatComplex hipConjf(hipFloatComplex z) { return {z.x, -z.y}; }
constexpr float hipCsqabsf(hipFloatComplex z) { return z.x * z.x + z.y * z.y; }
inline float hipCabsf(hipFloatComplex z) { return std::hypot(z.x, z.y); }
constexpr hipFloatComplex hipCaddf(hipFloatComplex a, hipFloatComplex b) {
    return {a.x + b.x, a.y + b.y};
}
constexpr hipFloatComplex hipCsubf(hipFloatComplex a, hipFloatComplex b) {
    return {a.x - b.x, a.y - b.y};
}
constexpr hipFloatComplex hipCmulf(hipFloatComplex a, hipFloatComplex b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

inline hipFloatComplex hipCdivf(hipFloatComplex a, hipFloatComplex b) {
    float norm = hipCsqabsf(b);
    auto numerator = hipCmulf(a, hipConjf(b));
    return {numerator.x / norm, numerator.y / norm};
}
inline hipComplex hipCfmaf(hipComplex a, hipComplex b, hipComplex c) {
    return {(a.x * b.x + c.x) - a.y * b.y, (a.y * b.x + c.y) + a.x * b.y};
}
