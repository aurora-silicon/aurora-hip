#pragma once

#include <hip/hip_vector_types.h>
#include <cmath>
#include <complex>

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
    auto q = std::complex<float>(a.x, a.y) / std::complex<float>(b.x, b.y);
    return {q.real(), q.imag()};
}
inline hipComplex hipCfmaf(hipComplex a, hipComplex b, hipComplex c) {
    return {(a.x * b.x + c.x) - a.y * b.y, (a.y * b.x + c.y) + a.x * b.y};
}

using hipDoubleComplex = double2;
constexpr hipDoubleComplex make_hipDoubleComplex(double x, double y) { return {x, y}; }
constexpr double hipCreal(hipDoubleComplex z) { return z.x; }
constexpr double hipCimag(hipDoubleComplex z) { return z.y; }
constexpr hipDoubleComplex hipConj(hipDoubleComplex z) { return {z.x, -z.y}; }
constexpr double hipCsqabs(hipDoubleComplex z) { return z.x * z.x + z.y * z.y; }
inline double hipCabs(hipDoubleComplex z) { return std::hypot(z.x, z.y); }
constexpr hipDoubleComplex hipCadd(hipDoubleComplex a, hipDoubleComplex b) {
    return {a.x + b.x, a.y + b.y};
}
constexpr hipDoubleComplex hipCsub(hipDoubleComplex a, hipDoubleComplex b) {
    return {a.x - b.x, a.y - b.y};
}
constexpr hipDoubleComplex hipCmul(hipDoubleComplex a, hipDoubleComplex b) {
    return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}

inline hipDoubleComplex hipCdiv(hipDoubleComplex a, hipDoubleComplex b) {
    auto q = std::complex<double>(a.x, a.y) / std::complex<double>(b.x, b.y);
    return {q.real(), q.imag()};
}
inline hipDoubleComplex hipCfma(hipDoubleComplex a, hipDoubleComplex b, hipDoubleComplex c) {
    return {(a.x * b.x + c.x) - a.y * b.y, (a.y * b.x + c.y) + a.x * b.y};
}

constexpr hipDoubleComplex hipComplexFloatToDouble(hipFloatComplex z) { return {z.x, z.y}; }
constexpr hipFloatComplex hipComplexDoubleToFloat(hipDoubleComplex z) {
    return {static_cast<float>(z.x), static_cast<float>(z.y)};
}
