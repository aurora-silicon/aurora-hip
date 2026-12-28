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
