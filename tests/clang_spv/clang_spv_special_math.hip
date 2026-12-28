// Keep inputs in a buffer so Clang cannot fold away the math calls.
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <limits>

namespace math_test {
struct Inputs {
    float x, y;
    int shift;
};

__global__ void evaluate(void* buffer, const Inputs* data, int*, float) {
    unsigned i = threadIdx.x;
    float x = data[i].x, y = data[i].y;
    float s, c, integral;
    int exponent;
    sincosf(x, &s, &c);
    float fraction = modff(x, &integral);
    float mantissa = frexpf(x, &exponent);
    auto out = static_cast<float*>(buffer) + i * 64;
    unsigned j = 0;
    out[j++] = expm1f(x);
    out[j++] = log1pf(x);
    out[j++] = copysignf(x, y);
    out[j++] = exp2f(x);
    out[j++] = exp10f(x);
    out[j++] = log2f(x);
    out[j++] = log10f(x);
    out[j++] = powf(x, y);
    out[j++] = hypotf(x, y);
    out[j++] = rhypotf(x, y);
    out[j++] = cbrtf(y);
    out[j++] = rcbrtf(y);
    out[j++] = sinhf(x);
    out[j++] = coshf(x);
    out[j++] = tanhf(x);
    out[j++] = asinhf(x);
    out[j++] = acoshf(x + 1);
    out[j++] = atanhf(x);
    out[j++] = asinf(x);
    out[j++] = acosf(x);
    out[j++] = atanf(x);
    out[j++] = atan2f(x, y);
    out[j++] = tanf(x);
    out[j++] = s;
    out[j++] = c;
    out[j++] = sinpif(y);
    out[j++] = cospif(y);
    out[j++] = erff(y);
    out[j++] = erfcf(y);
    out[j++] = fmodf(y, x);
    out[j++] = remainderf(y, x);
    out[j++] = ldexpf(x, data[i].shift);
    out[j++] = mantissa;
    out[j++] = exponent;
    out[j++] = fraction;
    out[j++] = integral;
    out[j++] = scalbnf(y, -data[i].shift);
    out[j++] = ilogbf(x);
    out[j++] = logbf(y);
    out[j++] = nextafterf(x, y);
    out[j++] = fdimf(x, y);
    out[j++] = isfinite(y);
    out[j++] = isinf(y);
    out[j++] = isnan(y);
    out[j++] = !!signbit(y);
    out[j++] = __saturatef(y);
    out[j++] = __fdividef(x, y);
    out[j++] = __sinf(x);
    out[j++] = __cosf(x);
    out[j++] = __tanf(x);
    out[j++] = __expf(x);
    out[j++] = __exp10f(x);
    out[j++] = __logf(x);
    out[j++] = __log2f(x);
    out[j++] = __log10f(x);
    out[j++] = __powf(x, y);
    out[j++] = __fsqrt_rn(x);
    out[j++] = __frsqrt_rn(x);
    out[j++] = __fmaf_rn(x, y, x);
    out[j++] = __fadd_rn(x, y);
    out[j++] = __fsub_rn(x, y);
    out[j++] = __fmul_rn(x, y);
    out[j++] = __fdiv_rn(x, y);
}
} // namespace math_test

namespace other {
__global__ void evaluate(void* buffer, float x) {
    auto out = reinterpret_cast<float*>(buffer);
    out[63] = isfinite(x) + 2 * isinf(x) + 4 * isnan(x) + 8 * !!signbit(x);
    if (isfinite(x))
        printf("unexpected finite value %f\n", x);
}
} // namespace other

int main() {
    using math_test::Inputs;
    constexpr Inputs samples[] = {{0.125f, -2.25f, 3},
                                  {0.5f, 1.75f, -2},
                                  {0.875f, -0.25f, 0},
                                  {0.375f, 0.9375f, 8},
                                  {0.75f, 2.625f, -9}};
    constexpr unsigned n = sizeof(samples) / sizeof(Inputs);
    Inputs* data;
    float* out;
    if (hipMallocManaged(&data, sizeof(samples)) || hipMallocManaged(&out, n * 64 * sizeof(float)))
        return 1;
    for (unsigned i = 0; i < n; ++i)
        data[i] = samples[i];
    math_test::evaluate<<<dim3(1), dim3(static_cast<unsigned>(n))>>>(
        out, data, reinterpret_cast<int*>(out), 0.0f);
    if (hipGetLastError() || hipDeviceSynchronize())
        return 2;
    for (unsigned i = 0; i < n; ++i) {
        double x = samples[i].x, y = samples[i].y;
        double pi = std::acos(-1.0), integral;
        int exponent;
        double mantissa = std::frexp(x, &exponent), fraction = std::modf(x, &integral);
        double expected[] = {std::expm1(x),
                             std::log1p(x),
                             std::copysign(x, y),
                             std::exp2(x),
                             std::pow(10, x),
                             std::log2(x),
                             std::log10(x),
                             std::pow(x, y),
                             std::hypot(x, y),
                             1 / std::hypot(x, y),
                             std::cbrt(y),
                             1 / std::cbrt(y),
                             std::sinh(x),
                             std::cosh(x),
                             std::tanh(x),
                             std::asinh(x),
                             std::acosh(x + 1),
                             std::atanh(x),
                             std::asin(x),
                             std::acos(x),
                             std::atan(x),
                             std::atan2(x, y),
                             std::tan(x),
                             std::sin(x),
                             std::cos(x),
                             std::sin(pi * y),
                             std::cos(pi * y),
                             std::erf(y),
                             std::erfc(y),
                             std::fmod(y, x),
                             std::remainder(y, x),
                             std::ldexp(x, samples[i].shift),
                             mantissa,
                             double(exponent),
                             fraction,
                             integral,
                             std::scalbn(y, -samples[i].shift),
                             double(std::ilogb(x)),
                             std::logb(y),
                             std::nextafter(samples[i].x, samples[i].y),
                             std::fdim(x, y),
                             1,
                             0,
                             0,
                             double(std::signbit(y)),
                             std::fmin(1., std::fmax(0., y)),
                             x / y,
                             std::sin(x),
                             std::cos(x),
                             std::tan(x),
                             std::exp(x),
                             std::pow(10, x),
                             std::log(x),
                             std::log2(x),
                             std::log10(x),
                             std::pow(x, y),
                             std::sqrt(x),
                             1 / std::sqrt(x),
                             std::fma(x, y, x),
                             x + y,
                             x - y,
                             x * y,
                             x / y};
        static_assert(sizeof(expected) / sizeof(double) == 63);
        for (unsigned j = 0; j < 63; ++j) {
            float got = out[i * 64 + j];
            double tolerance = j >= 29 && j <= 45 ? 0 : 5e-6 * (1 + std::abs(expected[j]));
            if (!(std::abs(got - expected[j]) <= tolerance)) {
                std::fprintf(stderr, "sample %u op %u got %a expected %a\n", i, j, got,
                             expected[j]);
                return 3;
            }
        }
    }
    other::evaluate<<<1, 1>>>(out, -std::numeric_limits<float>::infinity());
    if (hipGetLastError() || hipDeviceSynchronize() || out[63] != 10)
        return 4;
    other::evaluate<<<1, 1>>>(out, std::numeric_limits<float>::quiet_NaN());
    if (hipGetLastError() || hipDeviceSynchronize() || out[63] != 4)
        return 5;
    if (hipFree(out) || hipFree(data))
        return 6;
    std::puts("FP32 math, classification and namespaced kernels passed");
}
