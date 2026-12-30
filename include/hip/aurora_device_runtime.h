// SPDX-License-Identifier: MIT
#pragma once

// Forced into Clang's device pass only. Clang itself defines __HIP__,
// __HIPCC__ and __HIP_DEVICE_COMPILE__ for -x hip --cuda-device-only.
#ifndef AURORA_HIP_USE_ROCM_HEADERS
#define __HIP_PLATFORM_AURORA__ 1
#define __HIP_PLATFORM_AMD__ 1
#if !defined(__HIP_DEVICE_COMPILE__)
#define AURORA_HIP_NATIVE_HOST 1
#endif
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __managed__ __attribute__((managed))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline __attribute__((always_inline))

// Include <cstdlib> and declare device malloc/free before <algorithm>, which
// may pull Clang's <cuda_wrappers/new> under newer libstdc++ (GCC 15/16).
#include <cstddef>
#include <cstdlib>
#if defined(__HIP_DEVICE_COMPILE__)
extern "C" __device__ void* malloc(__SIZE_TYPE__) noexcept;
extern "C" __device__ void free(void*) noexcept;
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <limits>
#include <type_traits>
#include <vector>
// libstdc++ uses __noinline__ as an attribute token in basic_string.
#include <string>
#include <memory>
#define __noinline__ __attribute__((noinline))

// Share storage layouts and conversions with the host. Keep the pragma
// local to leaf headers so host runtime APIs remain host-only.
#pragma clang force_cuda_host_device begin
#include <hip/hip_vector_types.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/math_functions.h>
#pragma clang force_cuda_host_device end
#include <hip/hip_runtime.h>
using hipLaunchParm = int;
#define AURORA_DEVICE __device__ __forceinline__

// These declarations survive in LLVM IR and are consumed by Shader.intrinsic.
extern "C" {
__device__ __attribute__((const)) unsigned aurora_wave_size();
__device__ __attribute__((const)) unsigned long long __ockl_get_num_groups(unsigned);
__device__ __attribute__((convergent)) int __ockl_wgred_add_i32(int);
__device__ __attribute__((convergent)) int __ockl_wgred_and_i32(int);
__device__ __attribute__((convergent)) int __ockl_wgred_or_i32(int);
}
struct aurora_subgroup_width {
    AURORA_DEVICE operator int() const { return aurora_wave_size(); }
};
inline constexpr aurora_subgroup_width warpSize{};

AURORA_DEVICE unsigned aurora_block_size(unsigned axis) {
    // Code object v6 stores three 16-bit group sizes at byte offset 12.
    auto bytes = (const unsigned char __attribute__((address_space(4)))*)__builtin_amdgcn_implicitarg_ptr();
    return *(const unsigned short __attribute__((address_space(4)))*)(bytes + 12 + 2 * axis);
}
// Properties keep these names usable as fields of hipKernelNodeParams
// and project structs, and expose an ordinary unsigned value to templates.
template<unsigned Kind> struct aurora_index {
#define AURORA_AXIS(axis, number) \
    __declspec(property(get=read_##axis)) unsigned axis; \
    AURORA_DEVICE static unsigned read_##axis() { \
        if constexpr (Kind == 0) return __builtin_amdgcn_workitem_id_##axis(); \
        if constexpr (Kind == 1) return __builtin_amdgcn_workgroup_id_##axis(); \
        if constexpr (Kind == 2) return aurora_block_size(number); \
        return __ockl_get_num_groups(number); \
    }
    AURORA_AXIS(x, 0)
    AURORA_AXIS(y, 1)
    AURORA_AXIS(z, 2)
#undef AURORA_AXIS
    AURORA_DEVICE operator uint3() const { return {x,y,z}; }
    AURORA_DEVICE operator dim3() const { return {x,y,z}; }
};
inline constexpr aurora_index<0> threadIdx{};
inline constexpr aurora_index<1> blockIdx{};
inline constexpr aurora_index<2> blockDim{};
inline constexpr aurora_index<3> gridDim{};

AURORA_DEVICE void __syncthreads() { __builtin_amdgcn_s_barrier(); }
AURORA_DEVICE int __syncthreads_count(int x) { return __ockl_wgred_add_i32(x != 0); }
AURORA_DEVICE int __syncthreads_and(int x) { return __ockl_wgred_and_i32(x != 0); }
AURORA_DEVICE int __syncthreads_or(int x) { return __ockl_wgred_or_i32(x != 0); }
AURORA_DEVICE void __threadfence_block() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); }
AURORA_DEVICE void __threadfence() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent"); }
AURORA_DEVICE void __threadfence_system() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
AURORA_DEVICE __attribute__((convergent)) void __syncwarp(unsigned mask = 0xFFFFFFFFu) {
    (void)mask;
    __builtin_amdgcn_wave_barrier();
}
AURORA_DEVICE void __nanosleep(unsigned ns) {
    (void)ns;
    __threadfence();
}
AURORA_DEVICE unsigned long long clock64() { return __builtin_readcyclecounter(); }
AURORA_DEVICE unsigned long long wall_clock64() { return __builtin_readsteadycounter(); }
AURORA_DEVICE clock_t clock() { return clock64(); }
AURORA_DEVICE void abort() { __builtin_trap(); }
AURORA_DEVICE int __isnanf(float x) { return __builtin_isnan(x); }
AURORA_DEVICE int __float2int_rn(float x) { return int(__builtin_rintf(x)); }
AURORA_DEVICE void __assert_fail(const char*, const char*, unsigned, const char*) {}
AURORA_DEVICE void* memcpy(void* d, const void* s, size_t n) { return __builtin_memcpy(d, s, n); }
AURORA_DEVICE void* memset(void* d, int v, size_t n) { return __builtin_memset(d, v, n); }
namespace std { using ::memcpy; using ::memset; }
template<class T> AURORA_DEVICE T __ldg(const T* p) { return *p; }

// Device overloads coexist with glibc's host declarations. Re-export the
// overloads after <cmath>, whose using-declarations saw only host functions.
#define AURORA_UNARY(name, single, d) \
    AURORA_DEVICE float name##f(float x) { return (single); } \
    AURORA_DEVICE float name(float x) { return name##f(x); } \
    AURORA_DEVICE double name(double x) { return (d); } \
    namespace std { using ::name; using ::name##f; }
#define AURORA_BINARY(name, single, d) \
    AURORA_DEVICE float name##f(float x, float y) { return (single); } \
    AURORA_DEVICE float name(float x, float y) { return name##f(x, y); } \
    AURORA_DEVICE double name(double x, double y) { return (d); } \
    namespace std { using ::name; using ::name##f; }
#define AURORA_BUILTIN(name) AURORA_UNARY(name, __builtin_##name##f(x), __builtin_##name(x))
AURORA_BUILTIN(fabs)
AURORA_BUILTIN(sqrt)
AURORA_BUILTIN(floor)
AURORA_BUILTIN(ceil)
AURORA_BUILTIN(trunc)
AURORA_BUILTIN(round)
AURORA_BUILTIN(rint)
AURORA_BUILTIN(nearbyint)
#undef AURORA_BUILTIN
AURORA_BINARY(copysign, __builtin_copysignf(x,y), __builtin_copysign(x,y))
AURORA_BINARY(fmin, __builtin_fminf(x,y), __builtin_fmin(x,y))
AURORA_BINARY(fmax, __builtin_fmaxf(x,y), __builtin_fmax(x,y))
AURORA_DEVICE float fmaf(float x, float y, float z) { return __builtin_fmaf(x,y,z); }
AURORA_DEVICE float fma(float x, float y, float z) { return fmaf(x,y,z); }
AURORA_DEVICE double fma(double x, double y, double z) { return __builtin_fma(x,y,z); }
namespace std { using ::fma; using ::fmaf; }
using std::isfinite;
using std::isinf;
using std::isnan;
using std::signbit;
using std::abs;
AURORA_DEVICE int abs(int x) { return __builtin_abs(x); }
AURORA_DEVICE long abs(long x) { return __builtin_labs(x); }
AURORA_DEVICE long long abs(long long x) { return __builtin_llabs(x); }
namespace std { using ::abs; }
#define AURORA_EXPONENT(T, suffix) \
    AURORA_DEVICE T ldexp##suffix(T x, int n) { return __builtin_ldexp##suffix(x,n); } \
    AURORA_DEVICE T scalbn##suffix(T x, int n) { return ldexp##suffix(x,n); } \
    AURORA_DEVICE T frexp##suffix(T x, int* n) { return __builtin_frexp##suffix(x,n); }
AURORA_EXPONENT(float, f)
AURORA_EXPONENT(double, )
#undef AURORA_EXPONENT
namespace std { using ::ldexp; using ::ldexpf; using ::scalbn; using ::scalbnf; using ::frexp; using ::frexpf; }

// GLSL.std.450 transcendental operations take FP32 operands. Explicit
// narrowing here keeps the precision boundary visible to both compilers.
#define AURORA_GLSL(name) \
    extern "C" __device__ __attribute__((const)) float __ocml_##name##_f32(float); \
    AURORA_UNARY(name, __ocml_##name##_f32(x), name##f(float(x)))
AURORA_GLSL(sin)
AURORA_GLSL(cos)
AURORA_GLSL(tan)
AURORA_GLSL(atan)
AURORA_GLSL(sinh)
AURORA_GLSL(cosh)
AURORA_GLSL(tanh)
AURORA_GLSL(asinh)
AURORA_GLSL(acosh)
AURORA_GLSL(atanh)
AURORA_GLSL(exp)
AURORA_GLSL(exp2)
AURORA_GLSL(log)
AURORA_GLSL(log2)
#undef AURORA_GLSL
extern "C" __device__ float __ocml_atan2_f32(float, float);
extern "C" __device__ float __ocml_fmod_f32(float, float);
extern "C" __device__ double __ocml_fmod_f64(double, double);
extern "C" __device__ float __ocml_rsqrt_f32(float);
AURORA_BINARY(atan2, __ocml_atan2_f32(x,y), atan2f(float(x),float(y)))
AURORA_BINARY(fmod, __ocml_fmod_f32(x,y), __ocml_fmod_f64(x,y))
AURORA_UNARY(rsqrt, __ocml_rsqrt_f32(x), 1.0 / sqrt(x))
AURORA_UNARY(exp10, exp2f(x * 3.321928095f), exp10f(float(x)))
AURORA_UNARY(log10, log2f(x) * 0.301029996f, log10f(float(x)))
#endif

#ifdef AURORA_HIP_USE_ROCM_HEADERS
extern "C" __attribute__((device, const)) unsigned aurora_wave_size();
#define __builtin_amdgcn_wavefrontsize() aurora_wave_size()
#endif
// Clang folds mbcnt_hi away for its 32-lane target.
extern "C" __attribute__((device, const)) unsigned aurora_mbcnt_lo(unsigned, unsigned);
extern "C" __attribute__((device, const)) unsigned aurora_mbcnt_hi(unsigned, unsigned);
#define __builtin_amdgcn_mbcnt_lo(mask, count) aurora_mbcnt_lo(mask, count)
#define __builtin_amdgcn_mbcnt_hi(mask, count) aurora_mbcnt_hi(mask, count)
#ifdef AURORA_HIP_USE_ROCM_HEADERS
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_image_functions.h>
#undef __builtin_amdgcn_wavefrontsize
#endif
// Inline compound operations in Clang so LLVM handles the ordinary FP32
// arithmetic, private output pointers and branches before SPIR-V emission.
extern "C" {
__device__ __forceinline__ float __ocml_expm1_f32(float x) {
    if (fabsf(x) < 0x1p-25f) return x;
    if (fabsf(x) > 0.5f) return expf(x) - 1.0f;
    // Taylor through x^9 on [-1/2, 1/2] avoids cancellation at zero.
    float p = 1.f / 362880;
    p = fmaf(p, x, 1.f / 40320);
    p = fmaf(p, x, 1.f / 5040);
    p = fmaf(p, x, 1.f / 720);
    p = fmaf(p, x, 1.f / 120);
    p = fmaf(p, x, 1.f / 24);
    p = fmaf(p, x, 1.f / 6);
    return fmaf(x * x, fmaf(p, x, 0.5f), x);
}
__device__ __forceinline__ float __ocml_log1p_f32(float x) {
    if (fabsf(x) < 0x1p-25f) return x;
    if (x < -1) return __builtin_nanf("");
    if (x == -1) return -__builtin_inff();
    if (fabsf(x) > 0.5f) return logf(1 + x);
    // log(1+x) = 2 atanh(x/(2+x)), with |z| <= 1/3.
    float z = x / (2 + x), u = z * z;
    float p = 1.f / 15;
    p = fmaf(p, u, 1.f / 13);
    p = fmaf(p, u, 1.f / 11);
    p = fmaf(p, u, 1.f / 9);
    p = fmaf(p, u, 1.f / 7);
    p = fmaf(p, u, 1.f / 5);
    p = fmaf(p, u, 1.f / 3);
    return (2 * z) * fmaf(u, p, 1.f);
}
__device__ __forceinline__ float __ocml_hypot_f32(float x, float y) {
    float hi = fmaxf(fabsf(x), fabsf(y)), lo = fminf(fabsf(x), fabsf(y));
    if (isinf(hi)) return hi;
    if (isnan(x) || isnan(y)) return x + y;
    if (hi == 0) return hi;
    float r = lo / hi;
    return hi * sqrtf(fmaf(r, r, 1.f));
}
__device__ __forceinline__ float __ocml_rhypot_f32(float x, float y) {
    return 1.f / __ocml_hypot_f32(x, y);
}
// RADV's GLSL Asin and Acos lose about 6e-5 near 0.5. Atan2 with
// a factored radicand also avoids cancellation near the endpoints.
__device__ __forceinline__ float __ocml_asin_f32(float x) {
    return atan2f(x, sqrtf((1 - x) * (1 + x)));
}
__device__ __forceinline__ float __ocml_acos_f32(float x) {
    return atan2f(sqrtf((1 - x) * (1 + x)), x);
}
__device__ __forceinline__ float __ocml_pow_f32(float x, float y) {
    if (x == 1 || y == 0 || (x == -1 && isinf(y))) return 1;
    if (isnan(x) || isnan(y)) return x + y;
    bool integer = truncf(y) == y;
    if (x < 0 && isfinite(x) && !integer) return __builtin_nanf("");
    float p = __builtin_powf(fabsf(x), y);
    bool odd = integer && isfinite(y) && y != 2 * truncf(0.5f * y);
    return odd ? copysignf(p, x) : p;
}
__device__ __forceinline__ float __ocml_cbrt_f32(float x) {
    return copysignf(exp2f(log2f(fabsf(x)) / 3.f), x);
}
__device__ __forceinline__ float __ocml_rcbrt_f32(float x) {
    return 1.f / __ocml_cbrt_f32(x);
}
__device__ __forceinline__ float __ocml_sinpi_f32(float x) {
    // Reduce before multiplying by pi, including exact integer zeros.
    float r = x - 2 * rintf(x * 0.5f);
    float a = fabsf(r);
    return copysignf(sinf(0x1.921fb6p1f * fminf(a, 1 - a)), r);
}
__device__ __forceinline__ float __ocml_cospi_f32(float x) {
    float r = fabsf(x - 2 * rintf(x * 0.5f));
    return sinf(0x1.921fb6p1f * (0.5f - r));
}
// Abramowitz and Stegun 7.1.26 approximates the positive erfc tail
// directly. Computing 1-erf(x) instead would lose that tail for large x.
__device__ __forceinline__ float aurora_erfc_tail(float a) {
    float t = 1.f / (1.f + 0.3275911f * a);
    float p = fmaf(1.061405429f, t, -1.453152027f);
    p = fmaf(p, t, 1.421413741f);
    p = fmaf(p, t, -0.284496736f);
    p = fmaf(p, t, 0.254829592f);
    return t * p * expf(-a * a);
}
__device__ __forceinline__ float __ocml_erf_f32(float x) {
    if (fabsf(x) < 0.03125f)
        return 1.128379167f * x * (1.f - x * x / 3.f);
    return copysignf(1.f - aurora_erfc_tail(fabsf(x)), x);
}
__device__ __forceinline__ float __ocml_erfc_f32(float x) {
    float tail = aurora_erfc_tail(fabsf(x));
    return x < 0 ? 2.f - tail : tail;
}
__device__ __forceinline__ float __ocml_remainder_f32(float x, float y) {
    if (isinf(y) && isfinite(x)) return x;
    if (y == 0 || isinf(x)) return __builtin_nanf("");
    // Reduction modulo 2|y| keeps the quotient parity for exact ties.
    float d = fabsf(y);
    float r = d > 0x1.fffffep126f ? fabsf(x) : fmodf(fabsf(x), 2 * d);
    if (r > d * 0.5f) {
        r -= d;
        if (r >= d * 0.5f) r -= d;
    }
    return signbit(x) ? -r : r;
}
__device__ __forceinline__ float __ocml_modf_f32(float x, __attribute__((address_space(5))) float* i) {
    *i = truncf(x);
    return copysignf(isinf(x) ? 0.f : x - *i, x);
}
__device__ __forceinline__ int __ocml_ilogb_f32(float x) {
    if (x == 0 || isnan(x)) return -2147483647 - 1;
    if (isinf(x)) return 2147483647;
    int e;
    frexpf(x, &e);
    return e - 1;
}
__device__ __forceinline__ float __ocml_nextafter_f32(float x, float y) {
    if (isnan(x) || isnan(y)) return x + y;
    if (x == y) return y;
    if (x == 0) return copysignf(0x1p-149f, y);
    unsigned bits = __builtin_bit_cast(unsigned, x);
    bits += ((x < y) == (x > 0)) ? 1u : -1u;
    return __builtin_bit_cast(float, bits);
}
__device__ __forceinline__ float __ocml_fdim_f32(float x, float y) {
    return x <= y ? 0.f : x - y;
}
}

// Keep argument evaluation but discard device diagnostics. The variadic
// fallback (a format string alone) is handled as an ordinary call below.
template<class... Args>
__device__ __forceinline__ int printf(const char*, Args...) { return 0; }
#ifdef AURORA_HIP_USE_ROCM_HEADERS
__host__ inline bool operator==(__half x, int y) { return float(x) == y; }
#endif
#undef hipLaunchKernelGGL
#ifdef AURORA_HIP_NATIVE_HOST
inline hipError_t hip_spv_launch_status() { return hipPeekAtLastError(); }
#else
const hipError_t& hip_spv_launch_status();
#endif
// Aurora also provides a typed host overload for mapped allocations.
template<class T> hipError_t hipHostGetDevicePointer(T**, void*, unsigned);
#define hipLaunchKernelGGL(k,g,b,s,t,...) (k<<<g,b,s,t>>>(__VA_ARGS__), hip_spv_launch_status())

extern "C" __device__ __attribute__((convergent))
unsigned aurora_shuffle(unsigned, __attribute__((maybe_undef)) unsigned, unsigned, unsigned);
template<class T>
__device__ __forceinline__ T aurora_shuffle_value(unsigned op, __attribute__((maybe_undef)) T x, unsigned lane,
                                                  unsigned width = warpSize) {
    if constexpr (sizeof(T) == 1) {
        unsigned char bits = __builtin_bit_cast(unsigned char, x);
        bits = aurora_shuffle(op, bits, lane, width);
        return __builtin_bit_cast(T, bits);
    } else if constexpr (sizeof(T) == 2) {
        unsigned short bits = __builtin_bit_cast(unsigned short, x);
        bits = aurora_shuffle(op, bits, lane, width);
        return __builtin_bit_cast(T, bits);
    } else if constexpr (sizeof(T) == 8) {
        using U = unsigned long long;
        U bits = __builtin_bit_cast(U, x);
        U lo = aurora_shuffle(op, unsigned(bits), lane, width);
        U hi = aurora_shuffle(op, unsigned(bits >> 32), lane, width);
        return __builtin_bit_cast(T, (hi << 32) | lo);
    } else {
        static_assert(sizeof(T) == 4, "expected a 32- or 64-bit shuffle value");
        unsigned y = aurora_shuffle(op, __builtin_bit_cast(unsigned, x), lane, width);
        return __builtin_bit_cast(T, y);
    }
}
// Keep the subtraction unsigned even across the full signed input range.
template<class T>
__device__ __forceinline__ unsigned aurora_sad(T x, T y, unsigned z) {
    return (x > y ? unsigned(x) - unsigned(y) : unsigned(y) - unsigned(x)) + z;
}
extern "C" __device__ __attribute__((convergent)) int aurora_any(bool);
extern "C" __device__ __attribute__((convergent)) int aurora_all(bool);
extern "C" __device__ __attribute__((convergent)) unsigned long long aurora_ballot(bool);
#define __any(p) aurora_any(bool(p))
#define __all(p) aurora_all(bool(p))
#define __ballot(p) aurora_ballot(bool(p))
#define __activemask() aurora_ballot(true)
#define __sad(...) aurora_sad<int>(__VA_ARGS__)
#define __usad(...) aurora_sad<unsigned>(__VA_ARGS__)
#define __shfl(...) aurora_shuffle_value(0, __VA_ARGS__)
#define __shfl_xor(...) aurora_shuffle_value(1, __VA_ARGS__)
#define __shfl_up(...) aurora_shuffle_value(2, __VA_ARGS__)
#define __shfl_down(...) aurora_shuffle_value(3, __VA_ARGS__)
// The AMD inline functions normalize masks for the device compilation
// target (wave32), which need not match the Vulkan subgroup at dispatch.
using aurora_mask = unsigned long long;
__device__ __forceinline__ int aurora_all_sync(aurora_mask mask, bool test) {
    return (aurora_ballot(test) & mask) == (aurora_ballot(true) & mask);
}
template<class T>
__device__ __forceinline__ aurora_mask aurora_match(aurora_mask mask, T x) {
    // All lanes perform the same shuffles. Only consume a result for a
    // source that actually participated, even for divergent masks.
    mask &= aurora_ballot(true);
    aurora_mask result = 0;
    for (unsigned i = 0; i < aurora_wave_size(); ++i) {
        T y = aurora_shuffle_value(0, x, i);
        if (x == y) result |= 1ull << i;
    }
    return mask & result;
}
template<class T>
__device__ __forceinline__ aurora_mask aurora_match_all(aurora_mask mask, T x, int* pred) {
    aurora_mask result = aurora_match(mask, x);
    *pred = result == (mask & aurora_ballot(true));
    return *pred ? result : 0;
}
#define __match_any_sync(m,x) aurora_match(m,x)
#define __match_all_sync(m,x,p) aurora_match_all(m,x,p)
#define __ballot_sync(m,x) (aurora_ballot(bool(x)) & (m))
#define __any_sync(m,x) int(__ballot_sync(m,x) != 0)
#define __all_sync(m,x) aurora_all_sync(m,bool(x))
// Masks may be sparse and disjoint within a single subgroup. Walk sources
// in uniform order and accumulate only the lanes named by each caller.
template<unsigned Op, class T>
__device__ __forceinline__ T aurora_reduce(aurora_mask mask, T x) {
    mask &= aurora_ballot(true);
    T result = x;
    bool first = true;
    for (unsigned i = 0; i < aurora_wave_size(); ++i) {
        T y = aurora_shuffle_value(0, x, i);
        if (!(mask & (1ull << i))) continue;
        if (first) result = y;
        else if constexpr (Op == 0) result = result + y;
        else if constexpr (Op == 1) result = result < y ? result : y;
        else if constexpr (Op == 2) result = result > y ? result : y;
        else if constexpr (Op == 3) result = result & y;
        else if constexpr (Op == 4) result = result | y;
        else result = result ^ y;
        first = false;
    }
    return result;
}
#define AURORA_REDUCE(name, op) \
    template<class M, class T> __device__ __forceinline__ T name(M mask, T x) { \
        return aurora_reduce<op>(mask, x); \
    }
AURORA_REDUCE(aurora_reduce_add, 0)
AURORA_REDUCE(aurora_reduce_min, 1)
AURORA_REDUCE(aurora_reduce_max, 2)
AURORA_REDUCE(aurora_reduce_and, 3)
AURORA_REDUCE(aurora_reduce_or, 4)
AURORA_REDUCE(aurora_reduce_xor, 5)
#undef AURORA_REDUCE
#define __reduce_add_sync aurora_reduce_add
#define __reduce_min_sync aurora_reduce_min
#define __reduce_max_sync aurora_reduce_max
#define __reduce_and_sync aurora_reduce_and
#define __reduce_or_sync aurora_reduce_or
#define __reduce_xor_sync aurora_reduce_xor
// The invocation and its source must be active and named by the HIP mask.
// The mask imposes no additional lane remapping on a Vulkan shuffle.
#define __shfl_sync(mask, ...) ((void)(mask), __shfl(__VA_ARGS__))
#define __shfl_xor_sync(mask, ...) ((void)(mask), __shfl_xor(__VA_ARGS__))
#define __shfl_up_sync(mask, ...) ((void)(mask), __shfl_up(__VA_ARGS__))
#define __shfl_down_sync(mask, ...) ((void)(mask), __shfl_down(__VA_ARGS__))

#ifndef AURORA_HIP_USE_ROCM_HEADERS
#define AURORA_COMPOUND(name) AURORA_UNARY(name, __ocml_##name##_f32(x), name##f(float(x)))
AURORA_COMPOUND(expm1)
AURORA_COMPOUND(log1p)
AURORA_COMPOUND(asin)
AURORA_COMPOUND(acos)
AURORA_COMPOUND(cbrt)
AURORA_COMPOUND(rcbrt)
AURORA_COMPOUND(sinpi)
AURORA_COMPOUND(cospi)
AURORA_COMPOUND(erf)
AURORA_COMPOUND(erfc)
#undef AURORA_COMPOUND
AURORA_UNARY(normcdf, 0.5f * erfcf(-x * 0.707106781f), 0.5 * erfc(-x * 0.7071067811865475))
AURORA_DEVICE double aurora_pow_f64(double x, double y) {
    // Exact FP64 binary exponentiation for integer exponents (e.g. pow(10.0, exp10)),
    // avoiding float32 truncation when OCML FP64 pow is not linked.
    double t = __builtin_trunc(y);
    if (y == t && t >= -1022.0 && t <= 1022.0) {
        int n = (int)t;
        unsigned k = n < 0 ? (unsigned)(-n) : (unsigned)n;
        double acc = 1.0, base = x;
        while (k) {
            if (k & 1u) acc *= base;
            k >>= 1;
            if (k) base *= base;
        }
        return n < 0 ? (1.0 / acc) : acc;
    }
    return (double)__ocml_pow_f32(float(x), float(y));
}
AURORA_BINARY(pow, __ocml_pow_f32(x,y), aurora_pow_f64(x,y))
// The generic libstdc++ forwarding template was defined before device
// overloads were visible. Give common integer exponents a direct overload.
AURORA_DEVICE double pow(float x, int n) { return powf(x, float(n)); }
AURORA_DEVICE double pow(double x, int n) { return pow(x, double(n)); }
namespace std { using ::pow; }
AURORA_BINARY(hypot, __ocml_hypot_f32(x,y), hypotf(float(x),float(y)))
AURORA_BINARY(rhypot, __ocml_rhypot_f32(x,y), 1.0 / hypot(x,y))
AURORA_BINARY(fdim, __ocml_fdim_f32(x,y), x <= y ? 0.0 : x-y)
AURORA_BINARY(remainder, __ocml_remainder_f32(x,y), x - rint(x/y) * y)
AURORA_DEVICE double aurora_nextafter(double x, double y) {
    if (isnan(x) || isnan(y)) return x + y;
    if (x == y) return y;
    if (x == 0) return copysign(0x1p-1074, y);
    auto bits = __builtin_bit_cast(unsigned long long, x);
    bits += ((x < y) == (x > 0)) ? 1ull : -1ull;
    return __builtin_bit_cast(double, bits);
}
AURORA_BINARY(nextafter, __ocml_nextafter_f32(x,y), aurora_nextafter(x,y))
AURORA_DEVICE float modff(float x, float* i) {
    *i = truncf(x);
    return copysignf(isinf(x) ? 0.f : x - *i, x);
}
AURORA_DEVICE double modf(double x, double* i) {
    *i = trunc(x);
    return copysign(isinf(x) ? 0.0 : x - *i, x);
}
AURORA_DEVICE int ilogbf(float x) { return __ocml_ilogb_f32(x); }
AURORA_DEVICE float logbf(float x) {
    if (!isfinite(x)) return fabsf(x);
    return x ? float(ilogbf(x)) : -__builtin_inff();
}
AURORA_DEVICE int ilogb(double x) {
    if (x == 0 || isnan(x)) return -2147483647 - 1;
    if (isinf(x)) return 2147483647;
    int e;
    frexp(x, &e);
    return e - 1;
}
namespace std { using ::ilogb; using ::modf; using ::modff; using ::ilogbf; using ::logbf; }
AURORA_DEVICE void sincosf(float x, float* s, float* c) { *s = sinf(x); *c = cosf(x); }
AURORA_DEVICE void sincos(double x, double* s, double* c) { *s = sin(x); *c = cos(x); }
AURORA_DEVICE void sincospif(float x, float* s, float* c) { *s = sinpif(x); *c = cospif(x); }
AURORA_DEVICE void sincospi(double x, double* s, double* c) { *s = sinpi(x); *c = cospi(x); }

// Shift the positive argument into the asymptotic region before using
// Stirling's expansion. Reflection supplies the negative half-axis.
AURORA_DEVICE float aurora_lgamma(float x) {
    if (isinf(x) || (x <= 0 && x == truncf(x))) return __builtin_inff();
    float a = x < 0.5f ? 1 - x : x;
    float factor = 1;
    while (a < 7) { factor *= a; a += 1; }
    float r = 1 / a, r2 = r * r;
    float log_g = (a - 0.5f) * logf(a) - a + 0.9189385332f - logf(factor)
                + r * (1.f/12 + r2 * (-1.f/360 + r2/1260));
    return x < 0.5f ? 1.144729886f - logf(fabsf(sinpif(x))) - log_g : log_g;
}
AURORA_UNARY(lgamma, aurora_lgamma(x), lgammaf(float(x)))
AURORA_DEVICE float aurora_tgamma(float x) {
    if (x == 0) return 1 / x;
    if (x < 0 && x == truncf(x)) return __builtin_nanf("");
    return copysignf(expf(lgammaf(x)), x < 0 ? sinpif(x) : 1);
}
AURORA_UNARY(tgamma, aurora_tgamma(x), tgammaf(float(x)))
#undef AURORA_UNARY
#undef AURORA_BINARY

#define AURORA_FAST(name) AURORA_DEVICE float __##name(float x) { return name(x); }
AURORA_FAST(expf)
AURORA_FAST(exp10f)
AURORA_FAST(logf)
AURORA_FAST(log2f)
AURORA_FAST(log10f)
AURORA_FAST(sinf)
AURORA_FAST(cosf)
AURORA_FAST(tanf)
#undef AURORA_FAST
AURORA_DEVICE float __powf(float x, float y) { return powf(x,y); }
AURORA_DEVICE void __sincosf(float x, float* s, float* c) { sincosf(x,s,c); }
AURORA_DEVICE float __fdividef(float a, float b) { return a/b; }
AURORA_DEVICE float __frcp_rn(float x) { return 1/x; }
AURORA_DEVICE float __fsqrt_rn(float x) { return sqrtf(x); }
AURORA_DEVICE float __frsqrt_rn(float x) { return rsqrtf(x); }
AURORA_DEVICE float __fmaf_rn(float a, float b, float c) { return fmaf(a,b,c); }
AURORA_DEVICE float __saturatef(float x) { return fminf(1, fmaxf(0,x)); }
#define AURORA_RN(op) \
    extern "C" __device__ float __ocml_##op##_rte_f32(float, float); \
    AURORA_DEVICE float __f##op##_rn(float x, float y) { return __ocml_##op##_rte_f32(x,y); }
AURORA_RN(add)
AURORA_RN(sub)
AURORA_RN(mul)
AURORA_RN(div)
#undef AURORA_RN

#define AURORA_CAST(name, dst, src) \
    AURORA_DEVICE dst name(src value) { return __builtin_bit_cast(dst, value); }
AURORA_CAST(__float_as_uint, unsigned, float)
AURORA_CAST(__float_as_int, int, float)
AURORA_CAST(__uint_as_float, float, unsigned)
AURORA_CAST(__int_as_float, float, int)
AURORA_CAST(__double_as_longlong, long long, double)
AURORA_CAST(__longlong_as_double, double, long long)
#undef AURORA_CAST

AURORA_DEVICE unsigned __mbcnt_lo(unsigned mask, unsigned n) { return aurora_mbcnt_lo(mask,n); }
AURORA_DEVICE unsigned __mbcnt_hi(unsigned mask, unsigned n) { return aurora_mbcnt_hi(mask,n); }
AURORA_DEVICE unsigned __lane_id() { return __mbcnt_hi(~0u, __mbcnt_lo(~0u, 0)); }
AURORA_DEVICE unsigned __byte_perm(unsigned x, unsigned y, unsigned select) {
    unsigned result = 0;
    for (unsigned i = 0; i < 4; ++i, select >>= 4) {
        unsigned word = (select & 4) ? y : x;
        result |= ((word >> (8 * (select & 3))) & 255) << (8 * i);
    }
    return result;
}
AURORA_DEVICE unsigned __vcmpeq4(unsigned a, unsigned b) {
    unsigned x = a ^ b;
    unsigned z = ((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x;
    return ((~z & 0x80808080u) >> 7) * 0xffu;
}
AURORA_DEVICE int __hadd(int x, int y) { return (x & y) + ((x ^ y) >> 1); }
AURORA_DEVICE int __rhadd(int x, int y) { return (x | y) - ((x ^ y) >> 1); }
AURORA_DEVICE unsigned __uhadd(unsigned x, unsigned y) { return (x & y) + ((x ^ y) >> 1); }
AURORA_DEVICE unsigned __urhadd(unsigned x, unsigned y) { return (x | y) - ((x ^ y) >> 1); }
AURORA_DEVICE int __mulhi(int a, int b) { return ((long long)a * b) >> 32; }
AURORA_DEVICE unsigned __umulhi(unsigned a, unsigned b) { return (1ull * a * b) >> 32; }
AURORA_DEVICE long long __mul64hi(long long a, long long b) { return ((__int128)a * b) >> 64; }
AURORA_DEVICE unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
    return ((unsigned __int128)a * b) >> 64;
}
extern "C" __device__ int __ockl_mul24_i32(int,int);
extern "C" __device__ unsigned __ockl_mul24_u32(unsigned,unsigned);
extern "C" __device__ int __ockl_sdot4(int,int,int,bool);
extern "C" __device__ unsigned __ockl_udot4(unsigned,unsigned,unsigned,bool);
AURORA_DEVICE int __mul24(int a, int b) { return __ockl_mul24_i32(a,b); }
AURORA_DEVICE unsigned __umul24(unsigned a, unsigned b) { return __ockl_mul24_u32(a,b); }
AURORA_DEVICE int __dp4a(int a, int b, int c) { return __ockl_sdot4(a,b,c,false); }
AURORA_DEVICE unsigned __dp4a(unsigned a, unsigned b, unsigned c) { return __ockl_udot4(a,b,c,false); }
AURORA_DEVICE float __ockl_fdot2(half2 a, half2 b, float c, bool) {
    return (c + float(a.x) * float(b.x)) + float(a.y) * float(b.y);
}
AURORA_DEVICE float amd_mixed_dot(half2 a, half2 b, float c, bool sat) {
    return __ockl_fdot2(a,b,c,sat);
}

AURORA_DEVICE __hip_bfloat162 __floats2bfloat162_rn(float x, float y) { return {x,y}; }
AURORA_DEVICE __hip_bfloat162 __float2bfloat162_rn(float x) { return {x,x}; }
AURORA_DEVICE __hip_bfloat16 __hmin(__hip_bfloat16 a, __hip_bfloat16 b) { return fminf(a,b); }
AURORA_DEVICE __hip_bfloat16 __hmax(__hip_bfloat16 a, __hip_bfloat16 b) { return fmaxf(a,b); }
AURORA_DEVICE __hip_bfloat16 __habs(__hip_bfloat16 a) { return fabsf(a); }
#define AURORA_HALF_OPS(H, P) \
    AURORA_DEVICE H __hadd(H x, H y) { return x+y; } \
    AURORA_DEVICE H __hsub(H x, H y) { return x-y; } \
    AURORA_DEVICE H __hmul(H x, H y) { return x*y; } \
    AURORA_DEVICE H __hdiv(H x, H y) { return x/y; } \
    AURORA_DEVICE H __hneg(H x) { return -x; } \
    AURORA_DEVICE H __hfma(H x, H y, H z) { return fmaf(x,y,z); } \
    AURORA_DEVICE P __hfma2(P a, P b, P c) { return {__hfma(a.x,b.x,c.x),__hfma(a.y,b.y,c.y)}; } \
    AURORA_DEVICE P __hmax2(P a, P b) { return {__hmax(a.x,b.x),__hmax(a.y,b.y)}; } \
    AURORA_DEVICE P __hmin2(P a, P b) { return {__hmin(a.x,b.x),__hmin(a.y,b.y)}; }
AURORA_HALF_OPS(half, half2)
AURORA_HALF_OPS(__hip_bfloat16, __hip_bfloat162)
#undef AURORA_HALF_OPS
AURORA_DEVICE __hip_bfloat162 __hadd2(__hip_bfloat162 a, __hip_bfloat162 b) { return a+b; }
AURORA_DEVICE __hip_bfloat162 __hsub2(__hip_bfloat162 a, __hip_bfloat162 b) { return a-b; }
AURORA_DEVICE __hip_bfloat162 __hmul2(__hip_bfloat162 a, __hip_bfloat162 b) { return a*b; }
AURORA_DEVICE __hip_bfloat162 __h2div(__hip_bfloat162 a, __hip_bfloat162 b) { return a/b; }
AURORA_DEVICE __hip_bfloat162 __hneg2(__hip_bfloat162 a) { return -a; }
AURORA_DEVICE __hip_bfloat162 __habs2(__hip_bfloat162 a) { return {__habs(a.x),__habs(a.y)}; }
#define AURORA_COMPARE(name, op) \
    AURORA_DEVICE half2 name##2(half2 a, half2 b) { return {a.x op b.x, a.y op b.y}; } \
    AURORA_DEVICE bool name(__hip_bfloat16 a, __hip_bfloat16 b) { return a op b; } \
    AURORA_DEVICE __hip_bfloat162 name##2(__hip_bfloat162 a, __hip_bfloat162 b) { \
        return {a.x op b.x, a.y op b.y}; \
    }
AURORA_COMPARE(__heq, ==)
AURORA_COMPARE(__hne, !=)
AURORA_COMPARE(__hgt, >)
AURORA_COMPARE(__hge, >=)
AURORA_COMPARE(__hlt, <)
AURORA_COMPARE(__hle, <=)
#undef AURORA_COMPARE
#define AURORA_HMATH(name, fn) \
    AURORA_DEVICE half h##name(half x) { return fn(float(x)); } \
    AURORA_DEVICE half2 h2##name(half2 v) { return {h##name(v.x), h##name(v.y)}; } \
    AURORA_DEVICE __hip_bfloat16 h##name(__hip_bfloat16 x) { return fn(float(x)); } \
    AURORA_DEVICE __hip_bfloat162 h2##name(__hip_bfloat162 v) { return {h##name(v.x), h##name(v.y)}; }
AURORA_HMATH(exp, expf)
AURORA_HMATH(exp2, exp2f)
AURORA_HMATH(log, logf)
AURORA_HMATH(log2, log2f)
AURORA_HMATH(sqrt, sqrtf)
AURORA_HMATH(rsqrt, rsqrtf)
AURORA_HMATH(rcp, __frcp_rn)
AURORA_HMATH(sin, sinf)
AURORA_HMATH(cos, cosf)
#undef AURORA_HMATH

// Keep atomicrmw in LLVM IR. The shader backend implements unsupported
// native operations with word CAS loops, preserving neighboring halfwords.
template<class T> using aurora_bits = std::conditional_t<sizeof(T) == 2, unsigned short,
                                      std::conditional_t<sizeof(T) == 4, unsigned, unsigned long long>>;
template<class T, class U, class V> AURORA_DEVICE T atomicCAS(T* p, U compare, V value) {
    using B = aurora_bits<T>;
    B expected = __builtin_bit_cast(B, T(compare));
    __atomic_compare_exchange_n(reinterpret_cast<B*>(p), &expected, __builtin_bit_cast(B, T(value)),
                                false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return __builtin_bit_cast(T, expected);
}
#define AURORA_ATOMIC(name, op) \
    template<class T, class V> AURORA_DEVICE T name(T* p, V value) { \
        using R = std::conditional_t<std::is_same_v<T, half>, _Float16, T>; \
        return __atomic_fetch_##op(reinterpret_cast<R*>(p), R(value), __ATOMIC_RELAXED); \
    }
AURORA_ATOMIC(atomicAdd, add)
AURORA_ATOMIC(unsafeAtomicAdd, add)
AURORA_ATOMIC(atomicSub, sub)
AURORA_ATOMIC(atomicMin, min)
AURORA_ATOMIC(atomicMax, max)
#undef AURORA_ATOMIC
#define AURORA_BIT_ATOMIC(name, op) \
    template<class T, class V> AURORA_DEVICE T name(T* p, V value) { \
        using B = aurora_bits<T>; \
        B old = __atomic_##op(reinterpret_cast<B*>(p), __builtin_bit_cast(B, T(value)), __ATOMIC_RELAXED); \
        return __builtin_bit_cast(T, old); \
    }
AURORA_BIT_ATOMIC(atomicExch, exchange_n)
AURORA_BIT_ATOMIC(atomicAnd, fetch_and)
AURORA_BIT_ATOMIC(atomicOr, fetch_or)
AURORA_BIT_ATOMIC(atomicXor, fetch_xor)
#undef AURORA_BIT_ATOMIC
AURORA_DEVICE unsigned atomicInc(unsigned* p, unsigned limit) {
    return __builtin_amdgcn_atomic_inc32(p, limit, __ATOMIC_RELAXED, "");
}
AURORA_DEVICE unsigned atomicDec(unsigned* p, unsigned limit) {
    return __builtin_amdgcn_atomic_dec32(p, limit, __ATOMIC_RELAXED, "");
}
// Vulkan uses device scope for storage buffers and workgroup scope for
// shared memory. A system suffix cannot provide coherent host access.
#define AURORA_SCOPES(name) \
    template<class T, class... A> AURORA_DEVICE T name##_block(T* p, A... a) { return name(p,a...); } \
    template<class T, class... A> AURORA_DEVICE T name##_system(T* p, A... a) { return name(p,a...); }
AURORA_SCOPES(atomicAdd)
AURORA_SCOPES(unsafeAtomicAdd)
AURORA_SCOPES(atomicSub)
AURORA_SCOPES(atomicMin)
AURORA_SCOPES(atomicMax)
AURORA_SCOPES(atomicExch)
AURORA_SCOPES(atomicCAS)
AURORA_SCOPES(atomicInc)
AURORA_SCOPES(atomicDec)
AURORA_SCOPES(atomicAnd)
AURORA_SCOPES(atomicOr)
AURORA_SCOPES(atomicXor)
#undef AURORA_SCOPES
#include <hip/texture_types.h>
#include <hip/hip_image_functions.h>
#undef AURORA_DEVICE
#pragma clang force_cuda_host_device begin
#include <hip/hip_fp8.h>
#pragma clang force_cuda_host_device end

// Bessel J and Y share the same power series and large-x expansion.
// Differentiate J0 and Y0 term by term for order one. Use double for
// the alternating sums, which lose several digits near the crossover.
namespace aurora::math {
__device__ inline float bessel(float x, int order, bool second) {
    if (x == 0) return second ? -__builtin_inff() : float(order == 0);
    if (isinf(x)) return 0;
    constexpr double scale = 0.63661977236758134;
    if (x < 9) {
        double term = 1, harmonic = 0, j = 1, dj = 0, h = 0, dh = 0;
        for (int k = 1; k <= 24; ++k) {
            term *= (-0.25 * x * x) / (k * k);
            harmonic += 1.0 / k;
            j += term;
            dj += k * term;
            h += harmonic * term;
            dh += k * harmonic * term;
        }
        if (!second) return order ? -2 * dj / x : j;
        double z = logf(x) - 0.11593151565841245;
        return scale * (order ? (2 * dh - j - 2 * z * dj) / x : z * j - h);
    }
    // Hankel's expansion, with the phase shift applied to the sine
    // and cosine separately to retain the low bits of x.
    float s = sinf(x), c = cosf(x);
    float cosine = order ? s - c : c + s;
    float sine = order ? -c - s : s - c;
    float term = 1, p = 1, q = 0;
    for (int k = 1; k <= 10; ++k) {
        int odd = 2*k - 1;
        term *= (4*order - odd*odd) / (8.f * k * x);
        float value = (k & 2) ? -term : term;
        if (k & 1) q += value;
        else p += value;
    }
    return sqrtf(0.318309886f / x) * (second ? sine*p + cosine*q : cosine*p - sine*q);
}
} // namespace aurora::math
__device__ inline float j0f(float x) { return aurora::math::bessel(fabsf(x),0,false); }
__device__ inline float j1f(float x) {
    float y = aurora::math::bessel(fabsf(x),1,false);
    return x < 0 ? -y : y;
}
__device__ inline float y0f(float x) { return x < 0 ? NAN : aurora::math::bessel(x,0,true); }
__device__ inline float y1f(float x) { return x < 0 ? NAN : aurora::math::bessel(x,1,true); }
__device__ inline float jnf(int n, float x) {
    if (!n) return j0f(x);
    if (x == 0) return 0;
    float a = j0f(x), b = j1f(x);
    for (int i = 1; i < abs(n); ++i) {
        float c = 2 * i * b / x - a;
        a = b;
        b = c;
    }
    return n < 0 && (n & 1) ? -b : b;
}
__device__ inline float ynf(int n, float x) {
    if (!n) return y0f(x);
    float a = y0f(x), b = y1f(x);
    for (int i = 1; i < abs(n); ++i) {
        float c = 2 * i * b / x - a;
        a = b;
        b = c;
    }
    return n < 0 && (n & 1) ? -b : b;
}
__device__ inline float cyl_bessel_i0f(float x) {
    float term = 1, sum = 1;
    for (int k = 1; k <= 96; ++k) {
        term *= (0.25f * x * x) / (k * k);
        float prev = sum;
        sum += term;
        if (prev == sum) break;
    }
    return sum;
}
__device__ inline float erfcinvf(float x) {
    if (!(x >= 0 && x <= 2)) return NAN;
    if (x == 0 || x == 2) return copysignf(INFINITY, 1-x);
    if (x == 1) return 0;
    float target = fminf(x, 2-x), lo = 0, hi = 11;
    for (int i = 0; i < 27; ++i) {
        float mid = 0.5f * (lo + hi);
        if (erfcf(mid) > target) lo = mid;
        else hi = mid;
    }
    return copysignf(0.5f * (lo + hi), 1-x);
}
__device__ inline float erfinvf(float x) { return copysignf(erfcinvf(1-fabsf(x)),x); }
#endif
