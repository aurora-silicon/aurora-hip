// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <hip/hip_runtime.h>

// Clang's HIP runtime supplies the device math, synchronization and integer
// intrinsics during device compilation. Keep the scalar integer operations
// available to host/device helpers in the generated C++ translation unit too.
#ifndef HIP_INCLUDE_HIP_HIP_RUNTIME_H
#if defined(__HIP__) && defined(__clang__) && !defined(__HIP_PLATFORM_AURORA__)
#define AURORA_INTRINSIC __host__ __device__ inline
// Clang also parses device bodies when compiling just the host half with
// Aurora's headers and -nogpuinc.
#ifdef __HIP_DEVICE_COMPILE__
extern __device__ const uint3 threadIdx, blockIdx, blockDim, gridDim;
#endif
extern __device__ const int warpSize;
__device__ void __syncthreads();
__device__ void __threadfence();
__device__ void __threadfence_block();
__device__ unsigned long long __ballot(int);
__device__ unsigned long long __activemask();
__device__ unsigned __shfl(unsigned, int, int);
__device__ int __any(int);
__device__ int __all(int);
__device__ unsigned __lane_id();
__device__ unsigned __byte_perm(unsigned, unsigned, unsigned);
__device__ unsigned __vcmpeq4(unsigned, unsigned);
__device__ int __hadd(int, int);
__device__ int __rhadd(int, int);
__device__ unsigned __uhadd(unsigned, unsigned);
__device__ unsigned __urhadd(unsigned, unsigned);
__device__ int __mul24(int, int);
__device__ unsigned __umul24(unsigned, unsigned);
__device__ int __mulhi(int, int);
__device__ unsigned __umulhi(unsigned, unsigned);
__device__ long long __mul64hi(long long, long long);
__device__ unsigned long long __umul64hi(unsigned long long, unsigned long long);
__device__ unsigned __sad(int, int, unsigned);
__device__ unsigned __usad(unsigned, unsigned, unsigned);
__device__ float __fadd_rn(float, float);
__device__ float __fdiv_rn(float, float);
__device__ float __fdividef(float, float);
__device__ float __fmaf_rn(float, float, float);
__device__ float __fmul_rn(float, float);
__device__ float __frcp_rn(float);
__device__ float __frsqrt_rn(float);
__device__ float __fsqrt_rn(float);
__device__ float __fsub_rn(float, float);
__device__ float __saturatef(float);
#else
#if defined(__HIP_DEVICE_COMPILE__) || defined(AURORA_HIP_NATIVE_HOST)
#define AURORA_INTRINSIC __host__ __device__ inline
#else
#define AURORA_INTRINSIC inline
#endif
#endif

#if defined(__HIP_PLATFORM_AURORA__)
// Name the standard templates instead of declaring our own. Unqualified calls
// then stay unambiguous in sources that also use namespace std.
#include <algorithm>
#include <type_traits>
using std::max;
using std::min;
// The standard templates reject operands of different types, such as a size_t
// and an int. HIP accepts them with the usual arithmetic conversions.
template <class A, class B,
          std::enable_if_t<std::is_arithmetic_v<A> && std::is_arithmetic_v<B> &&
                               !std::is_same_v<A, B>, int> = 0>
constexpr std::common_type_t<A, B> min(A a, B b) {
    using T = std::common_type_t<A, B>;
    return T(b) < T(a) ? T(b) : T(a);
}
template <class A, class B,
          std::enable_if_t<std::is_arithmetic_v<A> && std::is_arithmetic_v<B> &&
                               !std::is_same_v<A, B>, int> = 0>
constexpr std::common_type_t<A, B> max(A a, B b) {
    using T = std::common_type_t<A, B>;
    return T(a) < T(b) ? T(b) : T(a);
}
#elif defined(__HIP__)
AURORA_INTRINSIC int min(int a, int b) { return a < b ? a : b; }
AURORA_INTRINSIC int max(int a, int b) { return a > b ? a : b; }
#endif
AURORA_INTRINSIC unsigned __popc(unsigned x) { return __builtin_popcount(x); }
AURORA_INTRINSIC unsigned __popcll(unsigned long long x) { return __builtin_popcountll(x); }
AURORA_INTRINSIC int __ffs(int x) { return __builtin_ffs(x); }
AURORA_INTRINSIC int __ffsll(long long x) { return __builtin_ffsll(x); }
AURORA_INTRINSIC int __clz(int x) { return x ? __builtin_clz(x) : 32; }
AURORA_INTRINSIC int __clzll(long long x) { return x ? __builtin_clzll(x) : 64; }

AURORA_INTRINSIC unsigned __brev(unsigned x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    return __builtin_bswap32(x);
}
AURORA_INTRINSIC unsigned long long __brevll(unsigned long long x) {
    return (static_cast<unsigned long long>(__brev(unsigned(x))) << 32) | __brev(x >> 32);
}

AURORA_INTRINSIC unsigned __bitextract_u32(unsigned x, unsigned offset, unsigned width) {
    return (x >> (offset & 31)) & ((1u << (width & 31)) - 1);
}
AURORA_INTRINSIC unsigned long long __bitextract_u64(unsigned long long x, unsigned offset,
                                                     unsigned width) {
    return (x >> (offset & 63)) & ((1ull << (width & 63)) - 1);
}
AURORA_INTRINSIC unsigned __bitinsert_u32(unsigned x, unsigned y, unsigned offset, unsigned width) {
    offset &= 31;
    unsigned mask = ((1u << (width & 31)) - 1) << offset;
    return (x & ~mask) | ((y << offset) & mask);
}
AURORA_INTRINSIC unsigned long long __bitinsert_u64(unsigned long long x, unsigned long long y,
                                                    unsigned offset, unsigned width) {
    offset &= 63;
    auto mask = ((1ull << (width & 63)) - 1) << offset;
    return (x & ~mask) | ((y << offset) & mask);
}

AURORA_INTRINSIC unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned shift) {
    shift &= 31;
    return shift ? (hi << shift) | (lo >> (32 - shift)) : hi;
}
AURORA_INTRINSIC unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned shift) {
    shift &= 31;
    return shift ? (lo >> shift) | (hi << (32 - shift)) : lo;
}
AURORA_INTRINSIC unsigned __funnelshift_lc(unsigned lo, unsigned hi, unsigned shift) {
    return shift >= 32 ? lo : __funnelshift_l(lo, hi, shift);
}
AURORA_INTRINSIC unsigned __funnelshift_rc(unsigned lo, unsigned hi, unsigned shift) {
    return shift >= 32 ? hi : __funnelshift_r(lo, hi, shift);
}
#undef AURORA_INTRINSIC
#endif
