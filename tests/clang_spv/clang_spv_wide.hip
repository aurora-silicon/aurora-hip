#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>

using U = unsigned long long;

static __global__ void delay(U* out, U cycles) {
    U start = wall_clock64();
    while (wall_clock64() - start < cycles) __builtin_amdgcn_s_sleep(1);
    U end = clock64();
    *out = end - start;
}

__global__ void exchange(U* p, float* f, volatile unsigned* flag) {
    if (!p) return;
    __shared__ U count;
    if (!threadIdx.x) __atomic_store_n(&count, 0ull, __ATOMIC_RELEASE);
    __syncthreads();
    atomicAdd(&count, 1ull);
    atomicAdd(p, 1ull << 33);
    atomicMax(f, float(threadIdx.x));
    atomicMin(f + 1, -float(threadIdx.x));
    atomicAdd(f + 2, 0.5f);
    __syncthreads();
    if (!threadIdx.x) {
        U n = __atomic_load_n(&count, __ATOMIC_ACQUIRE);
        __atomic_store_n(p + 1, n, __ATOMIC_RELEASE);
        p[2] = atomicCAS(p + 1, 64ull, 9ull);
        *flag = 42;
        __atomic_store_n(flag + 1, *flag, __ATOMIC_RELEASE);
        while (!__atomic_load_n(flag + 1, __ATOMIC_ACQUIRE)) __builtin_amdgcn_s_sleep(1);
        p[3] = __atomic_load_n(p + 1, __ATOMIC_ACQUIRE);
    }
}

__global__ void math64(double* out, double x, U n, int loops, float y) {
    if (loops < 0) __builtin_trap();
    for (int i = 0; i < loops; ++i) x = fma(x, 2.0, 0.25);
    out[0] = x;
    out[1] = sqrt(x + 0.25);
    out[2] = double(static_cast<long long>(-x)) + double(n);
    out[3] = double(static_cast<U>(x));
    out[4] = __builtin_popcountll(n);
    out[5] = __builtin_clzll(n);
    out[6] = __builtin_ctzll(n);
    out[7] = __half2float(__float2half_rd(y));
    out[8] = __half2float(__float2half_ru(y));
    out[9] = __half2float(__float2half_rz(-y));
    out[10] = __shfl(n, 0) + __shfl(x, 0);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    U* p;
    float* f;
    unsigned* flag;
    double* out;
    CHECK(!hipMallocManaged(&p, 4 * sizeof(U)) && !hipMallocManaged(&f, 3 * sizeof(float)));
    CHECK(!hipMallocManaged(&flag, 2 * sizeof(unsigned)) && !hipMallocManaged(&out, 11 * sizeof(double)));
    delay<<<1, 1>>>(p, 100000000ull);
    CHECK(!hipGetLastError() && !hipDeviceSynchronize() && p[0] >= 100000000ull);
    p[0] = 0;
    f[0] = f[1] = f[2] = 0;
    exchange<<<1, 64>>>(p, f, flag);
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    CHECK(p[0] == (64ull << 33) && p[1] == 9 && p[2] == 64 && p[3] == 9);
    CHECK(f[0] == 63 && f[1] == -63 && f[2] == 32 && flag[0] == 42 && flag[1] == 42);
    constexpr U n = (1ull << 40) + 8;
    math64<<<1, 1>>>(out, 2.0, n, 2, 1.0001f);
    CHECK(!hipGetLastError() && !hipDeviceSynchronize());
    CHECK(out[0] == 8.75 && out[1] == 3 && out[2] == n - 8 && out[3] == 8);
    CHECK(out[4] == 2 && out[5] == 23 && out[6] == 3);
    CHECK(out[7] == 1 && out[8] == 1.0009765625 && out[9] == -1 && out[10] == n + 8.75);
    return hipFree(out) || hipFree(flag) || hipFree(f) || hipFree(p);
}
