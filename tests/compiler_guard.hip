// Both drivers select the HIP implementation. The host pass reports
// which platform provided it without requiring a simulated AMD target.
#if !defined(__HIPCC__) || !defined(__HIP__)
#error expected HIP compiler
#endif
#include <hip/hip_runtime.h>
#include <cstdio>

#if defined(__HIP_PLATFORM_AURORA__)
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
#error unexpected AMD platform or separate device pass
#endif
#define BACKEND "Aurora"
#elif defined(__HIP_PLATFORM_AMD__)
#define BACKEND "AMD"
#else
#error missing platform
#endif

#ifdef __HIP__
__global__ void guarded(unsigned* result) {
    unsigned lane = threadIdx.x;
    result[lane] = lane * lane + 7u;
}
#endif

int main() {
    unsigned* words;
    if (hipMallocManaged(&words, 32 * sizeof(unsigned))) return 1;
    guarded<<<1, 32>>>(words);
    if (hipGetLastError() || hipDeviceSynchronize()) return 2;
    for (unsigned i = 0; i < 32; ++i)
        if (words[i] != i * i + 7) return 3;
    if (hipFree(words)) return 4;
    std::puts("HIP compiler guards selected " BACKEND);
}
