// The bound limits the product of block dimensions, independently of grid size.
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void __launch_bounds__((4 * 4) * 2, 2) bounded(unsigned* out) {
    unsigned rank = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    out[blockIdx.x * 32u + rank] = rank + 1u;
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    unsigned* output;
    CHECK(hipMallocManaged(&output, 64 * sizeof(unsigned)) == hipSuccess);
    bounded<<<2, dim3(4, 4, 2)>>>(output);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < 64; ++i)
        CHECK(output[i] == i % 32 + 1);
#ifndef __HIP_PLATFORM_AMD__
    bounded<<<1, dim3(4, 3, 3)>>>(output);
    CHECK(hipPeekAtLastError() == hipErrorInvalidConfiguration);
    CHECK(hipGetLastError() == hipErrorInvalidConfiguration);
    CHECK(hipLaunchKernelGGL(bounded, 1, dim3(65536, 65536, 1), 0, nullptr, output) ==
          hipErrorInvalidConfiguration);
    CHECK(hipGetLastError() == hipErrorInvalidConfiguration);
#endif
    CHECK(hipFree(output) == hipSuccess);
    std::puts("Launch bounds and multidimensional thread counts passed");
}
