// Use independent input, accumulator and output types in the same device helper.
#include <cstdio>
#include <hip/hip_runtime.h>

template <class Src, typename Acc, class Dst, unsigned Scale>
__device__ inline Dst scaled_cast(Src x, Acc bias) {
    return static_cast<Dst>(static_cast<Acc>(x) * static_cast<Acc>(Scale) + bias);
}

template <typename Input, unsigned Factor, class Output>
__global__ void affine_convert(const Input* src, Output* dst, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = scaled_cast<Input, float, Output, Factor>(src[i], 0.25f);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 137;
    float *input, *output;
    int* intermediate;
    CHECK(hipMallocManaged(&input, n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&intermediate, n * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&output, n * sizeof(float)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        input[i] = float(int(i) - 71) * 0.125f;
    affine_convert<float, 3, int><<<3, 64>>>(input, intermediate, n);
    CHECK(hipGetLastError() == hipSuccess);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(affine_convert<int, 2, float>), dim3(3), dim3(64), 0, nullptr,
                       intermediate, output, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        int expected = int(input[i] * 3.0f + 0.25f);
        CHECK(intermediate[i] == expected);
        CHECK(output[i] == float(expected) * 2.0f + 0.25f);
    }
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(intermediate) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Mixed input, accumulator and output template types passed");
}
