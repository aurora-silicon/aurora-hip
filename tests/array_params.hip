// Both parameter spellings must preserve subviews and pointer element types.
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void affine(const float input[], float output[], int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < unsigned(n))
        output[i] = __ldg(&input[i]) * 2.0f + 1.0f;
}

template <class T>
__global__ void combine(T const* __restrict__ x, const T* __restrict y,
                        T* __restrict__ out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = x[i] + y[i];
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
    float *src, *tmp, *result;
    CHECK(hipMallocManaged(&src, (n + 1) * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&tmp, (n + 2) * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&result, (n + 2) * sizeof(float)) == hipSuccess);
    result[0] = result[n + 1] = -99.0f;
    for (unsigned i = 0; i < n; ++i)
        src[i + 1] = float(int(i) - 63) * 0.125f;
    affine<<<3, 64>>>(src + 1, tmp + 2, int(n));
    CHECK(hipGetLastError() == hipSuccess);
    combine<float><<<3, 64>>>(src + 1, tmp + 2, result + 1, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        CHECK(result[i + 1] == src[i + 1] * 3.0f + 1.0f);
    CHECK(result[0] == -99.0f && result[n + 1] == -99.0f);
    CHECK(hipFree(result) == hipSuccess);
    CHECK(hipFree(tmp) == hipSuccess);
    CHECK(hipFree(src) == hipSuccess);
    std::puts("Array parameters and restricted pointers passed");
}
