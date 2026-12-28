// Test two concrete cast targets in a kernel and a templated helper.
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>

template <class T> __device__ T weighted(float x, unsigned factor) {
    return static_cast<T>(x * static_cast<float>(factor));
}

template <typename T>
__global__ void convert_values(const float* input, T* output, unsigned n) {
    unsigned i = static_cast<unsigned int>(blockIdx.x) * blockDim.x +
                 static_cast<uint32_t>(threadIdx.x);
    if (i < n) {
        unsigned j = static_cast<unsigned>(n - i - 1u);
        int whole = static_cast<int>(weighted<float>(input[j], 3u));
        output[i] = static_cast<T>(static_cast<float>(whole) + weighted<float>(input[i], 2u));
    }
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
    float *input, *fractions;
    int* integers;
    CHECK(hipMallocManaged(&input, n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&fractions, n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&integers, n * sizeof(int)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        input[i] = (static_cast<int>(i) - 61) * 0.125f;
    convert_values<int><<<3, 64>>>(input, integers, n);
    CHECK(hipGetLastError() == hipSuccess);
    convert_values<float><<<3, 64>>>(input, fractions, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        float expected = float(int(input[n - i - 1] * 3.0f)) + input[i] * 2.0f;
        CHECK(integers[i] == int(expected));
        CHECK(fractions[i] == expected);
    }
    CHECK(hipFree(integers) == hipSuccess);
    CHECK(hipFree(fractions) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Templated static casts and nested conversions passed");
}
