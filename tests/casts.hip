// The casts must include nested calls and subscripts, then stop before arithmetic.
#include <cstdint>
#include <cstdio>
#include <hip/hip_runtime.h>

__device__ float bias(float x, int i) {
    return x + (float)i * 0.25f;
}

__global__ void convert(const float* input, const int* order, float* output, unsigned n) {
    unsigned i = (unsigned int)blockIdx.x * blockDim.x + (uint32_t)threadIdx.x;
    if (i < n) {
        unsigned j = (unsigned)order[i];
        int a = (int)-input[(unsigned int)order[i]] + 2;
        int b = (int)bias(input[j], (int)(i % 5u));
        output[i] = (float)(a + b) + (float)(int)input[j] * 0.5f;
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
    float *input, *output;
    int* order;
    CHECK(hipMallocManaged(&input, n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&output, n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&order, n * sizeof(int)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        input[i] = (int(i) - 71) * 0.125f;
        order[i] = int((11 * i + 3) % n);
    }
    convert<<<3, 64>>>(input, order, output, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        float x = input[order[i]];
        int a = int(-x) + 2;
        int b = int(x + float(i % 5) * 0.25f);
        CHECK(output[i] == float(a + b) + float(int(x)) * 0.5f);
    }
    CHECK(hipFree(order) == hipSuccess);
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("C-style scalar casts and expression precedence passed");
}
