// Test scalar read-only loads, including a gather through offset descriptors.
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void cached_gather(const float* input, const int* order, const unsigned* weights,
                              float* output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = __ldg(input + __ldg(&order[i]));
        float y = __ldg(&input[(i + 1u) % n]);
        unsigned w = __ldg(weights + i);
        output[i] = x * float(w) + y - __ldg(input);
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
    unsigned* weights;
    CHECK(hipMallocManaged(&input, (n + 1) * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&order, (n + 2) * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&weights, (n + 3) * sizeof(unsigned)) == hipSuccess);
    CHECK(hipMallocManaged(&output, (n + 2) * sizeof(float)) == hipSuccess);
    output[0] = output[n + 1] = -99.0f;
    for (unsigned i = 0; i < n; ++i) {
        input[i + 1] = (int(i) - 64) * 0.125f;
        order[i + 2] = int((17 * i + 9) % n);
        weights[i + 3] = i % 7 + 1;
    }
    cached_gather<<<3, 64>>>(input + 1, order + 2, weights + 3, output + 1, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        float x = input[1 + order[2 + i]];
        float y = input[1 + (i + 1) % n];
        CHECK(output[i + 1] == x * float(weights[i + 3]) + y - input[1]);
    }
    CHECK(output[0] == -99.0f && output[n + 1] == -99.0f);
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(weights) == hipSuccess);
    CHECK(hipFree(order) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Read-only scalar loads and nested subview gathers passed");
}
