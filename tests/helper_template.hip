// One helper is deduced from buffer elements and from another helper's
// scalar arguments. Explicit calls also accept computed expressions.
#include <cstdio>
#include <hip/hip_runtime.h>

template <typename T> __device__ __forceinline__ T centered(T value, T bias) {
    return value - bias;
}

template <class T, int Scale> __device__ inline T scaled_delta(T value, T bias) {
    return T(Scale) * centered(value, bias);
}

template <typename T> __global__ void transform(const T* input, T* output, T bias, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        T delta = centered(input[i], bias);
        output[i] = scaled_delta<T, 3>(input[i], bias) + centered<T>(delta, T(1));
    }
}

__global__ void scale_index(unsigned* output, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        output[i] = scaled_delta<unsigned, 2>(i + 5u, 3u);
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
    float *x, *y;
    int *a, *b;
    unsigned* index;
    CHECK(hipMallocManaged(&x, n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&y, n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&a, n * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&b, n * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&index, n * sizeof(unsigned)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        x[i] = float(i) * 0.125f;
        a[i] = int(i) - 100;
    }
    transform<float><<<3, 64>>>(x, y, 1.5f, n);
    CHECK(hipGetLastError() == hipSuccess);
    transform<int><<<3, 64>>>(a, b, -3, n);
    CHECK(hipGetLastError() == hipSuccess);
    scale_index<<<3, 64>>>(index, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(y[i] == 4.0f * (x[i] - 1.5f) - 1.0f);
        CHECK(b[i] == 4 * (a[i] + 3) - 1);
        CHECK(index[i] == 2u * (i + 2u));
    }
    CHECK(hipFree(index) == hipSuccess);
    CHECK(hipFree(b) == hipSuccess);
    CHECK(hipFree(a) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    std::puts("Deduced, explicit and nested scalar device templates passed");
}
