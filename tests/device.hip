// Reuse helpers from two kernels. Only the kernels have descriptors and host
// wrappers. The second kernel also calls a helper defined between the kernels.
#include <cstdio>
#include <hip/hip_runtime.h>

static __device__ inline unsigned int position() { return blockIdx.x * blockDim.x + threadIdx.x; }

inline __device__ int centered(unsigned i, int pivot) { return int(i) - pivot; }

__device__ float square(const float value) { return value * value; }

__device__ __forceinline__ float distance_squared(unsigned i, int pivot) {
    return square(float(centered(i, pivot)));
}

__global__ void fill(float* values, unsigned n, int pivot) {
    unsigned i = position();
    if (i < n)
        values[i] = distance_squared(i, pivot);
}

__device__ inline float weighted(float input, unsigned i, int pivot, float weight) {
    float delta = distance_squared(i, pivot);
    return input + delta * weight;
}

__global__ void update(float* values, float weight, unsigned n, int pivot) {
    unsigned i = position();
    if (i < n)
        values[i] = weighted(values[i], i, pivot, weight);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 131;
    float result[n], *values = nullptr;
    CHECK(hipMalloc(&values, sizeof(result)) == hipSuccess);
    CHECK(hipLaunchKernelGGL(fill, 3, 64, 0, nullptr, values, n, 27) == hipSuccess);
    update<<<3, 64>>>(values, 0.5f, n, -5);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipMemcpy(result, values, sizeof(result), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(values) == hipSuccess);
    for (int i = 0; i < int(n); ++i) {
        const float first = float(i - 27), second = float(i + 5);
        CHECK(result[i] == first * first + second * second * 0.5f);
    }
    std::puts("Nested scalar device functions in multiple kernels passed");
}
