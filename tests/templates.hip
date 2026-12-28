// The same source exercises native AMD HIP and Aurora's explicit specializations.
#include <cstdio>
#include <hip/hip_runtime.h>

template <typename T>
__global__ void fill_progression(T* values, T base, T step, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = base + step * T(i);
}

template <class Value>
__global__ void double_values(Value* values, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        Value v = values[i];
        values[i] = v + v;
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
    constexpr unsigned n = 131;
    float floats[n], *f = nullptr;
    int ints[n], *s = nullptr;
    unsigned uints[n], *u = nullptr;
    CHECK(hipMalloc(&f, sizeof(floats)) == hipSuccess);
    CHECK(hipMalloc(&s, sizeof(ints)) == hipSuccess);
    CHECK(hipMalloc(&u, sizeof(uints)) == hipSuccess);

    fill_progression<float><<<3, 64>>>(f, -0.5f, 0.25f, n);
    CHECK(hipGetLastError() == hipSuccess);
    hipLaunchKernelGGL(fill_progression<int>, dim3(3), dim3(64), 0, nullptr, s, -5, -3, n);
    CHECK(hipGetLastError() == hipSuccess);
    fill_progression<unsigned int><<<3, 64>>>(u, 7u, 2u, n);
    CHECK(hipGetLastError() == hipSuccess);
    double_values<float><<<3, 64>>>(f, n);
    CHECK(hipGetLastError() == hipSuccess);
    hipLaunchKernelGGL(double_values<float>, dim3(3), dim3(64), 0, nullptr, f, n);
    CHECK(hipGetLastError() == hipSuccess);

    CHECK(hipMemcpy(floats, f, sizeof(floats), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(ints, s, sizeof(ints), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(uints, u, sizeof(uints), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipFree(f) == hipSuccess);
    CHECK(hipFree(s) == hipSuccess);
    CHECK(hipFree(u) == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(floats[i] == float(i) - 2.0f);
        CHECK(ints[i] == -5 - 3 * int(i));
        CHECK(uints[i] == 7u + 2u * i);
    }
    std::puts("Explicit HIP kernel template specializations passed");
}
