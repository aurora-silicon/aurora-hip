// Exercise forwarded outputs and references that also read their initial values.
#include <cmath>
#include <cstdio>
#include <hip/hip_runtime.h>

__device__ inline void sincos_pair(float angle, float& s, float& c) {
    sincosf(angle, &s, &c);
}

__device__ void rotate(float angle, float& x, float& y) {
    sincos_pair(angle, y, x);
    x *= 2.0f;
    y *= 2.0f;
}

__device__ void adjust(int& index, unsigned int& count) {
    index -= 7;
    count += 3u;
}

__global__ void pairs(float* out, int* indices, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x, y;
        rotate(float(i) * 0.03125f, x, y);
        out[2u * i] = x;
        out[2u * i + 1u] = y;
        int index = int(i);
        unsigned count = 2u * i;
        adjust(index, count);
        indices[i] = index + int(count);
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
    float* out;
    int* indices;
    CHECK(hipMallocManaged(&out, 2 * n * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&indices, n * sizeof(int)) == hipSuccess);
    pairs<<<3, 64>>>(out, indices, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        float angle = float(i) * 0.03125f;
        CHECK(std::fabs(out[2 * i] - 2.0f * std::cos(angle)) < 4.e-6f);
        CHECK(std::fabs(out[2 * i + 1] - 2.0f * std::sin(angle)) < 4.e-6f);
        CHECK(indices[i] == 3 * int(i) - 4);
    }
    CHECK(hipFree(indices) == hipSuccess);
    CHECK(hipFree(out) == hipSuccess);
    std::puts("Nested scalar device references passed");
}
