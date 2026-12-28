// Each thread accumulates four independent values. Exercise a new zeroed
// array on every loop iteration and a scratch array written before use.
#include <cstdio>
#include <hip/hip_runtime.h>

template <unsigned Width>
__global__ void local_tiles(const float* input, float* output, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float acc[Width] = {0};
    float scratch[Width];
    int bias[Width]{1, -2};
    unsigned next = 0u;
    unsigned order[Width] = {
        next++,
        next++,
        next++,
        next++,
    };
    for (unsigned pass = 0u; pass < 3u; ++pass) {
        float extra[Width]{};
        extra[pass] = float(i);
        for (unsigned j = 0u; j < Width; ++j) {
            scratch[j] = input[i * Width + j] * float(pass + 1u);
            acc[order[j]] += scratch[j] + extra[j] + float(bias[j]);
        }
    }
    for (unsigned j = 0u; j < Width; ++j)
        output[i * Width + j] = acc[j] + float(next);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 133;
    float *input, *output;
    CHECK(hipMallocManaged(&input, n * 4 * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&output, n * 4 * sizeof(float)) == hipSuccess);
    for (unsigned i = 0; i < n * 4; ++i)
        input[i] = float(int(i % 31) - 15) * 0.25f;
    local_tiles<4><<<3, 64>>>(input, output, n);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned j = 0; j < 4; ++j) {
            float bias = j == 0 ? 1.0f : (j == 1 ? -2.0f : 0.0f);
            unsigned k = i * 4 + j;
            float expected = input[k] * 6.0f + (j < 3 ? float(i) : 0.0f) + 3.0f * bias + 4.0f;
            if (output[k] != expected) {
                std::fprintf(stderr, "thread %u slot %u got %g expected %g\n", i, j, output[k],
                             expected);
                return 1;
            }
        }
    }
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Private arrays, ordered initializers and per-iteration zero fill passed");
}
