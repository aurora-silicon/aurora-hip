// Each block transposes a padded tile and sums adjacent transposed entries.
#include <cstdio>
#include <hip/hip_runtime.h>

__device__ int sum_pair(int a, int b) {
    constexpr int Count = 1 << 1;
    int pair[Count] = {a, b};
    return pair[0] + pair[Count - 1];
}

template <unsigned LogWidth>
__global__ void transpose_pairs(const int* input, int* output) {
    constexpr unsigned Width = 1u << LogWidth, Area = Width * Width;
    constexpr int Padding = 1;
    constexpr unsigned int Pairs = (Width + 1u) / 2u;
    __shared__ int tile[Width][Width + Padding];
    unsigned x = threadIdx.x, y = threadIdx.y;
    unsigned i = blockIdx.x * Area + y * Width + x;
    tile[y][x] = input[i];
    __syncthreads();
    int local[Width / Pairs];
    local[0] = tile[x][y];
    local[1] = tile[x][(y + 1u) % Width];
    output[i] = sum_pair(local[0], local[1]);
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned width = 8, blocks = 3, area = width * width, n = blocks * area;
    int *input, *output;
    CHECK(hipMallocManaged(&input, n * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&output, n * sizeof(int)) == hipSuccess);
    for (unsigned i = 0; i < n; ++i)
        input[i] = 3 * int(i) - 17;
    transpose_pairs<3><<<blocks, dim3(width, width)>>>(input, output);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned i = 0; i < n; ++i) {
        unsigned x = i % width, y = i / width % width;
        unsigned row = i / area * area + x * width;
        CHECK(output[i] == input[row + y] + input[row + (y + 1) % width]);
    }
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Local constexpr tile sizes and helper arrays passed");
}
