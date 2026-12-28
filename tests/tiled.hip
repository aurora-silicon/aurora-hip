// A padded row avoids a power-of-two shared stride. Edge blocks still
// synchronize all threads, and each valid store reads a valid input.
#include <cstdio>
#include <hip/hip_runtime.h>

template <unsigned Tile>
__global__ void transpose_tiles(const float* input, float* output, unsigned width,
                                unsigned height) {
    __shared__ float tile[Tile][Tile + 1];
    unsigned x = blockIdx.x * Tile + threadIdx.x;
    unsigned y = blockIdx.y * Tile + threadIdx.y;
    if (x < width && y < height)
        tile[threadIdx.y][threadIdx.x] = input[y * width + x];
    __syncthreads();
    unsigned column = blockIdx.y * Tile + threadIdx.x;
    unsigned row = blockIdx.x * Tile + threadIdx.y;
    if (column < height && row < width)
        output[row * height + column] = tile[threadIdx.x][threadIdx.y];
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned width = 53, height = 37, n = width * height;
    float *input, *output;
    CHECK(hipMallocManaged(&input, (n + 2) * sizeof(float)) == hipSuccess);
    CHECK(hipMallocManaged(&output, (n + 4) * sizeof(float)) == hipSuccess);
    for (unsigned i = 0; i < n + 2; ++i)
        input[i] = float(i) * 0.25f;
    for (unsigned i = 0; i < n + 4; ++i)
        output[i] = -1.0f;
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    transpose_tiles<16><<<grid, dim3(16, 16)>>>(input + 1, output + 3, width, height);
    CHECK(hipGetLastError() == hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (unsigned row = 0; row < height; ++row)
        for (unsigned col = 0; col < width; ++col)
            CHECK(output[3 + col * height + row] == input[1 + row * width + col]);
    CHECK(output[0] == -1.0f && output[1] == -1.0f && output[2] == -1.0f && output[n + 3] == -1.0f);
    CHECK(hipFree(output) == hipSuccess);
    CHECK(hipFree(input) == hipSuccess);
    std::puts("Padded shared tile transpose, partial edge blocks and subviews passed");
}
