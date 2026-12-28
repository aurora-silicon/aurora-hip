// SPDX-License-Identifier: MIT
// Quantized matrix rows combine a pointer in the launch record with a
// device-resident row table. Both must survive the device ABI intact.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

constexpr int WARP_SIZE = 32;
struct Block {
    __half scale;
    uint8_t packed[16];
};
struct Matrix {
    const Block* blocks;
    const int8_t* weights;
};

template<int Width>
__global__ void quantize(Matrix m, float** rows) {
    static_assert(std::is_trivially_copyable_v<Block>);
    unsigned lane = threadIdx.x % Width, row = threadIdx.x / Width;
    const auto& block = m.blocks[threadIdx.x];
    int a = 0, b = 0;
    for (unsigned j = 0; j < 4; ++j) {
        uint8_t byte = block.packed[j + 4 * (lane % 4)];
        int q = (row ? byte >> 4 : byte & 15) - 8;
        a |= int(unsigned(uint8_t(q)) << (8 * j));
        b |= int(unsigned(uint8_t(m.weights[j])) << (8 * j));
    }
    int dot = __dp4a(a, b, 3);
    half2 values = __hfma2(__floats2half2_rn(dot, 2), __half2half2(block.scale),
                            __floats2half2_rn(1, -1));
    float2 pair = __half22float2(values);
    float sum = std::sqrt(std::max(0.f, pair.y + 1)) + pair.x;
    int largest = std::max(dot, std::numeric_limits<int>::lowest());
    for (int n = Width / 2; n > 0; n >>= 1) {
        sum += __shfl_down(sum, n, Width);
        largest = std::max(largest, __shfl_xor(largest, n, Width));
    }
    if (!lane) {
        rows[row][0] = sum;
        rows[row][1] = float(largest);
    }
}

#define OK(call) do { if (auto rc = (call)) { std::fprintf(stderr, "%d: %d\n", __LINE__, int(rc)); return 1; } } while (0)
int main() {
    Block blocks[2 * WARP_SIZE];
    const int8_t weights[] = {-3, 1, 5, -2};
    float expected[2][2]{};
    for (int row = 0; row < 2; ++row) {
        expected[row][1] = -1000;
        for (int lane = 0; lane < WARP_SIZE; ++lane) {
            auto& block = blocks[row * WARP_SIZE + lane];
            block.scale = row ? 2.f : 0.5f;
            for (int i = 0; i < 16; ++i) block.packed[i] = uint8_t(lane * 31 + i * 13);
            int value = 3;
            for (int j = 0; j < 4; ++j) {
                int byte = block.packed[j + 4 * (lane % 4)];
                value += (((byte >> (row * 4)) & 15) - 8) * weights[j];
            }
            expected[row][0] += value * float(block.scale) + 1 + (row ? 2 : 1);
            expected[row][1] = std::max(expected[row][1], float(value));
        }
    }
    Block* data;
    int8_t* w;
    float *out, **table;
    OK(hipMalloc(&data, sizeof(blocks)));
    OK(hipMalloc(&w, sizeof(weights)));
    OK(hipMalloc(&out, sizeof(expected)));
    OK(hipMalloc(&table, 2 * sizeof(float*)));
    float* rows[] = {out, out + 2};
    OK(hipMemcpy(data, blocks, sizeof(blocks), hipMemcpyHostToDevice));
    OK(hipMemcpy(w, weights, sizeof(weights), hipMemcpyHostToDevice));
    OK(hipMemcpy(table, rows, sizeof(rows), hipMemcpyHostToDevice));
    Matrix matrix{data, w};
    OK(hipLaunchKernelGGL(HIP_KERNEL_NAME(quantize<WARP_SIZE>), 1, 2 * WARP_SIZE, 0, nullptr, matrix, table));
    float got[2][2];
    OK(hipMemcpy(got, out, sizeof(got), hipMemcpyDeviceToHost));
    OK(hipFree(table));
    OK(hipFree(out));
    OK(hipFree(w));
    OK(hipFree(data));
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            if (got[i][j] != expected[i][j]) {
                std::fprintf(stderr, "row %d result %d: %g expected %g\n", i, j, got[i][j], expected[i][j]);
                return 1;
            }
    std::puts("GGML quantized rows passed");
}
