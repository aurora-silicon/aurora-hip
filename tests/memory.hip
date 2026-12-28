#include <cstdio>
#include <hip/hip_runtime.h>
#include <vector>

__global__ void gather(const int* matrix, int* packed, unsigned stride, unsigned width) {
    unsigned row = blockIdx.x;
    unsigned col = threadIdx.x;
    packed[row * width + col] = matrix[row * stride + col] + 3;
}

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
int main() {
    constexpr unsigned w = 19, h = 7, row = w * sizeof(int);
    std::vector<int> input(w * h);
    for (int i = 0; i < int(input.size()); ++i)
        input[i] = 11 * i;
    int *matrix, *packed;
    size_t pitch;
    CHECK(hipMallocPitch(&matrix, &pitch, SIZE_MAX, h) == hipErrorInvalidValue);
    CHECK(hipMallocPitch(&matrix, &pitch, row, h) == hipSuccess);
    CHECK(pitch >= row && pitch % sizeof(int) == 0);
    CHECK(hipMallocManaged(&packed, row * h) == hipSuccess);
    CHECK(hipMemset(matrix, 0x55, pitch * h) == hipSuccess);
    CHECK(hipMemset2D(matrix, pitch, 0, row, h + 1) == hipErrorInvalidValue);
    CHECK(hipMemcpy2D(matrix, pitch, input.data(), row - 1, row, h, hipMemcpyHostToDevice) ==
          hipErrorInvalidPitchValue);
    CHECK(hipMemcpy2D(matrix, pitch, input.data(), row, row, h, hipMemcpyHostToDevice) ==
          hipSuccess);
    for (auto i = 0u; i < input.size(); ++i)
        packed[i] = -1;
    CHECK(hipLaunchKernelGGL(gather, h, w, 0, nullptr, matrix, packed, pitch / sizeof(int), w) ==
          hipSuccess);
    CHECK(hipDeviceSynchronize() == hipSuccess);
    for (auto i = 0u; i < input.size(); ++i)
        CHECK(packed[i] == input[i] + 3);
    CHECK(hipMemset2D(matrix, pitch, 0, row, h) == hipSuccess);
    std::vector<unsigned char> bytes(pitch * h);
    CHECK(hipMemcpy(bytes.data(), matrix, bytes.size(), hipMemcpyDeviceToHost) == hipSuccess);
    for (size_t i = 0; i < bytes.size(); ++i)
        CHECK(bytes[i] == (i % pitch < row ? 0 : 0x55));
    CHECK(hipFree(matrix) == hipSuccess);
    CHECK(hipFree(packed) == hipSuccess);
    std::puts("managed access, 2D bounds and row padding passed");
}
