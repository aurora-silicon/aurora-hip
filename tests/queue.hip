// Every launch reads the previous dispatch's writes. Cycle through more
// block shapes than the pipeline cache can hold without a host-side wait.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

__global__ void accumulate(float* data, unsigned int count, float step) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        data[i] += step;
}

#define CHECK(call) do {                                                    \
    hipError_t err = (call);                                                \
    if (err != hipSuccess) {                                                \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err));      \
        return 1;                                                           \
    }                                                                       \
} while (0)

int main() {
    constexpr unsigned count = 131085;
    constexpr size_t bytes = count * sizeof(float);
    float* data = nullptr;
    std::vector<float> result(count);
    CHECK(hipMalloc(&data, bytes));
    CHECK(hipMemset(data, 0, bytes));
    CHECK(hipStreamQuery(nullptr));

    float expected = 0;
    for (unsigned pass = 0; pass < 96; ++pass) {
        const unsigned block = 32 + pass % 20;
        const unsigned grid = (count + block - 1) / block;
        const float step = float(pass + 1);
        CHECK(hipLaunchKernelGGL(accumulate, grid, block, 0, nullptr, data, count, step));
        expected += step;
    }

    // A fast queue may already be done when the host checks it.
    const auto progress = hipStreamQuery(nullptr);
    if (progress != hipSuccess && progress != hipErrorNotReady) {
        std::fprintf(stderr, "query: %s\n", hipGetErrorString(progress));
        return 1;
    }
    CHECK(hipStreamSynchronize(nullptr));
    CHECK(hipStreamQuery(nullptr));
    CHECK(hipMemcpy(result.data(), data, bytes, hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < count; ++i) {
        if (result[i] != expected) {
            std::fprintf(stderr, "element %u: got %g, expected %g\n", i, result[i], expected);
            return 1;
        }
    }

    // A blocking read and free must each retire any users of the allocation,
    // even if the caller does not explicitly synchronize.
    const unsigned grid = (count + 63) / 64;
    CHECK(hipLaunchKernelGGL(accumulate, grid, 64, 0, nullptr, data, count, 1.0f));
    CHECK(hipMemcpy(result.data(), data, bytes, hipMemcpyDeviceToHost));
    if (result.back() != expected + 1.0f) {
        std::fprintf(stderr, "blocking copy returned stale data\n");
        return 1;
    }
    CHECK(hipLaunchKernelGGL(accumulate, grid, 64, 0, nullptr, data, count, 1.0f));
    CHECK(hipFree(data));
    CHECK(hipDeviceSynchronize());
    std::puts("queued dependent launches passed");
}
