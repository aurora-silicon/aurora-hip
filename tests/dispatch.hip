// Exercise all three specialization IDs, dynamic grid sizes, and reuse with
// different descriptors and push constants. Check unlaunched elements too.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

__global__ void coordinates(float* out, float bias) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int z = blockIdx.z * blockDim.z + threadIdx.z;
    unsigned int i = x + gridDim.x * blockDim.x * (y + gridDim.y * blockDim.y * z);
    out[i] = bias + float(x + 100u * y + 10000u * z);
}

// Same layout as coordinates, different SPIR-V. Consume prior writes directly.
__global__ void increment(float* out, float delta) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int z = blockIdx.z * blockDim.z + threadIdx.z;
    unsigned int i = x + gridDim.x * blockDim.x * (y + gridDim.y * blockDim.y * z);
    out[i] += delta;
}

#define CHECK(call) do {                                        \
    hipError_t err = (call);                                    \
    if (err != hipSuccess) {                                    \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(err)); \
        return 1;                                               \
    }                                                           \
} while (0)

int main() {
    constexpr size_t capacity = 2048;
    constexpr size_t bytes = capacity * sizeof(float);
    std::vector<float> output(capacity);
    float* buffers[2]{};
    for (auto& buffer : buffers)
        CHECK(hipMalloc(&buffer, bytes));

    // Reuse the first shape with a new grid and buffer, then force eviction
    // from the 16-entry cache and revisit the initial shape.
    std::vector<dim3> shapes{{4, 3, 2}, {4, 2, 3}, {2, 3, 4}, {4, 3, 2}};
    for (unsigned x = 1; x <= 12; ++x)
        shapes.emplace_back(x, 2, 2);
    shapes.emplace_back(4, 3, 2);

    for (size_t pass = 0; pass < shapes.size(); ++pass) {
        const dim3 block = shapes[pass];
        const dim3 grid(2 + pass % 2, 2, 2);
        const float bias = float(pass + 1);
        float* out = buffers[pass % 2];
        CHECK(hipMemset(out, 0, bytes));
        CHECK(hipLaunchKernelGGL(coordinates, grid, block, 0, nullptr, out, bias));
        CHECK(hipLaunchKernelGGL(increment, grid, block, 0, nullptr, out, 0.5f));
        CHECK(hipMemcpy(output.data(), out, bytes, hipMemcpyDeviceToHost));

        const unsigned width = block.x * grid.x;
        const unsigned height = block.y * grid.y;
        const unsigned depth = block.z * grid.z;
        for (size_t i = 0; i < capacity; ++i) {
            const unsigned x = i % width;
            const unsigned y = (i / width) % height;
            const unsigned z = i / (width * height);
            const float expected = z < depth ? bias + float(x + 100*y + 10000*z) + 0.5f : 0.f;
            if (output[i] != expected) {
                std::fprintf(stderr, "pass %zu element %zu: got %g, expected %g\n",
                             pass, i, output[i], expected);
                return 1;
            }
        }
    }
    for (auto buffer : buffers)
        CHECK(hipFree(buffer));
    std::puts("3D dispatch and pipeline reuse passed");
}
