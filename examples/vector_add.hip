#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

__global__ void add(const float* a, const float* b, float* c, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

#define CHECK(call) do { if (auto e = (call)) { \
    std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(e)); return 1; } } while (0)

int main() {
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    constexpr unsigned n = 10007, threads = 128;
    constexpr size_t bytes = n * sizeof(float);
    std::vector<float> a(n), b(n), c(n);
    for (unsigned i = 0; i < n; ++i) {
        a[i] = i * 0.5f;
        b[i] = 17.f - float(i % 31);
    }
    float *da, *db, *dc;
    CHECK(hipMalloc(&da, bytes));
    CHECK(hipMalloc(&db, bytes));
    CHECK(hipMalloc(&dc, bytes));
    CHECK(hipMemcpy(da, a.data(), bytes, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(db, b.data(), bytes, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(add, (n + threads - 1) / threads, threads, 0, nullptr, da, db, dc, n);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(c.data(), dc, bytes, hipMemcpyDeviceToHost));
    CHECK(hipFree(dc));
    CHECK(hipFree(db));
    CHECK(hipFree(da));
    for (unsigned i = 0; i < n; ++i) {
        if (c[i] != a[i] + b[i]) {
            std::fprintf(stderr, "mismatch at %u: %g vs %g\n", i, c[i], a[i] + b[i]);
            return 1;
        }
    }
    std::printf("%s: %u sums verified\n", props.name, n);
}
