// Bind several word-aligned views, including two descriptors into the same
// allocation. Scalar arguments are interleaved with pointers in the source.
#include <cstdio>
#include <hip/hip_runtime.h>
#include <vector>

__global__ void gather(float* out, float alpha, const float* input, const int* indices,
                       unsigned count, unsigned* bins) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = alpha * input[indices[i]];
        atomicAdd(&bins[(unsigned(indices[i]) ^ 0xbu) & 3u], 1u);
    }
}

// The two indices address the same element in each invocation. Neighbouring
// invocations operate on disjoint words, so the update requires no barrier.
__global__ void alias_update(unsigned* left, unsigned* right) {
    unsigned i = threadIdx.x;
    left[i + 2u] = 100u + i;
    right[i] += 7u;
}

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 129, src = 1, dst = n + 2;
    std::vector<float> data(dst + n + 1, -99.0f);
    std::vector<int> indices(n + 3, -1);
    unsigned bins[8] = {42, 42, 42, 0, 0, 0, 0, 42};
    unsigned expected[4]{};
    for (unsigned i = 0; i < n; ++i) {
        data[src + i] = float(i) + 0.5f;
        indices[2 + i] = int((i * 7) % n);
        ++expected[(unsigned(indices[2 + i]) ^ 0xbu) & 3u];
    }

    float* x = nullptr;
    int* order = nullptr;
    unsigned* counts = nullptr;
    const size_t bytes = data.size() * sizeof(float);
    const size_t index_bytes = indices.size() * sizeof(int);
    CHECK(hipMalloc(&x, bytes) == hipSuccess);
    CHECK(hipMalloc(&order, index_bytes) == hipSuccess);
    CHECK(hipMalloc(&counts, sizeof(bins)) == hipSuccess);
    CHECK(hipMemcpy(x, data.data(), bytes, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(order, indices.data(), index_bytes, hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipMemcpy(counts, bins, sizeof(bins), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(hipLaunchKernelGGL(gather, 3, 64, 0, nullptr, x + dst, 2.0f, x + src, order + 2, n,
                             counts + 3) == hipSuccess);
    CHECK(hipMemcpy(data.data(), x, bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(bins, counts, sizeof(bins), hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(data.front() == -99.0f && data[dst - 1] == -99.0f && data.back() == -99.0f);
    CHECK(bins[0] == 42 && bins[1] == 42 && bins[2] == 42 && bins[7] == 42);
    for (unsigned i = 0; i < n; ++i) {
        CHECK(data[src + i] == float(i) + 0.5f);
        CHECK(data[dst + i] == 2.0f * (float(indices[2 + i]) + 0.5f));
    }
    for (unsigned i = 0; i < 4; ++i)
        CHECK(bins[i + 3] == expected[i]);

    CHECK(hipLaunchKernelGGL(alias_update, 1, 4, 0, nullptr, counts + 1, counts + 3) == hipSuccess);
    CHECK(hipMemcpy(bins, counts, sizeof(bins), hipMemcpyDeviceToHost) == hipSuccess);
    for (unsigned i = 0; i < 4; ++i)
        CHECK(bins[i + 3] == 107 + i);
    CHECK(bins[2] == 42 && bins[7] == 42);

    auto* bad = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(counts) + 1);
    CHECK(hipLaunchKernelGGL(alias_update, 1, 1, 0, nullptr, counts, bad) == hipErrorInvalidValue);
    CHECK(hipGetLastError() == hipErrorInvalidValue);
    CHECK(hipFree(counts) == hipSuccess);
    CHECK(hipFree(order) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    std::puts("Subview gather, atomic counters and overlapping descriptor aliases passed");
}
