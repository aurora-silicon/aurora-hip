// Group observations by label without ordering the observations in a bin.
// A prefix sum determines exact storage ranges before scattering by ticket.
#include <hip/hip_runtime.h>
#include <rocprim/device/device_scan.hpp>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void histogram(const unsigned* keys, unsigned* counts, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicInc(&counts[keys[i]], n);
}

__global__ void distribute(const unsigned* keys, unsigned* counts, const unsigned* offsets,
                           unsigned* indices, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned bin = keys[i];
        unsigned ticket = atomicDec(&counts[bin], n);
        indices[offsets[bin] + ticket - 1u] = i;
    }
}

int main() {
    constexpr unsigned n = 8197, bins = 513;
    unsigned *keys, *counts, *offsets, *indices;
    OK(hipMallocManaged(&keys, n * sizeof(unsigned)));
    OK(hipMallocManaged(&indices, (n + 2) * sizeof(unsigned)));
    OK(hipMallocManaged(&counts, (bins + 1) * sizeof(unsigned)));
    OK(hipMallocManaged(&offsets, (bins + 1) * sizeof(unsigned)));
    size_t bytes{};
    OK(rocprim::exclusive_scan(nullptr, bytes, counts, offsets, 0u, bins + 1));
    void* scratch{};
    OK(hipMalloc(&scratch, bytes));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    hipLaunchConfig_t cfg{};
    cfg.gridDim = dim3((n + 127) / 128);
    cfg.blockDim = dim3(128);
    cfg.stream = stream;
    hipGraph_t g{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipMemsetAsync(counts, 0, (bins + 1) * sizeof(unsigned), stream));
    OK(hipLaunchKernelEx(&cfg, histogram, keys, counts, n));
    OK(rocprim::exclusive_scan(scratch, bytes, counts, offsets, 0u, bins + 1,
                               rocprim::plus<unsigned>{}, stream));
    OK(hipLaunchKernelEx(&cfg, distribute, keys, counts, offsets, indices + 1, n));
    OK(hipStreamEndCapture(stream, &g));
    OK(hipGraphInstantiateWithFlags(&exec, g, 0));
    OK(hipGraphDestroy(g));
    for (unsigned run = 0; run < 5; ++run) {
        std::vector<unsigned> expected(bins);
        std::vector<bool> seen(n);
        for (unsigned i = 0; i < n; ++i) {
            keys[i] = i % (run + 1) == 0 ? bins - 1 : (i * 109 + run * 17) % bins;
            ++expected[keys[i]];
        }
        indices[0] = indices[n + 1] = n;
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        CHECK(offsets[0] == 0 && offsets[bins] == n && indices[0] == n && indices[n + 1] == n);
        for (unsigned j = 0; j < bins; ++j) {
            CHECK(counts[j] == 0 && offsets[j + 1] == offsets[j] + expected[j]);
            for (unsigned p = offsets[j]; p < offsets[j + 1]; ++p) {
                unsigned i = indices[p + 1];
                CHECK(i < n && !seen[i] && keys[i] == j);
                seen[i] = true;
            }
        }
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(scratch));
    OK(hipFree(indices));
    OK(hipFree(offsets));
    OK(hipFree(counts));
    OK(hipFree(keys));
    std::puts("Bucket scatter passed 5 graph replays, 8197 observations and 513 bins");
}
