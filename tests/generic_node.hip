// Build a fill -> kernel -> copy graph entirely through tagged descriptors.
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void increment(unsigned* data, unsigned amount) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    data[i] += amount + i;
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t n = 256, bytes = n * sizeof(unsigned);
    unsigned *a{}, *b{}, result[n];
    OK(hipMalloc(&a, bytes));
    OK(hipMalloc(&b, bytes));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    hipGraphNode_t fill{}, kernel{}, copy{};
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(hipGraphCreate(&graph, 0));
    hipGraphNodeParams f{};
    f.type = hipGraphNodeTypeMemset;
    f.memset.dst = a;
    f.memset.elementSize = 4;
    f.memset.width = n;
    f.memset.height = 1;
    f.memset.value = 17;
    OK(hipGraphAddNode(&fill, graph, nullptr, 0, &f));

    unsigned amount = 3;
    void* args[] = {&a, &amount};
    hipGraphNodeParams k{};
    k.type = hipGraphNodeTypeKernel;
    k.kernel.func = reinterpret_cast<void*>(increment);
    k.kernel.gridDim = dim3(4);
    k.kernel.blockDim = dim3(64);
    k.kernel.kernelParams = args;
    OK(hipGraphAddNode(&kernel, graph, &fill, 1, &k));

    hipGraphNodeParams c{};
    c.type = hipGraphNodeTypeMemcpy;
    auto& p = c.memcpy.copyParams;
    p.srcPtr = make_hipPitchedPtr(a, bytes, bytes, 1);
    p.dstPtr = make_hipPitchedPtr(b, bytes, bytes, 1);
    p.extent = make_hipExtent(bytes, 1, 1);
    p.kind = hipMemcpyDeviceToDevice;
    OK(hipGraphAddNode(&copy, graph, &kernel, 1, &c));
    f.memset.value = 23;
    OK(hipGraphNodeSetParams(fill, &f));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (unsigned pass = 0; pass < 2; ++pass) {
        if (pass) {
            amount = 47;
            OK(hipGraphExecNodeSetParams(exec, kernel, &k));
            amount = 99;
        }
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        OK(hipMemcpy(result, b, bytes, hipMemcpyDeviceToHost));
        for (unsigned i = 0; i < n; ++i) CHECK(result[i] == 23 + (pass ? 47 : 3) + i);
    }
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipGraphNodeSetParams(kernel, &f) == hipErrorInvalidValue);
    c.memcpy.reserved[1] = 1;
    CHECK(hipGraphExecNodeSetParams(exec, copy, &c) == hipErrorInvalidValue);
    f.reserved0[2] = 1;
    CHECK(hipGraphNodeSetParams(fill, &f) == hipErrorInvalidValue);
    CHECK(hipGraphAddNode(&copy, graph, nullptr, 0, nullptr) == hipErrorInvalidValue);
#endif
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipStreamDestroy(stream));
    OK(hipFree(a));
    OK(hipFree(b));
    std::puts("Generic graph descriptors filled, dispatched, copied and updated kernel arguments");
}
