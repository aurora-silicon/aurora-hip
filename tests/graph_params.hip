// Exercise independent graph and executable edits, including a complete
// switch of the scratch allocation between launches.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void increment(unsigned* data, unsigned delta, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += delta;
}

int main() {
    unsigned n = 251;
    const size_t bytes = n * sizeof(unsigned);
    unsigned *scratch, *other, *out;
    OK(hipMalloc(&scratch, bytes));
    OK(hipMalloc(&other, bytes));
    OK(hipMalloc(&out, bytes));
    hipGraph_t graph{};
    hipGraphExec_t first{}, second{};
    hipGraphNode_t fill{}, kernel{}, copy{};
    OK(hipGraphCreate(&graph, 0));
    hipMemsetParams m{};
    m.dst = scratch;
    m.elementSize = sizeof(unsigned);
    m.width = n;
    m.height = 1;
    m.value = 17;
    OK(hipGraphAddMemsetNode(&fill, graph, nullptr, 0, &m));
    unsigned delta = 3;
    unsigned* ptr = scratch;
    void* args[] = {&ptr, &delta, &n};
    hipKernelNodeParams k{};
    k.func = reinterpret_cast<void*>(increment);
    k.kernelParams = args;
    k.gridDim = dim3(4);
    k.blockDim = dim3(64);
    OK(hipGraphAddKernelNode(&kernel, graph, &fill, 1, &k));
    OK(hipGraphAddMemcpyNode1D(&copy, graph, &kernel, 1, out, scratch, bytes, hipMemcpyDeviceToDevice));
    OK(hipGraphInstantiateWithFlags(&first, graph, 0));

    ptr = other;
    m.dst = other;
    m.value = 23;
    delta = 7;
    k.gridDim = dim3(8);
    k.blockDim = dim3(32);
    OK(hipGraphMemsetNodeSetParams(fill, &m));
    OK(hipGraphKernelNodeSetParams(kernel, &k));
    OK(hipGraphMemcpyNodeSetParams1D(copy, out, other, bytes, hipMemcpyDeviceToDevice));
    OK(hipGraphInstantiateWithFlags(&second, graph, 0));
    std::vector<unsigned> host(n);
    auto verify = [&](hipGraphExec_t exec, unsigned expected) {
        OK(hipGraphLaunch(exec, nullptr));
        OK(hipDeviceSynchronize());
        OK(hipMemcpy(host.data(), out, bytes, hipMemcpyDeviceToHost));
        for (auto x : host) CHECK(x == expected);
        return 0;
    };
    CHECK(!verify(first, 20));
    CHECK(!verify(second, 30));
    m.value = 41;
    delta = 11;
    OK(hipGraphExecMemsetNodeSetParams(first, fill, &m));
    OK(hipGraphExecKernelNodeSetParams(first, kernel, &k));
    OK(hipGraphExecMemcpyNodeSetParams1D(first, copy, out, other, bytes, hipMemcpyDeviceToDevice));
    m.value = 0;
    delta = 0;
    ptr = nullptr;
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipGraphExecKernelNodeSetParams(first, kernel, &k) == hipErrorInvalidDevicePointer);
    CHECK(hipGraphExecMemsetNodeSetParams(first, kernel, &m) == hipErrorInvalidValue);
    CHECK(hipGraphExecMemcpyNodeSetParams1D(first, copy, out, other, bytes + 4,
                                           hipMemcpyDeviceToDevice) == hipErrorInvalidValue);
    CHECK(hipGraphExecKernelNodeSetParams(nullptr, kernel, &k) == hipErrorInvalidValue);
    CHECK(hipGraphKernelNodeSetParams(kernel, nullptr) == hipErrorInvalidValue);
#endif
    OK(hipFree(scratch));
    OK(hipGraphDestroy(graph));
    CHECK(!verify(first, 52));
    CHECK(!verify(second, 30));
    OK(hipGraphExecDestroy(first));
    OK(hipGraphExecDestroy(second));
    OK(hipFree(out));
    OK(hipFree(other));
    std::puts("Graph node parameter updates and independent executable snapshots passed");
}
