// Exercise the driver-style argument array with an interleaved scalar,
// interior pointers and an explicit graph node that snapshots the values.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

extern "C" __global__ void __launch_bounds__(64) scale_bias(
    const float* x, float scale, float* y, int bias, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * scale + float(bias);
}

int main() {
    unsigned count = 131;
    size_t bytes = (count + 4) * sizeof(float);
    float *x, *y;
    OK(hipMalloc(&x, bytes));
    OK(hipMalloc(&y, bytes));
    std::vector<float> h(count + 4);
    for (unsigned i = 0; i < h.size(); ++i) h[i] = float(i) * .25f;
    OK(hipMemcpy(x, h.data(), bytes, hipMemcpyHostToDevice));
    OK(hipMemset(y, 0, bytes));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    float scale = -2.f;
    int bias = 7;
    float *in = x+1, *out = y+2;
    void* args[] = {&in, &scale, &out, &bias, &count};
    void* fn = reinterpret_cast<void*>(scale_bias);
    OK(hipLaunchKernel(fn, dim3(3), dim3(64), args, 0, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(h.data(), y, bytes, hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < count; ++i) CHECK(h[i+2] == 7.f - .5f * float(i+1));
    hipGraph_t graph{};
    hipGraphNode_t kernel{};
    hipGraphExec_t exec{};
    OK(hipGraphCreate(&graph, 0));
    hipKernelNodeParams p{};
    p.func = fn;
    p.blockDim = dim3(64);
    p.gridDim = dim3(3);
    p.kernelParams = args;
    scale = 3.f;
    bias = -5;
    OK(hipGraphAddKernelNode(&kernel, graph, nullptr, 0, &p));
    scale = 0;
    bias = 11;
    in = y;
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    OK(hipGraphDestroy(graph));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(h.data(), y, bytes, hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < count; ++i) CHECK(h[i+2] == .75f * float(i+1) - 5.f);
    CHECK(h.front() == 0 && h.back() == 0);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipLaunchKernel(fn, 1, 65, args) == hipErrorInvalidConfiguration);
    CHECK(hipLaunchKernel(h.data(), 1, 1, args) == hipErrorInvalidDeviceFunction);
    args[1] = nullptr;
    CHECK(hipLaunchKernel(fn, 1, 1, args) == hipErrorInvalidValue);
#endif
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(x));
    OK(hipFree(y));
    std::puts("Kernel address launch and direct graph argument snapshot passed");
}
