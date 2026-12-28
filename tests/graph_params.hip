// Exercise independent graph and executable edits, including a complete
// switch of the scratch allocation between launches.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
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
    hipKernelNodeParams query{};
    hipMemsetParams fillQuery{};
    hipMemcpy3DParms copyQuery{};
    OK(hipGraphKernelNodeGetParams(kernel, &query));
    OK(hipGraphMemsetNodeGetParams(fill, &fillQuery));
    OK(hipGraphMemcpyNodeGetParams(copy, &copyQuery));
    CHECK(query.blockDim.x == 32 && query.gridDim.x == 8);
    CHECK(fillQuery.dst == other && fillQuery.value == 23);
    CHECK(copyQuery.dstPtr.ptr == out && copyQuery.srcPtr.ptr == other);
    CHECK(copyQuery.extent.width == bytes);
    CHECK(query.kernelParams != nullptr);
    unsigned readDelta{};
    unsigned* readPtr{};
    std::memcpy(&readDelta, query.kernelParams[1], sizeof(readDelta));
    std::memcpy(&readPtr, query.kernelParams[0], sizeof(readPtr));
    CHECK(readDelta == 7 && readPtr == other);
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
    (void)hipGetLastError();
#endif
    OK(hipFree(scratch));
    OK(hipGraphDestroy(graph));
    CHECK(!verify(first, 52));
    CHECK(!verify(second, 30));
    OK(hipGraphExecDestroy(first));
    OK(hipGraphExecDestroy(second));
    // Query a captured kernel, then change the argument in a replacement
    // child. The executable retains the child after its handle is destroyed.
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    hipGraph_t child{}, parent{}, replacement{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    increment<<<4,64,0,stream>>>(out, 13u, n);
    OK(hipGetLastError());
    OK(hipStreamEndCapture(stream, &child));
    size_t length = 1;
    OK(hipGraphGetNodes(child, &kernel, &length));
    CHECK(length == 1);
    OK(hipGraphKernelNodeGetParams(kernel, &query));
    CHECK(query.blockDim.x == 64 && query.gridDim.x == 4);
    std::memcpy(&readDelta, query.kernelParams[1], sizeof(readDelta));
    CHECK(readDelta == 13);
    OK(hipGraphCreate(&parent, 0));
    hipGraphNode_t nested{};
    OK(hipGraphAddChildGraphNode(&nested, parent, nullptr, 0, child));
    OK(hipGraphInstantiateWithFlags(&first, parent, 0));
    OK(hipGraphClone(&replacement, child));
    hipGraphNode_t cloned{};
    OK(hipGraphNodeFindInClone(&cloned, kernel, replacement));
    ptr = out;
    delta = 57;
    query.kernelParams = args;
    OK(hipGraphKernelNodeSetParams(cloned, &query));
    OK(hipMemset(out, 0, bytes));
    CHECK(!verify(first, 13));
    OK(hipGraphExecChildGraphNodeSetParams(first, nested, replacement));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipGraphExecChildGraphNodeSetParams(first, nested, parent) == hipErrorInvalidValue);
    CHECK(hipGraphMemsetNodeGetParams(cloned, &fillQuery) == hipErrorInvalidValue);
#endif
    OK(hipGraphDestroy(replacement));
    OK(hipGraphDestroy(parent));
    OK(hipGraphDestroy(child));
    CHECK(!verify(first, 70));
    OK(hipGraphExecDestroy(first));
    OK(hipStreamDestroy(stream));
    OK(hipFree(out));
    OK(hipFree(other));
    std::puts("Graph node parameter updates and independent executable snapshots passed");
}
