// Discover and clone a captured pipeline using the public HIP graph API.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void increment(int data[]) {
    data[threadIdx.x] += 3;
}

int main() {
    int *x, *y;
    constexpr int n = 32;
    constexpr size_t bytes = n * sizeof(int);
    OK(hipMalloc(&x, bytes));
    OK(hipMalloc(&y, bytes));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    hipGraph_t g{}, clone{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    hipStreamCaptureStatus status{};
    unsigned long long id{}, again{};
    OK(hipStreamGetCaptureInfo(stream, &status, &id));
    CHECK(status == hipStreamCaptureStatusActive);
    OK(hipMemsetAsync(x, 0, bytes, stream));
    increment<<<1, n, 0, stream>>>(x);
    OK(hipGetLastError());
    OK(hipMemcpyAsync(y, x, bytes, hipMemcpyDeviceToDevice, stream));
    OK(hipStreamGetCaptureInfo(stream, &status, &again));
    CHECK(status == hipStreamCaptureStatusActive && id == again);
    OK(hipStreamEndCapture(stream, &g));
    OK(hipStreamGetCaptureInfo(stream, &status, &again));
    CHECK(status == hipStreamCaptureStatusNone);
    size_t count = 0;
    OK(hipGraphGetNodes(g, nullptr, &count));
    CHECK(count == 3);
    hipGraphNode_t nodes[3]{};
    OK(hipGraphGetNodes(g, nodes, &count));
    hipGraphNode_t byType[3]{};
    for (auto node : nodes) {
        hipGraphNodeType type{};
        OK(hipGraphNodeGetType(node, &type));
        CHECK(unsigned(type) < 3 && !byType[type]);
        byType[type] = node;
    }
    auto kernel = byType[hipGraphNodeTypeKernel];
    auto fill = byType[hipGraphNodeTypeMemset];
    auto copy = byType[hipGraphNodeTypeMemcpy];
    hipMemsetParams m{};
    hipMemcpy3DParms c{};
    OK(hipGraphMemsetNodeGetParams(fill, &m));
    OK(hipGraphMemcpyNodeGetParams(copy, &c));
    CHECK(m.dst == x && m.width * m.elementSize == bytes && m.value == 0);
    CHECK(c.srcPtr.ptr == x && c.dstPtr.ptr == y && c.extent.width == bytes);
    hipGraphNode_t root{};
    count = 1;
    OK(hipGraphGetRootNodes(g, &root, &count));
    CHECK(count == 1 && root == fill);
    hipGraphNode_t from[2]{}, to[2]{};
    OK(hipGraphGetEdges(g, nullptr, nullptr, &count));
    CHECK(count == 2);
    OK(hipGraphGetEdges(g, from, to, &count));
    int first = from[0] == fill ? 0 : 1;
    CHECK(from[first] == fill && to[first] == kernel);
    CHECK(from[1-first] == kernel && to[1-first] == copy);
    count = 1;
    hipGraphNode_t edge{};
    OK(hipGraphNodeGetDependencies(kernel, &edge, &count));
    CHECK(count == 1 && edge == fill);
    OK(hipGraphNodeGetDependentNodes(kernel, &edge, &count));
    CHECK(count == 1 && edge == copy);
    OK(hipGraphClone(&clone, g));
    hipGraphNode_t other{};
    OK(hipGraphNodeFindInClone(&other, kernel, clone));
    CHECK(other && other != kernel);
    hipGraphExec_t normal{}, alternate{}, cloned{};
    OK(hipGraphInstantiateWithFlags(&normal, g, 0));
    OK(hipGraphInstantiateWithFlags(&alternate, g, 0));
    OK(hipGraphInstantiateWithFlags(&cloned, clone, 0));
    OK(hipGraphNodeSetEnabled(alternate, kernel, 0));
    OK(hipGraphNodeSetEnabled(cloned, other, 0));
    unsigned enabled = 2;
    OK(hipGraphNodeGetEnabled(alternate, kernel, &enabled));
    CHECK(enabled == 0);
    OK(hipGraphNodeGetEnabled(normal, kernel, &enabled));
    CHECK(enabled == 1);
    auto run = [&](hipGraphExec_t exec, int expected) {
        int host[n];
        if (hipGraphLaunch(exec, stream) || hipStreamSynchronize(stream) ||
            hipMemcpy(host, y, bytes, hipMemcpyDeviceToHost)) return false;
        for (int v : host) if (v != expected) return false;
        return true;
    };
    CHECK(run(normal, 3));
    CHECK(run(alternate, 0));
    CHECK(run(cloned, 0));
    OK(hipGraphNodeSetEnabled(alternate, kernel, 1));
    CHECK(run(alternate, 3));
    OK(hipGraphNodeSetEnabled(alternate, fill, 0));
    CHECK(run(alternate, 6));
    OK(hipGraphNodeSetEnabled(alternate, copy, 0));
    CHECK(run(alternate, 6));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipGraphNodeSetEnabled(normal, other, 1) == hipErrorInvalidValue);
    hipGraphNode_t extra[5] = {fill, fill, fill, fill, fill};
    count = 5;
    OK(hipGraphGetNodes(g, extra, &count));
    CHECK(count == 3 && !extra[3] && !extra[4]);
    count = 1;
    OK(hipGraphGetEdges(g, from, to, &count));
    CHECK(count == 1 && from[0] == fill && to[0] == kernel);
    count = 1;
    OK(hipGraphNodeGetDependencies(fill, &edge, &count));
    CHECK(count == 0 && !edge);
#endif
    OK(hipGraphDestroy(g));
#ifndef __HIP_PLATFORM_AMD__
    hipGraphNodeType type{};
    CHECK(hipGraphNodeGetType(kernel, &type) == hipErrorInvalidValue);
    CHECK(hipGraphNodeGetEnabled(normal, kernel, &enabled) == hipErrorInvalidValue);
#endif
    CHECK(run(normal, 3));
    OK(hipGraphNodeSetEnabled(cloned, other, 1));
    OK(hipGraphDestroy(clone));
    CHECK(run(cloned, 3));
    OK(hipGraphExecDestroy(normal));
    OK(hipGraphExecDestroy(alternate));
    OK(hipGraphExecDestroy(cloned));
    OK(hipStreamDestroy(stream));
    OK(hipFree(x));
    OK(hipFree(y));
    std::puts("Graph topology, clones and per-executable node controls passed");
}
