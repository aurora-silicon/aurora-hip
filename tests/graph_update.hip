// Change arguments and allocations while retaining the executable. An
// incompatible replacement must leave the last successful update intact.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void add_delta(int* data, int delta) {
    data[threadIdx.x] += delta;
}

int main() {
    constexpr int n = 48;
    constexpr size_t bytes = n * sizeof(int);
    int *a, *b;
    OK(hipMalloc(&a, bytes));
    OK(hipMalloc(&b, bytes));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    hipGraph_t graphs[4]{};
    for (int i = 0; i < 4; ++i) {
        int* dst = i == 0 ? a : b;
        OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        OK(hipMemsetAsync(dst, 0, bytes, stream));
        if (i == 3) {
            OK(hipMemsetAsync(dst, 1, bytes, stream));
        } else if (i != 2) {
            add_delta<<<1, n, 0, stream>>>(dst, i ? 37 : 13);
            OK(hipGetLastError());
        }
        OK(hipStreamEndCapture(stream, graphs + i));
    }
    hipGraphExec_t exec{};
    OK(hipGraphInstantiateWithFlags(&exec, graphs[0], 0));
    OK(hipGraphLaunch(exec, stream));
    hipGraphNode_t error{};
    hipGraphExecUpdateResult result{};
    OK(hipGraphExecUpdate(exec, graphs[1], &error, &result));
    CHECK(result == hipGraphExecUpdateSuccess);
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    int out[n];
    OK(hipMemcpy(out, a, bytes, hipMemcpyDeviceToHost));
    for (int x : out) CHECK(x == 13);
    OK(hipMemcpy(out, b, bytes, hipMemcpyDeviceToHost));
    for (int x : out) CHECK(x == 37);
    CHECK(hipGraphExecUpdate(exec, graphs[2], &error, &result) == hipErrorGraphExecUpdateFailure);
    CHECK(result == hipGraphExecUpdateErrorTopologyChanged);
    CHECK(hipGraphExecUpdate(exec, graphs[3], &error, &result) == hipErrorGraphExecUpdateFailure);
    CHECK(result == hipGraphExecUpdateErrorNodeTypeChanged);
#ifndef __HIP_PLATFORM_AMD__
    hipGraphNodeType kind{};
    OK(hipGraphNodeGetType(error, &kind));
    CHECK(kind == hipGraphNodeTypeMemset);
#endif
    for (auto graph : graphs) OK(hipGraphDestroy(graph));
    OK(hipFree(a));
    OK(hipMemset(b, 0, bytes));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(out, b, bytes, hipMemcpyDeviceToHost));
    for (int x : out) CHECK(x == 37);
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(b));
    std::puts("Graph update, changed allocation and failed replacement rollback passed");
}
