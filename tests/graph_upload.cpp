// Upload prepares a graph without submitting its commands. Test on a
// non-default stream and launch after destroying the source graph.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) do { auto rc = (x); if (rc) { std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, hipGetErrorName(rc)); return 1; } } while (false)

int main() {
    hipGraph_t graph{};
    hipGraphNode_t node{};
    hipGraphExec_t exec{};
    hipStream_t stream{};
    unsigned* data;
    OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    OK(hipMallocManaged(&data, 64 * sizeof(unsigned)));
    for (int i = 0; i < 64; ++i) data[i] = 0;
    OK(hipGraphCreate(&graph, 0));
    hipMemsetParams fill{};
    fill.width = 64;
    fill.height = 1;
    fill.elementSize = sizeof(unsigned);
    fill.dst = data;
    fill.value = 37;
    OK(hipGraphAddMemsetNode(&node, graph, nullptr, 0, &fill));
    hipGraphInstantiateParams p{};
    p.uploadStream = stream;
    p.flags = hipGraphInstantiateFlagUpload;
    p.result_out = hipGraphInstantiateError;
    OK(hipGraphInstantiateWithParams(&exec, graph, &p));
    CHECK(p.result_out == hipGraphInstantiateSuccess && !p.errNode_out);
    unsigned long long flags = 99;
    OK(hipGraphExecGetFlags(exec, &flags));
    CHECK(flags == hipGraphInstantiateFlagUpload);
    OK(hipGraphUpload(exec, stream));
    OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 64; ++i) CHECK(data[i] == 0);
#ifndef __HIP_PLATFORM_AMD__
    hipGraphExec_t bad{};
    p.flags = hipGraphInstantiateFlagDeviceLaunch;
    CHECK(hipGraphInstantiateWithParams(&bad, graph, &p) == hipErrorNotSupported);
    CHECK(p.result_out == hipGraphInstantiateError && !bad);
    CHECK(hipGraphExecGetFlags(exec, nullptr) == hipErrorInvalidValue);
    OK(hipGraphInstantiateWithFlags(&bad, graph, 0));
    OK(hipGraphExecGetFlags(bad, &flags));
    CHECK(flags == 0);
    OK(hipGraphExecDestroy(bad));
#endif
    OK(hipGraphDestroy(graph));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    for (int i = 0; i < 64; ++i) CHECK(data[i] == 37);
    OK(hipFree(data));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipGraphUpload(exec, stream) == hipErrorInvalidDevicePointer);
    CHECK(hipGraphLaunch(exec, stream) == hipErrorInvalidDevicePointer);
#endif
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    std::puts("Graph upload, instantiation result and executable flags passed");
}
