// Interleave stream capture with graph construction. Two independent fills
// must both precede a single copy, even after appending a second capture.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t n = 1024;
    unsigned char *src{}, *dst{};
    unsigned char result[n];
    OK(hipMalloc(&src, n));
    OK(hipMalloc(&dst, n));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    hipStreamCaptureStatus status{};
    hipGraph_t graph{}, done{};
    const hipGraphNode_t* deps{};
    size_t count = 99;
    unsigned long long id{}, next{};
    OK(hipStreamGetCaptureInfo_v2(stream, &status));
    CHECK(status == hipStreamCaptureStatusNone);
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipStreamGetCaptureInfo_v2(stream, &status, &id, &graph, &deps, &count));
    CHECK(status == hipStreamCaptureStatusActive && graph && count == 0);
    OK(hipMemsetAsync(src, 0x31, n/2, stream));
    OK(hipStreamGetCaptureInfo_v2(stream, &status, &next, &done, &deps, &count));
    CHECK(graph == done && next == id && count == 1 && deps);
    hipGraphNode_t first = deps[0], second{};
    hipMemsetParams fill{};
    fill.dst = src + n/2;
    fill.elementSize = 1;
    fill.width = n/2;
    fill.height = 1;
    fill.value = 0x72;
    OK(hipGraphAddMemsetNode(&second, graph, nullptr, 0, &fill));
    OK(hipStreamUpdateCaptureDependencies(stream, &second, 1, hipStreamAddCaptureDependencies));
    OK(hipStreamGetCaptureInfo_v2(stream, &status, &next, &done, &deps, &count));
    CHECK(count == 2 && ((deps[0] == first && deps[1] == second) ||
                         (deps[1] == first && deps[0] == second)));
    OK(hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, stream));
    OK(hipStreamGetCaptureInfo_v2(stream, &status, &next, &done, &deps, &count));
    CHECK(count == 1);
    hipGraphNode_t copy = deps[0];
    OK(hipStreamEndCapture(stream, &done));
    CHECK(done == graph);
    OK(hipGraphNodeGetDependencies(copy, nullptr, &count));
    CHECK(count == 2);
    OK(hipStreamBeginCaptureToGraph(stream, graph, &copy, nullptr, 1, hipStreamCaptureModeGlobal));
    OK(hipStreamGetCaptureInfo_v2(stream, &status, &next, &done, &deps, &count));
    CHECK(next != id && graph == done && count == 1 && deps[0] == copy);
    OK(hipStreamUpdateCaptureDependencies(stream, &copy, 1, hipStreamSetCaptureDependencies));
    OK(hipMemsetAsync(dst + n/4, 0x1f, n/2, stream));
    OK(hipStreamEndCapture(stream, &done));
    CHECK(done == graph);
    OK(hipGraphGetNodes(graph, nullptr, &count));
    CHECK(count == 4);
    OK(hipGraphGetEdges(graph, nullptr, nullptr, &count));
    CHECK(count == 3);
#ifndef __HIP_PLATFORM_AMD__
    // Clone and instantiate the active prefix, then append a command.
    // Neither snapshot may inherit the later write, even after rollback.
    unsigned char* scratch{};
    OK(hipMalloc(&scratch, n));
    hipGraph_t prefix{};
    hipGraphExec_t saved{};
    OK(hipStreamBeginCaptureToGraph(stream, graph, &copy, nullptr, 1, hipStreamCaptureModeGlobal));
    OK(hipStreamUpdateCaptureDependencies(stream, nullptr, 0, hipStreamSetCaptureDependencies));
    OK(hipMemsetAsync(scratch, 0xe1, n, stream));
    OK(hipGraphClone(&prefix, graph));
    OK(hipGraphInstantiate(&saved, graph));
    OK(hipMemsetAsync(scratch, 0xf2, n, stream));
    OK(hipGraphGetRootNodes(graph, nullptr, &count));
    CHECK(count == 3);
    OK(hipGraphGetNodes(prefix, nullptr, &count));
    CHECK(count == 5);
    OK(hipGraphGetNodes(graph, nullptr, &count));
    CHECK(count == 6);
    CHECK(hipGraphDestroy(graph) == hipErrorStreamCaptureUnsupported);
    CHECK(hipStreamEndCapture(stream, &done) == hipErrorStreamCaptureInvalidated && !done);
    OK(hipGraphGetNodes(graph, nullptr, &count));
    CHECK(count == 4);
    OK(hipGraphLaunch(saved, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(result, dst, n, hipMemcpyDeviceToHost));
    CHECK(result[0] == 0x31 && result[n - 1] == 0x72);
    OK(hipMemcpy(result, scratch, n, hipMemcpyDeviceToHost));
    for (auto value : result) CHECK(value == 0xe1);
    OK(hipGraphExecDestroy(saved));
    OK(hipGraphDestroy(prefix));
    OK(hipFree(scratch));

    // An invalidated extension must restore the previous graph and node IDs.
    OK(hipStreamBeginCaptureToGraph(stream, graph, &copy, nullptr, 1, hipStreamCaptureModeGlobal));
    OK(hipMemsetAsync(dst, 0xee, n, stream));
    CHECK(hipStreamSynchronize(stream) == hipErrorStreamCaptureUnsupported);
    CHECK(hipStreamEndCapture(stream, &done) == hipErrorStreamCaptureInvalidated && !done);
    OK(hipGraphGetNodes(graph, nullptr, &count));
    CHECK(count == 4);
    OK(hipGraphNodeGetDependencies(copy, nullptr, &count));
    CHECK(count == 2);
#endif
    hipGraphExec_t exec{};
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    for (int pass = 0; pass < 3; ++pass) {
        OK(hipMemsetAsync(src, pass, n, stream));
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        OK(hipMemcpy(result, dst, n, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i)
            CHECK(result[i] == (i < n/4 ? 0x31 : i < 3*n/4 ? 0x1f : 0x72));
    }
    OK(hipGraphExecDestroy(exec));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipStreamUpdateCaptureDependencies(stream, nullptr, 0) == hipErrorIllegalState);
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph));
    CHECK(hipStreamUpdateCaptureDependencies(stream, &copy, 1) == hipErrorInvalidValue);
    OK(hipStreamGetCaptureInfo_v2(stream, &status));
    CHECK(status == hipStreamCaptureStatusInvalidated);
    CHECK(hipStreamEndCapture(stream, &done) == hipErrorStreamCaptureInvalidated && !done);
    CHECK(hipGraphGetNodes(graph, nullptr, &count) == hipErrorInvalidValue);
#endif
    OK(hipStreamDestroy(stream));
    OK(hipFree(src));
    OK(hipFree(dst));
    std::puts("Live capture graph, forked fills, joined copy and capture extension passed");
}
