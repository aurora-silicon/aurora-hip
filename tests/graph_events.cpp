// Graph replay must update event markers on its launch stream. Host and
// stream waits then observe the writes immediately before the record.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) do { auto rc = (x); if (rc) { std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #x, hipGetErrorName(rc)); return 1; } } while (false)

int main() {
    constexpr size_t count = 512, bytes = count * sizeof(unsigned);
    unsigned *src, *dst;
    OK(hipMallocManaged(&src, bytes));
    OK(hipMallocManaged(&dst, bytes));
    hipStream_t produce{}, consume{};
    OK(hipStreamCreateWithFlags(&produce, hipStreamNonBlocking));
    OK(hipStreamCreateWithFlags(&consume, hipStreamNonBlocking));
    hipEvent_t start{}, done{}, next{}, other{};
    OK(hipEventCreate(&start));
    OK(hipEventCreate(&done));
    OK(hipEventCreateWithFlags(&next, hipEventDisableTiming));
    OK(hipEventCreateWithFlags(&other, hipEventDisableTiming));
    hipGraph_t g{};
    hipGraphExec_t exec{};
    hipGraphNode_t wait{}, copy{}, record{};
    OK(hipGraphCreate(&g, 0));
    OK(hipGraphAddEventWaitNode(&wait, g, nullptr, 0, start));
    OK(hipGraphAddMemcpyNode1D(&copy, g, &wait, 1, dst, src, bytes, hipMemcpyDeviceToDevice));
    OK(hipGraphAddEventRecordNode(&record, g, &copy, 1, done));
    OK(hipGraphInstantiateWithFlags(&exec, g, 0));
    hipEvent_t read{};
    OK(hipGraphEventWaitNodeGetEvent(wait, &read));
    CHECK(read == start);
    OK(hipGraphEventRecordNodeGetEvent(record, &read));
    CHECK(read == done);
    OK(hipGraphEventWaitNodeSetEvent(wait, next));
    OK(hipGraphEventRecordNodeSetEvent(record, other));
    for (unsigned pass = 1; pass <= 3; ++pass) {
        if (pass == 2) {
            OK(hipGraphExecEventWaitNodeSetEvent(exec, wait, next));
            OK(hipGraphExecEventRecordNodeSetEvent(exec, record, other));
        }
        OK(hipMemsetAsync(src, pass, bytes, produce));
        OK(hipEventRecord(pass == 1 ? start : next, produce));
        OK(hipGraphLaunch(exec, consume));
        OK(hipEventSynchronize(pass == 1 ? done : other));
        for (size_t i = 0; i < count; ++i) CHECK(dst[i] == pass * 0x01010101u);
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(g));

    OK(hipStreamBeginCapture(consume, hipStreamCaptureModeGlobal));
    OK(hipStreamWaitEvent(consume, start, hipEventWaitExternal));
    OK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, consume));
    OK(hipEventRecordWithFlags(done, consume, hipEventRecordExternal));
    OK(hipStreamEndCapture(consume, &g));
    size_t n = 3;
    hipGraphNode_t nodes[3]{};
    OK(hipGraphGetNodes(g, nodes, &n));
    CHECK(n == 3);
    unsigned mask = 0;
    for (auto node : nodes) {
        hipGraphNodeType type{};
        OK(hipGraphNodeGetType(node, &type));
        if (type == hipGraphNodeTypeEventRecord) mask |= 1;
        if (type == hipGraphNodeTypeWaitEvent) mask |= 2;
        if (type == hipGraphNodeTypeMemcpy) mask |= 4;
    }
    CHECK(mask == 7);
    OK(hipGraphInstantiateWithFlags(&exec, g, 0));
    OK(hipGraphDestroy(g));
    OK(hipMemsetAsync(src, 42, bytes, produce));
    OK(hipEventRecord(start, produce));
    OK(hipGraphLaunch(exec, consume));
    OK(hipStreamWaitEvent(produce, done, 0));
    OK(hipStreamSynchronize(produce));
    for (size_t i = 0; i < count; ++i) CHECK(dst[i] == 0x2a2a2a2au);
    OK(hipGraphExecDestroy(exec));
#ifndef __HIP_PLATFORM_AMD__
    // A missing nested event must fail preflight before an earlier fill.
    hipGraph_t nested{};
    OK(hipGraphCreate(&nested, 0));
    OK(hipGraphAddEventRecordNode(&record, nested, nullptr, 0, other));
    CHECK(hipGraphEventWaitNodeGetEvent(record, &read) == hipErrorInvalidValue);
    OK(hipGraphCreate(&g, 0));
    hipMemsetParams fill{};
    fill.dst = dst;
    fill.width = bytes;
    fill.height = 1;
    fill.elementSize = 1;
    OK(hipGraphAddMemsetNode(&copy, g, nullptr, 0, &fill));
    OK(hipGraphAddChildGraphNode(&wait, g, &copy, 1, nested));
    OK(hipGraphInstantiateWithFlags(&exec, g, 0));
    OK(hipGraphDestroy(nested));
    OK(hipGraphDestroy(g));
    OK(hipEventDestroy(other));
    CHECK(hipGraphLaunch(exec, consume) == hipErrorInvalidResourceHandle);
    OK(hipStreamSynchronize(consume));
    CHECK(dst[0] == 0x2a2a2a2au);
    OK(hipGraphExecDestroy(exec));
#else
    OK(hipEventDestroy(other));
#endif
    for (auto e : {start, done, next}) OK(hipEventDestroy(e));
    OK(hipStreamDestroy(produce));
    OK(hipStreamDestroy(consume));
    OK(hipFree(src));
    OK(hipFree(dst));
    std::puts("External graph event capture, replacement and stream dependencies passed");
}
