// A host operation bridges two kernels through coherent mapped storage.
// Keep user data alive independently of the source graph and executable.
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void advance(unsigned* data, unsigned step) {
    unsigned i = threadIdx.x;
    data[i] += step;
}

struct Edit {
    unsigned* data;
    unsigned expected, value;
    std::atomic<int> calls{0};
};
struct Completion {
    hipStream_t expected;
    std::atomic<int> calls{0};
};
static void notify(hipStream_t stream, hipError_t status, void* ptr) {
    auto& completion = *static_cast<Completion*>(ptr);
    if (status != hipSuccess || stream != completion.expected) completion.calls = -1000;
    ++completion.calls;
}

static void rewrite(void* ptr) {
    auto& edit = *static_cast<Edit*>(ptr);
    for (unsigned i = 0; i < 64; ++i) {
        if (edit.data[i] != edit.expected + i) edit.calls = -1000;
        edit.data[i] = edit.value + i;
    }
    ++edit.calls;
}

#ifndef __HIP_PLATFORM_AMD__
static void hold(void* ptr) {
    auto& gate = *static_cast<std::atomic<int>*>(ptr);
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    gate.store(1);
    while (gate.load() == 1 && std::chrono::steady_clock::now() < end)
        std::this_thread::yield();
    if (gate.load() == 1) gate.store(-1);
}
#endif

int main() {
    hipStream_t stream{};
    OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    unsigned* data{};
    OK(hipMallocManaged(&data, 64 * sizeof(unsigned)));
    for (unsigned i = 0; i < 64; ++i) data[i] = i;

#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipLaunchHostFunc(stream, nullptr, nullptr) == hipErrorInvalidValue);
    CHECK(hipStreamAddCallback(stream, notify, nullptr, 1) == hipErrorInvalidValue);
    hipError_t recursive = hipSuccess;
    OK(hipLaunchHostFunc(stream, [](void* ptr) {
        *static_cast<hipError_t*>(ptr) = hipDeviceSynchronize();
    }, &recursive));
    OK(hipStreamSynchronize(stream));
    CHECK(recursive == hipErrorNotPermitted);
    std::atomic<int> gate{0};
    OK(hipLaunchHostFunc(stream, hold, &gate));
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!gate.load() && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    CHECK(gate.load() == 1);
    hipEvent_t event{};
    OK(hipEventCreateWithFlags(&event, hipEventDisableTiming));
    OK(hipEventRecord(event, stream));
    advance<<<1, 64, 0, stream>>>(data, 0);
    CHECK(hipStreamQuery(stream) == hipErrorNotReady);
    CHECK(hipEventQuery(event) == hipErrorNotReady);
    CHECK(gate.exchange(2) == 1);
    OK(hipEventSynchronize(event));
    OK(hipEventDestroy(event));
#endif

    Completion completion{stream};
    OK(hipStreamAddCallback(stream, notify, &completion, 0));
    Edit direct{data, 7, 20}, captured{data, 25, 100};
    advance<<<1, 64, 0, stream>>>(data, 7);
    OK(hipLaunchHostFunc(stream, rewrite, &direct));
    advance<<<1, 64, 0, stream>>>(data, 3);
    OK(hipStreamSynchronize(stream));
    CHECK(direct.calls == 1 && completion.calls == 1);
    for (unsigned i = 0; i < 64; ++i) CHECK(data[i] == 23 + i);

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    advance<<<1, 64, 0, stream>>>(data, 2);
    OK(hipLaunchHostFunc(stream, rewrite, &captured));
    advance<<<1, 64, 0, stream>>>(data, 5);
    OK(hipStreamEndCapture(stream, &graph));
    CHECK(!captured.calls);
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipGraphExecDestroy(exec));
    CHECK(captured.calls == 1);
    for (unsigned i = 0; i < 64; ++i) CHECK(data[i] == 105 + i);

    Edit first{data, 105, 200}, second{data, 200, 300}, third{data, 300, 400};
    hipHostNodeParams p{rewrite, &first}, copy{};
    hipGraphNode_t node{};
    OK(hipGraphCreate(&graph, 0));
    OK(hipGraphAddHostNode(&node, graph, nullptr, 0, &p));
    OK(hipGraphHostNodeGetParams(node, &copy));
    CHECK(copy.fn == rewrite && copy.userData == &first);
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    p.userData = &third;
    OK(hipGraphHostNodeSetParams(node, &p));
    OK(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
    // The native runtime can read the updated userData from an earlier
    // launch that is still pending. Keep the in-flight edit test on Aurora.
    OK(hipStreamSynchronize(stream));
#endif
    p.userData = &second;
    OK(hipGraphExecHostNodeSetParams(exec, node, &p));
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamSynchronize(stream));
    CHECK(first.calls == 1 && second.calls == 1 && third.calls == 1);
    for (unsigned i = 0; i < 64; ++i) CHECK(data[i] == 400 + i);
#ifndef __HIP_PLATFORM_AMD__
    hipGraphNodeParams generic{};
    generic.type = hipGraphNodeTypeHost;
    OK(hipGraphCreate(&graph, 0));
    CHECK(hipGraphAddNode(&node, graph, nullptr, 0, &generic) == hipErrorInvalidValue);
    Edit replay{data, 400, 399};
    generic.host = {rewrite, &replay};
    OK(hipGraphAddNode(&node, graph, nullptr, 0, &generic));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (unsigned i = 0; i < 96; ++i) {
        OK(hipGraphLaunch(exec, stream));
        advance<<<1, 64, 0, stream>>>(data, 1);
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipStreamSynchronize(stream));
    CHECK(replay.calls == 96);
    for (unsigned i = 0; i < 64; ++i) CHECK(data[i] == 400 + i);
#endif
    OK(hipFree(data));
    OK(hipStreamDestroy(stream));
    std::puts("Host callback ordering, capture, node edits and replay passed");
}
