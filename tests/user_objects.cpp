// A final host release and destruction of the source graph must not
// reclaim a resource still retained through a clone or an executable.
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

struct Probe {
    std::atomic<unsigned> calls{0};
    bool finished() const {
        auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!calls.load() && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return calls.load() == 1;
    }
};
static void notify(void* ptr) { ++static_cast<Probe*>(ptr)->calls; }

int main() {
    Probe direct, shared;
    hipUserObject_t token{}, payload{};
    OK(hipUserObjectCreate(&token, &direct, notify, 2, hipUserObjectNoDestructorSync));
    OK(hipUserObjectRetain(token, 3));
    OK(hipUserObjectRelease(token, 4));
    CHECK(!direct.calls);
    OK(hipUserObjectRelease(token));
    CHECK(direct.finished());

    hipGraph_t graph{}, clone{};
    hipGraphNode_t node{};
    hipGraphExec_t exec{};
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(hipGraphCreate(&graph, 0));
    OK(hipGraphAddEmptyNode(&node, graph, nullptr, 0));
    OK(hipUserObjectCreate(&payload, &shared, notify, 1, hipUserObjectNoDestructorSync));
    OK(hipGraphRetainUserObject(graph, payload, 2));
    OK(hipGraphReleaseUserObject(graph, payload));
    OK(hipUserObjectRelease(payload));
    CHECK(!shared.calls);
    OK(hipGraphClone(&clone, graph));
    OK(hipGraphInstantiate(&exec, clone, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    CHECK(!shared.calls);
    OK(hipGraphDestroy(clone));
    CHECK(!shared.calls);
    OK(hipGraphLaunch(exec, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipGraphExecDestroy(exec));
    CHECK(shared.finished());
#ifndef __HIP_PLATFORM_AMD__
    // Check Aurora's over-release handling and completion without a host fence.
    struct Watch {
        unsigned* data{};
        Probe done;
        bool valid = false;
    } watch;
    constexpr size_t words = 65536;
    OK(hipMallocManaged(&watch.data, words * sizeof(unsigned)));
    for (size_t i = 0; i < words; ++i) watch.data[i] = 0;
    auto verify = [](void* ptr) {
        auto& w = *static_cast<Watch*>(ptr);
        w.valid = true;
        for (size_t i = 0; i < words; ++i)
            if (w.data[i] != 0x12345678u) w.valid = false;
        ++w.done.calls;
    };
    OK(hipUserObjectCreate(&token, &watch, verify, 2, hipUserObjectNoDestructorSync));
    OK(hipGraphCreate(&graph, 0));
    OK(hipGraphAddEmptyNode(&node, graph, nullptr, 0));
    CHECK(hipGraphRetainUserObject(graph, token, 3, hipGraphUserObjectMove) == hipErrorInvalidValue);
    OK(hipGraphRetainUserObject(graph, token, 2, hipGraphUserObjectMove));
    CHECK(hipUserObjectRelease(token) == hipErrorInvalidValue);
    CHECK(hipGraphReleaseUserObject(graph, token, 3) == hipErrorInvalidValue);
    OK(hipGraphReleaseUserObject(graph, token));
    hipGraph_t parent{};
    hipGraphNode_t child{};
    OK(hipGraphCreate(&parent, 0));
    OK(hipGraphAddChildGraphNode(&child, parent, nullptr, 0, graph));
    hipMemsetParams fill{watch.data, 4, 1, 0, 0x12345678u, words};
    OK(hipGraphAddMemsetNode(&node, parent, &child, 1, &fill));
    OK(hipGraphInstantiate(&exec, parent, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    OK(hipGraphDestroy(parent));
    CHECK(!watch.done.calls);
    OK(hipGraphLaunch(exec, stream));
    OK(hipGraphExecDestroy(exec));
    CHECK(watch.done.finished() && watch.valid);
    CHECK(hipUserObjectRetain(token) == hipErrorInvalidValue);
    OK(hipFree(watch.data));

    // A failed update keeps the original owner. A successful update
    // releases it, even if the executable itself is still live.
    Probe old, replacement;
    OK(hipGraphCreate(&graph, 0));
    OK(hipGraphAddEmptyNode(&node, graph, nullptr, 0));
    OK(hipUserObjectCreate(&token, &old, notify, 1, hipUserObjectNoDestructorSync));
    OK(hipGraphRetainUserObject(graph, token, 1, hipGraphUserObjectMove));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    OK(hipGraphCreate(&graph, 0));
    OK(hipUserObjectCreate(&payload, &replacement, notify, 1, hipUserObjectNoDestructorSync));
    OK(hipGraphRetainUserObject(graph, payload, 1, hipGraphUserObjectMove));
    hipGraphExecUpdateResult result{};
    hipGraphNode_t error{};
    CHECK(hipGraphExecUpdate(exec, graph, &error, &result) == hipErrorGraphExecUpdateFailure);
    CHECK(result == hipGraphExecUpdateErrorTopologyChanged && !old.calls);
    OK(hipGraphAddEmptyNode(&node, graph, nullptr, 0));
    OK(hipGraphExecUpdate(exec, graph, &error, &result));
    OK(hipGraphDestroy(graph));
    CHECK(old.finished() && !replacement.calls);
    OK(hipGraphExecDestroy(exec));
    CHECK(replacement.finished());

    // Borrow references from one live graph on several host threads.
    // Each clone gets an independent count and relinquishes it in full.
    Probe contested;
    OK(hipGraphCreate(&graph, 0));
    OK(hipUserObjectCreate(&token, &contested, notify, 1, hipUserObjectNoDestructorSync));
    OK(hipGraphRetainUserObject(graph, token, 1, hipGraphUserObjectMove));
    std::thread threads[8];
    std::atomic<int> failures{0};
    for (auto& thread : threads) thread = std::thread([&] {
        for (int i = 0; i < 128; ++i) {
            hipGraph_t copy{};
            if (hipUserObjectRetain(token, 2) || hipGraphClone(&copy, graph) ||
                hipGraphRetainUserObject(copy, token, 1, hipGraphUserObjectMove) ||
                hipUserObjectRelease(token) || hipGraphReleaseUserObject(copy, token, 2) ||
                hipGraphDestroy(copy) || contested.calls) {
                ++failures;
                break;
            }
        }
    });
    for (auto& thread : threads) thread.join();
    CHECK(!failures && !contested.calls);
    OK(hipGraphDestroy(graph));
    CHECK(contested.finished());
#endif
    OK(hipStreamDestroy(stream));
    CHECK(direct.calls == 1 && shared.calls == 1);
    std::puts("HIP user objects retained across host counts, graph clone and executable");
}
