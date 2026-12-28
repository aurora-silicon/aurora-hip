// An embedded graph is a clone owned by the child node. Editing its fill
// must change new parent instances without affecting older snapshots.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    unsigned* data{};
    constexpr size_t n = 256;
    OK(hipMalloc(&data, n * sizeof(unsigned)));
    hipGraph_t leaf{}, branch{}, root{}, view{}, inner{}, again{};
    hipGraphNode_t fill{}, child{}, outer{}, read{};
    hipMemsetParams p{};
    p.dst = data;
    p.elementSize = sizeof(unsigned);
    p.width = n;
    p.height = 1;
    p.value = 17;
    OK(hipGraphCreate(&leaf, 0));
    OK(hipGraphAddMemsetNode(&fill, leaf, nullptr, 0, &p));
    OK(hipGraphCreate(&branch, 0));
    OK(hipGraphAddChildGraphNode(&child, branch, nullptr, 0, leaf));
    OK(hipGraphCreate(&root, 0));
    OK(hipGraphAddChildGraphNode(&outer, root, nullptr, 0, branch));
    OK(hipGraphChildGraphNodeGetGraph(outer, &view));
    CHECK(view && view != branch);
    OK(hipGraphChildGraphNodeGetGraph(outer, &again));
    CHECK(again == view);
    size_t count = 1;
    OK(hipGraphGetNodes(view, &read, &count));
    CHECK(count == 1 && read != child);
    OK(hipGraphChildGraphNodeGetGraph(read, &inner));
    count = 1;
    OK(hipGraphGetNodes(inner, &read, &count));
    CHECK(count == 1 && read != fill);
    OK(hipGraphDestroy(leaf));
    OK(hipGraphDestroy(branch));
    hipGraphExec_t original{}, edited{};
    OK(hipGraphInstantiate(&original, root, nullptr, nullptr, 0));
    hipMemsetParams got{};
    OK(hipGraphMemsetNodeGetParams(read, &got));
    CHECK(got.dst == data && got.value == 17);
    p.value = 42;
    OK(hipGraphMemsetNodeSetParams(read, &p));
    OK(hipGraphInstantiate(&edited, root, nullptr, nullptr, 0));
#ifndef __HIP_PLATFORM_AMD__
    // Append a new allocation to one nested graph. Neither its sibling
    // nor the pre-existing executable can acquire that allocation.
    hipGraph_t sibling{}, siblingLeaf{};
    hipGraphNode_t siblingNode{}, appended{}, anchor{};
    OK(hipGraphAddChildGraphNode(&siblingNode, root, &outer, 1, inner));
    OK(hipGraphChildGraphNodeGetGraph(siblingNode, &sibling));
    CHECK(sibling != inner);
    unsigned* extra{};
    OK(hipMalloc(&extra, n * sizeof(unsigned)));
    p.dst = extra;
    p.value = 65;
    OK(hipGraphAddMemsetNode(&appended, inner, &read, 1, &p));
    OK(hipGraphAddEmptyNode(&anchor, inner, nullptr, 0));
    OK(hipGraphAddDependencies(inner, &anchor, &read, 1));
    OK(hipGraphGetNodes(sibling, nullptr, &count));
    CHECK(count == 1);
    OK(hipGraphGetNodes(inner, nullptr, &count));
    CHECK(count == 3);
    hipGraphExec_t expanded{};
    OK(hipGraphInstantiate(&expanded, root));
    OK(hipGraphLaunch(expanded, stream));
    OK(hipStreamSynchronize(stream));
    unsigned output[n];
    OK(hipMemcpy(output, extra, sizeof(output), hipMemcpyDeviceToHost));
    for (unsigned x : output) CHECK(x == 65);
    OK(hipGraphDestroyNode(appended));
    OK(hipGraphDestroyNode(anchor));
    OK(hipFree(extra));
    CHECK(hipGraphLaunch(expanded, stream) == hipErrorInvalidDevicePointer);
    OK(hipGraphExecDestroy(expanded));
    OK(hipGraphInstantiate(&expanded, root));
    OK(hipGraphLaunch(expanded, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipGraphExecDestroy(expanded));

    // Replacing the child retires only the old embedded view.
    hipGraphNodeParams replacement{};
    replacement.type = hipGraphNodeTypeGraph;
    replacement.graph.graph = inner;
    OK(hipGraphNodeSetParams(siblingNode, &replacement));
    CHECK(hipGraphGetNodes(sibling, nullptr, &count) == hipErrorInvalidValue);
    OK(hipGraphChildGraphNodeGetGraph(siblingNode, &siblingLeaf));
    CHECK(siblingLeaf != sibling && siblingLeaf != inner);
    OK(hipGraphDestroyNode(siblingNode));
    CHECK(hipGraphGetNodes(siblingLeaf, nullptr, &count) == hipErrorInvalidValue);
    CHECK(hipGraphDestroy(inner) == hipErrorInvalidValue);
    CHECK(hipGraphChildGraphNodeGetGraph(read, &again) == hipErrorInvalidValue);
    CHECK(hipGraphChildGraphNodeGetGraph(outer, nullptr) == hipErrorInvalidValue);
    OK(hipGraphDestroyNode(outer));
    CHECK(hipGraphGetNodes(view, nullptr, &count) == hipErrorInvalidValue);
    CHECK(hipGraphGetNodes(inner, nullptr, &count) == hipErrorInvalidValue);
    CHECK(hipGraphMemsetNodeGetParams(read, &got) == hipErrorInvalidValue);
#endif
    OK(hipGraphDestroy(root));
    unsigned host[n];
    for (int i = 0; i < 4; ++i) {
        OK(hipGraphLaunch(i % 2 ? edited : original, stream));
        OK(hipStreamSynchronize(stream));
        OK(hipMemcpy(host, data, sizeof(host), hipMemcpyDeviceToHost));
        for (unsigned x : host) CHECK(x == (i % 2 ? 42u : 17u));
    }
    OK(hipGraphExecDestroy(original));
    OK(hipGraphExecDestroy(edited));
    OK(hipFree(data));
    OK(hipStreamDestroy(stream));
    std::puts("Embedded graph identity, nested edits and independent executable snapshots passed");
}
