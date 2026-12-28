// Removing a join drops both incident edges. Earlier graph snapshots
// keep their work and surviving node handles still address the same work.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <algorithm>
#include <random>
#include <set>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

// Assign a random topological order independently of node creation order.
// An edge survives exactly while both endpoint handles remain in the graph.
static int shuffled() {
    using Node = hipGraphNode_t;
    using Edges = std::set<std::pair<Node, Node>>;
    std::mt19937 rng(701);
    for (int trial = 0; trial < 12; ++trial) {
        hipGraph_t g{};
        OK(hipGraphCreate(&g, 0));
        std::vector<Node> nodes(23);
        for (auto& node : nodes) OK(hipGraphAddEmptyNode(&node, g, nullptr, 0));
        std::shuffle(nodes.begin(), nodes.end(), rng);
        Edges edges;
        std::vector<Node> from, to;
        for (size_t i = 0; i < nodes.size(); ++i)
            for (size_t j = i + 1; j < nodes.size(); ++j) {
                if (rng() % 5) continue;
                edges.emplace(nodes[i], nodes[j]);
                from.push_back(nodes[i]);
                to.push_back(nodes[j]);
            }
        OK(hipGraphAddDependencies(g, from.data(), to.data(), from.size()));
        std::shuffle(nodes.begin(), nodes.end(), rng);
        while (!nodes.empty()) {
            auto victim = nodes.back();
            nodes.pop_back();
            OK(hipGraphDestroyNode(victim));
            std::set<Node> roots(nodes.begin(), nodes.end());
            for (auto it = edges.begin(); it != edges.end();) {
                if (it->first == victim || it->second == victim) it = edges.erase(it);
                else {
                    roots.erase(it->second);
                    ++it;
                }
            }
            size_t count = 0;
            OK(hipGraphGetEdges(g, nullptr, nullptr, &count));
            CHECK(count == edges.size());
            if (count) {
                OK(hipGraphGetEdges(g, from.data(), to.data(), &count));
                Edges actual;
                for (size_t i = 0; i < count; ++i) actual.emplace(from[i], to[i]);
                CHECK(actual == edges);
            }
            OK(hipGraphGetRootNodes(g, nullptr, &count));
            CHECK(count == roots.size());
            if (count) {
                std::vector<Node> actual(count);
                OK(hipGraphGetRootNodes(g, actual.data(), &count));
                CHECK(std::set<Node>(actual.begin(), actual.end()) == roots);
            }
        }
        OK(hipGraphDestroy(g));
    }
    return 0;
}

int main() {
    CHECK(!shuffled());
    unsigned *data;
    OK(hipMalloc(&data, 3 * sizeof(unsigned)));
    hipGraph_t graph{}, clone{};
    hipGraphExec_t old{}, edited{};
    hipGraphNode_t first{}, middle{}, last{}, join{}, found{}, cloneLast{};
    hipMemsetParams fill{};
    fill.width = fill.height = 1;
    fill.elementSize = sizeof(unsigned);
    OK(hipGraphCreate(&graph, 0));
    fill.dst = data;
    fill.value = 11;
    OK(hipGraphAddMemsetNode(&first, graph, nullptr, 0, &fill));
    fill.dst = data + 1;
    fill.value = 22;
    OK(hipGraphAddMemsetNode(&middle, graph, &first, 1, &fill));
    OK(hipGraphAddEmptyNode(&join, graph, &middle, 1));
    fill.dst = data + 2;
    fill.value = 33;
    OK(hipGraphAddMemsetNode(&last, graph, &join, 1, &fill));
    OK(hipGraphClone(&clone, graph));
    OK(hipGraphNodeFindInClone(&cloneLast, last, clone));
    OK(hipGraphInstantiateWithFlags(&old, graph, 0));
    OK(hipGraphDestroyNode(middle));
    size_t count{};
    OK(hipGraphGetRootNodes(graph, nullptr, &count));
    CHECK(count == 2);
    OK(hipGraphGetEdges(graph, nullptr, nullptr, &count));
    CHECK(count == 1);
    OK(hipGraphDestroyNode(join));
    OK(hipGraphGetNodes(graph, nullptr, &count));
    CHECK(count == 2);
    OK(hipGraphGetEdges(graph, nullptr, nullptr, &count));
    CHECK(count == 0);
    OK(hipGraphGetNodes(clone, nullptr, &count));
    CHECK(count == 4);
    OK(hipGraphNodeFindInClone(&found, last, clone));
    CHECK(found == cloneLast);
    OK(hipGraphAddDependencies(graph, &last, &first, 1));
    OK(hipGraphInstantiateWithFlags(&edited, graph, 0));
    auto verify = [&](hipGraphExec_t exec, unsigned b, unsigned c) {
        OK(hipMemset(data, 0, 3 * sizeof(unsigned)));
        OK(hipGraphLaunch(exec, nullptr));
        OK(hipDeviceSynchronize());
        unsigned result[3]{};
        OK(hipMemcpy(result, data, sizeof(result), hipMemcpyDeviceToHost));
        CHECK(result[0] == 11 && result[1] == b && result[2] == c);
        return 0;
    };
    CHECK(!verify(old, 22, 33));
    CHECK(!verify(edited, 0, 33));
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipGraphDestroyNode(middle) == hipErrorInvalidValue);
    CHECK(hipGraphNodeSetEnabled(old, middle, 0) == hipErrorInvalidValue);
    OK(hipGraphNodeSetEnabled(old, last, 0));
    CHECK(!verify(old, 22, 0));
    OK(hipGraphNodeSetEnabled(old, last, 1));
    fill.value = 47;
    OK(hipGraphExecMemsetNodeSetParams(old, last, &fill));
    CHECK(!verify(old, 22, 47));
    hipGraphNode_t added{};
    OK(hipGraphAddMemsetNode(&added, graph, &last, 1, &fill));
    CHECK(hipGraphNodeSetEnabled(old, added, 0) == hipErrorInvalidValue);
    OK(hipGraphNodeFindInClone(&found, first, clone));
    OK(hipGraphDestroyNode(found));
    OK(hipGraphNodeFindInClone(&found, last, clone));
    CHECK(found == cloneLast);
    OK(hipGraphDestroyNode(cloneLast));
    CHECK(hipGraphNodeFindInClone(&found, last, clone) == hipErrorInvalidValue);
    OK(hipGraphDestroyNode(added));
    OK(hipGraphDestroyNode(last));
    OK(hipGraphDestroyNode(first));
    OK(hipGraphGetRootNodes(graph, nullptr, &count));
    CHECK(count == 0);
    CHECK(!verify(edited, 0, 33));

    // Rebuild from empty. A retired child must release both its event
    // and allocation requirements without dropping the surviving fill.
    hipGraph_t child{};
    hipEvent_t marker{};
    unsigned* scratch;
    OK(hipMalloc(&scratch, sizeof(unsigned)));
    OK(hipEventCreate(&marker));
    OK(hipGraphCreate(&child, 0));
    fill.dst = scratch;
    OK(hipGraphAddMemsetNode(&middle, child, nullptr, 0, &fill));
    OK(hipGraphAddEventRecordNode(&join, child, &middle, 1, marker));
    OK(hipGraphAddChildGraphNode(&added, graph, nullptr, 0, child));
    fill.dst = data;
    fill.value = 11;
    OK(hipGraphAddMemsetNode(&first, graph, &added, 1, &fill));
    OK(hipGraphDestroy(child));
    OK(hipGraphDestroyNode(added));
    OK(hipEventDestroy(marker));
    OK(hipFree(scratch));
    hipGraphExec_t fresh{};
    OK(hipGraphInstantiateWithFlags(&fresh, graph, 0));
    CHECK(!verify(fresh, 0, 0));
    OK(hipGraphExecDestroy(fresh));
#endif
    OK(hipGraphExecDestroy(edited));
    OK(hipGraphExecDestroy(old));
    OK(hipGraphDestroy(graph));
    OK(hipGraphDestroy(clone));
    OK(hipFree(data));
    std::puts("Graph removal preserved clone identity and executable snapshots");
}
