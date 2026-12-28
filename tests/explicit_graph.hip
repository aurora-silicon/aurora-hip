// Two independent branches feed a captured kernel. A later copy publishes
// its output. Editing the graph must leave the existing snapshot intact.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void mix(const unsigned* x, const unsigned* y, unsigned* out) {
    unsigned i = threadIdx.x;
    out[i] = x[i] + 2u * y[i] + i;
}

int main() {
    constexpr unsigned n = 64, bytes = n * sizeof(unsigned);
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    unsigned *x, *y, *mid, *dst;
    OK(hipMalloc(&x, bytes));
    OK(hipMalloc(&y, bytes));
    OK(hipMalloc(&mid, bytes));
    OK(hipMalloc(&dst, bytes));
    hipGraph_t child{}, g{}, clone{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    mix<<<1,n,0,stream>>>(x,y,mid);
    OK(hipGetLastError());
    OK(hipStreamEndCapture(stream, &child));
    OK(hipGraphCreate(&g, 0));
    hipMemsetParams p{};
    p.elementSize = 4;
    p.height = 1;
    p.width = n;
    p.dst = x;
    p.value = 37;
    hipGraphNode_t starts[2]{}, join{}, run{}, copy{};
    OK(hipGraphAddMemsetNode(starts, g, nullptr, 0, &p));
    p.dst = y;
    p.value = 19;
    OK(hipGraphAddMemsetNode(starts+1, g, nullptr, 0, &p));
    OK(hipGraphAddEmptyNode(&join, g, starts, 2));
    OK(hipGraphAddChildGraphNode(&run, g, &join, 1, child));
    OK(hipGraphDestroy(child));
    OK(hipGraphAddMemcpyNode1D(&copy, g, &run, 1, dst, mid, bytes, hipMemcpyDeviceToDevice));
    size_t count{};
    OK(hipGraphGetRootNodes(g, nullptr, &count));
    CHECK(count == 2);
    OK(hipGraphGetEdges(g, nullptr, nullptr, &count));
    CHECK(count == 4);
    hipGraphNode_t inputs[2]{};
    count = 2;
    OK(hipGraphNodeGetDependencies(join, inputs, &count));
    CHECK(count == 2 && inputs[0] != inputs[1]);
    for (auto input : inputs) CHECK(input == starts[0] || input == starts[1]);
    OK(hipGraphClone(&clone, g));
    hipGraphExec_t original{}, edited{}, second{};
    OK(hipGraphInstantiateWithFlags(&original, g, 0));
    hipGraphNode_t last{};
    p.value = 61;
    p.dst = dst;
    OK(hipGraphAddMemsetNode(&last, g, &copy, 1, &p));
    OK(hipGraphInstantiateWithFlags(&edited, g, 0));
    OK(hipGraphInstantiateWithFlags(&second, clone, 0));
    OK(hipGraphGetNodes(clone, nullptr, &count));
    CHECK(count == 5);
#ifndef __HIP_PLATFORM_AMD__
    hipGraphNode_t invalid{}, duplicates[] = {join, join};
    CHECK(hipGraphAddEmptyNode(&invalid, g, duplicates, 2) == hipErrorInvalidValue);
    CHECK(hipGraphAddEmptyNode(&invalid, clone, &join, 1) == hipErrorInvalidValue);
    CHECK(hipGraphAddChildGraphNode(&invalid, g, &copy, 1, g) == hipErrorInvalidValue);
    CHECK(hipGraphNodeFindInClone(&invalid, last, clone) == hipErrorInvalidValue);
    CHECK(hipGraphNodeSetEnabled(original, last, 0) == hipErrorInvalidValue);
    CHECK(hipGraphNodeSetEnabled(edited, join, 0) == hipErrorInvalidValue);
    OK(hipGraphGetNodes(g, nullptr, &count));
    CHECK(count == 6);
#endif
    OK(hipGraphDestroy(g));
    OK(hipGraphDestroy(clone));
    std::vector<unsigned> out(n);
    for (auto exec : {original, edited, second}) {
        OK(hipGraphLaunch(exec, stream));
        OK(hipStreamSynchronize(stream));
        OK(hipMemcpy(out.data(), dst, bytes, hipMemcpyDeviceToHost));
        for (unsigned i = 0; i < n; ++i) CHECK(out[i] == (exec == edited ? 61u : 75u + i));
        OK(hipGraphExecDestroy(exec));
    }
#ifndef __HIP_PLATFORM_AMD__
    // Same node count and kinds, different topology. A rejected update
    // preserves the executable. A child allocation freed after instantiation
    // must invalidate the whole graph before the leading fill is submitted.
    hipGraph_t parent{}, nested{}, alternate{};
    OK(hipGraphCreate(&nested, 0));
    p.dst = x;
    p.value = 101;
    hipGraphNode_t inside{};
    OK(hipGraphAddMemsetNode(&inside, nested, nullptr, 0, &p));
    OK(hipGraphCreate(&parent, 0));
    OK(hipGraphCreate(&alternate, 0));
    p.dst = y;
    p.value = 99;
    hipGraphNode_t head{}, tail{};
    OK(hipGraphAddMemsetNode(&head, parent, nullptr, 0, &p));
    OK(hipGraphAddChildGraphNode(&tail, parent, &head, 1, nested));
    OK(hipGraphAddMemsetNode(&head, alternate, nullptr, 0, &p));
    OK(hipGraphAddChildGraphNode(&tail, alternate, nullptr, 0, nested));
    OK(hipGraphInstantiateWithFlags(&original, parent, 0));
    hipGraphExecUpdateResult update{};
    hipGraphNode_t bad{};
    CHECK(hipGraphExecUpdate(original, alternate, &bad, &update) == hipErrorGraphExecUpdateFailure);
    CHECK(update == hipGraphExecUpdateErrorTopologyChanged);
    OK(hipGraphDestroy(parent));
    OK(hipGraphDestroy(nested));
    OK(hipGraphDestroy(alternate));
    OK(hipGraphLaunch(original, stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(out.data(), x, bytes, hipMemcpyDeviceToHost));
    for (auto v : out) CHECK(v == 101);
    OK(hipMemset(y, 0, bytes));
    OK(hipFree(x));
    x = nullptr;
    CHECK(hipGraphLaunch(original, stream) == hipErrorInvalidDevicePointer);
    OK(hipMemcpy(out.data(), y, bytes, hipMemcpyDeviceToHost));
    for (auto v : out) CHECK(v == 0);
    OK(hipGraphExecDestroy(original));
#endif
    OK(hipStreamDestroy(stream));
    for (auto ptr : {x, y, mid, dst}) OK(hipFree(ptr));
    std::puts("Explicit fork, join, captured child and independent graph snapshots passed");
}
