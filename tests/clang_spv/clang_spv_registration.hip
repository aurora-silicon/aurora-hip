#include "clang_spv_registration.hh"
#include <cstdio>

using U = unsigned long long;
template<class T>
__global__ void mix(T* out, unsigned char a, short b, unsigned c, U d) {
    *out = a + int(b) + c + d;
}

__global__ void overloaded(int* x) { *x = 3; }
__global__ void overloaded(float* x) { *x = 4; }

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    CHECK(other_header_address() == reinterpret_cast<const void*>(&header_empty));
    CHECK(other_local_address() != reinterpret_cast<const void*>(&local_empty));
    external_empty<<<1, 1>>>();
    OK(hipGetLastError());
    OK(hipLaunchKernel(other_header_address(), 1, 1, nullptr, 0, nullptr));
    OK(hipLaunchKernel(other_local_address(), 1, 1, nullptr, 0, nullptr));
    OK(hipDeviceSynchronize());

    U* out;
    OK(hipMallocManaged(&out, sizeof(U)));
    unsigned char a = 6;
    short b = -3;
    unsigned c = 8;
    U d = (1ull << 45) + 1;
    void* args[] = {&out, &a, &b, &c, &d};
    void* fn = reinterpret_cast<void*>(&mix<U>);
    int blocks = 0, threads = 0;
    OK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 64, 0));
    CHECK(blocks > 0);
    OK(hipOccupancyMaxPotentialBlockSize(&blocks, &threads, fn, 0, 0));
    CHECK(blocks > 0 && threads > 0);
    OK(hipLaunchKernel(fn, 1, 1, args, 0, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(*out == d + 11);

    hipGraph_t graph{};
    hipGraphNode_t kernel{};
    hipGraphExec_t exec{};
    hipKernelNodeParams p{};
    p.func = fn;
    p.gridDim = p.blockDim = dim3(1);
    p.kernelParams = args;
    OK(hipGraphCreate(&graph, 0));
    d += 100;
    OK(hipGraphAddKernelNode(&kernel, graph, nullptr, 0, &p));
    d = 0;
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    OK(hipGraphLaunch(exec, nullptr));
    OK(hipDeviceSynchronize());
    CHECK(*out == (1ull << 45) + 112);
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    return hipFree(out);
}
