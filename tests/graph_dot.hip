// Export a runnable graph repeatedly, then verify the nested copy and kernel.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

__global__ void add_index(unsigned* data, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += i + 1u;
}

struct DotFile {
    char path[64] = "/tmp/aurora-hip-graph-XXXXXX.dot";
    bool created = false;

    DotFile() {
        int fd = mkstemps(path, 4);
        if (fd >= 0) {
            created = true;
            close(fd);
        }
    }
    ~DotFile() {
        if (created) std::remove(path);
    }
    std::string read() const {
        std::ifstream file(path);
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    }
};

int main() {
    DotFile file;
    CHECK(file.created);
    unsigned n = 123;
    unsigned *scratch, *out;
    unsigned host[123];
    const size_t bytes = sizeof(host);
    OK(hipMalloc(&scratch, bytes));
    OK(hipMalloc(&out, bytes));
    hipGraph_t graph{}, child{};
    hipGraphNode_t fill{}, kernel{}, copy{}, nested{};
    OK(hipGraphCreate(&graph, 0));
    OK(hipGraphCreate(&child, 0));
    hipMemsetParams m{};
    m.dst = scratch;
    m.elementSize = sizeof(unsigned);
    m.width = n;
    m.height = 1;
    m.value = 37;
    OK(hipGraphAddMemsetNode(&fill, graph, nullptr, 0, &m));
    void* args[] = {&scratch, &n};
    hipKernelNodeParams k{};
    k.func = reinterpret_cast<void*>(add_index);
    k.kernelParams = args;
    k.gridDim = dim3(2);
    k.blockDim = dim3(64);
    OK(hipGraphAddKernelNode(&kernel, graph, &fill, 1, &k));
    OK(hipGraphAddMemcpyNode1D(&copy, child, nullptr, 0, out, scratch, bytes, hipMemcpyDeviceToDevice));
    OK(hipGraphAddChildGraphNode(&nested, graph, &kernel, 1, child));

    OK(hipGraphDebugDotPrint(graph, file.path, 0));
    const auto basic = file.read();
    CHECK(basic.find('{') < basic.rfind('}'));
    CHECK(basic.rfind('}') != std::string::npos);
    CHECK(basic.find("->") != std::string::npos);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(basic.find("digraph") != std::string::npos);
    CHECK(basic.find("n0_0 -> n0_1") != std::string::npos);
    CHECK(basic.find("add_index") != std::string::npos);
    CHECK(basic.find("cluster_1") != std::string::npos);
    CHECK(basic.find("handle=") == std::string::npos);
    CHECK(basic.find("grid=") == std::string::npos);
    CHECK(basic.find("block=") == std::string::npos);
    CHECK(basic.find("extent=") == std::string::npos);
    CHECK(basic.find("value=") == std::string::npos);
    const unsigned params = hipGraphDebugDotFlagsKernelNodeParams |
                            hipGraphDebugDotFlagsMemcpyNodeParams |
                            hipGraphDebugDotFlagsMemsetNodeParams;
    OK(hipGraphDebugDotPrint(graph, file.path, params));
    const auto details = file.read();
    CHECK(details.find("grid=2x1x1") != std::string::npos);
    CHECK(details.find("block=64x1x1") != std::string::npos);
    CHECK(details.find("extent=492x1x1") != std::string::npos);
    CHECK(details.find("value=37") != std::string::npos);
    CHECK(details.find("handle=") == std::string::npos);
    OK(hipGraphDebugDotPrint(graph, file.path, hipGraphDebugDotFlagsHandles));
    const auto handles = file.read();
    CHECK(handles.find("handle=") != std::string::npos);
    CHECK(handles.find("grid=") == std::string::npos);
    OK(hipGraphDebugDotPrint(graph, file.path, hipGraphDebugDotFlagsVerbose));
    const auto verbose = file.read();
    CHECK(verbose.find("handle=") != std::string::npos);
    CHECK(verbose.find("extent=") != std::string::npos);
    CHECK(hipGraphDebugDotPrint(graph, file.path, 1u << 31) == hipErrorInvalidValue);
    CHECK(hipGraphDebugDotPrint(graph, "/dev/full", 0) == hipErrorOperatingSystem);
#endif

    hipGraphExec_t exec{};
    OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    OK(hipGraphLaunch(exec, nullptr));
    OK(hipDeviceSynchronize());
    OK(hipMemcpy(host, out, bytes, hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < n; ++i) CHECK(host[i] == 38u + i);
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipGraphDestroy(child));
    OK(hipFree(out));
    OK(hipFree(scratch));
    std::puts("HIP graph DOT export and nested graph execution passed");
}
