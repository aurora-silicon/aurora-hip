// A driver memcpy node can be edited independently in a graph and its executable.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    hipDeviceptr_t a{}, b{};
    constexpr size_t bytes = 4096;
    std::vector<unsigned char> input(bytes), output(bytes);
    for (size_t i = 0; i < bytes; ++i) input[i] = (i * 19 + i / 31) % 251;
    OK(hipMalloc(&a, bytes));
    OK(hipMalloc(&b, bytes));
    OK(hipMemcpyHtoD(a, input.data(), bytes));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    hipGraphNode_t node{};
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(hipGraphCreate(&graph, 0));
    HIP_MEMCPY3D p{}, info{};
    p.srcMemoryType = p.dstMemoryType = hipMemoryTypeDevice;
    p.srcDevice = a;
    p.dstDevice = b;
    p.srcPitch = p.dstPitch = 128;
    p.srcHeight = p.dstHeight = 8;
    p.srcXInBytes = 4;
    p.dstXInBytes = 12;
    p.srcY = 2;
    p.dstY = 1;
    p.srcZ = 1;
    p.dstZ = 2;
    p.WidthInBytes = 32;
    p.Height = 4;
    p.Depth = 2;
    hipCtx_t ctx{};
    OK(hipCtxGetCurrent(&ctx));
    hipDevice_t physical{};
    int ordinal = -1;
    OK(hipCtxGetDevice(&physical));
    OK(hipGetDevice(&ordinal));
    CHECK(physical == ordinal);
    OK(hipDrvGraphAddMemcpyNode(&node, graph, nullptr, 0, &p, ctx));
    OK(hipDrvGraphMemcpyNodeGetParams(node, &info));
    CHECK(info.srcDevice == a && info.dstDevice == b && info.srcXInBytes == 4 &&
          info.srcHeight == 8 && info.dstZ == 2 && info.Depth == 2 && info.WidthInBytes == 32);
    p.srcXInBytes = 16;
    OK(hipDrvGraphMemcpyNodeSetParams(node, &p));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) {
            p.srcXInBytes = 40;
            OK(hipDrvGraphExecMemcpyNodeSetParams(exec, node, &p, ctx));
            OK(hipDrvGraphMemcpyNodeGetParams(node, &info));
            CHECK(info.srcXInBytes == 16);
        }
        OK(hipMemset(b, 0xfe, bytes));
        OK(hipGraphLaunch(exec, stream));
        if (!pass) {
            OK(hipStreamSynchronize(stream));
        } else {
            auto rc = hipCtxSynchronize();
#ifdef __HIP_PLATFORM_AMD__
            // The AMD runtime on gfx1151 no longer implements this deprecated call.
            if (rc == hipErrorNotSupported) rc = hipDeviceSynchronize();
#endif
            CHECK(rc == hipSuccess);
        }
        OK(hipMemcpyDtoH(output.data(), b, bytes));
        std::vector<unsigned char> expected(bytes, 0xfe);
        for (size_t z = 0; z < 2; ++z)
            for (size_t y = 0; y < 4; ++y)
                for (size_t x = 0; x < 32; ++x)
                    expected[((z+2)*8+y+1)*128+12+x] = input[((z+1)*8+y+2)*128+p.srcXInBytes+x];
        CHECK(output == expected);
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    OK(hipStreamDestroy(stream));
    OK(hipFree(a));
    OK(hipFree(b));
    std::puts("Driver graph node and executable independently edited 3D copy regions");
}
