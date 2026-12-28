// Copy only a rectangular box into a prefilled target. Check the untouched
// border, per-plane row padding, and new source values on every replay.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t cols = 41, rows = 19, depth = 7, width = cols * sizeof(unsigned);
    hipPitchedPtr src{}, dst{};
    auto shape = make_hipExtent(width, rows, depth);
    OK(hipMalloc3D(&src, shape));
    OK(hipMallocPitch(&dst.ptr, &dst.pitch, width, rows * depth));
    dst.xsize = width;
    dst.ysize = rows;
    CHECK(dst.pitch % 4 == 0);
    const size_t stride = dst.pitch / 4;
    std::vector<unsigned> data(cols * rows * depth), result(stride * rows * depth);
    hipGraph_t g{};
    hipGraphExec_t exec{};
    hipGraphNode_t fill{}, copy{};
    OK(hipGraphCreate(&g, 0));
    hipMemsetParams f{};
    f.dst = dst.ptr;
    f.height = rows * depth;
    f.width = width;
    f.pitch = dst.pitch;
    f.value = 0xa3;
    f.elementSize = 1;
    OK(hipGraphAddMemsetNode(&fill, g, nullptr, 0, &f));
    hipMemcpy3DParms p{};
    p.srcPtr = src;
    p.dstPtr = dst;
    p.extent = make_hipExtent(31 * sizeof(unsigned), 15, 5);
    p.srcPos = make_hipPos(3 * sizeof(unsigned), 2, 1);
    p.dstPos = make_hipPos(6 * sizeof(unsigned), 3, 2);
    p.kind = hipMemcpyDeviceToDevice;
    OK(hipGraphAddMemcpyNode(&copy, g, &fill, 1, &p));
    p.srcPos = make_hipPos(0,0,0);
    f.value = 0;
    OK(hipGraphInstantiateWithFlags(&exec, g, 0));
    OK(hipGraphMemcpyNodeGetParams(copy, &p));
    CHECK(p.srcPos.x == 3 * sizeof(unsigned) && p.srcPos.y == 2 && p.srcPos.z == 1);
    CHECK(p.extent.width == 31 * sizeof(unsigned) && p.extent.depth == 5);
    auto changed = p;
    changed.srcPos = make_hipPos(0, 0, 0);
    OK(hipGraphMemcpyNodeSetParams(copy, &changed));
    OK(hipGraphMemcpyNodeGetParams(copy, &changed));
    CHECK(changed.srcPos.x == 0 && changed.srcPos.y == 0 && changed.srcPos.z == 0);
    for (unsigned run = 1; run <= 3; ++run) {
        for (size_t i = 0; i < data.size(); ++i) data[i] = unsigned(i) * 17 + run;
        OK(hipMemcpy2D(src.ptr, src.pitch, data.data(), width, width, rows * depth,
                       hipMemcpyHostToDevice));
        OK(hipMemset(dst.ptr, run, result.size() * sizeof(unsigned)));
        if (run > 1) {
            p.srcPos = make_hipPos(run * sizeof(unsigned), run, run - 1);
            OK(hipGraphExecMemcpyNodeSetParams(exec, copy, &p));
#ifndef __HIP_PLATFORM_AMD__
            auto bad = p;
            bad.srcPos.z = depth;
            CHECK(hipGraphExecMemcpyNodeSetParams(exec, copy, &bad) == hipErrorInvalidValue);
#endif
        }
        OK(hipGraphLaunch(exec, nullptr));
        OK(hipDeviceSynchronize());
        OK(hipMemcpy(result.data(), dst.ptr, result.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
        for (size_t z = 0; z < depth; ++z)
            for (size_t y = 0; y < rows; ++y)
                for (size_t x = 0; x < stride; ++x) {
                    unsigned want = x < cols ? 0xa3a3a3a3u : run * 0x01010101u;
                    if (z >= 2 && y >= 3 && y < 18 && x >= 6 && x < 37)
                        want = data[((z-2+p.srcPos.z)*rows + y-3+p.srcPos.y)*cols
                                    + x-6+p.srcPos.x/sizeof(unsigned)];
                    CHECK(result[(z*rows+y)*stride+x] == want);
                }
    }
    OK(hipGraphDestroy(g));
    OK(hipGraphExecDestroy(exec));
    OK(hipFree(src.ptr));
    OK(hipFree(dst.ptr));
    std::puts("Explicit graph pitched fill, 3D box copy and row guards passed");
}
