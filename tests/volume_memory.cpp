// Copy a subvolume across different row and plane pitches. The 85-row
// region also crosses the Vulkan region batching boundary.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t w = 92, h = 23, depth = 8;
    const auto shape = make_hipExtent(w, h, depth);
    const auto target = make_hipExtent(160, 21, 7);
    hipPitchedPtr a{}, b{};
    OK(hipMalloc3D(&a, shape));
    OK(hipMalloc3D(&b, target));
    CHECK(a.pitch >= w && a.xsize == w && a.ysize == h);
    CHECK(b.pitch >= 160 && b.xsize == 160 && b.ysize == 21);
    std::vector<unsigned char> src(w*h*depth), dst(160*21*7);
    hipMemcpy3DParms up{}, copy{}, down{};
    up.srcPtr = make_hipPitchedPtr(src.data(), w, w, h);
    up.dstPtr = a;
    up.extent = shape;
    up.kind = hipMemcpyHostToDevice;
    copy.srcPtr = a;
    copy.dstPtr = b;
    copy.srcPos = make_hipPos(8, 3, 2);
    copy.dstPos = make_hipPos(28, 1, 1);
    copy.extent = make_hipExtent(76, 17, 5);
    copy.kind = hipMemcpyDeviceToDevice;
    down.srcPtr = b;
    down.dstPtr = make_hipPitchedPtr(dst.data(), 160, 160, 21);
    down.extent = target;
    down.kind = hipMemcpyDeviceToHost;
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipMemset3DAsync(b, 0x5b, target, stream));
    OK(hipMemcpy3DAsync(&copy, stream));
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    for (int pass = 0; pass < 3; ++pass) {
        for (size_t i = 0; i < src.size(); ++i) src[i] = (i * 41 + pass * 13) % 251;
        if (!pass) {
            OK(hipMemcpy3D(&up));
            OK(hipMemset3D(b, 0x5b, target));
            OK(hipMemcpy3D(&copy));
            OK(hipMemcpy3D(&down));
            copy.srcPos = make_hipPos(0, 0, 0); // Capture owns the original parameters.
        } else {
            OK(hipMemcpy3DAsync(&up, stream));
            OK(hipGraphLaunch(exec, stream));
            OK(hipMemcpy3DAsync(&down, stream));
            OK(hipStreamSynchronize(stream));
        }
        for (size_t z = 0; z < 7; ++z)
            for (size_t y = 0; y < 21; ++y)
                for (size_t x = 0; x < 160; ++x) {
                    bool inside = z >= 1 && z < 6 && y >= 1 && y < 18 && x >= 28 && x < 104;
                    int want = inside ? src[((z+1)*h+y+2)*w+x-20] : 0x5b;
                    int got = dst[(z*21+y)*160+x];
                    if (got != want) {
                        std::fprintf(stderr, "pass %d (%zu,%zu,%zu) got %d expected %d\n", pass, x,y,z,got,want);
                        return 1;
                    }
                }
    }
#ifndef __HIP_PLATFORM_AMD__
    auto before = dst;
    CHECK(hipMemcpy3D(nullptr) == hipErrorInvalidValue);
    CHECK(hipMemset3D(b, 1, make_hipExtent(160, 21, 8)) == hipErrorInvalidValue);
    CHECK(hipMemset3D(b, 1, make_hipExtent(161, 1, 1)) == hipErrorInvalidValue);
    CHECK(hipMemset3D(b, 1, make_hipExtent(1, 22, 1)) == hipErrorInvalidValue);
    hipPitchedPtr bad{};
    CHECK(hipMalloc3D(&bad, make_hipExtent(4, SIZE_MAX, 2)) == hipErrorInvalidValue);
    copy.srcPos.z = SIZE_MAX;
    CHECK(hipMemcpy3DAsync(&copy, stream) == hipErrorInvalidValue);
    copy.srcPos.z = 4;
    CHECK(hipMemcpy3D(&copy) == hipErrorInvalidValue);
    copy.srcPos.z = 1;
    copy.dstPos.x = 85;
    CHECK(hipMemcpy3DAsync(&copy, stream) == hipErrorInvalidValue);
    copy.dstPos.x = 0;
    copy.srcPtr.pitch = SIZE_MAX;
    CHECK(hipMemcpy3D(&copy) == hipErrorInvalidValue);
    OK(hipMemcpy3D(&down));
    CHECK(dst == before);
    // Short, unaligned rows use the mapped fallback. Only the first three
    // rows in each of two full-pitch slices should change.
    OK(hipMemset3DAsync(b, 0x71, make_hipExtent(7, 3, 2), stream));
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy3D(&down));
    for (size_t z = 0; z < 2; ++z)
        for (size_t y = 0; y < 3; ++y)
            std::fill_n(before.begin() + (z*21+y)*160, 7, 0x71);
    CHECK(dst == before);
#endif
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(a.ptr));
    OK(hipFree(b.ptr));
    std::puts("Pitched 3D copies, fills, offsets and graph replay passed");
}
