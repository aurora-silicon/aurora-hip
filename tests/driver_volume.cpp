#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t bytes = 4096;
    std::vector<unsigned char> input(bytes), result(bytes), ref(bytes, 0xab);
    for (size_t i = 0; i < bytes; ++i) input[i] = (i * 73 + i / 19) % 251;
    hipDeviceptr_t a{}, b{};
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(hipMalloc(&a, bytes));
    OK(hipMalloc(&b, bytes));
    OK(hipMemset(b, 0xab, bytes));
    hip_Memcpy2D t{};
    t.srcMemoryType = hipMemoryTypeHost;
    t.srcHost = input.data();
    t.dstMemoryType = hipMemoryTypeDevice;
    t.dstDevice = a;
    t.srcPitch = t.dstPitch = t.WidthInBytes = 64;
    t.Height = 64;
    OK(hipMemcpyParam2D(&t));

    HIP_MEMCPY3D v{};
    v.srcMemoryType = v.dstMemoryType = hipMemoryTypeDevice;
    v.srcDevice = a;
    v.dstDevice = b;
    v.srcPitch = 64;
    v.dstPitch = 128;
    v.srcHeight = 7;
    v.dstHeight = 6;
    v.srcXInBytes = 8;
    v.srcY = 2;
    v.srcZ = 1;
    v.dstXInBytes = 12;
    v.dstY = 1;
    v.dstZ = 2;
    v.WidthInBytes = 36;
    v.Height = 4;
    v.Depth = 3;
    for (size_t z = 0; z < 3; ++z)
        for (size_t y = 0; y < 4; ++y)
            for (size_t x = 0; x < 36; ++x)
                ref[((z+2)*6+y+1)*128+12+x] = input[((z+1)*7+y+2)*64+8+x];
    OK(hipDrvMemcpy3D(&v));
    OK(hipMemcpyDtoH(result.data(), b, bytes));
    CHECK(result == ref);
    OK(hipMemset(b, 0xab, bytes));
#ifndef __HIP_PLATFORM_AMD__
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
#endif
    OK(hipDrvMemcpy3DAsync(&v, stream));
#ifndef __HIP_PLATFORM_AMD__
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphLaunch(exec, stream));
#endif
    hip_Memcpy2D read{};
    read.srcMemoryType = hipMemoryTypeDevice;
    read.srcDevice = b;
    read.dstMemoryType = hipMemoryTypeHost;
    read.srcPitch = read.dstPitch = read.WidthInBytes = 128;
    read.Height = 32;
    result.assign(bytes, 0);
    read.dstHost = result.data();
    OK(hipMemcpyParam2DAsync(&read, stream));
    OK(hipStreamSynchronize(stream));
    CHECK(result == ref);
    t.srcXInBytes = 3;
    t.srcY = 5;
    t.dstXInBytes = 9;
    t.dstY = 1;
    t.dstDevice = b;
    t.WidthInBytes = 17;
    t.Height = 5;
    OK(hipDrvMemcpy2DUnaligned(&t));
    for (size_t y = 0; y < 5; ++y)
        for (size_t x = 0; x < 17; ++x)
            ref[(y+1)*64+9+x] = input[(y+5)*64+3+x];
    OK(hipMemcpyDtoH(result.data(), b, bytes));
    CHECK(result == ref);
#ifndef __HIP_PLATFORM_AMD__
    OK(hipGraphExecDestroy(exec));
    OK(hipGraphDestroy(graph));
    CHECK(hipMemcpyParam2D(nullptr) == hipErrorInvalidValue);
    t.dstY = SIZE_MAX;
    CHECK(hipMemcpyParam2D(&t) == hipErrorInvalidValue);
    t.dstY = 0;
    t.srcPitch = 19;
    CHECK(hipDrvMemcpy2DUnaligned(&t) == hipErrorInvalidValue);
    v.dstZ = 3;
    CHECK(hipDrvMemcpy3DAsync(&v, stream) == hipErrorInvalidValue);
    v.dstZ = 0;
    v.srcHeight = 0;
    CHECK(hipDrvMemcpy3D(&v) == hipErrorInvalidValue);
    v.srcMemoryType = hipMemoryTypeArray;
    CHECK(hipDrvMemcpy3D(&v) == hipErrorNotSupported);
    OK(hipMemcpyDtoH(result.data(), b, bytes));
    CHECK(result == ref);
#endif
    OK(hipStreamDestroy(stream));
    OK(hipFree(b));
    OK(hipFree(a));
    std::puts("Driver pitched copies preserved byte offsets, borders and plane padding");
}
