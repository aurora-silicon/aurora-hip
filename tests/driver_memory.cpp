// Exercise driver-style byte copies on padded allocations and interior pointers.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t rows = 11, width = 43 * sizeof(unsigned);
    hipDeviceptr_t a{}, b{};
    size_t pitch{}, bytes{};
    OK(hipMemAllocPitch(&a, &pitch, width, rows, 4));
    CHECK(pitch >= width && pitch % 4 == 0);
    OK(hipMemPtrGetInfo(a, &bytes));
    CHECK(bytes >= pitch * rows);
    const size_t total = pitch * rows;
    OK(hipMalloc(&b, total));
    std::vector<unsigned> src(total / 4), dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) src[i] = unsigned(i * 251u + 13u);
    OK(hipMemcpyHtoD(a, src.data(), total));
    OK(hipMemcpyDtoD(b, a, total));
    OK(hipMemcpyDtoH(dst.data(), b, total));
    CHECK(dst == src);
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipMemsetD32Async(b, -1, total / 4, stream));
    for (size_t row = 0; row < rows; ++row)
        OK(hipMemcpyDtoDAsync(static_cast<char*>(b) + row * pitch,
                              static_cast<char*>(a) + (rows - row - 1) * pitch, width, stream));
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    for (int replay = 0; replay < 3; ++replay) {
        for (auto& x : src) x += 103;
        OK(hipMemcpyHtoDAsync(a, src.data(), total, stream));
        OK(hipGraphLaunch(exec, stream));
        OK(hipMemcpyDtoHAsync(dst.data(), b, total, stream));
        OK(hipStreamSynchronize(stream));
        for (size_t row = 0; row < rows; ++row)
            for (size_t j = 0; j < pitch / 4; ++j)
                CHECK(dst[row * pitch / 4 + j] ==
                      (j < width / 4 ? src[(rows - row - 1) * pitch / 4 + j] : ~0u));
    }
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipMemPtrGetInfo(a, nullptr) == hipErrorInvalidValue);
    CHECK(hipMemPtrGetInfo(src.data(), &bytes) == hipErrorInvalidValue);
    OK(hipMemPtrGetInfo(static_cast<char*>(a) + width, &bytes));
    CHECK(bytes == total);
    CHECK(hipMemcpyHtoD(a, src.data(), total + 1) == hipErrorInvalidValue);
    CHECK(hipMemcpyDtoD(b, src.data(), width) == hipErrorInvalidMemcpyDirection);
    hipDeviceptr_t invalid{};
    CHECK(hipMemAllocPitch(&invalid, &pitch, width, rows, 2) == hipErrorInvalidValue);
#endif
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(a));
    OK(hipFree(b));
    std::puts("Driver memory copies and reversed pitched rows passed");
}
