// Use unequal pitches and more than two region batches. Verify bytes
// outside each destination rectangle as well as the transfer itself.
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d failed %s\n", __LINE__, #expr);                          \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr size_t rows = 137, sp = 92, dp = 116, width = 72;
    unsigned char *src, *dst;
    hipStream_t stream;
    CHECK(!hipStreamCreate(&stream));
    CHECK(!hipMallocManaged(&src, sp * rows));
    CHECK(!hipMallocManaged(&dst, dp * rows));
    std::memset(src, 0, sp * rows);
    std::memset(dst, 0x3b, dp * rows);

    CHECK(hipMemcpy2DAsync(dst, dp, src, sp, sp + 1, rows, hipMemcpyDefault, stream) ==
          hipErrorInvalidValue);
    CHECK(hipMemcpy2DAsync(dst, dp, src + 24, sp, width, rows, hipMemcpyDeviceToDevice, stream) ==
          hipErrorInvalidValue);
    CHECK(hipMemset2DAsync(dst, dp, 1, width, SIZE_MAX, stream) == hipErrorInvalidValue);
    CHECK(hipMemset2DAsync(dst + 48, dp, 2, width, rows, stream) == hipErrorInvalidValue);
    CHECK(!hipMemcpy2DAsync(nullptr, 0, nullptr, 0, 0, rows, hipMemcpyDefault, stream));
    CHECK(!hipMemset2DAsync(nullptr, 0, 0, width, 0, stream));

    hipGraph_t graph;
    hipGraphExec_t exec;
    CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(!cudaMemset2DAsync(dst + 4, dp, 0x5e, 96, rows, stream));
    CHECK(!cudaMemcpy2DAsync(dst + 12, dp, src + 8, sp, width, rows, cudaMemcpyDeviceToDevice,
                             stream));
    CHECK(!hipStreamEndCapture(stream, &graph));
    CHECK(!hipGraphInstantiate(&exec, graph));
    CHECK(!hipGraphDestroy(graph));
    for (size_t i = 0; i < dp * rows; ++i)
        CHECK(dst[i] == 0x3b);
    for (unsigned pass = 1; pass <= 3; ++pass) {
        for (size_t i = 0; i < sp * rows; ++i)
            src[i] = (i * 17 + 41 * pass) % 251;
        CHECK(!hipGraphLaunch(exec, stream));
        CHECK(!hipStreamSynchronize(stream));
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < dp; ++c) {
                auto expected = c >= 12 && c < 12 + width ? src[r * sp + c - 4]
                                : c >= 4 && c < 100       ? 0x5e
                                                          : 0x3b;
                CHECK(dst[r * dp + c] == expected);
            }
    }
    CHECK(!hipGraphExecDestroy(exec));
    // A pageable, byte-offset transfer observes all preceding GPU writes.
    std::vector<unsigned char> host(rows * 83, 0);
    CHECK(!hipMemset2DAsync(dst, dp, 0x71, width, rows, stream));
    CHECK(!hipMemset2DAsync(dst + 3, dp, 0x48, 65, rows, stream));
    CHECK(!hipMemcpy2DAsync(host.data(), 83, dst + 1, dp, 71, rows, hipMemcpyDeviceToHost, stream));
    CHECK(!hipStreamSynchronize(stream));
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < 83; ++c)
            CHECK(host[r * 83 + c] == (c >= 71 ? 0 : c >= 2 && c < 67 ? 0x48 : 0x71));
    CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(!hipMemcpy2DAsync(dst, dp, host.data(), 83, 71, rows, hipMemcpyHostToDevice, stream));
    CHECK(!hipStreamEndCapture(stream, &graph));
    CHECK(!hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(!hipGraphDestroy(graph));
    CHECK(!hipMemset2DAsync(dst, dp, 0x11, 71, rows, stream));
    CHECK(!hipGraphLaunch(exec, stream));
    CHECK(!hipStreamSynchronize(stream));
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < 71; ++c)
            CHECK(dst[r * dp + c] == host[r * 83 + c]);
    CHECK(!hipGraphExecDestroy(exec));
    CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(hipMemcpy2D(dst, dp, host.data(), 83, 71, rows, hipMemcpyHostToDevice) ==
          hipErrorStreamCaptureUnsupported);
    CHECK(hipStreamEndCapture(stream, &graph) == hipErrorStreamCaptureInvalidated);
    CHECK(!hipStreamDestroy(stream));
    CHECK(hipMemset2DAsync(dst, dp, 0, width, rows, stream) == hipErrorInvalidResourceHandle);
    CHECK(!hipFree(dst));
    CHECK(!hipFree(src));
    std::puts("Pitched asynchronous copies, fills and graph replay passed");
}
