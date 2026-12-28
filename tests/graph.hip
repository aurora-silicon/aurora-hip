// Capture transfers and compute, then replay against changing device data.
// A failure in the last node must also prevent earlier writes from running.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

__global__ void transform(const unsigned* input, unsigned* output, unsigned n, unsigned factor) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        output[i + 1u] += input[i] * factor + i;
}

#define EXPECT(call, expected)                                                                     \
    do {                                                                                           \
        hipError_t err = (call);                                                                   \
        if (err != (expected)) {                                                                   \
            std::fprintf(stderr, "%s: got %s, expected %s\n", #call, hipGetErrorString(err),       \
                         #expected);                                                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
#define CHECK(call) EXPECT(call, hipSuccess)
#define REQUIRE(expr)                                                                              \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int main() {
    constexpr unsigned n = 1029, grid = (n + 63) / 64;
    constexpr size_t bytes = n * sizeof(unsigned);
    constexpr size_t padded = (n + 2) * sizeof(unsigned);
    std::vector<unsigned> host(n), result(n + 2);
    unsigned *src = nullptr, *dst = nullptr;
    hipStream_t producer{}, consumer{};
    hipStreamCaptureStatus state{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamCreate(&producer));
    CHECK(hipStreamCreate(&consumer));
    CHECK(hipMalloc(&src, bytes));
    CHECK(hipMalloc(&dst, padded));
    CHECK(hipMemset(src, 0, bytes));
    CHECK(hipMemset(dst, 0x7b, padded));

    CHECK(hipStreamIsCapturing(producer, &state));
    REQUIRE(state == hipStreamCaptureStatusNone);
    CHECK(hipStreamBeginCapture(producer, hipStreamCaptureModeGlobal));
    CHECK(hipStreamIsCapturing(producer, &state));
    REQUIRE(state == hipStreamCaptureStatusActive);
    CHECK(hipMemsetAsync(dst, 0x12, padded, producer));
    CHECK(hipMemcpyAsync(dst + 1, src, bytes, hipMemcpyDeviceToDevice, producer));
    unsigned factor = 7;
    CHECK(hipLaunchKernelGGL(transform, grid, 64, 0, producer, src, dst, n, factor));
    factor = 100;
    CHECK(hipStreamEndCapture(producer, &graph));
    CHECK(hipStreamIsCapturing(producer, &state));
    REQUIRE(state == hipStreamCaptureStatusNone);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(hipGraphDestroy(graph));

    // Recording and instantiation must leave memory untouched.
    CHECK(hipMemcpy(result.data(), dst, padded, hipMemcpyDeviceToHost));
    for (auto value : result)
        REQUIRE(value == 0x7b7b7b7bu);

    for (unsigned pass = 0; pass < 4; ++pass) {
        hipStream_t stream = pass % 2 ? producer : consumer;
        for (unsigned i = 0; i < n; ++i)
            host[i] = factor * (pass + 1) + 3 * i;
        CHECK(hipMemcpy(src, host.data(), bytes, hipMemcpyHostToDevice));
        CHECK(hipMemset(dst, 0, padded));
        CHECK(hipGraphLaunch(exec, stream));
        if (pass == 3)
            CHECK(hipGraphExecDestroy(exec));
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipMemcpy(result.data(), dst, padded, hipMemcpyDeviceToHost));
        REQUIRE(result.front() == 0x12121212u && result.back() == 0x12121212u);
        for (unsigned i = 0; i < n; ++i) {
            unsigned expected = 8 * host[i] + i; // Copy plus captured factor 7.
            if (result[i + 1] != expected) {
                std::fprintf(stderr, "pass %u element %u: got %u, expected %u\n", pass, i,
                             result[i + 1], expected);
                return 1;
            }
        }
    }

    // The fill is valid but the subsequent kernel loses its input before
    // launch. Check after a blocking read so a partially queued fill is visible.
    CHECK(hipMemset(dst, 0x5a, padded));
    CHECK(hipStreamBeginCapture(producer, hipStreamCaptureModeGlobal));
    CHECK(hipMemsetAsync(dst, 0, padded, producer));
    CHECK(hipLaunchKernelGGL(transform, grid, 64, 0, producer, src, dst, n, factor));
    CHECK(hipStreamEndCapture(producer, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(hipGraphDestroy(graph));
    CHECK(hipFree(src));
    EXPECT(hipGraphLaunch(exec, consumer), hipErrorInvalidDevicePointer);
    CHECK(hipGraphExecDestroy(exec));
    CHECK(hipMemcpy(result.data(), dst, padded, hipMemcpyDeviceToHost));
    for (auto value : result)
        REQUIRE(value == 0x5a5a5a5au);

    CHECK(hipStreamBeginCapture(producer, hipStreamCaptureModeGlobal));
    CHECK(hipMemsetAsync(dst, 0, padded, producer));
    EXPECT(hipStreamSynchronize(producer), hipErrorStreamCaptureUnsupported);
    CHECK(hipStreamIsCapturing(producer, &state));
    REQUIRE(state == hipStreamCaptureStatusInvalidated);
    EXPECT(hipStreamEndCapture(producer, &graph), hipErrorStreamCaptureInvalidated);
    REQUIRE(graph == nullptr);
    CHECK(hipStreamIsCapturing(producer, &state));
    REQUIRE(state == hipStreamCaptureStatusNone);
    CHECK(hipStreamSynchronize(producer));
    CHECK(hipMemcpy(result.data(), dst, padded, hipMemcpyDeviceToHost));
    for (auto value : result)
        REQUIRE(value == 0x5a5a5a5au);

    CHECK(hipFree(dst));
    CHECK(hipStreamDestroy(consumer));
    CHECK(hipStreamDestroy(producer));
    std::puts("graph capture, replay, lifetime and preflight checks passed");
}
