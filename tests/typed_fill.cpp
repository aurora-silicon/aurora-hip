// Check all bytes including row padding, then change the guards between replays.
#include <hip/hip_runtime.h>
#include <array>
#include <cstdio>
#include <cstring>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)
#define OK(x) CHECK((x) == hipSuccess)

int main() {
    constexpr size_t pitch = 128, rows = 9;
    std::array<unsigned char, pitch * rows> actual{}, ref{};
    unsigned char* p{};
    OK(hipMalloc(&p, actual.size()));
    hipStream_t stream{};
    OK(hipStreamCreate(&stream));
    OK(hipMemsetD8(p, 0x39, actual.size()));
    ref.fill(0x39);
    auto set = [&](size_t at, auto value, size_t count, size_t height = 1) {
        for (size_t row = 0; row < height; ++row)
            for (size_t j = 0; j < count; ++j)
                std::memcpy(ref.data() + at + pitch*row + j*sizeof(value), &value, sizeof(value));
    };
    OK(hipMemsetD16(p + 2, 0xf123, 13));
    set(2, uint16_t(0xf123), 13);
    OK(hipMemsetD32(p + 32, -123456, 5));
    set(32, -123456, 5);
    OK(hipMemsetD2D8(p + 55, pitch, 0xa5, 7, rows));
    set(55, uint8_t(0xa5), 7, rows);
    OK(hipMemsetD2D16(p + 66, pitch, 0x33ef, 7, rows));
    set(66, uint16_t(0x33ef), 7, rows);
    OK(hipMemsetD2D32(p + 84, pitch, 0xabc123efu, 8, rows));
    set(84, 0xabc123efu, 8, rows);
    OK(hipMemsetD16Async(p + 118, 0x7e81, 3, stream));
    set(118, uint16_t(0x7e81), 3);
    OK(hipStreamSynchronize(stream));
    OK(hipMemcpy(actual.data(), p, actual.size(), hipMemcpyDeviceToHost));
    CHECK(actual == ref);
#ifndef __HIP_PLATFORM_AMD__
    CHECK(hipMemsetD16(p + 1, 2, 3) == hipErrorInvalidValue);
    CHECK(hipMemsetD32(p, 2, SIZE_MAX / 4 + 1) == hipErrorInvalidValue);
    CHECK(hipMemsetD2D16(p, 15, 2, 6, 3) == hipErrorInvalidValue);
    CHECK(hipMemsetD2D32Async(p, pitch, 2, 33, 1, stream) == hipErrorInvalidValue);
    CHECK(hipMemsetD2D16Async(p + 2, pitch, 2, 64, rows, stream) == hipErrorInvalidValue);
    OK(hipMemsetD32(nullptr, 5, 0));
#endif
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    OK(hipMemsetD8Async(p, 0xa9, 12, stream));
    OK(hipMemsetD16Async(p + 12, 0x20ef, 6, stream));
    OK(hipMemsetD32Async(p + 24, -12345, 4, stream));
    OK(hipMemsetD2D8Async(p + 40, pitch, 0xab, 12, rows, stream));
    // The installed AMD runtime records pitched D16/D32 as byte fills
    // during capture. Exercise the same calls directly there.
#ifndef __HIP_PLATFORM_AMD__
    OK(hipMemsetD2D16Async(p + 52, pitch, 0xabcd, 14, rows, stream));
    OK(hipMemsetD2D32Async(p + 80, pitch, 0xf1234567u, 10, rows, stream));
#endif
    OK(hipStreamEndCapture(stream, &graph));
    OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    OK(hipGraphDestroy(graph));
    for (unsigned char guard : {0x21, 0x42}) {
        OK(hipMemsetAsync(p, guard, actual.size(), stream));
        OK(hipGraphLaunch(exec, stream));
#ifdef __HIP_PLATFORM_AMD__
        OK(hipMemsetD2D16Async(p + 52, pitch, 0xabcd, 14, rows, stream));
        OK(hipMemsetD2D32Async(p + 80, pitch, 0xf1234567u, 10, rows, stream));
#endif
        OK(hipStreamSynchronize(stream));
        OK(hipMemcpy(actual.data(), p, actual.size(), hipMemcpyDeviceToHost));
        ref.fill(guard);
        set(0, uint8_t(0xa9), 12);
        set(12, uint16_t(0x20ef), 6);
        set(24, -12345, 4);
        set(40, uint8_t(0xab), 12, rows);
        set(52, uint16_t(0xabcd), 14, rows);
        set(80, 0xf1234567u, 10, rows);
        for (size_t i = 0; i < actual.size(); ++i)
            if (actual[i] != ref[i]) {
                std::fprintf(stderr, "byte %zu got %02x expected %02x\n", i, actual[i], ref[i]);
                return 1;
            }
    }
    OK(hipGraphExecDestroy(exec));
    OK(hipStreamDestroy(stream));
    OK(hipFree(p));
    std::puts("Typed fills, byte pitches and graph replay passed");
}
