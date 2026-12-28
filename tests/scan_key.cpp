// Compare against sequential segment prefixes and replay the same graph
// after changing the locations of the segment boundaries.
#include <rocprim/device/device_scan_by_key.hpp>
#include <rocprim/rocprim.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {
template <class T> struct Buffer {
    T* ptr{};
    explicit Buffer(size_t n) { CHECK(hipMallocManaged(&ptr, n * sizeof(T)) == hipSuccess); }
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

template <class K, class T>
void verify(const K* keys, const T* input, const T* output, size_t n, T initial, bool exclusive) {
    T sum = initial;
    for (size_t i = 0; i < n; ++i) {
        if (i && keys[i] != keys[i - 1])
            sum = initial;
        const T before = sum;
        sum += input[i];
        if (output[i] != (exclusive ? before : sum)) {
            std::fprintf(stderr, "length %zu index %zu exclusive %d expected %g got %g\n", n, i,
                         exclusive, double(exclusive ? before : sum), double(output[i]));
            std::exit(1);
        }
    }
}

template <class K, class T> void check(size_t n, bool inplace, hipStream_t stream) {
    Buffer<K> k(n + 2);
    Buffer<T> x(n + 2), y(n + 2);
    const K* keys = k.ptr + 1;
    const T* input = x.ptr + 1;
    T* output = (inplace ? x.ptr : y.ptr) + 1;
    const T initial = std::is_same_v<T, float> ? T(-1.25f) : T(-13);
    size_t bytes = 0, other = 0;
    CHECK(rocprim::inclusive_scan_by_key(nullptr, bytes, keys, input, output, n) == hipSuccess);
    CHECK(rocprim::exclusive_scan_by_key(nullptr, other, keys, input, output, initial, n) ==
          hipSuccess);
    CHECK(bytes > 0 && bytes == other);
    Buffer<unsigned> scratch(bytes / 4 + 2);
    scratch.ptr[0] = scratch.ptr[bytes / 4 + 1] = 0xabc12345u;
    std::vector<T> values(n);
    for (size_t i = 0; i < n; ++i) {
        // A single long run traverses more than 128 full workgroups.
        // The remaining keys return to earlier values within one block.
        k.ptr[i + 1] = i < 17000 && n > 17000 ? K(-9) : K(int(i / 37 % 3) - 1);
        if constexpr (std::is_same_v<T, float>)
            values[i] = float(int(i % 17) - 7) * 0.125f;
        else if constexpr (std::is_unsigned_v<T>)
            values[i] = unsigned(i) * 0x9e3779b9u + 17u;
        else
            values[i] = int(i % 17) - 7;
    }
    for (bool exclusive : {false, true}) {
        std::copy(values.begin(), values.end(), x.ptr + 1);
        output[-1] = output[n] = T(54);
        const bool debug = n == 129;
        if (exclusive)
            CHECK(rocprim::exclusive_scan_by_key(
                      scratch.ptr + 1, bytes, keys, input, output, initial, n, rocprim::plus<T>{},
                      rocprim::equal_to<K>{}, stream, debug) == hipSuccess);
        else
            CHECK(rocprim::inclusive_scan_by_key<rocprim::default_config>(
                      scratch.ptr + 1, bytes, keys, input, output, n, rocprim::plus<>{},
                      rocprim::equal_to<>{}, stream, debug) == hipSuccess);
        if (debug)
            CHECK(hipStreamQuery(stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        verify(keys, values.data(), output, n, exclusive ? initial : T(0), exclusive);
        if (!inplace)
            CHECK(std::equal(values.begin(), values.end(), input));
        CHECK(output[-1] == T(54) && output[n] == T(54));
        CHECK(scratch.ptr[0] == 0xabc12345u && scratch.ptr[bytes / 4 + 1] == 0xabc12345u);
    }
}

void replay(hipStream_t stream) {
    constexpr size_t n = 32769;
    Buffer<unsigned> keys(n), x(n), y(n), z(n);
    size_t bytes = 0;
    CHECK(rocprim::inclusive_scan_by_key(nullptr, bytes, keys.ptr, x.ptr, y.ptr, n) == hipSuccess);
    Buffer<unsigned> scratch(bytes / 4);
    size_t shortBytes = bytes - 1;
    CHECK(rocprim::inclusive_scan_by_key(scratch.ptr, shortBytes, keys.ptr, x.ptr, y.ptr, n) ==
          hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan_by_key(scratch.ptr, bytes, keys.ptr, x.ptr, keys.ptr, n) ==
          hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan_by_key(scratch.ptr, bytes, keys.ptr, x.ptr, x.ptr + 1, n - 1) ==
          hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan_by_key(scratch.ptr, bytes, keys.ptr + 1, x.ptr, y.ptr, n) ==
          hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan_by_key(scratch.ptr, bytes, keys.ptr, x.ptr, y.ptr, SIZE_MAX) ==
          hipErrorInvalidValue);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    y.ptr[0] = 13;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(rocprim::inclusive_scan_by_key(scratch.ptr, bytes, keys.ptr, x.ptr, y.ptr, n,
                                         rocprim::plus<unsigned>{}, rocprim::equal_to<unsigned>{},
                                         stream) == hipSuccess);
    CHECK(rocprim::exclusive_scan_by_key(scratch.ptr, bytes, keys.ptr, x.ptr, z.ptr, 9u, n,
                                         rocprim::plus<unsigned>{}, rocprim::equal_to<unsigned>{},
                                         stream) == hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(y.ptr[0] == 13);
    for (unsigned width : {1u, 128u, 257u, 65536u}) {
        for (size_t i = 0; i < n; ++i) {
            keys.ptr[i] = (i / width) % 2;
            x.ptr[i] = unsigned(i % 19) + 1;
        }
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        verify(keys.ptr, x.ptr, y.ptr, n, 0u, false);
        verify(keys.ptr, x.ptr, z.ptr, n, 9u, true);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
}
} // namespace
int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (size_t n : {0, 1, 127, 128, 129, 257, 16384, 32769}) {
        check<int, float>(n, true, stream);
        check<unsigned, int>(n, false, nullptr);
        check<unsigned, unsigned>(n, true, stream);
    }
    replay(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocPRIM scan-by-key prefixes and replay matched CPU references");
}
