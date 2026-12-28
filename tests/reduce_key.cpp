// A CPU fold over adjacent keys checks the order, count and every aggregate.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <rocprim/device/device_reduce_by_key.hpp>
#include <rocprim/rocprim.hpp>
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
    explicit Buffer(size_t size) { CHECK(hipMallocManaged(&ptr, size * sizeof(T)) == hipSuccess); }
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

template <class K, class T, class Count>
void verify(const K* keys, const T* values, size_t size, const K* unique, const T* sums,
            Count total) {
    size_t runs = 0;
    for (size_t i = 0; i < size;) {
        K key = keys[i];
        T sum = 0;
        do {
            sum += values[i++];
        } while (i < size && keys[i] == key);
        CHECK(key == unique[runs] && sum == sums[runs]);
        ++runs;
    }
    CHECK(total == Count(runs));
}

template <class K, class T, class Count> void check(size_t n, hipStream_t stream) {
    Buffer<K> k(n + 2), out(n + 2);
    Buffer<T> x(n + 2), sums(n + 2);
    Buffer<Count> count(3);
    const K* keys = n ? k.ptr + 1 : nullptr;
    const T* values = n ? x.ptr + 1 : nullptr;
    K* dst = n ? out.ptr + 1 : nullptr;
    T* result = n ? sums.ptr + 1 : nullptr;
    size_t bytes = 0;
    CHECK(rocprim::reduce_by_key(nullptr, bytes, keys, values, n, dst, result, count.ptr + 1) ==
          hipSuccess);
    CHECK(bytes > 0 && bytes % 4 == 0);
    Buffer<unsigned> scratch(bytes / 4 + 2);
    scratch.ptr[0] = scratch.ptr[bytes / 4 + 1] = 0xabcde123u;
    std::vector<K> keyData(n);
    std::vector<T> data(n);
    for (size_t i = 0; i < n; ++i) {
        keyData[i] = K(int((i / 41) % 5) - 2);
        if constexpr (std::is_same_v<T, float>)
            data[i] = float(int(i % 17) - 7) * 0.125f;
        else if constexpr (std::is_unsigned_v<T>)
            data[i] = unsigned(i) * 0x9e3779b9u + 7u;
        else
            data[i] = int(i % 19) - 11;
    }
    std::copy(keyData.begin(), keyData.end(), k.ptr + 1);
    std::copy(data.begin(), data.end(), x.ptr + 1);
    std::fill_n(out.ptr, n + 2, K(36));
    std::fill_n(sums.ptr, n + 2, T(42));
    std::fill_n(count.ptr, 3, Count(-1));
    const bool debug = n == 257;
    CHECK(rocprim::reduce_by_key<rocprim::default_config>(
              scratch.ptr + 1, bytes, keys, values, n, dst, result, count.ptr + 1,
              rocprim::plus<T>{}, rocprim::equal_to<K>{}, stream, debug) == hipSuccess);
    if (debug)
        CHECK(hipStreamQuery(stream) == hipSuccess);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    verify(keyData.data(), data.data(), n, dst, result, count.ptr[1]);
    CHECK(std::equal(keyData.begin(), keyData.end(), k.ptr + 1));
    CHECK(std::equal(data.begin(), data.end(), x.ptr + 1));
    CHECK(count.ptr[0] == Count(-1) && count.ptr[2] == Count(-1));
    CHECK(out.ptr[0] == K(36) && sums.ptr[0] == T(42));
    for (size_t i = size_t(count.ptr[1]) + 1; i < n + 2; ++i)
        CHECK(out.ptr[i] == K(36) && sums.ptr[i] == T(42));
    CHECK(scratch.ptr[0] == 0xabcde123u && scratch.ptr[bytes / 4 + 1] == 0xabcde123u);
}

void replay(hipStream_t stream) {
    constexpr size_t n = 65537;
    Buffer<unsigned> keys(n), unique(6);
    Buffer<float> input(n), output(6);
    Buffer<size_t> count(1);
    size_t bytes = 0;
    CHECK(rocprim::reduce_by_key(nullptr, bytes, keys.ptr, input.ptr, n, unique.ptr, output.ptr,
                                 count.ptr) == hipSuccess);
    Buffer<unsigned> scratch(bytes / 4);
    size_t shortBytes = bytes - 1;
    CHECK(rocprim::reduce_by_key(scratch.ptr, shortBytes, keys.ptr, input.ptr, n, unique.ptr,
                                 output.ptr, count.ptr) == hipErrorInvalidValue);
    CHECK(rocprim::reduce_by_key(scratch.ptr, bytes, keys.ptr + 1, input.ptr, n, unique.ptr,
                                 output.ptr, count.ptr) == hipErrorInvalidValue);
    CHECK(rocprim::reduce_by_key(scratch.ptr, bytes, keys.ptr, input.ptr, n, keys.ptr, output.ptr,
                                 count.ptr) == hipErrorInvalidValue);
    CHECK(rocprim::reduce_by_key(scratch.ptr, bytes, keys.ptr, input.ptr, n, unique.ptr, input.ptr,
                                 count.ptr) == hipErrorInvalidValue);
    CHECK(rocprim::reduce_by_key(scratch.ptr, bytes, keys.ptr, input.ptr, n, unique.ptr, output.ptr,
                                 unique.ptr) == hipErrorInvalidValue);
    CHECK(rocprim::reduce_by_key(nullptr, shortBytes, keys.ptr, input.ptr, SIZE_MAX, unique.ptr,
                                 output.ptr, count.ptr) == hipErrorInvalidValue);

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    count.ptr[0] = SIZE_MAX;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(rocprim::reduce_by_key(scratch.ptr, bytes, keys.ptr, input.ptr, n, unique.ptr, output.ptr,
                                 count.ptr, rocprim::plus<>{}, rocprim::equal_to<>{},
                                 stream) == hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(count.ptr[0] == SIZE_MAX);
    for (unsigned runs : {6u, 1u, 4u}) {
        constexpr size_t ends[] = {1, 128, 255, 256, 65536, n};
        size_t begin = 0;
        for (unsigned r = 0; r < runs; ++r) {
            size_t end = r + 1 == runs ? n : ends[r];
            std::fill(keys.ptr + begin, keys.ptr + end, r % 2);
            begin = end;
        }
        for (size_t i = 0; i < n; ++i)
            input.ptr[i] = float(int(i % 13) - int(runs)) * 0.25f;
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(count.ptr[0] == runs);
        verify(keys.ptr, input.ptr, n, unique.ptr, output.ptr, count.ptr[0]);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
}
} // namespace

int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (size_t n : {0, 1, 127, 128, 129, 256, 257, 32769}) {
        check<int, float, unsigned>(n, nullptr);
        check<unsigned, int, size_t>(n, stream);
        check<int, unsigned, int>(n, stream);
    }
    replay(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocPRIM reduce-by-key and graph replay matched CPU folds");
}
