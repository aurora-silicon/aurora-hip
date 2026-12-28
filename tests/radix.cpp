// Sort input positions with the standard library. Distinct positions
// expose unstable partitions even when multiple full keys are identical.
#include <rocprim/device/device_radix_sort.hpp>
#include <rocprim/rocprim.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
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
    T* data{};
    explicit Buffer(size_t size) { CHECK(hipMallocManaged(&data, size * sizeof(T)) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(data) == hipSuccess); }
};

template <class T>
std::vector<unsigned> order(const T* keys, unsigned n, unsigned begin, unsigned end) {
    std::vector<unsigned> ids(n);
    std::iota(ids.begin(), ids.end(), 0u);
    const unsigned mask = unsigned((uint64_t(1) << (end - begin)) - 1);
    auto digit = [=](T key) {
        unsigned bits = static_cast<unsigned>(key);
        if constexpr (std::is_signed_v<T>)
            bits ^= 0x80000000u;
        return (bits >> begin) & mask;
    };
    std::stable_sort(ids.begin(), ids.end(), [&](unsigned a, unsigned b) {
        if (begin == 0 && end == 32)
            return keys[a] < keys[b];
        return digit(keys[a]) < digit(keys[b]);
    });
    return ids;
}

template <class T> T makeKey(unsigned i) {
    if (i % 19 == 0)
        return std::numeric_limits<T>::min();
    if (i % 23 == 0)
        return std::numeric_limits<T>::max();
    return T(int((i * 73) % 101) - 55);
}

template <class Key, class Value>
void check(unsigned n, unsigned begin, unsigned end, hipStream_t stream) {
    Buffer<Key> x(n + 2), y(n + 2);
    Buffer<Value> values(n + 2), sorted(n + 2);
    std::vector<Key> input(n);
    for (unsigned i = 0; i < n; ++i) {
        input[i] = x.data[i + 1] = makeKey<Key>(i);
        values.data[i + 1] = Value(i);
    }
    const Key* keys = n ? x.data + 1 : nullptr;
    Key* result = n ? y.data + 1 : nullptr;
    const Value* source = n ? values.data + 1 : nullptr;
    Value* output = n ? sorted.data + 1 : nullptr;
    const auto ids = order(keys, n, begin, end);
    size_t keyBytes = 0, pairBytes = 0;
    CHECK(rocprim::radix_sort_keys(nullptr, keyBytes, keys, result, n, begin, end) == hipSuccess);
    CHECK(rocprim::radix_sort_pairs(nullptr, pairBytes, keys, result, source, output, size_t(n),
                                    begin, end) == hipSuccess);
    CHECK(pairBytes >= keyBytes && keyBytes > 0 && pairBytes % 4 == 0);
    Buffer<unsigned> scratch(pairBytes / 4 + 2);
    const bool debug = n == 257;
    for (bool pairs : {false, true}) {
        size_t bytes = pairs ? pairBytes : keyBytes;
        scratch.data[0] = scratch.data[bytes / 4 + 1] = 0xdeadbeefu;
        std::fill_n(y.data, n + 2, Key(83));
        std::fill_n(sorted.data, n + 2, Value(93));
        if (pairs)
            CHECK(rocprim::radix_sort_pairs<rocprim::default_config>(
                      scratch.data + 1, bytes, keys, result, source, output, size_t(n), begin, end,
                      stream, debug) == hipSuccess);
        else
            CHECK(rocprim::radix_sort_keys(scratch.data + 1, bytes, keys, result, n, begin, end,
                                           stream, debug) == hipSuccess);
        if (debug)
            CHECK(hipStreamQuery(stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(scratch.data[0] == 0xdeadbeefu && scratch.data[bytes / 4 + 1] == 0xdeadbeefu);
        CHECK(y.data[0] == Key(83) && y.data[n + 1] == Key(83));
        CHECK(sorted.data[0] == Value(93) && sorted.data[n + 1] == Value(93));
        for (unsigned i = 0; i < n; ++i) {
            CHECK(keys[i] == input[i] && source[i] == Value(i));
            CHECK(result[i] == input[ids[i]]);
            CHECK(output[i] == (pairs ? Value(ids[i]) : Value(93)));
        }
    }
}

void replay(hipStream_t stream) {
    constexpr unsigned n = 65537, begin = 3, end = 8;
    Buffer<int> input(n), keys(n);
    Buffer<unsigned> values(n), out(n);
    size_t bytes = 0;
    CHECK(rocprim::radix_sort_pairs(nullptr, bytes, input.data, keys.data, values.data, out.data, n,
                                    begin, end) == hipSuccess);
    Buffer<unsigned> scratch(bytes / 4);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    keys.data[0] = 12345;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(rocprim::radix_sort_pairs(scratch.data, bytes, input.data, keys.data, values.data,
                                    out.data, n, begin, end, stream) == hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(keys.data[0] == 12345);
    for (unsigned pass = 1; pass <= 2; ++pass) {
        for (unsigned i = 0; i < n; ++i) {
            input.data[i] = makeKey<int>(i * pass + pass);
            values.data[i] = i + pass;
        }
        auto ids = order(input.data, n, begin, end);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        for (unsigned i = 0; i < n; ++i) {
            CHECK(keys.data[i] == makeKey<int>(ids[i] * pass + pass));
            CHECK(out.data[i] == ids[i] + pass);
        }
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
}

void validation() {
    Buffer<int> x(4), y(4), v(4), w(4);
    size_t bytes = 0;
    CHECK(rocprim::radix_sort_keys(nullptr, bytes, x.data, y.data, -1) == hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_keys(nullptr, bytes, x.data, y.data, 4, 4, 4) ==
          hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_keys(nullptr, bytes, x.data, y.data, 4, 6, 3) ==
          hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_keys(nullptr, bytes, x.data, y.data, 4, 0, 33) ==
          hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_pairs(nullptr, bytes, x.data, y.data, v.data, w.data, 4) ==
          hipSuccess);
    Buffer<unsigned> scratch(bytes / 4);
    size_t shortBytes = bytes - 1;
    CHECK(rocprim::radix_sort_pairs(scratch.data, shortBytes, x.data, y.data, v.data, w.data, 4) ==
          hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_pairs(scratch.data, bytes, x.data, y.data, v.data, w.data + 1, 4) ==
          hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_pairs(scratch.data, bytes, x.data, y.data, v.data, y.data, 4) ==
          hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_keys(scratch.data, bytes, x.data, x.data, 4) == hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_keys(scratch.data + 1, bytes, x.data, y.data, 4, 0, 33) ==
          hipErrorInvalidValue);
    CHECK(rocprim::radix_sort_keys(scratch.data, bytes, scratch.data, scratch.data + 4, 4) ==
          hipErrorInvalidValue);
}
} // namespace

int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    validation();
    check<int, unsigned>(0, 0, 32, nullptr);
    check<unsigned, float>(1, 4, 13, stream);
    check<int, int>(257, 31, 32, stream);
    check<unsigned, unsigned>(256, 7, 13, nullptr);
    check<int, float>(259, 28, 32, stream);
    check<int, unsigned>(1025, 0, 32, stream);
    check<unsigned, float>(513, 0, 32, nullptr);
    replay(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocPRIM radix keys, pairs and replay matched stable CPU ordering");
}
