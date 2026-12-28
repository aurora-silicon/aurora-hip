// Compare ordered runs with a host encoder. Use separately guarded subviews
// for each device array and reuse the same workspace across input patterns.
#include <rocprim/device/device_run_length_encode.hpp>
#include <rocprim/rocprim.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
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
    explicit Buffer(size_t count) {
        CHECK(hipMallocManaged(&data, count * sizeof(T)) == hipSuccess);
    }
    ~Buffer() { CHECK(hipFree(data) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

template <class Key, class Count, class Total>
void verify(const Key* input, unsigned size, const Key* keys, const Count* counts, Total total) {
    unsigned runs = 0;
    for (unsigned begin = 0; begin < size;) {
        unsigned end = begin + 1;
        while (end < size && input[end] == input[begin])
            ++end;
        CHECK(keys[runs] == input[begin]);
        CHECK(counts[runs] == Count(end - begin));
        ++runs;
        begin = end;
    }
    CHECK(total == Total(runs));
}

template <class Key, class Count, class Total> void check(unsigned size, hipStream_t stream) {
    Buffer<Key> source(size + 2), unique(size + 2);
    Buffer<Count> lengths(size + 2);
    Buffer<Total> total(3);
    const Key* input = size ? source.data + 1 : nullptr;
    Key* keys = size ? unique.data + 1 : nullptr;
    Count* counts = size ? lengths.data + 1 : nullptr;
    size_t bytes = 0;
    CHECK(rocprim::run_length_encode(nullptr, bytes, input, size, keys, counts, total.data + 1) ==
          hipSuccess);
    size_t uniqueBytes = 0;
    CHECK(rocprim::unique(nullptr, uniqueBytes, input, keys, total.data + 1, size) == hipSuccess);
    CHECK(uniqueBytes > 0 && uniqueBytes <= bytes);
    CHECK(bytes >= 4 && bytes % 4 == 0);
    Buffer<unsigned> scratch(bytes / 4 + 2);
    scratch.data[0] = scratch.data[bytes / 4 + 1] = 0xcafef00du;
    for (unsigned pattern = 0; pattern < 3; ++pattern) {
        std::vector<Key> values(size);
        for (unsigned i = 0; i < size; ++i) {
            if (pattern == 0)
                values[i] = Key(-9);
            else if (pattern == 1)
                values[i] = Key(i % 2 ? -1 : 0);
            else
                values[i] = Key(int((i / 137u) % 5u) - 2);
        }
        source.data[0] = source.data[size + 1] = Key(38);
        std::copy(values.begin(), values.end(), source.data + 1);
        std::fill_n(unique.data, size + 2, Key(51));
        std::fill_n(lengths.data, size + 2, Count(-1));
        std::fill_n(total.data, 3, Total(-1));
        const bool debug = size == 257;
        CHECK(rocprim::run_length_encode<rocprim::default_config>(
                  scratch.data + 1, bytes, input, size, keys, counts, total.data + 1, stream,
                  debug) == hipSuccess);
        if (debug)
            CHECK(hipStreamQuery(stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        verify(values.data(), size, keys, counts, total.data[1]);
        CHECK(std::equal(values.begin(), values.end(), source.data + 1));
        CHECK(source.data[0] == Key(38) && source.data[size + 1] == Key(38));
        CHECK(total.data[0] == Total(-1) && total.data[2] == Total(-1));
        CHECK(unique.data[0] == Key(51) && lengths.data[0] == Count(-1));
        for (unsigned i = unsigned(total.data[1]) + 1; i < size + 2; ++i) {
            CHECK(unique.data[i] == Key(51));
            CHECK(lengths.data[i] == Count(-1));
        }
        std::vector<Key> expected;
        std::unique_copy(values.begin(), values.end(), std::back_inserter(expected));
        std::fill_n(unique.data, size + 2, Key(51));
        total.data[1] = Total(-1);
        CHECK(rocprim::unique(scratch.data + 1, uniqueBytes, input, keys, total.data + 1, size,
                              rocprim::equal_to<Key>{}, stream, debug) == hipSuccess);
        if (debug)
            CHECK(hipStreamQuery(stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(total.data[1] == Total(expected.size()));
        CHECK(std::equal(expected.begin(), expected.end(), unique.data + 1));
        CHECK(unique.data[0] == Key(51) && unique.data[expected.size() + 1] == Key(51));
        CHECK(total.data[0] == Total(-1) && total.data[2] == Total(-1));
        CHECK(scratch.data[0] == 0xcafef00du && scratch.data[bytes / 4 + 1] == 0xcafef00du);
    }
}

void replay(hipStream_t stream) {
    constexpr unsigned size = 65537;
    Buffer<int> input(size), keys(6), counts(6), total(1);
    size_t bytes = 0;
    CHECK(rocprim::run_length_encode(nullptr, bytes, input.data, size, keys.data, counts.data,
                                     total.data) == hipSuccess);
    CHECK(bytes == (size + 257 + 2 + 1) * sizeof(unsigned));
    Buffer<unsigned> scratch(bytes / 4);
    auto encode = [&](void* tmp, size_t available, const int* values, int* out, int* lengths,
                      int* runs) {
        return rocprim::run_length_encode(tmp, available, values, size, out, lengths, runs, stream);
    };
    CHECK(encode(scratch.data, bytes - 1, input.data, keys.data, counts.data, total.data) ==
          hipErrorInvalidValue);
    CHECK(encode(scratch.data + 1, bytes, input.data, keys.data, counts.data, total.data) ==
          hipErrorInvalidValue);
    CHECK(encode(scratch.data, bytes, input.data + 1, keys.data, counts.data, total.data) ==
          hipErrorInvalidValue);
    CHECK(encode(scratch.data, bytes, input.data, input.data, counts.data, total.data) ==
          hipErrorInvalidValue);
    CHECK(encode(scratch.data, bytes, input.data, keys.data, keys.data, total.data) ==
          hipErrorInvalidValue);
    CHECK(encode(scratch.data, bytes, input.data, keys.data, counts.data, counts.data) ==
          hipErrorInvalidValue);
    CHECK(encode(scratch.data, bytes, input.data, keys.data, counts.data, nullptr) ==
          hipErrorInvalidValue);
    CHECK(rocprim::run_length_encode(nullptr, bytes, input.data, UINT32_MAX, keys.data, counts.data,
                                     total.data) == hipErrorInvalidValue);

    Buffer<int> compact(6);
    Buffer<size_t> compactTotal(1);
    size_t uniqueBytes = 0;
    CHECK(rocprim::unique(nullptr, uniqueBytes, input.data, compact.data, compactTotal.data,
                          size) == hipSuccess);
    CHECK(uniqueBytes > 0 && uniqueBytes <= bytes);
    size_t shortBytes = uniqueBytes - 1;
    CHECK(rocprim::unique(scratch.data, shortBytes, input.data, compact.data, compactTotal.data,
                          size) == hipErrorInvalidValue);
    CHECK(rocprim::unique(scratch.data, uniqueBytes, input.data, input.data, compactTotal.data,
                          size) == hipErrorInvalidValue);
    CHECK(rocprim::unique(nullptr, shortBytes, input.data, compact.data, compactTotal.data,
                          SIZE_MAX) == hipErrorInvalidValue);

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    Buffer<size_t> emptyTotal(1);
    int* empty = nullptr;
    total.data[0] = -1;
    emptyTotal.data[0] = SIZE_MAX;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(encode(scratch.data, bytes, input.data, keys.data, counts.data, total.data) ==
          hipSuccess);
    CHECK(rocprim::run_length_encode(scratch.data, bytes, empty, 0, empty, empty, emptyTotal.data,
                                     stream) == hipSuccess);
    CHECK(rocprim::unique(scratch.data, uniqueBytes, input.data, compact.data, compactTotal.data,
                          size, rocprim::equal_to<>{}, stream) == hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(total.data[0] == -1 && emptyTotal.data[0] == SIZE_MAX);
    for (unsigned runs : {6u, 1u, 3u}) {
        // Split at scan boundaries. The last run is a singleton for
        // the six-run case. Equal values in separated runs stay separate.
        constexpr unsigned ends[] = {1, 128, 255, 256, 65536, size};
        unsigned start = 0;
        for (unsigned r = 0; r < runs; ++r) {
            unsigned end = r + 1 == runs ? size : ends[r];
            std::fill(input.data + start, input.data + end, r % 2 ? -23 : 19);
            start = end;
        }
        emptyTotal.data[0] = SIZE_MAX;
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(total.data[0] == int(runs) && emptyTotal.data[0] == 0);
        verify(input.data, size, keys.data, counts.data, total.data[0]);
        CHECK(compactTotal.data[0] == runs);
        CHECK(std::equal(keys.data, keys.data + runs, compact.data));
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
}
} // namespace

int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (unsigned size : {0u, 1u, 2u, 127u, 128u, 129u, 255u, 256u, 257u, 65537u}) {
        check<int, int, size_t>(size, nullptr);
        check<unsigned, size_t, unsigned>(size, stream);
    }
    replay(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocPRIM run lengths, unique and replay matched CPU encoding");
}
