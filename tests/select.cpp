// Compare the flag overload against a sequential filter. Reuse a captured
// graph with different flags to check that the ranks are recomputed.
#include <cstdio>
#include <cstdlib>
#include <rocprim/device/device_select.hpp>
#include <rocprim/rocprim.hpp>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {
template <class T, class F, class Count> void check(size_t n, hipStream_t stream) {
    T *x{}, *y{};
    F* flags{};
    Count* total{};
    size_t bytes = 0;
    CHECK(rocprim::select(nullptr, bytes, x, flags, y, total, n) == hipSuccess);
    CHECK(bytes >= 4 && bytes % 4 == 0);
    unsigned* scratch{};
    CHECK(hipMallocManaged(&scratch, bytes + 8) == hipSuccess);
    scratch[0] = scratch[bytes / 4 + 1] = 0x11223344u;
    CHECK(hipMallocManaged(&total, 3 * sizeof(Count)) == hipSuccess);
    total[0] = total[2] = Count(42);
    if (n) {
        CHECK(hipMallocManaged(&x, n * sizeof(T)) == hipSuccess);
        CHECK(hipMallocManaged(&flags, n * sizeof(F)) == hipSuccess);
        CHECK(hipMallocManaged(&y, (n + 2) * sizeof(T)) == hipSuccess);
    }
    const T* source = x;
    const F* mask = flags;
    for (unsigned pattern = 0; pattern < 3; ++pattern) {
        std::vector<T> expected;
        for (size_t i = 0; i < n; ++i) {
            x[i] = T(i + 1);
            flags[i] = pattern == 0   ? F(0)
                       : pattern == 1 ? F(-7)
                       : i % 5 == 0   ? F(17)
                       : i % 7 == 1   ? F(-1)
                                      : F(0);
            if (flags[i])
                expected.push_back(x[i]);
        }
        if (n)
            for (size_t i = 0; i < n + 2; ++i)
                y[i] = T(0);
        total[1] = Count(-1);
        const bool debug = n == 257;
        CHECK(rocprim::select<rocprim::default_config>(scratch + 1, bytes, source, mask,
                                                       n ? y + 1 : y, total + 1, n, stream,
                                                       debug) == hipSuccess);
        if (debug)
            CHECK(hipStreamQuery(stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(total[1] == Count(expected.size()));
        CHECK(total[0] == 42 && total[2] == 42);
        if (n) {
            CHECK(y[0] == 0 && y[n + 1] == 0);
            for (size_t i = 0; i < n; ++i)
                CHECK(y[i + 1] == (i < expected.size() ? expected[i] : T(0)));
        }
        CHECK(scratch[0] == 0x11223344u && scratch[bytes / 4 + 1] == 0x11223344u);
    }
    if (n) {
        CHECK(hipFree(x) == hipSuccess);
        CHECK(hipFree(y) == hipSuccess);
        CHECK(hipFree(flags) == hipSuccess);
    }
    CHECK(hipFree(total) == hipSuccess);
    CHECK(hipFree(scratch) == hipSuccess);
}

void replay(hipStream_t stream) {
    constexpr size_t n = 65537;
    int *x{}, *flags{}, *y{};
    size_t* total{};
    CHECK(hipMallocManaged(&x, n * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&flags, n * sizeof(int)) == hipSuccess);
    // Every pass keeps at most ceil(n/2) items.
    CHECK(hipMallocManaged(&y, ((n + 1) / 2) * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&total, sizeof(size_t)) == hipSuccess);
    size_t bytes = 0;
    CHECK(rocprim::select(nullptr, bytes, x, flags, y, total, n) == hipSuccess);
    void* temp{};
    CHECK(hipMalloc(&temp, bytes) == hipSuccess);
    size_t shortBytes = bytes - 1;
    CHECK(rocprim::select(temp, shortBytes, x, flags, y, total, n) == hipErrorInvalidValue);
    CHECK(rocprim::select(temp, bytes, x, flags + 1, y, total, n) == hipErrorInvalidValue);
    CHECK(rocprim::select(temp, bytes, x, flags, x, total, n) == hipErrorInvalidValue);
    CHECK(rocprim::select(temp, bytes, x, flags, y, flags, n) == hipErrorInvalidValue);
    CHECK(rocprim::select(nullptr, bytes, x, flags, y, total, SIZE_MAX) == hipErrorInvalidValue);
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    *total = SIZE_MAX;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(rocprim::select(temp, bytes, x, flags, y, total, n, stream) == hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(*total == SIZE_MAX);
    for (int pass = 2; pass <= 4; ++pass) {
        std::vector<int> expected;
        for (size_t i = 0; i < n; ++i) {
            x[i] = pass - int(i);
            flags[i] = int(i) % pass == 0 ? -pass : 0;
            if (flags[i])
                expected.push_back(x[i]);
        }
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(*total == expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
            CHECK(y[i] == expected[i]);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipFree(temp) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(flags) == hipSuccess);
    CHECK(hipFree(total) == hipSuccess);
}
} // namespace

int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (size_t n : {0, 1, 127, 128, 129, 256, 257, 65537}) {
        check<int, int, size_t>(n, stream);
        check<float, unsigned, unsigned>(n, nullptr);
    }
    check<unsigned, int, int>(513, stream);
    replay(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocPRIM flag selection and replay matched stable CPU filtering");
}
