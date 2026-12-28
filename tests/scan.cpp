// Validate the public pointer API, every hierarchy depth used here, and
// graph replay against changing device-resident data.
#include <cstdio>
#include <cstdlib>
#include <rocprim/rocprim.hpp>
#include <type_traits>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {
template <class T> void check(size_t n, bool inplace, hipStream_t stream) {
    T *in{}, *out{};
    size_t bytes = 0, exclusiveBytes = 0;
    const T initial = std::is_same_v<T, float> ? T(-17.25f)
                      : std::is_signed_v<T>    ? T(-17)
                                               : T(0xfffffffdu);
    CHECK(rocprim::inclusive_scan(nullptr, bytes, in, out, n) == hipSuccess);
    CHECK(rocprim::exclusive_scan(nullptr, exclusiveBytes, in, out, initial, n) == hipSuccess);
    CHECK(bytes > 0 && bytes == exclusiveBytes);

    const size_t words = bytes / sizeof(unsigned);
    unsigned* scratch{};
    CHECK(hipMallocManaged(&scratch, bytes + 2 * sizeof(unsigned)) == hipSuccess);
    scratch[0] = scratch[words + 1] = 0x11223344u;
    const size_t span = (n + 2) * sizeof(T);
    CHECK(hipMallocManaged(&in, span) == hipSuccess);
    if (inplace)
        out = in;
    else
        CHECK(hipMallocManaged(&out, span) == hipSuccess);

    std::vector<T> values(n);
    for (size_t i = 0; i < n; ++i) {
        if constexpr (std::is_same_v<T, float>)
            // Dyadic fractions with bounded partial sums are exact in any tree.
            values[i] = float(int(i % 19) - 9) * 0.125f;
        else if constexpr (std::is_signed_v<T>)
            values[i] = int(i % 23) - 10;
        else
            values[i] = unsigned(i) * 0x9e3779b9u + 13u;
    }
    for (bool inclusive : {true, false}) {
        in[0] = in[n + 1] = out[0] = out[n + 1] = T(42);
        for (size_t i = 0; i < n; ++i)
            in[1 + i] = values[i];
        const T* src = in + 1;
        const bool debug = n == 257;
        if (inclusive)
            CHECK(rocprim::inclusive_scan<rocprim::default_config>(scratch + 1, bytes, src, out + 1,
                                                                   n, rocprim::plus<T>{}, stream,
                                                                   debug) == hipSuccess);
        else
            CHECK(rocprim::exclusive_scan(scratch + 1, bytes, src, out + 1, initial, n,
                                          rocprim::plus<>{}, stream, debug) == hipSuccess);
        if (debug)
            CHECK(hipStreamQuery(stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        T running = inclusive ? T(0) : initial;
        for (size_t i = 0; i < n; ++i) {
            const T before = running;
            running += values[i];
            if (out[1 + i] != (inclusive ? running : before)) {
                std::fprintf(stderr, "length %zu, index %zu, inclusive %d, in-place %d\n", n, i,
                             inclusive, inplace);
                std::exit(1);
            }
            if (!inplace)
                CHECK(in[1 + i] == values[i]);
        }
        CHECK(in[0] == 42 && in[n + 1] == 42 && out[0] == 42 && out[n + 1] == 42);
        CHECK(scratch[0] == 0x11223344u && scratch[words + 1] == 0x11223344u);
    }
    if (!inplace)
        CHECK(hipFree(out) == hipSuccess);
    CHECK(hipFree(in) == hipSuccess);
    CHECK(hipFree(scratch) == hipSuccess);
}

template <class T> void replay(hipStream_t stream) {
    constexpr size_t n = 65537;
    T *x{}, *y{};
    CHECK(hipMallocManaged(&x, n * sizeof(T)) == hipSuccess);
    CHECK(hipMallocManaged(&y, n * sizeof(T)) == hipSuccess);
    size_t bytes = 0;
    CHECK(rocprim::inclusive_scan(nullptr, bytes, x, y, n) == hipSuccess);
    // Keep the published storage query independent of the selected kernel.
    CHECK(bytes == (257 + 2 + 1) * sizeof(unsigned));
    void* temporary{};
    CHECK(hipMalloc(&temporary, bytes) == hipSuccess);
    size_t shortBytes = bytes - 1;
    CHECK(rocprim::inclusive_scan(temporary, shortBytes, x, y, n) == hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan(temporary, bytes, x, y + 1, n) == hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan(temporary, bytes, x, x + 1, n - 1) == hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan(x, bytes, x, y, n) == hipErrorInvalidValue);
    CHECK(rocprim::inclusive_scan(temporary, bytes, x, y, SIZE_MAX) == hipErrorInvalidValue);

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    y[0] = 99;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(rocprim::exclusive_scan(temporary, bytes, x, y, T(5), n, rocprim::plus<T>{}, stream) ==
          hipSuccess);
    CHECK(rocprim::inclusive_scan(temporary, bytes, y, y, n, rocprim::plus<>{}, stream) ==
          hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(y[0] == 99);
    for (unsigned pass = 1; pass <= 3; ++pass) {
        for (size_t i = 0; i < n; ++i)
            x[i] = std::is_same_v<T, float> ? T(int((i + pass) % 11) - 5) : T(pass + i % 11);
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        T prefix = 5, cumulative = 0;
        for (size_t i = 0; i < n; ++i) {
            cumulative += prefix;
            CHECK(y[i] == cumulative);
            prefix += x[i];
        }
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipFree(temporary) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
}
} // namespace

int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (size_t n : {0, 1, 2, 127, 128, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 65536,
                     65537, 131077}) {
        check<int>(n, true, nullptr);
        check<unsigned>(n, false, stream);
        check<float>(n, true, stream);
        check<float>(n, false, nullptr);
    }
    check<float>(1u << 22, false, stream);
    check<float>((1u << 22) + 3, true, stream);
    check<unsigned>(1u << 22, true, stream);
    replay<unsigned>(stream);
    replay<float>(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocPRIM integer and float scans and graph replay matched CPU prefixes");
}
