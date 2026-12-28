// Compare device-wide reductions with sequential CPU folds. Data for
// the FP32 sums uses exact binary fractions so changes in order are exact.
#include <cstdio>
#include <cstdlib>
#include <rocprim/device/device_reduce.hpp>
#include <rocprim/rocprim.hpp>
#include <type_traits>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {
template <class T, class Op>
void compare(void* scratch, size_t bytes, const T* x, T* out, size_t n, T initial, Op op,
             hipStream_t stream) {
    const bool debug = n == 257;
    T expected = n ? x[0] : T{};
    for (size_t i = 1; i < n; ++i)
        expected = op(expected, x[i]);
    CHECK(rocprim::reduce(scratch, bytes, x, out, n, op, stream, debug) == hipSuccess);
    CHECK(rocprim::reduce<rocprim::default_config>(scratch, bytes, x, out + 1, initial, n, op,
                                                   stream, debug) == hipSuccess);
    if (debug)
        CHECK(hipStreamQuery(stream) == hipSuccess);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(out[0] == expected);
    CHECK(out[1] == (n ? op(initial, expected) : initial));
}

template <class T> void check(size_t n, hipStream_t stream) {
    T *x{}, *y{};
    size_t bytes = 0;
    CHECK(rocprim::reduce(nullptr, bytes, x, y, n) == hipSuccess);
    CHECK(bytes >= sizeof(T));
    unsigned* temp{};
    CHECK(hipMallocManaged(&temp, bytes + 8) == hipSuccess);
    temp[0] = temp[1 + bytes / 4] = 0xabcd1234u;
    CHECK(hipMallocManaged(&y, 4 * sizeof(T)) == hipSuccess);
    y[0] = y[3] = T(31);
    if (n)
        CHECK(hipMallocManaged(&x, n * sizeof(T)) == hipSuccess);
    for (size_t i = 0; i < n; ++i) {
        if constexpr (std::is_unsigned_v<T>)
            x[i] = 0x80000000u + unsigned(i % 31);
        else if constexpr (std::is_same_v<T, float>)
            x[i] = -0.25f * float(1 + i % 13);
        else
            x[i] = int(i % 19) - 10;
    }
    if (n > 256)
        x[n - 1] = T(123);
    compare(temp + 1, bytes, x, y + 1, n, T(17), rocprim::plus<T>{}, stream);
    compare(temp + 1, bytes, x, y + 1, n, std::is_unsigned_v<T> ? T(0) : T(-999),
            rocprim::minimum<>{}, stream);
    compare(temp + 1, bytes, x, y + 1, n, T(999), rocprim::maximum<T>{}, stream);
    CHECK(y[0] == T(31) && y[3] == T(31));
    CHECK(temp[0] == 0xabcd1234u && temp[1 + bytes / 4] == 0xabcd1234u);
    if (n)
        CHECK(hipFree(x) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(temp) == hipSuccess);
}

void replay(hipStream_t stream) {
    constexpr size_t n = 65537;
    int *x{}, *y{};
    CHECK(hipMallocManaged(&x, n * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&y, 2 * sizeof(int)) == hipSuccess);
    size_t bytes = 0;
    CHECK(rocprim::reduce(nullptr, bytes, x, y, -11, n) == hipSuccess);
    CHECK(bytes == (257 + 2) * sizeof(int));
    void* temp{};
    CHECK(hipMalloc(&temp, bytes) == hipSuccess);
    size_t shortBytes = bytes - 1;
    CHECK(rocprim::reduce(temp, shortBytes, x, y, n) == hipErrorInvalidValue);
    CHECK(rocprim::reduce(x, bytes, x, y, n) == hipErrorInvalidValue);
    CHECK(rocprim::reduce(temp, bytes, x, x + 1, n) == hipErrorInvalidValue);
    CHECK(rocprim::reduce(temp, bytes, x, y, n + 1) == hipErrorInvalidValue);
    CHECK(rocprim::reduce(temp, bytes, x, y, SIZE_MAX) == hipErrorInvalidValue);

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    y[0] = y[1] = 42;
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(rocprim::reduce(temp, bytes, x, y, -11, n, rocprim::plus<>{}, stream) == hipSuccess);
    CHECK(rocprim::reduce(temp, bytes, x, y + 1, n, rocprim::maximum<>{}, stream) == hipSuccess);
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    CHECK(y[0] == 42 && y[1] == 42);
    for (int pass = 1; pass <= 3; ++pass) {
        int sum = -11;
        for (size_t i = 0; i < n; ++i) {
            x[i] = pass + int(i % 7);
            sum += x[i];
        }
        CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(y[0] == sum && y[1] == pass + 6);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipFree(temp) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
}
} // namespace

int main() {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    for (size_t n : {0, 1, 127, 128, 129, 256, 257, 65537}) {
        check<int>(n, nullptr);
        check<unsigned>(n, stream);
        check<float>(n, stream);
    }
    replay(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("rocPRIM sum, min, max and graph replay matched CPU reductions");
}
