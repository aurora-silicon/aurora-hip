// Compare all dense storage orders and both orientations of the right
// operand against a dense reference with an empty row and duplicate CSR entries.
#include <hip/hip_runtime.h>
#include <hipsparse/hipsparse.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)
#define OK(call) CHECK((call) == HIPSPARSE_STATUS_SUCCESS)

namespace {
constexpr auto normal = HIPSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto trans = HIPSPARSE_OPERATION_TRANSPOSE;
constexpr auto alg = HIPSPARSE_SPMM_ALG_DEFAULT;
constexpr auto fp = HIP_R_32F;
constexpr auto i32 = HIPSPARSE_INDEX_32I;
constexpr auto invalid = HIPSPARSE_STATUS_INVALID_VALUE;
constexpr auto unsupported = HIPSPARSE_STATUS_NOT_SUPPORTED;

template <class T> struct Buffer {
    T* ptr{};
    explicit Buffer(size_t size) { CHECK(hipMallocManaged(&ptr, size * sizeof(T)) == hipSuccess); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
};

struct Layout {
    int rows, cols;
    hipsparseOrder_t order;
    int ld() const { return (order == HIPSPARSE_ORDER_ROW ? cols : rows) + 3; }
    int size() const { return (order == HIPSPARSE_ORDER_ROW ? rows : cols) * ld() + 2; }
    int pos(int r, int c) const {
        return 1 + (order == HIPSPARSE_ORDER_ROW ? r * ld() + c : c * ld() + r);
    }
};

void product(hipsparseHandle_t h, hipStream_t stream, hipsparseOrder_t bOrder,
             hipsparseOrder_t cOrder, bool transpose, int n) {
    constexpr int m = 5, k = 4;
    // Extend the last row with canceling duplicates to cross several warp
    // loads, the four-entry unrolled loop, and a partial final group.
    constexpr int nnz = 8 + 68;
    constexpr int offsets[] = {0, 3, 3, 5, 6, nnz};
    constexpr int columns[] = {2, 0, 2, 3, 1, 2, 0, 3};
    constexpr float values[] = {1, 2, 3, -1, 2, 4, -2, 3};
    constexpr float dense[m][k] = {
        {2, 0, 4, 0}, {0, 0, 0, 0}, {0, 2, 0, -1}, {0, 0, 4, 0}, {-2, 0, 0, 3}};
    const auto base = transpose ? HIPSPARSE_INDEX_BASE_ONE : HIPSPARSE_INDEX_BASE_ZERO;
    const auto opB = transpose ? trans : normal;
    Layout rhs{transpose ? n : k, transpose ? k : n, bOrder};
    Layout dst{m, n, cOrder};
    Buffer<int> row(m + 1), col(nnz);
    Buffer<float> data(nnz), input(rhs.size()), output(dst.size()), coeff(2);
    for (int i = 0; i <= m; ++i)
        row.ptr[i] = offsets[i] + base;
    for (int i = 0; i < 8; ++i) {
        col.ptr[i] = columns[i] + base;
        data.ptr[i] = values[i];
    }
    for (int i = 8; i < nnz; ++i) {
        col.ptr[i] = i / 2 % k + base;
        data.ptr[i] = i % 2 ? -1.0f : 1.0f;
    }
    hipsparseSpMatDescr_t a{};
    hipsparseConstDnMatDescr_t b{};
    hipsparseDnMatDescr_t c{};
    OK(hipsparseCreateCsr(&a, m, k, nnz, row.ptr, col.ptr, data.ptr, i32, i32, base, fp));
    OK(hipsparseCreateConstDnMat(&b, rhs.rows, rhs.cols, rhs.ld(), input.ptr + 1, fp, bOrder));
    CHECK(hipsparseCreateDnMat(&c, m, n, dst.ld() - 4, output.ptr + 1, fp, cOrder) == invalid);
    CHECK(hipsparseCreateDnMat(&c, m, n, dst.ld(), output.ptr + 1, HIP_R_64F, cOrder) ==
          unsupported);
    OK(hipsparseCreateDnMat(&c, m, n, dst.ld(), output.ptr + 1, fp, cOrder));
    int64_t rows, cols, ld;
    hipDataType type;
    hipsparseOrder_t order;
    void* ptr{};
    const void* constPtr{};
    OK(hipsparseDnMatGet(c, &rows, &cols, &ld, &ptr, &type, &order));
    CHECK(rows == m && cols == n && ld == dst.ld() && ptr == output.ptr + 1 && type == fp &&
          order == cOrder);
    OK(hipsparseConstDnMatGetValues(b, &constPtr));
    CHECK(constPtr == input.ptr + 1);
    float alpha = -0.75f, beta = transpose ? 0.0f : 0.5f;
    size_t bytes{};
    OK(hipsparseSpMM_bufferSize(h, normal, opB, &alpha, a, b, &beta, c, fp, alg, &bytes));
    CHECK(bytes == sizeof(unsigned));
    Buffer<unsigned> scratch(1);
    CHECK(hipsparseSpMM(h, trans, opB, &alpha, a, b, &beta, c, fp, alg, nullptr) == unsupported);
    CHECK(hipsparseSpMM(h, normal, opB, &alpha, a, b, &beta, c, fp, HIPSPARSE_SPMM_CSR_ALG1,
                        nullptr) == unsupported);
    CHECK(hipsparseSpMM(h, normal, transpose ? normal : trans, &alpha, a, b, &beta, c, fp, alg,
                        nullptr) == invalid);
    OK(hipsparseDnMatSetValues(c, output.ptr + dst.size() - 1));
    CHECK(hipsparseSpMM(h, normal, opB, &alpha, a, b, &beta, c, fp, alg, nullptr) == invalid);
    OK(hipsparseDnMatSetValues(c, output.ptr + 1));
    CHECK(hipsparseSpMM_preprocess(h, normal, opB, &alpha, a, b, &beta, c, fp, alg,
                                   output.ptr + 1) == invalid);
    col.ptr[0] = k + base;
    CHECK(hipsparseSpMM_preprocess(h, normal, opB, &alpha, a, b, &beta, c, fp, alg, scratch.ptr) ==
          invalid);
    col.ptr[0] = columns[0] + base;
    OK(hipsparseSpMM_preprocess(h, normal, opB, &alpha, a, b, &beta, c, fp, alg, scratch.ptr));

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(hipsparseSpMM_preprocess(h, normal, opB, &alpha, a, b, &beta, c, fp, alg, scratch.ptr) ==
          unsupported);
    OK(hipsparseSpMM(h, normal, opB, &alpha, a, b, &beta, c, fp, alg, nullptr));
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    for (int pass = 1; pass <= 4; ++pass) {
        const float scaleA = pass == 4 ? 0.0f : alpha;
        std::fill_n(input.ptr, rhs.size(), -1234.0f);
        std::fill_n(output.ptr, dst.size(), -4321.0f);
        auto value = [pass](int r, int c) { return float(r * 3 + c % 11 - pass) * 0.25f; };
        for (int r = 0; r < k; ++r)
            for (int j = 0; j < n; ++j)
                input.ptr[transpose ? rhs.pos(j, r) : rhs.pos(r, j)] = value(r, j);
        std::vector<float> expected(dst.size(), -4321.0f);
        for (int r = 0; r < m; ++r) {
            for (int j = 0; j < n; ++j) {
                float sum = 0;
                for (int p = 0; p < k; ++p)
                    sum += dense[r][p] * value(p, j);
                const float old = float(r - j);
                output.ptr[dst.pos(r, j)] =
                    beta == 0 ? std::numeric_limits<float>::quiet_NaN() : old;
                expected[dst.pos(r, j)] = scaleA * sum + beta * old;
            }
        }
        if (pass <= 2)
            CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        else {
            coeff.ptr[0] = scaleA;
            coeff.ptr[1] = beta;
            OK(hipsparseSetPointerMode(h, HIPSPARSE_POINTER_MODE_DEVICE));
            OK(hipsparseSpMM(h, normal, opB, coeff.ptr, a, b, coeff.ptr + 1, c, fp, alg, nullptr));
            OK(hipsparseSetPointerMode(h, HIPSPARSE_POINTER_MODE_HOST));
        }
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(std::equal(expected.begin(), expected.end(), output.ptr));
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    OK(hipsparseDestroyDnMat(b));
    OK(hipsparseDestroyDnMat(c));
    OK(hipsparseDestroySpMat(a));
}

void emptyProduct(hipsparseHandle_t h, hipStream_t stream) {
    Buffer<int> offsets(3);
    std::fill_n(offsets.ptr, 3, 0);
    Buffer<float> output(8);
    std::fill_n(output.ptr, 8, 3.0f);
    hipsparseSpMatDescr_t a{};
    hipsparseDnMatDescr_t b{}, c{};
    OK(hipsparseCreateCsr(&a, 2, 0, 0, offsets.ptr, nullptr, nullptr, i32, i32,
                          HIPSPARSE_INDEX_BASE_ZERO, fp));
    OK(hipsparseCreateDnMat(&b, 0, 3, 3, nullptr, fp, HIPSPARSE_ORDER_ROW));
    OK(hipsparseCreateDnMat(&c, 2, 3, 4, output.ptr, fp, HIPSPARSE_ORDER_ROW));
    float alpha = 1, beta = -2;
    OK(hipsparseSpMM(h, normal, normal, &alpha, a, b, &beta, c, fp, alg, nullptr));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    for (int i = 0; i < 8; ++i)
        CHECK(output.ptr[i] == (i % 4 == 3 ? 3.0f : -6.0f));
    OK(hipsparseDestroyDnMat(b));
    OK(hipsparseDestroyDnMat(c));

    OK(hipsparseDestroySpMat(a));
}

// Opt in with --benchmark. The timed batches include submission and the
// stream wait. Check the full product before timing either width.
void benchmark(hipsparseHandle_t h, hipStream_t stream, int n) {
    constexpr int m = 16384, degree = 32, nnz = m * degree;
    Buffer<int> row(m + 1), col(nnz);
    Buffer<float> val(nnz), rhs(m * n), dst(m * n);
    for (int r = 0; r <= m; ++r)
        row.ptr[r] = r * degree;
    // Managed storage can be write-combined, so keep the CPU reference in host memory.
    std::vector<int> indices(nnz);
    std::vector<float> weights(nnz), input(m * n), output(m * n);
    unsigned seed = 42;
    for (int p = 0; p < nnz; ++p) {
        seed = 1664525u * seed + 1013904223u;
        indices[p] = seed >> 18;
        weights[p] = float(p % 13 - 6) / 8;
    }
    for (int i = 0; i < m * n; ++i)
        input[i] = float(i % 37 - 18) / 16;
    std::copy(indices.begin(), indices.end(), col.ptr);
    std::copy(weights.begin(), weights.end(), val.ptr);
    std::copy(input.begin(), input.end(), rhs.ptr);
    hipsparseSpMatDescr_t a{};
    hipsparseDnMatDescr_t b{}, c{};
    OK(hipsparseCreateCsr(&a, m, m, nnz, row.ptr, col.ptr, val.ptr, i32, i32,
                          HIPSPARSE_INDEX_BASE_ZERO, fp));
    OK(hipsparseCreateDnMat(&b, m, n, n, rhs.ptr, fp, HIPSPARSE_ORDER_ROW));
    OK(hipsparseCreateDnMat(&c, m, n, n, dst.ptr, fp, HIPSPARSE_ORDER_ROW));
    const float alpha = 1, beta = 0;
    auto run = [&](int count) {
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < count; ++i)
            OK(hipsparseSpMM(h, normal, normal, &alpha, a, b, &beta, c, fp, alg, nullptr));
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                   .count() /
               count;
    };
    run(1);
    std::copy_n(dst.ptr, m * n, output.begin());
    for (int r = 0; r < m; ++r) {
        for (int j = 0; j < n; ++j) {
            double sum = 0;
            for (int p = r * degree; p < (r + 1) * degree; ++p)
                sum += double(weights[p]) * input[indices[p] * n + j];
            CHECK(output[r * n + j] == sum);
        }
    }
    run(10);
    std::vector<double> times;
    for (int i = 0; i < 7; ++i)
        times.push_back(run(30));
    std::sort(times.begin(), times.end());
    std::printf("SpMM M=K=%d degree=%d N=%d median %.2f us (%.2f..%.2f)\n", m, degree, n, times[3],
                times.front(), times.back());
    OK(hipsparseDestroyDnMat(b));
    OK(hipsparseDestroyDnMat(c));
    OK(hipsparseDestroySpMat(a));
}
} // namespace

int main(int argc, char** argv) {
    hipStream_t stream{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    hipsparseHandle_t h{};
    OK(hipsparseCreate(&h));
    OK(hipsparseSetStream(h, stream));
    for (auto b : {HIPSPARSE_ORDER_ROW, HIPSPARSE_ORDER_COL})
        for (auto c : {HIPSPARSE_ORDER_ROW, HIPSPARSE_ORDER_COL})
            for (bool transpose : {false, true})
                for (int n : {7, 8, 15, 16, 31, 32, 39, 64, 65, 129})
                    product(h, stream, b, c, transpose, n);
    if (argc == 2 && std::strcmp(argv[1], "--benchmark") == 0) {
        hipDeviceProp_t props{};
        CHECK(hipGetDeviceProperties(&props, 0) == hipSuccess);
        std::printf("%s warp=%d shuffle=%d\n", props.name, props.warpSize, props.hasShuffle);
        for (int n : {32, 128})
            benchmark(h, stream, n);
    }
    emptyProduct(h, stream);
    OK(hipsparseDestroy(h));
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("hipSPARSE SpMM and graph replay matched dense CPU products");
}
