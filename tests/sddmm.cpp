// Sample a dense product at each CSR slot, including repeated row/column pairs.
#include <hip/hip_runtime.h>
#include <hipsparse/hipsparse.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
constexpr auto alg = HIPSPARSE_SDDMM_ALG_DEFAULT;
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

void product(hipsparseHandle_t h, hipStream_t stream, bool ta, bool tb) {
    constexpr int m = 5, n = 4, k = 3, nnz = 7;
    constexpr int offsets[] = {0, 0, 3, 3, 5, 7};
    constexpr int columns[] = {2, 1, 2, 0, 3, 1, 1};
    const auto base = ta ? HIPSPARSE_INDEX_BASE_ONE : HIPSPARSE_INDEX_BASE_ZERO;
    const auto opA = ta ? trans : normal, opB = tb ? trans : normal;
    Layout lhs{ta ? k : m, ta ? m : k, HIPSPARSE_ORDER_ROW};
    Layout rhs{tb ? n : k, tb ? k : n, HIPSPARSE_ORDER_COL};
    Buffer<int> rows(m + 1), cols(nnz);
    Buffer<float> left(lhs.size()), right(rhs.size()), out(nnz + 2);
    Buffer<unsigned> scratch(1);
    for (int i = 0; i <= m; ++i)
        rows.ptr[i] = offsets[i] + base;
    for (int i = 0; i < nnz; ++i)
        cols.ptr[i] = columns[i] + base;
    std::fill_n(left.ptr, lhs.size(), -1234.0f);
    std::fill_n(right.ptr, rhs.size(), -4567.0f);
    out.ptr[0] = out.ptr[nnz + 1] = -321;
    hipsparseConstDnMatDescr_t a{}, b{};
    hipsparseSpMatDescr_t c{};
    OK(hipsparseCreateConstDnMat(&a, lhs.rows, lhs.cols, lhs.ld(), left.ptr + 1, fp, lhs.order));
    OK(hipsparseCreateConstDnMat(&b, rhs.rows, rhs.cols, rhs.ld(), right.ptr + 1, fp, rhs.order));
    OK(hipsparseCreateCsr(&c, m, n, nnz, rows.ptr, cols.ptr, out.ptr + 1, i32, i32, base, fp));
    float alpha = -0.75f, beta = tb ? 0.0f : 0.5f;
    size_t bytes = 0;
    OK(hipsparseSDDMM_bufferSize(h, opA, opB, &alpha, a, b, &beta, c, fp, alg, &bytes));
    CHECK(bytes == sizeof(unsigned));
    auto validate = [&](void* p) {
        return hipsparseSDDMM_preprocess(h, opA, opB, &alpha, a, b, &beta, c, fp, alg, p);
    };
    CHECK(validate(nullptr) == invalid);
    CHECK(validate(out.ptr + 1) == invalid);
    cols.ptr[1] = n + base;
    CHECK(validate(scratch.ptr) == invalid);
    cols.ptr[1] = columns[1] + base;
    OK(validate(scratch.ptr));
    CHECK(hipsparseSDDMM(h, ta ? normal : trans, opB, &alpha, a, b, &beta, c, fp, alg, nullptr) ==
          invalid);
    CHECK(hipsparseSDDMM(h, opA, opB, &alpha, a, b, &beta, c, HIP_R_64F, alg, nullptr) ==
          unsupported);
    CHECK(hipsparseSDDMM(h, HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE, opB, &alpha, a, b, &beta, c,
                         fp, alg, nullptr) == unsupported);
    OK(hipsparseSpMatSetValues(c, left.ptr + 1));
    CHECK(hipsparseSDDMM(h, opA, opB, &alpha, a, b, &beta, c, fp, alg, nullptr) == invalid);
    OK(hipsparseSpMatSetValues(c, out.ptr + 1));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    CHECK(validate(scratch.ptr) == unsupported);
    OK(hipsparseSDDMM(h, opA, opB, &alpha, a, b, &beta, c, fp, alg, nullptr));
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);
    for (int pass = 1; pass <= 3; ++pass) {
        auto av = [pass](int i, int t) { return float(2 * i - 3 * t + pass); };
        auto bv = [pass](int t, int j) { return float(4 * t + j - 2 * pass); };
        for (int i = 0; i < m; ++i)
            for (int t = 0; t < k; ++t)
                left.ptr[ta ? lhs.pos(t, i) : lhs.pos(i, t)] = av(i, t);
        for (int t = 0; t < k; ++t)
            for (int j = 0; j < n; ++j)
                right.ptr[tb ? rhs.pos(j, t) : rhs.pos(t, j)] = bv(t, j);
        float expected[nnz]{};
        const float scale = pass == 3 ? 0.0f : alpha;
        for (int i = 0; i < m; ++i)
            for (int p = offsets[i]; p < offsets[i + 1]; ++p) {
                float old = float(p + pass);
                out.ptr[p + 1] = beta ? old : std::numeric_limits<float>::quiet_NaN();
                float dot = 0;
                for (int t = 0; t < k; ++t)
                    dot += av(i, t) * bv(t, columns[p]);
                expected[p] = scale * dot + beta * old;
            }
        if (pass < 3)
            CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
        else
            OK(hipsparseSDDMM(h, opA, opB, &scale, a, b, &beta, c, fp, alg, nullptr));
        CHECK(hipStreamSynchronize(stream) == hipSuccess);
        CHECK(out.ptr[0] == -321 && out.ptr[nnz + 1] == -321);
        for (int p = 0; p < nnz; ++p) {
            CHECK(out.ptr[p + 1] == expected[p]);
            CHECK(cols.ptr[p] == columns[p] + base);
        }
        for (int i = 0; i <= m; ++i)
            CHECK(rows.ptr[i] == offsets[i] + base);
    }
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    OK(hipsparseDestroySpMat(c));
    OK(hipsparseDestroyDnMat(a));
    OK(hipsparseDestroyDnMat(b));
}
} // namespace
int main() {
    hipsparseHandle_t h{};
    hipStream_t stream{};
    OK(hipsparseCreate(&h));
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(hipsparseSetStream(h, stream));
    for (bool ta : {false, true})
        for (bool tb : {false, true})
            product(h, stream, ta, tb);
    OK(hipsparseDestroy(h));
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}
