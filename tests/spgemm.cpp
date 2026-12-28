// Exact dyadic test data keeps the FP64 oracle independent of FP32 reduction order.
#include <rocsparse/rocsparse.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)
#define HIP(call) CHECK((call) == hipSuccess)
#define SP(call) CHECK((call) == HIPSPARSE_STATUS_SUCCESS)
#define ROC(call) CHECK((call) == rocsparse_status_success)

namespace {
constexpr auto normal = HIPSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto i32 = HIPSPARSE_INDEX_32I;
constexpr auto alg = HIPSPARSE_SPGEMM_DEFAULT;

template <class T> struct Buffer {
    T* data{};
    explicit Buffer(size_t n) {
        if (n)
            HIP(hipMallocManaged(&data, n * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        if (!v.empty())
            std::copy(v.begin(), v.end(), data);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (data)
            HIP(hipFree(data));
    }
};

struct Csr {
    int m, n;
    std::vector<int> rows{0}, cols;
    std::vector<float> vals;
    Csr(int m, int n) : m(m), n(n) {}
    void add(int col, float val) {
        cols.push_back(col);
        vals.push_back(val);
    }
    void endRow() { rows.push_back(int(cols.size())); }
};

struct Input {
    Buffer<int> rows, cols;
    Buffer<float> vals;
    hipsparseSpMatDescr_t mat{};
    Input(const Csr& a, int base) : rows(a.rows), cols(a.cols), vals(a.vals) {
        for (size_t i = 0; i < a.rows.size(); ++i)
            rows.data[i] = a.rows[i] + base;
        for (size_t i = 0; i < a.cols.size(); ++i)
            cols.data[i] = a.cols[i] + base;
        SP(hipsparseCreateCsr(&mat, a.m, a.n, a.cols.size(), rows.data, cols.data, vals.data, i32,
                              i32, hipsparseIndexBase_t(base), HIP_R_32F));
    }
    ~Input() { SP(hipsparseDestroySpMat(mat)); }
};

void multiply(rocsparse_handle h, hipStream_t stream, const Csr& a, const Csr& b, bool roc) {
    const int base = roc ? 1 : 0;
    const float alpha = -1.25f, beta = 0.0f;
    std::vector<int> offsets{base}, columns;
    std::vector<double> expected;
    for (int i = 0; i < a.m; ++i) {
        std::map<int, double> row;
        for (int p = a.rows[i]; p < a.rows[i + 1]; ++p) {
            int k = a.cols[p];
            for (int q = b.rows[k]; q < b.rows[k + 1]; ++q)
                row[b.cols[q]] += double(a.vals[p]) * b.vals[q];
        }
        for (auto [col, val] : row) {
            columns.push_back(col + base);
            expected.push_back(alpha * val);
        }
        offsets.push_back(int(columns.size()) + base);
    }
    Input left(a, 1 - base), right(b, base);
    Buffer<int> row(!roc && b.n > 1024 ? 0 : a.m + 1);
    hipsparseSpMatDescr_t c{};
    if (roc)
        ROC(rocsparse_create_csr_descr(&c, a.m, b.n, 0, row.data, nullptr, nullptr,
                                       rocsparse_indextype_i32, rocsparse_indextype_i32,
                                       rocsparse_index_base(base), rocsparse_datatype_f32_r));
    else
        SP(hipsparseCreateCsr(&c, a.m, b.n, 0, row.data, nullptr, nullptr, i32, i32,
                              hipsparseIndexBase_t(base), HIP_R_32F));
    hipsparseSpGEMMDescr_t plan{};
    size_t bytes = 0, est = 0;
    auto staged = [&](rocsparse_spgemm_stage stage, void* ptr) {
        return rocsparse_spgemm(h, rocsparse_operation_none, rocsparse_operation_none, &alpha,
                                left.mat, right.mat, nullptr, nullptr, c, rocsparse_datatype_f32_r,
                                rocsparse_spgemm_alg_default, stage, &bytes, ptr);
    };
    auto estimate = [&](void* ptr) {
        return hipsparseSpGEMM_workEstimation(h, normal, normal, &alpha, left.mat, right.mat, &beta,
                                              c, HIP_R_32F, alg, plan, &est, ptr);
    };
    auto compute = [&](void* ptr) {
        return hipsparseSpGEMM_compute(h, normal, normal, &alpha, left.mat, right.mat, &beta, c,
                                       HIP_R_32F, alg, plan, &bytes, ptr);
    };
    auto copy = [&]() {
        return hipsparseSpGEMM_copy(h, normal, normal, &alpha, left.mat, right.mat, &beta, c,
                                    HIP_R_32F, alg, plan);
    };
    if (roc) {
        ROC(staged(rocsparse_spgemm_stage_buffer_size, nullptr));
    } else {
        SP(hipsparseSpGEMM_createDescr(&plan));
        CHECK(copy() == HIPSPARSE_STATUS_INVALID_VALUE);
        SP(estimate(nullptr));
    }
    Buffer<char> validation(est);
    if (!roc) {
        SP(estimate(validation.data));
        SP(compute(nullptr));
    }
    CHECK(bytes > 0);
    Buffer<char> scratch(bytes);
    --bytes;
    if (roc)
        CHECK(staged(rocsparse_spgemm_stage_nnz, scratch.data) == rocsparse_status_invalid_size);
    else
        CHECK(compute(scratch.data) == HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES);
    ++bytes;
    if (roc)
        ROC(staged(rocsparse_spgemm_stage_nnz, scratch.data));
    else
        SP(compute(scratch.data));
    int64_t m, n, nnz;
    if (roc)
        ROC(rocsparse_spmat_get_size(c, &m, &n, &nnz));
    else
        SP(hipsparseSpMatGetSize(c, &m, &n, &nnz));
    CHECK(m == a.m && n == b.n && nnz == int64_t(expected.size()));
    if (row.data)
        CHECK(std::equal(offsets.begin(), offsets.end(), row.data));

    // Rebind even the offsets, and exercise aligned interior device pointers.
    Buffer<int> newRows(m + 1), outCols(nnz + 2);
    Buffer<float> outVals(nnz + 2);
    int* col = nnz ? outCols.data + 1 : nullptr;
    float* val = nnz ? outVals.data + 1 : nullptr;
    if (roc)
        ROC(rocsparse_csr_set_pointers(c, newRows.data, col, val));
    else
        SP(hipsparseCsrSetPointers(c, newRows.data, col, val));
    auto reset = [&]() {
        std::fill_n(newRows.data, m + 1, -1);
        std::fill_n(outCols.data, nnz + 2, -2);
        std::fill_n(outVals.data, nnz + 2, -3.0f);
    };
    auto check = [&](int factor) {
        HIP(hipStreamSynchronize(stream));
        CHECK(std::equal(offsets.begin(), offsets.end(), newRows.data));
        CHECK(outCols.data[0] == -2 && outCols.data[nnz + 1] == -2);
        CHECK(outVals.data[0] == -3 && outVals.data[nnz + 1] == -3);
        for (int64_t i = 0; i < nnz; ++i) {
            CHECK(columns[i] == col[i]);
            CHECK(factor * expected[i] == val[i]);
        }
    };
    if (roc) {
        reset();
        ROC(staged(rocsparse_spgemm_stage_symbolic, scratch.data));
        HIP(hipStreamSynchronize(stream));
        for (int64_t i = 0; i < nnz; ++i)
            CHECK(col[i] == columns[i] && val[i] == -3);
        ROC(staged(rocsparse_spgemm_stage_numeric, scratch.data));
        check(1);
    } else {
        const float one = 1;
        CHECK(hipsparseSpGEMM_copy(h, normal, normal, &alpha, left.mat, right.mat, &one, c,
                                   HIP_R_32F, alg, plan) == HIPSPARSE_STATUS_NOT_SUPPORTED);
    }
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (roc)
        ROC(staged(rocsparse_spgemm_stage_compute, scratch.data));
    else
        SP(copy());
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass : {1, 2}) {
        reset();
        for (size_t p = 0; p < a.vals.size(); ++p)
            left.vals.data[p] = pass * a.vals[p];
        HIP(hipGraphLaunch(exec, stream));
        check(pass);
    }
    HIP(hipGraphExecDestroy(exec));
    if (plan)
        SP(hipsparseSpGEMM_destroyDescr(plan));
    if (roc)
        ROC(rocsparse_destroy_spmat_descr(c));
    else
        SP(hipsparseDestroySpMat(c));
}

void blockProduct(rocsparse_handle h, hipStream_t stream, int dim, int base, bool column,
                  bool roc) {
    constexpr int mb = 5, nb = 7, nnzb = 10;
    const int row[] = {0, 3, 3, 4, 8, 10};
    const int col[] = {0, 1, 6, 4, 0, 2, 3, 5, 1, 4};
    Buffer<int> offsets(mb + 1), columns(nnzb);
    Buffer<float> values(nnzb * dim * dim), x(nb * dim), y(mb * dim);
    for (int i = 0; i <= mb; ++i)
        offsets.data[i] = row[i] + base;
    for (int p = 0; p < nnzb; ++p) {
        columns.data[p] = col[p] + base;
        for (int r = 0; r < dim; ++r)
            for (int c = 0; c < dim; ++c)
                values.data[p * dim * dim + (column ? c * dim + r : r * dim + c)] =
                    float(p - 2 * r + c) / 4;
    }
    hipsparseMatDescr_t desc{};
    if (roc) {
        ROC(rocsparse_create_mat_descr(&desc));
        ROC(rocsparse_set_mat_index_base(desc, rocsparse_index_base(base)));
    } else {
        SP(hipsparseCreateMatDescr(&desc));
        SP(hipsparseSetMatIndexBase(desc, hipsparseIndexBase_t(base)));
    }
    const float alpha = -0.75f, beta = column ? 0.0f : 0.5f;
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    if (roc) {
        ROC(rocsparse_sbsrmv(h, column ? rocsparse_direction_column : rocsparse_direction_row,
                             rocsparse_operation_none, mb, nb, nnzb, &alpha, desc, values.data,
                             offsets.data, columns.data, dim, nullptr, x.data, &beta, y.data));
    } else {
        SP(hipsparseSbsrmv(h, column ? HIPSPARSE_DIRECTION_COLUMN : HIPSPARSE_DIRECTION_ROW, normal,
                           mb, nb, nnzb, &alpha, desc, values.data, offsets.data, columns.data, dim,
                           x.data, &beta, y.data));
    }
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP(hipGraphDestroy(graph));
    for (int pass : {1, 2}) {
        auto input = [pass](int i) { return double(i % 11 - pass) / 8; };
        for (int i = 0; i < nb * dim; ++i)
            x.data[i] = input(i);
        for (int i = 0; i < mb * dim; ++i)
            y.data[i] = beta == 0 ? std::numeric_limits<float>::quiet_NaN() : float(i);
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < mb * dim; ++i) {
            double sum = 0;
            for (int p = row[i / dim]; p < row[i / dim + 1]; ++p)
                for (int c = 0; c < dim; ++c)
                    sum += double(p - 2 * (i % dim) + c) / 4 * input(col[p] * dim + c);
            CHECK(y.data[i] == alpha * sum + beta * i);
        }
    }
    HIP(hipGraphExecDestroy(exec));
    if (roc)
        ROC(rocsparse_destroy_mat_descr(desc));
    else
        SP(hipsparseDestroyMatDescr(desc));
}
} // namespace

int main() {
    rocsparse_handle h{};
    hipStream_t stream{};
    HIP(hipStreamCreate(&stream));
    ROC(rocsparse_create_handle(&h));
    ROC(rocsparse_set_stream(h, stream));
    Csr a(128, 96), b(96, 160), identity(96, 96), dense(96, 160), lap(1024, 1024);
    for (int r = 0; r < 128; ++r) {
        if (r % 11) {
            for (int j = 0; j < 9; ++j)
                a.add((r * 17 + j * 29) % 96, float(j - 5) / 4);
            a.add(r * 17 % 96, 1.25f);
        }
        a.endRow();
    }
    for (int r = 0; r < 96; ++r) {
        if (r % 7)
            for (int j = 0; j < 13; ++j)
                b.add((r * 11 + j * 43) % 160, float(j - 8) / 8);
        b.endRow();
        identity.add(r, 1);
        identity.endRow();
        for (int j = 0; j < dense.n; ++j)
            dense.add(j, float(r - j) / 8);
        dense.endRow();
    }
    for (int i = 0; i < 1024; ++i) {
        if (i >= 32)
            lap.add(i - 32, -1);
        if (i % 32)
            lap.add(i - 1, -1);
        lap.add(i, 4);
        if (i % 32 != 31)
            lap.add(i + 1, -1);
        if (i < 992)
            lap.add(i + 32, -1);
        lap.endRow();
    }
    Csr wide(96, 100001), zero(96, 160);
    for (int r = 0; r < 96; ++r) {
        for (int j : {100000, 1024, 1023, 8192, 2047, 0, 1024})
            wide.add(j, 1);
        wide.endRow();
        zero.endRow();
    }
    for (bool roc : {false, true}) {
        multiply(h, stream, a, b, roc);
        multiply(h, stream, identity, dense, roc);
        multiply(h, stream, lap, lap, roc);
        multiply(h, stream, a, zero, roc);
        multiply(h, stream, Csr(0, 96), b, roc);
        multiply(h, stream, a, wide, roc);
        for (int dim : {2, 4, 8})
            for (int base : {0, 1})
                for (bool column : {false, true})
                    blockProduct(h, stream, dim, base, column, roc);
    }
    ROC(rocsparse_destroy_handle(h));
    HIP(hipStreamDestroy(stream));
    std::puts("hipSPARSE and rocSPARSE SpGEMM and BSR SpMV matched FP64 references");
}
