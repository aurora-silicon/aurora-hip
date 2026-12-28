// Build CSR from an independent dense reference and exercise both index bases.
#include <hipsparse/hipsparse.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); \
} } while (false)
#define OK(call) CHECK((call) == HIPSPARSE_STATUS_SUCCESS)

namespace {
constexpr auto op = HIPSPARSE_OPERATION_NON_TRANSPOSE;
constexpr auto alg = HIPSPARSE_SPMV_ALG_DEFAULT;
constexpr auto index32 = HIPSPARSE_INDEX_32I;
constexpr auto invalid = HIPSPARSE_STATUS_INVALID_VALUE;
constexpr auto unsupported = HIPSPARSE_STATUS_NOT_SUPPORTED;

template<class T> struct Buffer {
    T* ptr{};
    size_t count;
    explicit Buffer(const std::vector<T>& data) : count(data.size()) {
        CHECK(hipMalloc(&ptr, count * sizeof(T)) == hipSuccess);
        write(data);
    }
    void write(const std::vector<T>& data) {
        CHECK(count == data.size());
        CHECK(hipMemcpy(ptr, data.data(), count * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
    }
    void check(const std::vector<T>& expected) const {
        std::vector<T> actual(count);
        CHECK(hipMemcpy(actual.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(actual == expected);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CHECK(hipFree(ptr) == hipSuccess); }
};

void product(hipsparseHandle_t h, hipsparseIndexBase_t base, bool device) {
    constexpr int rows = 259, cols = 17;
    constexpr float alpha = -0.75f;
    const float beta = device ? 0 : 0.25f;
    std::vector<int> offsets(1, 77), columns(3, 88);
    std::vector<float> values(1, 99), x(cols + 2, 66), y(rows + 3, 55);
    std::vector<float> dense(rows * cols);
    for (int col = 0; col < cols; ++col) x[1 + col] = (col - 8) / 4.0f;
    for (int row = 0; row < rows; ++row) {
        y[2 + row] = beta == 0 ? std::numeric_limits<float>::quiet_NaN() : float(row % 5);
        offsets.push_back(int(columns.size()) - 3 + base);
        if (row % 11 == 0 || row == rows - 1) continue;
        // Store columns in descending order, leaving regular empty rows.
        for (int col = cols - 1; col >= 0; --col) {
            if ((3 * row + 7 * col) % 5) continue;
            float value = float((row + col) % 9 - 4) / 2;
            if (value == 0) continue;
            dense[row * cols + col] = value;
            columns.push_back(col + base);
            values.push_back(value);
        }
    }
    const int nnz = int(columns.size()) - 3;
    offsets.push_back(nnz + base);
    Buffer<int> dr(offsets), dc(columns);
    Buffer<float> dv(values), dx(x), dy(y), factors({alpha, beta});
    hipsparseSpMatDescr_t mat{};
    hipsparseDnVecDescr_t vx{}, vy{};
    OK(hipsparseCreateCsr(&mat, rows, cols, nnz, dr.ptr + 1, dc.ptr + 3, dv.ptr + 1,
                          index32, index32, base, HIP_R_32F));
    OK(hipsparseCreateDnVec(&vx, cols, dx.ptr + 1, HIP_R_32F));
    OK(hipsparseCreateDnVec(&vy, rows, dy.ptr + 2, HIP_R_32F));
    int64_t m, n, entries;
    OK(hipsparseSpMatGetSize(mat, &m, &n, &entries));
    CHECK(m == rows && n == cols && entries == nnz);
    void* ptr{};
    OK(hipsparseSpMatGetValues(mat, &ptr));
    CHECK(ptr == dv.ptr + 1);
    OK(hipsparseDnVecGetValues(vx, &ptr));
    CHECK(ptr == dx.ptr + 1);
    auto a = device ? factors.ptr : &alpha;
    auto b = device ? factors.ptr + 1 : &beta;
    if (device) OK(hipsparseSetPointerMode(h, HIPSPARSE_POINTER_MODE_DEVICE));

    size_t bytes = 0;
    OK(hipsparseSpMV_bufferSize(h, op, a, mat, vx, b, vy, HIP_R_32F, alg, &bytes));
    CHECK(bytes == sizeof(unsigned));
    void* scratch{};
    CHECK(hipMalloc(&scratch, bytes) == hipSuccess);
    auto validate = [&] {
        return hipsparseSpMV_preprocess(h, op, a, mat, vx, b, vy, HIP_R_32F, alg, scratch);
    };
    OK(validate());
    OK(hipsparseSpMV(h, op, a, mat, vx, b, vy, HIP_R_32F, alg, scratch));
    for (int row = 0; row < rows; ++row) {
        double sum = 0;
        for (int col = 0; col < cols; ++col)
            sum += dense[row * cols + col] * x[1 + col];
        y[2 + row] = float(alpha * sum + beta * (row % 5));
    }
    dy.check(y);
    dx.check(x);
    dv.check(values);
    dr.check(offsets);
    dc.check(columns);

    // Invalid CSR contents require a fresh analysis. Failed analysis must not
    // modify the output. Include out-of-range columns in both directions.
    int saved = columns[3];
    for (int bad : {int(base) - 1, cols + int(base)}) {
        columns[3] = bad;
        dc.write(columns);
        CHECK(validate() == invalid);
    }
    columns[3] = saved;
    dc.write(columns);
    offsets.back()--;
    dr.write(offsets);
    CHECK(validate() == invalid);
    offsets.back()++;
    offsets[2] = nnz + base;
    dr.write(offsets);
    CHECK(validate() == invalid);
    dy.check(y);

    CHECK(hipsparseSpMV(h, HIPSPARSE_OPERATION_TRANSPOSE, a, mat, vx, b, vy, HIP_R_32F,
                         alg, scratch) == unsupported);
    CHECK(hipsparseSpMV(h, op, a, mat, vx, b, vy, HIP_R_64F, alg, scratch) == unsupported);
    CHECK(hipsparseSpMV(h, op, a, mat, vx, b, vy, HIP_R_32F, HIPSPARSE_SPMV_COO_ALG1,
                         scratch) == unsupported);
    CHECK(hipsparseSpMV(h, op, a, mat, vy, b, vx, HIP_R_32F, alg, scratch) == invalid);
    OK(hipsparseDnVecSetValues(vx, dy.ptr + 2));
    CHECK(hipsparseSpMV(h, op, a, mat, vx, b, vy, HIP_R_32F, alg, scratch) == invalid);
    OK(hipsparseDnVecSetValues(vx, dx.ptr + 1));
    OK(hipsparseSpMatSetValues(mat, dv.ptr + 2));
    CHECK(hipsparseSpMV(h, op, a, mat, vx, b, vy, HIP_R_32F, alg, scratch) == invalid);

    OK(hipsparseSetPointerMode(h, HIPSPARSE_POINTER_MODE_HOST));
    OK(hipsparseDestroySpMat(mat));
    OK(hipsparseDestroyDnVec(vx));
    OK(hipsparseDestroyDnVec(vy));
    CHECK(hipFree(scratch) == hipSuccess);
}

void capture_and_rebind(hipsparseHandle_t h, hipStream_t stream) {
    Buffer<int> offsets({0, 2, 4}), columns({1, 1, 0, 1});
    Buffer<float> values({1, 2, 3, 4}), changed({-1, 3, 1, 1});
    Buffer<float> x({5, 7}), y({0, 0}), next({0, 0});
    hipsparseSpMatDescr_t mat{};
    hipsparseDnVecDescr_t vx{}, vy{};
    const float a = 1, b = 0;
    OK(hipsparseCreateCsr(&mat, 2, 2, 4, offsets.ptr, columns.ptr, values.ptr, index32,
                          index32, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_32F));
    OK(hipsparseCreateDnVec(&vx, 2, x.ptr, HIP_R_32F));
    OK(hipsparseCreateDnVec(&vy, 2, y.ptr, HIP_R_32F));

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) == hipSuccess);
    OK(hipsparseSpMV(h, op, &a, mat, vx, &b, vy, HIP_R_32F, alg, nullptr));
    CHECK(hipStreamEndCapture(stream, &graph) == hipSuccess);
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess);
    CHECK(hipGraphDestroy(graph) == hipSuccess);

    // The recorded kernel keeps the original views even if the descriptors
    // are rebound and destroyed before the graph is replayed.
    OK(hipsparseCsrSetPointers(mat, offsets.ptr, columns.ptr, changed.ptr));
    OK(hipsparseDnVecSetValues(vy, next.ptr));
    OK(hipsparseSpMV(h, op, &a, mat, vx, &b, vy, HIP_R_32F, alg, nullptr));
    OK(hipsparseDestroySpMat(mat));
    OK(hipsparseDestroyDnVec(vx));
    OK(hipsparseDestroyDnVec(vy));
    CHECK(hipGraphLaunch(exec, stream) == hipSuccess);
    CHECK(hipGraphExecDestroy(exec) == hipSuccess);
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    y.check({21, 43});
    next.check({14, 12});
}

void bsr_edges(hipsparseHandle_t h) {
    hipsparseMatDescr_t desc{};
    OK(hipsparseCreateMatDescr(&desc));
    CHECK(hipsparseGetMatType(desc) == HIPSPARSE_MATRIX_TYPE_GENERAL);
    CHECK(hipsparseGetMatIndexBase(desc) == HIPSPARSE_INDEX_BASE_ZERO);
    Buffer<int> offsets({0, 1, 1}), col({0});
    Buffer<float> values({1, 2, 3, 4}), x({1, -1}), y({1, 2, 3, 4});
    const float alpha = 2, beta = -1;
    auto call = [&](int dim, const float* a, const float* b, float* out) {
        return hipsparseSbsrmv(h, HIPSPARSE_DIRECTION_ROW, op, 2, 1, 1, a, desc, values.ptr,
                               offsets.ptr, col.ptr, dim, x.ptr, b, out);
    };
    CHECK(call(3, &alpha, &beta, y.ptr) == unsupported);
    CHECK(call(2, &alpha, &beta, values.ptr) == invalid);
    CHECK(call(2, &alpha, &beta, y.ptr + 1) == invalid);
    OK(hipsparseSetMatType(desc, HIPSPARSE_MATRIX_TYPE_SYMMETRIC));
    CHECK(call(2, &alpha, &beta, y.ptr) == unsupported);
    OK(hipsparseSetMatType(desc, HIPSPARSE_MATRIX_TYPE_GENERAL));
    Buffer<float> coeff({alpha, beta});
    OK(hipsparseSetPointerMode(h, HIPSPARSE_POINTER_MODE_DEVICE));
    OK(call(2, coeff.ptr, coeff.ptr + 1, y.ptr));
    OK(hipsparseSetPointerMode(h, HIPSPARSE_POINTER_MODE_HOST));
    y.check({-3, -4, -3, -4});
    offsets.write({0, 0, 0});
    OK(hipsparseSbsrmv(h, HIPSPARSE_DIRECTION_COLUMN, op, 2, 0, 0, &alpha, desc, nullptr,
                       offsets.ptr, nullptr, 2, nullptr, &beta, y.ptr));
    y.check({3, 4, 3, 4});
    OK(hipsparseDestroyMatDescr(desc));
}

void empty_matrix(hipsparseHandle_t h) {
    Buffer<int> offsets({0, 0, 0, 0});
    Buffer<float> y({1, -2, 3});
    hipsparseSpMatDescr_t mat{};
    hipsparseDnVecDescr_t vx{}, vy{};
    const float a = 1, b = -2;
    constexpr auto base = HIPSPARSE_INDEX_BASE_ZERO;
    CHECK(hipsparseCreateCsr(&mat, -1, 0, 0, offsets.ptr, nullptr, nullptr, index32,
                             index32, base, HIP_R_32F) == invalid);
    CHECK(hipsparseCreateCsr(&mat, 3, 0, 0, offsets.ptr, nullptr, nullptr, HIPSPARSE_INDEX_64I,
                             index32, base, HIP_R_32F) == unsupported);
    OK(hipsparseCreateCsr(&mat, 3, 0, 0, offsets.ptr, nullptr, nullptr, index32, index32,
                          base, HIP_R_32F));
    OK(hipsparseCreateDnVec(&vx, 0, nullptr, HIP_R_32F));
    OK(hipsparseCreateDnVec(&vy, 3, y.ptr, HIP_R_32F));
    OK(hipsparseSpMV(h, op, &a, mat, vx, &b, vy, HIP_R_32F, alg, nullptr));
    y.check({-2, 4, -6});
    OK(hipsparseDestroySpMat(mat));
    OK(hipsparseDestroyDnVec(vx));
    OK(hipsparseDestroyDnVec(vy));
}
} // namespace

int main() {
    hipsparseHandle_t h;
    hipStream_t stream, selected{};
    hipsparsePointerMode_t mode;
    OK(hipsparseCreate(&h));
    OK(hipsparseGetPointerMode(h, &mode));
    CHECK(mode == HIPSPARSE_POINTER_MODE_HOST);
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(hipsparseSetStream(h, stream));
    OK(hipsparseGetStream(h, &selected));
    CHECK(stream == selected);
    product(h, HIPSPARSE_INDEX_BASE_ZERO, false);
    product(h, HIPSPARSE_INDEX_BASE_ONE, true);
    empty_matrix(h);
    bsr_edges(h);
    capture_and_rebind(h, stream);
    OK(hipsparseDestroy(h));
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::puts("CSR SpMV, index validation, empty rows and both scalar modes passed");
}
