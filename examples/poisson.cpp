// Solve a finite-difference Dirichlet problem by conjugate gradients.
// All matrix and vector operations run through the public HIP libraries.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsparse/hipsparse.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { if (auto err = (call)) { \
    std::fprintf(stderr, "%s failed with status %d\n", #call, int(err)); std::exit(1); \
} } while (false)

namespace {
constexpr int width = 29, height = 23, n = width * height;

template<class T>
struct Buffer {
    T* data{};
    explicit Buffer(size_t count) { if (count) CHECK(hipMalloc(&data, count * sizeof(T))); }
    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) {
        CHECK(hipMemcpy(data, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data) CHECK(hipFree(data)); }
};

// Manufacture the right hand side independently of the CSR construction.
// The factor vanishes just outside the rectangular grid.
double exact(int x, int y) {
    double u = (x + 1.) / (width + 1.), v = (y + 1.) / (height + 1.);
    return 16 * u * (1 - u) * v * (1 - v) * (1 + 0.3 * std::sin(11 * u + 3 * v));
}

template<class Sample>
double stencil(Sample sample, int x, int y) {
    return 4. * sample(x, y) - sample(x - 1, y) - sample(x + 1, y)
           - sample(x, y - 1) - sample(x, y + 1);
}
} // namespace

int main() {
    std::vector<int> offsets{0}, indices;
    std::vector<float> values, rhs(n);
    for (int i = 0; i < n; ++i) {
        int x = i % width, y = i / width;
        rhs[i] = float(stencil(exact, x, y));
        auto add = [&](int j, float value) {
            indices.push_back(j);
            values.push_back(value);
        };
        if (y) add(i - width, -1);
        if (x) add(i - 1, -1);
        add(i, 4);
        if (x + 1 < width) add(i + 1, -1);
        if (y + 1 < height) add(i + width, -1);
        offsets.push_back(int(indices.size()));
    }

    Buffer<int> rows(offsets), cols(indices);
    Buffer<float> a(values), r(rhs), p(n), x(n), ap(n);
    CHECK(hipMemset(x.data, 0, n * sizeof(float)));
    hipblasHandle_t blas;
    hipsparseHandle_t sparse;
    hipsparseSpMatDescr_t mat;
    hipsparseDnVecDescr_t src, dst;
    CHECK(hipblasCreate(&blas));
    CHECK(hipsparseCreate(&sparse));
    CHECK(hipsparseCreateCsr(&mat, n, n, values.size(), rows.data, cols.data, a.data,
                             HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO,
                             HIP_R_32F));
    CHECK(hipsparseCreateDnVec(&src, n, p.data, HIP_R_32F));
    CHECK(hipsparseCreateDnVec(&dst, n, ap.data, HIP_R_32F));
    const float one = 1, zero = 0;
    const auto op = HIPSPARSE_OPERATION_NON_TRANSPOSE;
    const auto alg = HIPSPARSE_SPMV_ALG_DEFAULT;
    size_t bytes = 0;
    CHECK(hipsparseSpMV_bufferSize(sparse, op, &one, mat, src, &zero, dst, HIP_R_32F, alg, &bytes));
    // AMD hipSPARSE requires a null workspace when its size query returns zero.
    Buffer<unsigned char> work(bytes);
    CHECK(hipblasScopy(blas, n, r.data, 1, p.data, 1));
    CHECK(hipsparseSpMV_preprocess(sparse, op, &one, mat, src, &zero, dst, HIP_R_32F, alg, work.data));

    float rr;
    CHECK(hipblasSdot(blas, n, r.data, 1, r.data, 1, &rr));
    const double initial = rr;
    int steps = 0;
    while (rr > initial * 1.e-12 && steps < 200) {
        CHECK(hipsparseSpMV(sparse, op, &one, mat, src, &zero, dst, HIP_R_32F, alg, work.data));
        float pap, next;
        CHECK(hipblasSdot(blas, n, p.data, 1, ap.data, 1, &pap));
        if (!(pap > 0)) return 1;
        const float alpha = rr / pap, negative = -alpha;
        CHECK(hipblasSaxpy(blas, n, &alpha, p.data, 1, x.data, 1));
        CHECK(hipblasSaxpy(blas, n, &negative, ap.data, 1, r.data, 1));
        CHECK(hipblasSdot(blas, n, r.data, 1, r.data, 1, &next));
        const float beta = next / rr;
        CHECK(hipblasSscal(blas, n, &beta, p.data, 1));
        CHECK(hipblasSaxpy(blas, n, &one, r.data, 1, p.data, 1));
        rr = next;
        ++steps;
    }
    std::vector<float> result(n);
    CHECK(hipMemcpy(result.data(), x.data, n * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipsparseDestroyDnVec(src));
    CHECK(hipsparseDestroyDnVec(dst));
    CHECK(hipsparseDestroySpMat(mat));
    CHECK(hipsparseDestroy(sparse));
    CHECK(hipblasDestroy(blas));

    // Recompute the residual independently. Recursive FP32 residuals can
    // drift away from the true residual near convergence.
    auto sample = [&](int col, int row) {
        if (col < 0 || col >= width || row < 0 || row >= height) return 0.;
        return double(result[col + width * row]);
    };
    double worst = 0, residual = 0, norm = 0;
    for (int i = 0; i < n; ++i) {
        int col = i % width, row = i / width;
        double diff = stencil(sample, col, row) - rhs[i];
        residual += diff * diff;
        norm += double(rhs[i]) * rhs[i];
        worst = std::max(worst, std::abs(result[i] - exact(col, row)));
    }
    double relative = std::sqrt(residual / norm);
    std::printf("Poisson %d unknowns, %d CG steps, max error %.3g, relative residual %.3g\n",
                n, steps, worst, relative);
    return rr <= initial * 1.e-12 && worst < 1.e-5 && relative < 5.e-5 ? 0 : 1;
}
