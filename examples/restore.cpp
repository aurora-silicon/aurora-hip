// Solve several screened Laplacian systems with known solutions.
// Generate RHS with a sparse product, solve with dense Cholesky, and check
// the first residual independently via the sparse matrix-vector interface.
#include "device_buffer.hpp"
#include <rocsolver/rocsolver.h>
#include <rocsparse/rocsparse.h>
#include <algorithm>
#include <cmath>

int main() {
    constexpr int n = 193, channels = 5;
    std::vector<int> rows{0}, cols;
    std::vector<float> matrix(n*n), coeffs, exact(n*channels), rhs(n*channels);
    for (int i = 0; i < n; ++i) {
        for (int j = std::max(i - 1, 0); j <= std::min(i + 1, n - 1); ++j) {
            cols.push_back(j);
            float weight = i == j ? (i == 0 || i == n-1 ? 1.75f : 2.5f) : -.75f;
            coeffs.push_back(weight);
            matrix[i + j*n] = weight;
        }
        rows.push_back(int(cols.size()));
        for (int c = 0; c < channels; ++c)
            exact[i + n*c] = std::sin(.05*i*(c+1)) + (i % 23 == c ? .75f : 0.f);
    }
    Buffer<int> offsets(rows), indices(cols), info(1);
    Buffer<float> values(coeffs), dense(matrix), reference(exact), solution(n*channels), residual(n);
    hipStream_t stream{};
    rocblas_handle solver{};
    rocsparse_handle sparse{};
    CHECK(hipStreamCreate(&stream));
    CHECK(rocblas_create_handle(&solver));
    CHECK(rocblas_set_stream(solver, stream));
    CHECK(rocsparse_create_handle(&sparse));
    CHECK(rocsparse_set_stream(sparse, stream));

    rocsparse_spmat_descr a{};
    rocsparse_dnmat_descr x{}, b{};
    constexpr auto fp = rocsparse_datatype_f32_r;
    constexpr auto op = rocsparse_operation_none;
    CHECK(rocsparse_create_csr_descr(&a, n, n, cols.size(), offsets.ptr, indices.ptr,
        values.ptr, rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, fp));
    CHECK(rocsparse_create_dnmat_descr(&x, n, channels, n, reference.ptr, fp, rocsparse_order_column));
    CHECK(rocsparse_create_dnmat_descr(&b, n, channels, n, solution.ptr, fp, rocsparse_order_column));
    const float one = 1, zero = 0, minus = -1;
    size_t bytes = 0;
    auto product = [&](rocsparse_spmm_stage stage, void* scratch) {
        return rocsparse_spmm(sparse, op, op, &one, a, x, &zero, b, fp,
                              rocsparse_spmm_alg_default, stage, &bytes, scratch);
    };
    CHECK(product(rocsparse_spmm_stage_buffer_size, nullptr));
    Buffer<unsigned char> temp(std::max<size_t>(1, bytes));
    CHECK(product(rocsparse_spmm_stage_preprocess, temp.ptr));
    CHECK(product(rocsparse_spmm_stage_compute, temp.ptr));
    CHECK(hipMemcpyAsync(residual.ptr, solution.ptr, n * sizeof(float), hipMemcpyDeviceToDevice, stream));
    CHECK(rocsolver_spotrf(solver, rocblas_fill_lower, n, dense.ptr, n, info.ptr));
    CHECK(rocsolver_spotrs(solver, rocblas_fill_lower, n, channels, dense.ptr, n, solution.ptr, n));

    rocsparse_dnvec_descr v{}, r{};
    CHECK(rocsparse_create_dnvec_descr(&v, n, solution.ptr, fp));
    CHECK(rocsparse_create_dnvec_descr(&r, n, residual.ptr, fp));
    rocsparse_spmv_descr desc{};
    CHECK(rocsparse_create_spmv_descr(&desc));
    constexpr auto alg = rocsparse_spmv_alg_default;
    CHECK(rocsparse_spmv_set_input(sparse, desc, rocsparse_spmv_input_alg, &alg, sizeof(alg), nullptr));
    CHECK(rocsparse_spmv_set_input(sparse, desc, rocsparse_spmv_input_operation,
                                    &op, sizeof(op), nullptr));
    CHECK(rocsparse_spmv_set_input(sparse, desc, rocsparse_spmv_input_compute_datatype,
                                    &fp, sizeof(fp), nullptr));
    CHECK(rocsparse_spmv_set_input(sparse, desc, rocsparse_spmv_input_scalar_datatype,
                                    &fp, sizeof(fp), nullptr));
    size_t analysis = 0, compute = 0;
    CHECK(rocsparse_v2_spmv_buffer_size(sparse, desc, a, v, r, rocsparse_v2_spmv_stage_analysis,
                                         &analysis, nullptr));
    Buffer<unsigned char> work(analysis);
    CHECK(rocsparse_v2_spmv(sparse, desc, &one, a, v, &minus, r, rocsparse_v2_spmv_stage_analysis,
                             analysis, work.ptr, nullptr));
    CHECK(rocsparse_v2_spmv_buffer_size(sparse, desc, a, v, r, rocsparse_v2_spmv_stage_compute,
                                         &compute, nullptr));
    Buffer<unsigned char> extra(compute);
    CHECK(rocsparse_v2_spmv(sparse, desc, &one, a, v, &minus, r, rocsparse_v2_spmv_stage_compute,
                             compute, extra.ptr, nullptr));
    float norm = 0;
    CHECK(rocblas_snrm2(solver, n, residual.ptr, 1, &norm));
    CHECK(hipStreamSynchronize(stream));
    int status = -1;
    CHECK(hipMemcpy(&status, info.ptr, sizeof(status), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(rhs.data(), solution.ptr, rhs.size()*sizeof(float), hipMemcpyDeviceToHost));
    CHECK(rocsparse_destroy_spmv_descr(desc));
    CHECK(rocsparse_destroy_dnvec_descr(r));
    CHECK(rocsparse_destroy_dnvec_descr(v));
    CHECK(rocsparse_destroy_dnmat_descr(b));
    CHECK(rocsparse_destroy_dnmat_descr(x));
    CHECK(rocsparse_destroy_spmat_descr(a));
    CHECK(rocsparse_destroy_handle(sparse));
    CHECK(rocblas_destroy_handle(solver));
    CHECK(hipStreamDestroy(stream));
    if (status || !std::isfinite(norm)) return 1;
    float worst = 0;
    for (size_t i = 0; i < rhs.size(); ++i) {
        if (!std::isfinite(rhs[i])) return 1;
        worst = std::max(worst, std::abs(rhs[i] - exact[i]));
    }
    std::printf("rocSPARSE and rocSOLVER recovered %d signals, max error %.3g, residual %.3g\n",
                channels, worst, norm);
    return worst > 2e-6f || norm > 1e-5f;
}
