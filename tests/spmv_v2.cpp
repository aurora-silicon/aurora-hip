// Analysis follows CSR structure. Updating numerical values leaves it valid.
#include <rocsparse/rocsparse.h>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d failed %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    rocsparse_handle h{};
    rocsparse_spmv_descr d{};
    rocsparse_spmat_descr a{};
    rocsparse_dnvec_descr x{}, y{};
    hipStream_t stream{};
    CHECK(!hipStreamCreate(&stream));
    CHECK(!rocsparse_create_handle(&h));
    CHECK(!rocsparse_set_stream(h, stream));
    CHECK(!rocsparse_create_spmv_descr(&d));
    int *rows{}, *cols{}, *other{};
    float *data{}, *replacement{}, *input{}, *output{};
    CHECK(!hipMallocManaged(&rows, 4*sizeof(int)));
    CHECK(!hipMallocManaged(&cols, 3*sizeof(int)));
    CHECK(!hipMallocManaged(&other, 3*sizeof(int)));
    CHECK(!hipMallocManaged(&data, 3*sizeof(float)));
    CHECK(!hipMallocManaged(&replacement, 3*sizeof(float)));
    CHECK(!hipMallocManaged(&input, 3*sizeof(float)));
    CHECK(!hipMallocManaged(&output, 3*sizeof(float)));
    for (int i = 0; i < 3; ++i) {
        rows[i] = cols[i] = i;
        other[i] = 2-i;
        data[i] = 2;
        replacement[i] = 3;
        input[i] = i + 1;
    }
    rows[3] = 3;
    constexpr auto fp = rocsparse_datatype_f32_r;
    constexpr auto index = rocsparse_indextype_i32;
    CHECK(!rocsparse_create_csr_descr(&a, 3, 3, 3, rows, cols, data, index, index,
                                      rocsparse_index_base_zero, fp));
    CHECK(!rocsparse_create_dnvec_descr(&x, 3, input, fp));
    CHECK(!rocsparse_create_dnvec_descr(&y, 3, output, fp));
    const float one = 1, zero = 0;
    constexpr auto analysis = rocsparse_v2_spmv_stage_analysis;
    constexpr auto compute = rocsparse_v2_spmv_stage_compute;
    size_t size = 0;
    rocsparse_error error{};
    CHECK(rocsparse_v2_spmv_buffer_size(h, d, a, x, y, analysis, &size, &error) ==
          rocsparse_status_invalid_value);
    CHECK(error && rocsparse_error_get_message(error));
    CHECK(!rocsparse_destroy_error(error));
    auto set = [&](rocsparse_spmv_input field, auto value) {
        return rocsparse_spmv_set_input(h, d, field, &value, sizeof(value), nullptr);
    };
    CHECK(set(rocsparse_spmv_input_operation, rocsparse_operation_transpose) ==
          rocsparse_status_not_implemented);
    CHECK(!set(rocsparse_spmv_input_alg, rocsparse_spmv_alg_default));
    CHECK(!set(rocsparse_spmv_input_operation, rocsparse_operation_none));
    CHECK(!set(rocsparse_spmv_input_compute_datatype, fp));
    CHECK(!set(rocsparse_spmv_input_scalar_datatype, fp));
    CHECK(!rocsparse_v2_spmv_buffer_size(h, d, a, x, y, analysis, &size, nullptr));
    void* work{};
    CHECK(size && !hipMalloc(&work, size));
    auto apply = [&](rocsparse_v2_spmv_stage stage, size_t bytes = 0, void* p = nullptr) {
        return rocsparse_v2_spmv(h, d, &one, a, x, &zero, y, stage, bytes, p, nullptr);
    };
    CHECK(apply(compute) == rocsparse_status_not_initialized);
    CHECK(apply(analysis, size-1, work) == rocsparse_status_invalid_size);
    CHECK(!apply(analysis, size, work));
    CHECK(!rocsparse_csr_set_pointers(a, rows, cols, replacement));
    CHECK(!apply(compute));
    CHECK(!hipStreamSynchronize(stream));
    CHECK(output[0] == 3 && output[2] == 9);
    CHECK(!rocsparse_csr_set_pointers(a, rows, other, data));
    CHECK(apply(compute) == rocsparse_status_not_initialized);
    CHECK(!apply(analysis, size, work));
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    CHECK(!hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(!apply(compute));
    CHECK(!hipStreamEndCapture(stream, &graph));
    CHECK(!hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(!hipGraphDestroy(graph));
    for (int t = 1; t <= 3; ++t) {
        input[0] = t;
        CHECK(!hipGraphLaunch(exec, stream));
        CHECK(!hipStreamSynchronize(stream));
        CHECK(output[0] == 6 && output[1] == 4 && output[2] == 2*t);
    }
    CHECK(!hipGraphExecDestroy(exec));
    other[0] = 3;
    CHECK(apply(analysis, size, work) != rocsparse_status_success);
    CHECK(apply(compute) == rocsparse_status_not_initialized);
    CHECK(!rocsparse_destroy_spmv_descr(d));
    CHECK(!rocsparse_destroy_spmat_descr(a));
    CHECK(!rocsparse_destroy_dnvec_descr(x));
    CHECK(!rocsparse_destroy_dnvec_descr(y));
    CHECK(!rocsparse_destroy_handle(h));
    CHECK(!hipStreamDestroy(stream));
    CHECK(!hipFree(work));
    CHECK(!hipFree(rows));
    CHECK(!hipFree(cols));
    CHECK(!hipFree(other));
    CHECK(!hipFree(data));
    CHECK(!hipFree(replacement));
    CHECK(!hipFree(input));
    CHECK(!hipFree(output));
    std::puts("rocSPARSE v2 analysis, rebinding and graph checks passed");
}
