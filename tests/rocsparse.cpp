#include <cstdio>
#include <cstdlib>
#include <rocsparse/rocsparse.h>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr);                         \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)
#define OK(expr) CHECK((expr) == rocsparse_status_success)

int main() {
    constexpr auto fp = rocsparse_datatype_f32_r;
    constexpr auto i32 = rocsparse_indextype_i32;
    constexpr auto none = rocsparse_operation_none;
    constexpr auto badptr = rocsparse_status_invalid_pointer;
    rocsparse_handle h{};
    CHECK(rocsparse_create_handle(nullptr) == badptr);
    OK(rocsparse_create_handle(&h));
    CHECK(rocsparse_set_pointer_mode(h, static_cast<rocsparse_pointer_mode>(17)) ==
          rocsparse_status_invalid_value);
    rocsparse_pointer_mode mode{};
    OK(rocsparse_get_pointer_mode(h, &mode));
    CHECK(mode == rocsparse_pointer_mode_host);
    hipStream_t stream{}, got{};
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    OK(rocsparse_set_stream(h, stream));
    OK(rocsparse_get_stream(h, &got));
    CHECK(got == stream);
    int* idx{};
    float* v{};
    CHECK(hipMallocManaged(&idx, 5 * sizeof(int)) == hipSuccess);
    CHECK(hipMallocManaged(&v, 18 * sizeof(float)) == hipSuccess);
    idx[0] = 1;
    idx[1] = 2;
    idx[2] = 3;
    idx[3] = 1;
    idx[4] = 2;
    v[0] = 2;
    v[1] = 3;
    v[2] = 5;
    v[3] = 7;
    rocsparse_const_spmat_descr a{};
    OK(rocsparse_create_const_csr_descr(&a, 2, 2, 2, idx, idx + 3, v, i32, i32,
                                        rocsparse_index_base_one, fp));
    const void* p{};
    OK(rocsparse_const_spmat_get_values(a, &p));
    CHECK(p == v);
    rocsparse_const_dnvec_descr x{};
    rocsparse_dnvec_descr y{};
    CHECK(rocsparse_create_dnvec_descr(&y, -1, v, fp) == rocsparse_status_invalid_size);
    CHECK(rocsparse_create_dnvec_descr(&y, 1, v, rocsparse_datatype_f64_r) ==
          rocsparse_status_not_implemented);
    OK(rocsparse_create_const_dnvec_descr(&x, 2, v + 2, fp));
    OK(rocsparse_create_dnvec_descr(&y, 2, v + 4, fp));
    float one = 1, zero = 0;
    auto mv = [&](rocsparse_spmv_stage stage, size_t* bytes, void* scratch,
                  rocsparse_spmv_alg alg = rocsparse_spmv_alg_default) {
        return rocsparse_spmv(h, none, &one, a, x, &zero, y, fp, alg, stage, bytes, scratch);
    };
    size_t n = 0;
    CHECK(mv(rocsparse_spmv_stage_buffer_size, nullptr, nullptr) == badptr);
    CHECK(mv(rocsparse_spmv_stage_buffer_size, &n, nullptr, rocsparse_spmv_alg_csr_adaptive) ==
          rocsparse_status_not_implemented);
    OK(mv(rocsparse_spmv_stage_buffer_size, &n, nullptr));
    CHECK(n == 4);
    CHECK(mv(rocsparse_spmv_stage_preprocess, &n, nullptr) == badptr);
    size_t shortSize = n - 1;
    CHECK(mv(rocsparse_spmv_stage_preprocess, &shortSize, v + 14) == rocsparse_status_invalid_size);
    idx[3] = 0;
    CHECK(mv(rocsparse_spmv_stage_preprocess, &n, v + 14) == rocsparse_status_invalid_value);
    idx[3] = 1;
    OK(mv(rocsparse_spmv_stage_preprocess, &n, v + 14));
    OK(mv(rocsparse_spmv_stage_compute, nullptr, nullptr));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(v[4] == 10 && v[5] == 21);

    rocsparse_const_dnmat_descr b{};
    rocsparse_dnmat_descr c{};
    v[6] = 1;
    v[7] = 2;
    v[8] = 3;
    v[9] = 4;
    v[15] = 1;
    v[16] = 0;
    OK(rocsparse_create_const_dnmat_descr(&b, 2, 2, 2, v + 6, fp, rocsparse_order_row));
    OK(rocsparse_create_dnmat_descr(&c, 2, 2, 2, v + 10, fp, rocsparse_order_column));
    OK(rocsparse_set_pointer_mode(h, rocsparse_pointer_mode_device));
    auto mm = [&](rocsparse_spmm_stage stage, void* scratch) {
        return rocsparse_spmm(h, none, none, v + 15, a, b, v + 16, c, fp,
                              rocsparse_spmm_alg_default, stage, &n, scratch);
    };
    CHECK(mm(static_cast<rocsparse_spmm_stage>(0), nullptr) == rocsparse_status_invalid_value);
    OK(mm(rocsparse_spmm_stage_buffer_size, nullptr));
    CHECK(n == 4);
    OK(mm(rocsparse_spmm_stage_preprocess, v + 14));
    OK(mm(rocsparse_spmm_stage_compute, nullptr));
    CHECK(hipStreamSynchronize(stream) == hipSuccess);
    CHECK(v[10] == 2 && v[11] == 9 && v[12] == 4 && v[13] == 12);
    OK(rocsparse_destroy_dnmat_descr(c));
    OK(rocsparse_destroy_dnmat_descr(b));
    OK(rocsparse_destroy_dnvec_descr(x));
    OK(rocsparse_destroy_dnvec_descr(y));
    OK(rocsparse_destroy_spmat_descr(a));
    OK(rocsparse_destroy_handle(h));
    CHECK(hipFree(idx) == hipSuccess);
    CHECK(hipFree(v) == hipSuccess);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}
