#pragma once

// Included by rocsparse.h after the descriptor and status definitions.
#include <cstring>
#include <new>

enum rocsparse_spmv_input : int {
    rocsparse_spmv_input_alg,
    rocsparse_spmv_input_operation,
    rocsparse_spmv_input_scalar_datatype,
    rocsparse_spmv_input_compute_datatype,
    rocsparse_spmv_input_nnz_use_starting_block_ids,
    rocsparse_spmv_input_enable_extra
};
enum rocsparse_v2_spmv_stage : int {
    rocsparse_v2_spmv_stage_analysis,
    rocsparse_v2_spmv_stage_compute
};
struct _rocsparse_spmv_descr {
    unsigned configured{};
    uint64_t analyzed{};
};
using rocsparse_spmv_descr = _rocsparse_spmv_descr*;
struct _rocsparse_error { const char* message; };
using rocsparse_error = _rocsparse_error*;

extern "C" uint64_t auroraSpmvStructure(hipsparseConstSpMatDescr_t,
                                        hipsparseConstDnVecDescr_t, hipsparseConstDnVecDescr_t);

namespace aurora::rocsparse {
inline rocsparse_status report(rocsparse_status s, rocsparse_error* error) {
    if (error)
        *error = s == rocsparse_status_success ? nullptr :
            new (std::nothrow) _rocsparse_error{rocsparse_get_status_description(s)};
    return s;
}
} // namespace aurora::rocsparse

inline rocsparse_status rocsparse_destroy_error(rocsparse_error e) {
    delete e;
    return rocsparse_status_success;
}
inline const char* rocsparse_error_get_message(rocsparse_error e) {
    return e ? e->message : nullptr;
}
inline rocsparse_status rocsparse_create_spmv_descr(rocsparse_spmv_descr* out) {
    if (!out) return rocsparse_status_invalid_pointer;
    *out = new (std::nothrow) _rocsparse_spmv_descr;
    return *out ? rocsparse_status_success : rocsparse_status_memory_error;
}
inline rocsparse_status rocsparse_destroy_spmv_descr(rocsparse_spmv_descr d) {
    delete d;
    return rocsparse_status_success;
}

inline rocsparse_status rocsparse_spmv_set_input(rocsparse_handle h, rocsparse_spmv_descr d,
    rocsparse_spmv_input field, const void* data, size_t bytes, rocsparse_error* error) {
    using aurora::rocsparse::report;
    if (!h) return report(rocsparse_status_invalid_handle, error);
    if (!d || !data) return report(rocsparse_status_invalid_pointer, error);
    if (bytes != sizeof(int)) return report(rocsparse_status_invalid_size, error);
    int value;
    std::memcpy(&value, data, sizeof(value));
    int supported;
    switch (field) {
    case rocsparse_spmv_input_alg: supported = rocsparse_spmv_alg_default; break;
    case rocsparse_spmv_input_operation: supported = rocsparse_operation_none; break;
    case rocsparse_spmv_input_scalar_datatype:
    case rocsparse_spmv_input_compute_datatype: supported = rocsparse_datatype_f32_r; break;
    case rocsparse_spmv_input_nnz_use_starting_block_ids:
    case rocsparse_spmv_input_enable_extra: return report(rocsparse_status_not_implemented, error);
    default: return report(rocsparse_status_invalid_value, error);
    }
    if (value != supported) return report(rocsparse_status_not_implemented, error);
    d->configured |= 1u << field;
    return report(rocsparse_status_success, error);
}

inline rocsparse_status rocsparse_v2_spmv_buffer_size(rocsparse_handle h, rocsparse_spmv_descr d,
    rocsparse_const_spmat_descr a, rocsparse_const_dnvec_descr x, rocsparse_const_dnvec_descr y,
    rocsparse_v2_spmv_stage stage, size_t* bytes, rocsparse_error* error) {
    using aurora::rocsparse::report;
    if (!h) return report(rocsparse_status_invalid_handle, error);
    if (!d || !a || !x || !y || !bytes) return report(rocsparse_status_invalid_pointer, error);
    if (d->configured != 15 || (stage != rocsparse_v2_spmv_stage_analysis &&
                                stage != rocsparse_v2_spmv_stage_compute))
        return report(rocsparse_status_invalid_value, error);
    if (!auroraSpmvStructure(a, x, y)) return report(rocsparse_status_invalid_size, error);
    *bytes = stage == rocsparse_v2_spmv_stage_analysis ? sizeof(unsigned) : 0;
    return report(rocsparse_status_success, error);
}

inline rocsparse_status rocsparse_v2_spmv(rocsparse_handle h, rocsparse_spmv_descr d,
    const void* alpha, rocsparse_const_spmat_descr a, rocsparse_const_dnvec_descr x,
    const void* beta, rocsparse_dnvec_descr y, rocsparse_v2_spmv_stage stage, size_t bytes,
    void* workspace, rocsparse_error* error) {
    using aurora::rocsparse::report;
    size_t need{};
    auto s = rocsparse_v2_spmv_buffer_size(h, d, a, x, y, stage, &need, error);
    if (s != rocsparse_status_success) return s;
    if (bytes < need) return report(rocsparse_status_invalid_size, error);
    if ((need && !workspace) || !alpha || !beta)
        return report(rocsparse_status_invalid_pointer, error);
    const auto id = auroraSpmvStructure(a, x, y);
    constexpr auto op = HIPSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr auto alg = HIPSPARSE_SPMV_ALG_DEFAULT;
    if (stage == rocsparse_v2_spmv_stage_analysis) {
        d->analyzed = 0;
        s = aurora::rocsparse::status(hipsparseSpMV_preprocess(
            h, op, alpha, a, x, beta, y, HIP_R_32F, alg, workspace));
        if (s == rocsparse_status_success) d->analyzed = id;
    } else {
        if (d->analyzed != id) return report(rocsparse_status_not_initialized, error);
        s = aurora::rocsparse::status(hipsparseSpMV(h, op, alpha, a, x, beta, y, HIP_R_32F, alg, nullptr));
    }
    return report(s, error);
}
