#pragma once

// C++ source bridge to Aurora hipSPARSE. Descriptor storage remains owned
// by hipSPARSE and the application retains ownership of every data buffer.
#include <cstdint>
#include <hipsparse/hipsparse.h>

using rocsparse_int = int32_t;
using rocsparse_handle = struct _rocsparse_handle*;
using rocsparse_spmat_descr = hipsparseSpMatDescr_t;
using rocsparse_const_spmat_descr = hipsparseConstSpMatDescr_t;
using rocsparse_dnvec_descr = struct _rocsparse_dnvec_descr*;
using rocsparse_const_dnvec_descr = const _rocsparse_dnvec_descr*;
using rocsparse_dnmat_descr = struct _rocsparse_dnmat_descr*;
using rocsparse_const_dnmat_descr = const _rocsparse_dnmat_descr*;
enum rocsparse_pointer_mode : int {
    rocsparse_pointer_mode_host = 0,
    rocsparse_pointer_mode_device = 1
};
enum rocsparse_operation : int {
    rocsparse_operation_none = 111,
    rocsparse_operation_transpose = 112,
    rocsparse_operation_conjugate_transpose = 113
};
enum rocsparse_order : int { rocsparse_order_row = 0, rocsparse_order_column = 1 };
enum rocsparse_index_base : int { rocsparse_index_base_zero = 0, rocsparse_index_base_one = 1 };
enum rocsparse_indextype : int {
    rocsparse_indextype_u16 = 1,
    rocsparse_indextype_i32 = 2,
    rocsparse_indextype_i64 = 3
};
enum rocsparse_datatype : int {
    rocsparse_datatype_f16_r = 150,
    rocsparse_datatype_f32_r = 151,
    rocsparse_datatype_f64_r = 152,
    rocsparse_datatype_f32_c = 154,
    rocsparse_datatype_f64_c = 155,
    rocsparse_datatype_i8_r = 160,
    rocsparse_datatype_u8_r = 161,
    rocsparse_datatype_i32_r = 162,
    rocsparse_datatype_u32_r = 163,
    rocsparse_datatype_bf16_r = 168
};
enum rocsparse_spmv_alg : int {
    rocsparse_spmv_alg_default = 0,
    rocsparse_spmv_alg_coo = 1,
    rocsparse_spmv_alg_csr_adaptive = 2,
    rocsparse_spmv_alg_csr_rowsplit = 3,
    rocsparse_spmv_alg_ell = 4,
    rocsparse_spmv_alg_coo_atomic = 5,
    rocsparse_spmv_alg_bsr = 6,
    rocsparse_spmv_alg_csr_lrb = 7,
    rocsparse_spmv_alg_csr_nnzsplit = 8,
    rocsparse_spmv_alg_sell = 9,
    rocsparse_spmv_alg_csr_stream = rocsparse_spmv_alg_csr_rowsplit
};
enum rocsparse_spmm_alg : int {
    rocsparse_spmm_alg_default = 0,
    rocsparse_spmm_alg_csr = 1,
    rocsparse_spmm_alg_coo_segmented = 2,
    rocsparse_spmm_alg_coo_atomic = 3,
    rocsparse_spmm_alg_csr_row_split = 4,
    rocsparse_spmm_alg_csr_merge = 5,
    rocsparse_spmm_alg_coo_segmented_atomic = 6,
    rocsparse_spmm_alg_bell = 7,
    rocsparse_spmm_alg_bsr = 8,
    rocsparse_spmm_alg_csr_merge_path = 9,
    rocsparse_spmm_alg_csr_nnz_split = rocsparse_spmm_alg_csr_merge
};
enum rocsparse_spmv_stage : int {
    rocsparse_spmv_stage_buffer_size = 1,
    rocsparse_spmv_stage_preprocess = 2,
    rocsparse_spmv_stage_compute = 3
};
enum rocsparse_spmm_stage : int {
    rocsparse_spmm_stage_buffer_size = 1,
    rocsparse_spmm_stage_preprocess = 2,
    rocsparse_spmm_stage_compute = 3
};
enum rocsparse_status : int {
    rocsparse_status_success = 0,
    rocsparse_status_invalid_handle = 1,
    rocsparse_status_not_implemented = 2,
    rocsparse_status_invalid_pointer = 3,
    rocsparse_status_invalid_size = 4,
    rocsparse_status_memory_error = 5,
    rocsparse_status_internal_error = 6,
    rocsparse_status_invalid_value = 7,
    rocsparse_status_arch_mismatch = 8,
    rocsparse_status_zero_pivot = 9,
    rocsparse_status_not_initialized = 10,
    rocsparse_status_type_mismatch = 11,
    rocsparse_status_requires_sorted_storage = 12,
    rocsparse_status_thrown_exception = 13,
    rocsparse_status_continue = 14,
};
inline const char* rocsparse_get_status_name(rocsparse_status s) {
    constexpr const char* names[] = {
        "rocsparse_status_success",
        "rocsparse_status_invalid_handle",
        "rocsparse_status_not_implemented",
        "rocsparse_status_invalid_pointer",
        "rocsparse_status_invalid_size",
        "rocsparse_status_memory_error",
        "rocsparse_status_internal_error",
        "rocsparse_status_invalid_value",
        "rocsparse_status_arch_mismatch",
        "rocsparse_status_zero_pivot",
        "rocsparse_status_not_initialized",
        "rocsparse_status_type_mismatch",
        "rocsparse_status_requires_sorted_storage",
        "rocsparse_status_thrown_exception",
        "rocsparse_status_continue",
    };
    return s >= rocsparse_status_success && s <= rocsparse_status_continue
               ? names[s]
               : "rocsparse_status_unknown";
}
inline const char* rocsparse_get_status_description(rocsparse_status s) {
    switch (s) {
    case rocsparse_status_success:
        return "Success";
    case rocsparse_status_invalid_handle:
        return "Missing sparse handle";
    case rocsparse_status_invalid_pointer:
        return "Missing or invalid pointer";
    case rocsparse_status_invalid_size:
        return "Invalid dimensions or buffer size";
    case rocsparse_status_not_implemented:
        return "Unsupported operation or data type";
    case rocsparse_status_invalid_value:
        return "Invalid argument or CSR data";
    default:
        return rocsparse_get_status_name(s);
    }
}

namespace aurora::rocsparse {
inline rocsparse_status status(hipsparseStatus_t result) {
    switch (result) {
    case HIPSPARSE_STATUS_SUCCESS:
        return rocsparse_status_success;
    case HIPSPARSE_STATUS_NOT_INITIALIZED:
        return rocsparse_status_invalid_handle;
    case HIPSPARSE_STATUS_ALLOC_FAILED:
    case HIPSPARSE_STATUS_MAPPING_ERROR:
    case HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES:
        return rocsparse_status_memory_error;
    case HIPSPARSE_STATUS_INVALID_VALUE:
        return rocsparse_status_invalid_value;
    case HIPSPARSE_STATUS_ARCH_MISMATCH:
        return rocsparse_status_arch_mismatch;
    case HIPSPARSE_STATUS_ZERO_PIVOT:
        return rocsparse_status_zero_pivot;
    case HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED:
    case HIPSPARSE_STATUS_NOT_SUPPORTED:
        return rocsparse_status_not_implemented;
    default:
        return rocsparse_status_internal_error;
    }
}
inline rocsparse_status typeStatus(rocsparse_datatype type) {
    switch (type) {
    case rocsparse_datatype_f32_r:
        return rocsparse_status_success;
    case rocsparse_datatype_f16_r:
    case rocsparse_datatype_f64_r:
    case rocsparse_datatype_f32_c:
    case rocsparse_datatype_f64_c:
    case rocsparse_datatype_i8_r:
    case rocsparse_datatype_u8_r:
    case rocsparse_datatype_i32_r:
    case rocsparse_datatype_u32_r:
    case rocsparse_datatype_bf16_r:
        return rocsparse_status_not_implemented;
    default:
        return rocsparse_status_invalid_value;
    }
}
} // namespace aurora::rocsparse

inline rocsparse_status rocsparse_create_handle(rocsparse_handle* h) {
    if (!h)
        return rocsparse_status_invalid_pointer;
    hipsparseHandle_t handle{};
    auto s = hipsparseCreate(&handle);
    *h = static_cast<rocsparse_handle>(handle);
    return aurora::rocsparse::status(s);
}
inline rocsparse_status rocsparse_destroy_handle(rocsparse_handle h) {
    return aurora::rocsparse::status(hipsparseDestroy(h));
}
inline rocsparse_status rocsparse_set_stream(rocsparse_handle h, hipStream_t stream) {
    return aurora::rocsparse::status(hipsparseSetStream(h, stream));
}
inline rocsparse_status rocsparse_get_stream(rocsparse_handle h, hipStream_t* stream) {
    if (!h)
        return rocsparse_status_invalid_handle;
    if (!stream)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseGetStream(h, stream));
}
inline rocsparse_status rocsparse_set_pointer_mode(rocsparse_handle h,
                                                   rocsparse_pointer_mode mode) {
    if (!h)
        return rocsparse_status_invalid_handle;
    if (mode != rocsparse_pointer_mode_host && mode != rocsparse_pointer_mode_device)
        return rocsparse_status_invalid_value;
    return aurora::rocsparse::status(hipsparseSetPointerMode(
        h, mode == rocsparse_pointer_mode_host ? HIPSPARSE_POINTER_MODE_HOST
                                               : HIPSPARSE_POINTER_MODE_DEVICE));
}
inline rocsparse_status rocsparse_get_pointer_mode(rocsparse_handle h,
                                                   rocsparse_pointer_mode* mode) {
    if (!h)
        return rocsparse_status_invalid_handle;
    if (!mode)
        return rocsparse_status_invalid_pointer;
    hipsparsePointerMode_t m;
    auto s = hipsparseGetPointerMode(h, &m);
    if (s == HIPSPARSE_STATUS_SUCCESS)
        *mode = m == HIPSPARSE_POINTER_MODE_HOST ? rocsparse_pointer_mode_host
                                                 : rocsparse_pointer_mode_device;
    return aurora::rocsparse::status(s);
}

inline rocsparse_status
rocsparse_create_csr_descr(rocsparse_spmat_descr* desc, int64_t rows, int64_t cols, int64_t nnz,
                           void* offsets, void* columns, void* values,
                           rocsparse_indextype offsetType, rocsparse_indextype colType,
                           rocsparse_index_base base, rocsparse_datatype type) {
    if (!desc)
        return rocsparse_status_invalid_pointer;
    if (rows < 0 || cols < 0 || nnz < 0 || (nnz && (!rows || !cols)))
        return rocsparse_status_invalid_size;
    if (base != rocsparse_index_base_zero && base != rocsparse_index_base_one)
        return rocsparse_status_invalid_value;
    if (offsetType < rocsparse_indextype_u16 || offsetType > rocsparse_indextype_i64 ||
        colType < rocsparse_indextype_u16 || colType > rocsparse_indextype_i64)
        return rocsparse_status_invalid_value;
    if (offsetType != rocsparse_indextype_i32 || colType != rocsparse_indextype_i32)
        return rocsparse_status_not_implemented;
    if (type != rocsparse_datatype_f32_r)
        return aurora::rocsparse::typeStatus(type);
    if ((rows && !offsets && (nnz || columns || values)) || (nnz && (!columns || !values)))
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseCreateCsr(
        desc, rows, cols, nnz, offsets, columns, values, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I,
        base == rocsparse_index_base_zero ? HIPSPARSE_INDEX_BASE_ZERO : HIPSPARSE_INDEX_BASE_ONE,
        HIP_R_32F));
}
inline rocsparse_status rocsparse_create_const_csr_descr(
    rocsparse_const_spmat_descr* desc, int64_t rows, int64_t cols, int64_t nnz, const void* offsets,
    const void* columns, const void* values, rocsparse_indextype offsetType,
    rocsparse_indextype colType, rocsparse_index_base base, rocsparse_datatype type) {
    if (!desc)
        return rocsparse_status_invalid_pointer;
    rocsparse_spmat_descr d{};
    auto s = rocsparse_create_csr_descr(&d, rows, cols, nnz, const_cast<void*>(offsets),
                                        const_cast<void*>(columns), const_cast<void*>(values),
                                        offsetType, colType, base, type);
    if (s == rocsparse_status_success)
        *desc = d;
    return s;
}
inline rocsparse_status rocsparse_spmat_get_size(rocsparse_const_spmat_descr d, int64_t* rows,
                                                 int64_t* cols, int64_t* nnz) {
    if (!d || !rows || !cols || !nnz)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseSpMatGetSize(d, rows, cols, nnz));
}
inline rocsparse_status rocsparse_csr_set_pointers(rocsparse_spmat_descr d, void* offsets,
                                                   void* columns, void* values) {
    if (!d)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseCsrSetPointers(d, offsets, columns, values));
}
inline rocsparse_status rocsparse_create_dnvec_descr(rocsparse_dnvec_descr* desc, int64_t size,
                                                     void* data, rocsparse_datatype type) {
    if (!desc || (size > 0 && !data))
        return rocsparse_status_invalid_pointer;
    if (size < 0)
        return rocsparse_status_invalid_size;
    if (type != rocsparse_datatype_f32_r)
        return aurora::rocsparse::typeStatus(type);
    hipsparseDnVecDescr_t d{};
    auto s = hipsparseCreateDnVec(&d, size, data, HIP_R_32F);
    if (s == HIPSPARSE_STATUS_SUCCESS)
        *desc = static_cast<rocsparse_dnvec_descr>(d);
    return aurora::rocsparse::status(s);
}
inline rocsparse_status rocsparse_create_const_dnvec_descr(rocsparse_const_dnvec_descr* desc,
                                                           int64_t size, const void* data,
                                                           rocsparse_datatype type) {
    if (!desc)
        return rocsparse_status_invalid_pointer;
    rocsparse_dnvec_descr d{};
    auto s = rocsparse_create_dnvec_descr(&d, size, const_cast<void*>(data), type);
    if (s == rocsparse_status_success)
        *desc = d;
    return s;
}
inline rocsparse_status rocsparse_create_dnmat_descr(rocsparse_dnmat_descr* desc, int64_t rows,
                                                     int64_t cols, int64_t ld, void* data,
                                                     rocsparse_datatype type,
                                                     rocsparse_order order) {
    if (!desc)
        return rocsparse_status_invalid_pointer;
    if (order != rocsparse_order_row && order != rocsparse_order_column)
        return rocsparse_status_invalid_value;
    if (rows < 0 || cols < 0 || ld < 0 ||
        (rows && cols && ld < (order == rocsparse_order_row ? cols : rows)))
        return rocsparse_status_invalid_size;
    if (rows && cols && !data)
        return rocsparse_status_invalid_pointer;
    if (type != rocsparse_datatype_f32_r)
        return aurora::rocsparse::typeStatus(type);
    hipsparseDnMatDescr_t d{};
    auto s = hipsparseCreateDnMat(&d, rows, cols, ld, data, HIP_R_32F,
                                  order == rocsparse_order_row ? HIPSPARSE_ORDER_ROW
                                                               : HIPSPARSE_ORDER_COL);
    if (s == HIPSPARSE_STATUS_SUCCESS)
        *desc = static_cast<rocsparse_dnmat_descr>(d);
    return aurora::rocsparse::status(s);
}
inline rocsparse_status rocsparse_create_const_dnmat_descr(rocsparse_const_dnmat_descr* desc,
                                                           int64_t rows, int64_t cols, int64_t ld,
                                                           const void* data,
                                                           rocsparse_datatype type,
                                                           rocsparse_order order) {
    if (!desc)
        return rocsparse_status_invalid_pointer;
    rocsparse_dnmat_descr d{};
    auto s = rocsparse_create_dnmat_descr(&d, rows, cols, ld, const_cast<void*>(data), type, order);
    if (s == rocsparse_status_success)
        *desc = d;
    return s;
}

inline rocsparse_status rocsparse_destroy_spmat_descr(rocsparse_const_spmat_descr d) {
    if (!d)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDestroySpMat(d));
}
inline rocsparse_status rocsparse_spmat_get_values(rocsparse_spmat_descr d, void** values) {
    if (!d || !values)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseSpMatGetValues(d, values));
}
inline rocsparse_status rocsparse_const_spmat_get_values(rocsparse_const_spmat_descr d,
                                                         const void** values) {
    if (!values)
        return rocsparse_status_invalid_pointer;
    void* data{};
    auto s = rocsparse_spmat_get_values(const_cast<rocsparse_spmat_descr>(d), &data);
    if (s == rocsparse_status_success)
        *values = data;
    return s;
}
inline rocsparse_status rocsparse_spmat_set_values(rocsparse_spmat_descr d, void* values) {
    if (!d)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseSpMatSetValues(d, values));
}

inline rocsparse_status rocsparse_destroy_dnvec_descr(rocsparse_const_dnvec_descr d) {
    if (!d)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDestroyDnVec(d));
}
inline rocsparse_status rocsparse_dnvec_get_values(rocsparse_dnvec_descr d, void** values) {
    if (!d || !values)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDnVecGetValues(d, values));
}
inline rocsparse_status rocsparse_const_dnvec_get_values(rocsparse_const_dnvec_descr d,
                                                         const void** values) {
    if (!values)
        return rocsparse_status_invalid_pointer;
    void* data{};
    auto s = rocsparse_dnvec_get_values(const_cast<rocsparse_dnvec_descr>(d), &data);
    if (s == rocsparse_status_success)
        *values = data;
    return s;
}
inline rocsparse_status rocsparse_dnvec_set_values(rocsparse_dnvec_descr d, void* values) {
    if (!d)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDnVecSetValues(d, values));
}

inline rocsparse_status rocsparse_destroy_dnmat_descr(rocsparse_const_dnmat_descr d) {
    if (!d)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDestroyDnMat(d));
}
inline rocsparse_status rocsparse_dnmat_get_values(rocsparse_dnmat_descr d, void** values) {
    if (!d || !values)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDnMatGetValues(d, values));
}
inline rocsparse_status rocsparse_const_dnmat_get_values(rocsparse_const_dnmat_descr d,
                                                         const void** values) {
    if (!values)
        return rocsparse_status_invalid_pointer;
    void* data{};
    auto s = rocsparse_dnmat_get_values(const_cast<rocsparse_dnmat_descr>(d), &data);
    if (s == rocsparse_status_success)
        *values = data;
    return s;
}
inline rocsparse_status rocsparse_dnmat_set_values(rocsparse_dnmat_descr d, void* values) {
    if (!d)
        return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDnMatSetValues(d, values));
}

inline rocsparse_status rocsparse_spmv(rocsparse_handle h, rocsparse_operation op,
                                       const void* alpha, rocsparse_const_spmat_descr a,
                                       rocsparse_const_dnvec_descr x, const void* beta,
                                       rocsparse_dnvec_descr y, rocsparse_datatype type,
                                       rocsparse_spmv_alg alg, rocsparse_spmv_stage stage,
                                       size_t* bytes, void* scratch) {
    if (!h)
        return rocsparse_status_invalid_handle;
    if (!alpha || !a || !x || !beta || !y)
        return rocsparse_status_invalid_pointer;
    if (stage < rocsparse_spmv_stage_buffer_size || stage > rocsparse_spmv_stage_compute ||
        alg < 0 || alg > 9 || op < rocsparse_operation_none ||
        op > rocsparse_operation_conjugate_transpose)
        return rocsparse_status_invalid_value;

    if (op != rocsparse_operation_none || alg != rocsparse_spmv_alg_default)
        return rocsparse_status_not_implemented;
    if (type != rocsparse_datatype_f32_r)
        return aurora::rocsparse::typeStatus(type);
    if (stage == rocsparse_spmv_stage_compute)
        return aurora::rocsparse::status(hipsparseSpMV(h, HIPSPARSE_OPERATION_NON_TRANSPOSE, alpha,
                                                       a, x, beta, y, HIP_R_32F,
                                                       HIPSPARSE_SPMV_ALG_DEFAULT, scratch));
    if (stage == rocsparse_spmv_stage_buffer_size && !bytes)
        return rocsparse_status_invalid_pointer;
    size_t needed = 0;
    auto s = hipsparseSpMV_bufferSize(h, HIPSPARSE_OPERATION_NON_TRANSPOSE, alpha, a, x, beta, y,
                                      HIP_R_32F, HIPSPARSE_SPMV_ALG_DEFAULT, &needed);
    if (s != HIPSPARSE_STATUS_SUCCESS)
        return aurora::rocsparse::status(s);
    if (stage == rocsparse_spmv_stage_buffer_size) {
        *bytes = needed;
        return rocsparse_status_success;
    }
    if (needed && !scratch)
        return rocsparse_status_invalid_pointer;
    if (bytes && *bytes < needed)
        return rocsparse_status_invalid_size;
    return aurora::rocsparse::status(hipsparseSpMV_preprocess(h, HIPSPARSE_OPERATION_NON_TRANSPOSE,
                                                              alpha, a, x, beta, y, HIP_R_32F,
                                                              HIPSPARSE_SPMV_ALG_DEFAULT, scratch));
}

inline rocsparse_status rocsparse_spmm(rocsparse_handle h, rocsparse_operation op,
                                       rocsparse_operation opB, const void* alpha,
                                       rocsparse_const_spmat_descr a, rocsparse_const_dnmat_descr x,
                                       const void* beta, rocsparse_dnmat_descr y,
                                       rocsparse_datatype type, rocsparse_spmm_alg alg,
                                       rocsparse_spmm_stage stage, size_t* bytes, void* scratch) {
    if (!h)
        return rocsparse_status_invalid_handle;
    if (!alpha || !a || !x || !beta || !y)
        return rocsparse_status_invalid_pointer;
    if (stage < rocsparse_spmm_stage_buffer_size || stage > rocsparse_spmm_stage_compute ||
        alg < 0 || alg > 9 || op < rocsparse_operation_none ||
        op > rocsparse_operation_conjugate_transpose)
        return rocsparse_status_invalid_value;
    if (opB < rocsparse_operation_none || opB > rocsparse_operation_conjugate_transpose)
        return rocsparse_status_invalid_value;
    if (opB == rocsparse_operation_conjugate_transpose)
        return rocsparse_status_not_implemented;
    if (op != rocsparse_operation_none || alg != rocsparse_spmm_alg_default)
        return rocsparse_status_not_implemented;
    if (type != rocsparse_datatype_f32_r)
        return aurora::rocsparse::typeStatus(type);
    if (stage == rocsparse_spmm_stage_compute)
        return aurora::rocsparse::status(
            hipsparseSpMM(h, HIPSPARSE_OPERATION_NON_TRANSPOSE,
                          opB == rocsparse_operation_none ? HIPSPARSE_OPERATION_NON_TRANSPOSE
                                                          : HIPSPARSE_OPERATION_TRANSPOSE,
                          alpha, a, x, beta, y, HIP_R_32F, HIPSPARSE_SPMM_ALG_DEFAULT, scratch));
    if (stage == rocsparse_spmm_stage_buffer_size && !bytes)
        return rocsparse_status_invalid_pointer;
    size_t needed = 0;
    auto s = hipsparseSpMM_bufferSize(
        h, HIPSPARSE_OPERATION_NON_TRANSPOSE,
        opB == rocsparse_operation_none ? HIPSPARSE_OPERATION_NON_TRANSPOSE
                                        : HIPSPARSE_OPERATION_TRANSPOSE,
        alpha, a, x, beta, y, HIP_R_32F, HIPSPARSE_SPMM_ALG_DEFAULT, &needed);
    if (s != HIPSPARSE_STATUS_SUCCESS)
        return aurora::rocsparse::status(s);
    if (stage == rocsparse_spmm_stage_buffer_size) {
        *bytes = needed;
        return rocsparse_status_success;
    }
    if (needed && !scratch)
        return rocsparse_status_invalid_pointer;
    if (bytes && *bytes < needed)
        return rocsparse_status_invalid_size;
    return aurora::rocsparse::status(hipsparseSpMM_preprocess(
        h, HIPSPARSE_OPERATION_NON_TRANSPOSE,
        opB == rocsparse_operation_none ? HIPSPARSE_OPERATION_NON_TRANSPOSE
                                        : HIPSPARSE_OPERATION_TRANSPOSE,
        alpha, a, x, beta, y, HIP_R_32F, HIPSPARSE_SPMM_ALG_DEFAULT, scratch));
}
#include <rocsparse/aurora_spmv_v2.hpp>

using rocsparse_mat_descr = hipsparseMatDescr_t;
using rocsparse_mat_info = struct _rocsparse_mat_info*;
enum rocsparse_direction : int { rocsparse_direction_row = 0, rocsparse_direction_column = 1 };
enum rocsparse_matrix_type : int {
    rocsparse_matrix_type_general = 0,
    rocsparse_matrix_type_symmetric = 1,
    rocsparse_matrix_type_hermitian = 2,
    rocsparse_matrix_type_triangular = 3
};
inline rocsparse_status rocsparse_create_mat_descr(rocsparse_mat_descr* d) {
    if (!d) return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseCreateMatDescr(d));
}
inline rocsparse_status rocsparse_destroy_mat_descr(rocsparse_mat_descr d) {
    if (!d) return rocsparse_status_invalid_pointer;
    return aurora::rocsparse::status(hipsparseDestroyMatDescr(d));
}
inline rocsparse_status rocsparse_set_mat_index_base(rocsparse_mat_descr d, rocsparse_index_base base) {
    if (!d) return rocsparse_status_invalid_pointer;
    if (base != rocsparse_index_base_zero && base != rocsparse_index_base_one)
        return rocsparse_status_invalid_value;
    return aurora::rocsparse::status(hipsparseSetMatIndexBase(d, hipsparseIndexBase_t(base)));
}
inline rocsparse_index_base rocsparse_get_mat_index_base(rocsparse_mat_descr d) {
    return rocsparse_index_base(hipsparseGetMatIndexBase(d));
}
inline rocsparse_status rocsparse_set_mat_type(rocsparse_mat_descr d, rocsparse_matrix_type type) {
    if (!d) return rocsparse_status_invalid_pointer;
    if (type < rocsparse_matrix_type_general || type > rocsparse_matrix_type_triangular)
        return rocsparse_status_invalid_value;
    return aurora::rocsparse::status(hipsparseSetMatType(d, hipsparseMatrixType_t(type)));
}
inline rocsparse_matrix_type rocsparse_get_mat_type(rocsparse_mat_descr d) {
    return rocsparse_matrix_type(hipsparseGetMatType(d));
}
inline rocsparse_status rocsparse_sbsrmv(
    rocsparse_handle h, rocsparse_direction dir, rocsparse_operation op, rocsparse_int mb,
    rocsparse_int nb, rocsparse_int nnzb, const float* alpha, rocsparse_mat_descr descr,
    const float* values, const rocsparse_int* offsets, const rocsparse_int* columns,
    rocsparse_int blockDim, rocsparse_mat_info info, const float* x, const float* beta, float* y) {
    if (!h) return rocsparse_status_invalid_handle;
    if (mb < 0 || nb < 0 || nnzb < 0 || blockDim <= 0 || (nnzb && (!mb || !nb)))
        return rocsparse_status_invalid_size;
    if (!descr || !alpha || !beta || (mb && (!offsets || !y)) ||
        (nnzb && (!values || !columns || !x)))
        return rocsparse_status_invalid_pointer;
    if ((dir != rocsparse_direction_row && dir != rocsparse_direction_column) ||
        op < rocsparse_operation_none || op > rocsparse_operation_conjugate_transpose)
        return rocsparse_status_invalid_value;
    if (info || op != rocsparse_operation_none) return rocsparse_status_not_implemented;
    return aurora::rocsparse::status(hipsparseSbsrmv(
        h, hipsparseDirection_t(dir), HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nb, nnzb, alpha,
        descr, values, offsets, columns, blockDim, x, beta, y));
}

enum rocsparse_spgemm_alg : int { rocsparse_spgemm_alg_default = 0 };
enum rocsparse_spgemm_stage : int {
    rocsparse_spgemm_stage_buffer_size = 1,
    rocsparse_spgemm_stage_nnz = 2,
    rocsparse_spgemm_stage_compute = 3,
    rocsparse_spgemm_stage_symbolic = 4,
    rocsparse_spgemm_stage_numeric = 5
};
// D is unused for the supported beta == 0 product. Keep the nnz workspace
// live and unchanged for subsequent compute or symbolic/numeric calls.
extern "C" rocsparse_status rocsparse_spgemm(
    rocsparse_handle h, rocsparse_operation opA, rocsparse_operation opB, const void* alpha,
    rocsparse_const_spmat_descr a, rocsparse_const_spmat_descr b, const void* beta,
    rocsparse_const_spmat_descr d, rocsparse_spmat_descr c, rocsparse_datatype type,
    rocsparse_spgemm_alg alg, rocsparse_spgemm_stage stage, size_t* bytes, void* workspace);
