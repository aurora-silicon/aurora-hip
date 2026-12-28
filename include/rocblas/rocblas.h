#pragma once

// FP32 source adapter. rocBLAS status codes and flags are translated
// explicitly because the two libraries have separate public enums.
#include <algorithm>
#include <cstdint>
#include <hipblas/hipblas.h>
#include <new>

struct _rocblas_handle {
    hipblasHandle_t blas{};
    // Only rocSOLVER routines without a public info output allocate this.
    int* solverInfo{};
};
using rocblas_handle = _rocblas_handle*;
using rocblas_int = int32_t;
using rocblas_float_complex = hipFloatComplex;
using rocblas_stride = int64_t;
enum rocblas_diagonal : int { rocblas_diagonal_non_unit = 131, rocblas_diagonal_unit = 132 };
enum rocblas_side : int {
    rocblas_side_left = 141,
    rocblas_side_right = 142,
    rocblas_side_both = 143
};
enum rocblas_fill : int {
    rocblas_fill_upper = 121,
    rocblas_fill_lower = 122,
    rocblas_fill_full = 123
};
enum rocblas_operation : int {
    rocblas_operation_none = 111,
    rocblas_operation_transpose = 112,
    rocblas_operation_conjugate_transpose = 113
};
enum rocblas_pointer_mode : int { rocblas_pointer_mode_host = 0, rocblas_pointer_mode_device = 1 };
enum rocblas_status : int {
    rocblas_status_success = 0,
    rocblas_status_invalid_handle = 1,
    rocblas_status_not_implemented = 2,
    rocblas_status_invalid_pointer = 3,
    rocblas_status_invalid_size = 4,
    rocblas_status_memory_error = 5,
    rocblas_status_internal_error = 6,
    rocblas_status_perf_degraded = 7,
    rocblas_status_size_query_mismatch = 8,
    rocblas_status_size_increased = 9,
    rocblas_status_size_unchanged = 10,
    rocblas_status_invalid_value = 11,
    rocblas_status_continue = 12,
    rocblas_status_check_numerics_fail = 13,
    rocblas_status_excluded_from_build = 14,
    rocblas_status_arch_mismatch = 15,
};
inline const char* rocblas_status_to_string(rocblas_status s) {
    constexpr const char* names[] = {
        "rocblas_status_success",
        "rocblas_status_invalid_handle",
        "rocblas_status_not_implemented",
        "rocblas_status_invalid_pointer",
        "rocblas_status_invalid_size",
        "rocblas_status_memory_error",
        "rocblas_status_internal_error",
        "rocblas_status_perf_degraded",
        "rocblas_status_size_query_mismatch",
        "rocblas_status_size_increased",
        "rocblas_status_size_unchanged",
        "rocblas_status_invalid_value",
        "rocblas_status_continue",
        "rocblas_status_check_numerics_fail",
        "rocblas_status_excluded_from_build",
        "rocblas_status_arch_mismatch",
    };
    return s >= rocblas_status_success && s <= rocblas_status_arch_mismatch
               ? names[s]
               : "rocblas_status_unknown";
}

namespace aurora::rocblas {
inline hipblasHandle_t native(rocblas_handle h) { return h ? h->blas : nullptr; }
inline rocblas_status status(hipblasStatus_t s) {
    switch (s) {
    case HIPBLAS_STATUS_SUCCESS:
        return rocblas_status_success;
    case HIPBLAS_STATUS_HANDLE_IS_NULLPTR:
    case HIPBLAS_STATUS_NOT_INITIALIZED:
        return rocblas_status_invalid_handle;
    case HIPBLAS_STATUS_ALLOC_FAILED:
    case HIPBLAS_STATUS_MAPPING_ERROR:
        return rocblas_status_memory_error;
    case HIPBLAS_STATUS_INVALID_ENUM:
        return rocblas_status_invalid_value;
    case HIPBLAS_STATUS_INVALID_VALUE:
        return rocblas_status_invalid_pointer;
    case HIPBLAS_STATUS_NOT_SUPPORTED:
        return rocblas_status_not_implemented;
    case HIPBLAS_STATUS_ARCH_MISMATCH:
        return rocblas_status_arch_mismatch;
    default:
        return rocblas_status_internal_error;
    }
}
inline bool operation(rocblas_operation op, hipblasOperation_t& out) {
    switch (op) {
    case rocblas_operation_none:
        out = HIPBLAS_OP_N;
        return true;
    case rocblas_operation_transpose:
        out = HIPBLAS_OP_T;
        return true;
    case rocblas_operation_conjugate_transpose:
        out = HIPBLAS_OP_C;
        return true;
    default:
        return false;
    }
}
inline bool validLd(int ld, int rows) { return ld >= std::max(1, rows); }
} // namespace aurora::rocblas

inline rocblas_status rocblas_create_handle(rocblas_handle* handle) {
    if (!handle)
        return rocblas_status_invalid_pointer;
    *handle = new (std::nothrow) _rocblas_handle;
    if (!*handle)
        return rocblas_status_memory_error;
    auto result = hipblasCreate(&(*handle)->blas);
    if (result != HIPBLAS_STATUS_SUCCESS) {
        delete *handle;
        *handle = nullptr;
    }
    return aurora::rocblas::status(result);
}
inline rocblas_status rocblas_destroy_handle(rocblas_handle handle) {
    if (!handle)
        return rocblas_status_invalid_handle;
    if (handle->solverInfo && hipFree(handle->solverInfo) != hipSuccess)
        return rocblas_status_memory_error;
    auto result = hipblasDestroy(handle->blas);
    delete handle;
    return aurora::rocblas::status(result);
}
inline rocblas_status rocblas_set_stream(rocblas_handle h, hipStream_t stream) {
    return aurora::rocblas::status(hipblasSetStream(aurora::rocblas::native(h), stream));
}
inline rocblas_status rocblas_get_stream(rocblas_handle h, hipStream_t* stream) {
    return aurora::rocblas::status(hipblasGetStream(aurora::rocblas::native(h), stream));
}
inline rocblas_status rocblas_set_pointer_mode(rocblas_handle h, rocblas_pointer_mode mode) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (mode != rocblas_pointer_mode_host && mode != rocblas_pointer_mode_device)
        return rocblas_status_invalid_value;
    return aurora::rocblas::status(
        hipblasSetPointerMode(aurora::rocblas::native(h), mode == rocblas_pointer_mode_host
                                                              ? HIPBLAS_POINTER_MODE_HOST
                                                              : HIPBLAS_POINTER_MODE_DEVICE));
}
inline rocblas_status rocblas_get_pointer_mode(rocblas_handle h, rocblas_pointer_mode* mode) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (!mode)
        return rocblas_status_invalid_pointer;
    hipblasPointerMode_t value;
    auto result = hipblasGetPointerMode(aurora::rocblas::native(h), &value);
    if (result == HIPBLAS_STATUS_SUCCESS)
        *mode = value == HIPBLAS_POINTER_MODE_HOST ? rocblas_pointer_mode_host
                                                   : rocblas_pointer_mode_device;
    return aurora::rocblas::status(result);
}
inline rocblas_status rocblas_scopy(rocblas_handle h, rocblas_int n, const float* x, rocblas_int ix,
                                    float* y, rocblas_int iy) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (n > 0 && (!ix || !iy))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(hipblasScopy(aurora::rocblas::native(h), n, x, ix, y, iy));
}
inline rocblas_status rocblas_sswap(rocblas_handle h, rocblas_int n, float* x, rocblas_int ix,
                                    float* y, rocblas_int iy) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (n > 0 && (!ix || !iy))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(hipblasSswap(aurora::rocblas::native(h), n, x, ix, y, iy));
}
inline rocblas_status rocblas_srot(rocblas_handle h, rocblas_int n, float* x, rocblas_int ix,
                                   float* y, rocblas_int iy, const float* c, const float* s) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (n > 0 && (!ix || !iy))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(hipblasSrot(aurora::rocblas::native(h), n, x, ix, y, iy, c, s));
}
inline rocblas_status rocblas_sscal(rocblas_handle h, rocblas_int n, const float* alpha, float* x,
                                    rocblas_int ix) {
    return aurora::rocblas::status(hipblasSscal(aurora::rocblas::native(h), n, alpha, x, ix));
}
inline rocblas_status rocblas_saxpy(rocblas_handle h, rocblas_int n, const float* alpha,
                                    const float* x, rocblas_int ix, float* y, rocblas_int iy) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (n > 0 && (!ix || !iy))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(
        hipblasSaxpy(aurora::rocblas::native(h), n, alpha, x, ix, y, iy));
}
inline rocblas_status rocblas_sdot(rocblas_handle h, rocblas_int n, const float* x, rocblas_int ix,
                                   const float* y, rocblas_int iy, float* result) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (n > 0 && (!ix || !iy))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(
        hipblasSdot(aurora::rocblas::native(h), n, x, ix, y, iy, result));
}
inline rocblas_status rocblas_sasum(rocblas_handle h, rocblas_int n, const float* x, rocblas_int ix,
                                    float* result) {
    return aurora::rocblas::status(hipblasSasum(aurora::rocblas::native(h), n, x, ix, result));
}
inline rocblas_status rocblas_snrm2(rocblas_handle h, rocblas_int n, const float* x, rocblas_int ix,
                                    float* result) {
    return aurora::rocblas::status(hipblasSnrm2(aurora::rocblas::native(h), n, x, ix, result));
}

inline rocblas_status rocblas_isamax(rocblas_handle h, rocblas_int n, const float* x,
                                     rocblas_int ix, rocblas_int* result) {
    return aurora::rocblas::status(hipblasIsamax(aurora::rocblas::native(h), n, x, ix, result));
}
inline rocblas_status rocblas_isamin(rocblas_handle h, rocblas_int n, const float* x,
                                     rocblas_int ix, rocblas_int* result) {
    return aurora::rocblas::status(hipblasIsamin(aurora::rocblas::native(h), n, x, ix, result));
}

inline rocblas_status rocblas_sger(rocblas_handle h, rocblas_int m, rocblas_int n,
                                   const float* alpha, const float* x, rocblas_int ix,
                                   const float* y, rocblas_int iy, float* a, rocblas_int lda) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (m < 0 || n < 0 || !ix || !iy || !aurora::rocblas::validLd(lda, m))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(
        hipblasSger(aurora::rocblas::native(h), m, n, alpha, x, ix, y, iy, a, lda));
}
inline rocblas_status rocblas_sspr(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                   const float* alpha, const float* x, rocblas_int ix, float* a) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix)
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasSspr(aurora::rocblas::native(h), fill, n, alpha, x, ix, a));
}
inline rocblas_status rocblas_sspr2(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                    const float* alpha, const float* x, rocblas_int ix,
                                    const float* y, rocblas_int iy, float* a) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix || !iy)
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasSspr2(aurora::rocblas::native(h), fill, n, alpha, x, ix, y, iy, a));
}
inline rocblas_status rocblas_ssyr(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                   const float* alpha, const float* x, rocblas_int ix, float* a,
                                   rocblas_int lda) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix || !aurora::rocblas::validLd(lda, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasSsyr(aurora::rocblas::native(h), fill, n, alpha, x, ix, a, lda));
}
inline rocblas_status rocblas_ssyr2(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                    const float* alpha, const float* x, rocblas_int ix,
                                    const float* y, rocblas_int iy, float* a, rocblas_int lda) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix || !iy || !aurora::rocblas::validLd(lda, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasSsyr2(aurora::rocblas::native(h), fill, n, alpha, x, ix, y, iy, a, lda));
}
inline rocblas_status rocblas_sgbmv(rocblas_handle h, rocblas_operation trans, rocblas_int m,
                                    rocblas_int n, rocblas_int kl, rocblas_int ku, const float* alpha,
                                    const float* a, rocblas_int lda, const float* x, rocblas_int incx,
                                    const float* beta, float* y, rocblas_int incy) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t op;
    if (!operation(trans, op))
        return rocblas_status_invalid_value;
    if (m < 0 || n < 0 || kl < 0 || ku < 0 || int64_t(kl) + ku + 1 > lda || !incx || !incy)
        return rocblas_status_invalid_size;
    return status(hipblasSgbmv(native(h), op, m, n, kl, ku, alpha, a, lda, x, incx, beta, y, incy));
}
inline rocblas_status rocblas_ssbmv(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                    rocblas_int k, const float* alpha, const float* a, rocblas_int lda,
                                    const float* x, rocblas_int ix, const float* beta, float* y,
                                    rocblas_int iy) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || k < 0 || lda <= k || !ix || !iy)
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasSsbmv(aurora::rocblas::native(h), fill, n, k, alpha, a, lda, x, ix, beta, y, iy));
}
inline rocblas_status rocblas_sspmv(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                    const float* alpha, const float* a,
                                    const float* x, rocblas_int ix, const float* beta,
                                    float* y, rocblas_int iy) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix || !iy)
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasSspmv(aurora::rocblas::native(h), fill, n, alpha, a, x, ix, beta, y, iy));
}
inline rocblas_status rocblas_ssymv(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                    const float* alpha, const float* a, rocblas_int lda,
                                    const float* x, rocblas_int ix, const float* beta,
                                    float* y, rocblas_int iy) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix || !iy || !aurora::rocblas::validLd(lda, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasSsymv(aurora::rocblas::native(h), fill, n, alpha, a, lda, x, ix, beta, y, iy));
}
inline rocblas_status rocblas_chemv_strided_batched(
    rocblas_handle h, rocblas_fill uplo, rocblas_int n, const rocblas_float_complex* alpha,
    const rocblas_float_complex* a, rocblas_int lda, rocblas_stride strideA,
    const rocblas_float_complex* x, rocblas_int ix, rocblas_stride strideX,
    const rocblas_float_complex* beta, rocblas_float_complex* y, rocblas_int iy,
    rocblas_stride strideY, rocblas_int batchCount) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || batchCount < 0 || !ix || !iy || !validLd(lda, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return status(hipblasChemvStridedBatched(native(h), fill, n, alpha, a, lda, strideA,
                                             x, ix, strideX, beta, y, iy, strideY, batchCount));
}
inline rocblas_status rocblas_chemv(
    rocblas_handle h, rocblas_fill uplo, rocblas_int n, const rocblas_float_complex* alpha,
    const rocblas_float_complex* a, rocblas_int lda, const rocblas_float_complex* x,
    rocblas_int ix, const rocblas_float_complex* beta, rocblas_float_complex* y, rocblas_int iy) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix || !iy || !aurora::rocblas::validLd(lda, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasChemv(aurora::rocblas::native(h), fill, n, alpha, a, lda, x, ix, beta, y, iy));
}
inline rocblas_status rocblas_cher(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                   const float* alpha, const rocblas_float_complex* x,
                                   rocblas_int ix, rocblas_float_complex* a, rocblas_int lda) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;
    if (n < 0 || !ix || !aurora::rocblas::validLd(lda, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::rocblas::status(
        hipblasCher(aurora::rocblas::native(h), fill, n, alpha, x, ix, a, lda));
}
inline rocblas_status rocblas_cgeru(
    rocblas_handle h, rocblas_int m, rocblas_int n, const rocblas_float_complex* alpha,
    const rocblas_float_complex* x, rocblas_int ix, const rocblas_float_complex* y,
    rocblas_int iy, rocblas_float_complex* a, rocblas_int lda) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (m < 0 || n < 0 || !ix || !iy || !aurora::rocblas::validLd(lda, m))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(
        hipblasCgeru(aurora::rocblas::native(h), m, n, alpha, x, ix, y, iy, a, lda));
}
inline rocblas_status rocblas_cgerc(
    rocblas_handle h, rocblas_int m, rocblas_int n, const rocblas_float_complex* alpha,
    const rocblas_float_complex* x, rocblas_int ix, const rocblas_float_complex* y,
    rocblas_int iy, rocblas_float_complex* a, rocblas_int lda) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (m < 0 || n < 0 || !ix || !iy || !aurora::rocblas::validLd(lda, m))
        return rocblas_status_invalid_size;
    return aurora::rocblas::status(
        hipblasCgerc(aurora::rocblas::native(h), m, n, alpha, x, ix, y, iy, a, lda));
}
inline rocblas_status rocblas_cgemv(rocblas_handle h, rocblas_operation op, rocblas_int m,
                                    rocblas_int n, const rocblas_float_complex* alpha, const rocblas_float_complex* a,
                                    rocblas_int lda, const rocblas_float_complex* x, rocblas_int ix,
                                    const rocblas_float_complex* beta, rocblas_float_complex* y, rocblas_int iy) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t t;
    if (!operation(op, t))
        return rocblas_status_invalid_value;
    if (m < 0 || n < 0 || !ix || !iy || !validLd(lda, m))
        return rocblas_status_invalid_size;
    return status(
        hipblasCgemv(aurora::rocblas::native(h), t, m, n, alpha, a, lda, x, ix, beta, y, iy));
}
inline rocblas_status rocblas_cgemv_strided_batched(
    rocblas_handle h, rocblas_operation op, rocblas_int m, rocblas_int n,
    const rocblas_float_complex* alpha, const rocblas_float_complex* a, rocblas_int lda,
    rocblas_stride strideA, const rocblas_float_complex* x, rocblas_int ix, rocblas_stride strideX,
    const rocblas_float_complex* beta, rocblas_float_complex* y, rocblas_int iy,
    rocblas_stride strideY, rocblas_int batchCount) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t t;
    if (!operation(op, t))
        return rocblas_status_invalid_value;
    if (m < 0 || n < 0 || batchCount < 0 || !ix || !iy || !validLd(lda, m))
        return rocblas_status_invalid_size;
    return status(hipblasCgemvStridedBatched(native(h), t, m, n, alpha, a, lda, strideA,
                                             x, ix, strideX, beta, y, iy, strideY, batchCount));
}
inline rocblas_status rocblas_sgemv(rocblas_handle h, rocblas_operation op, rocblas_int m,
                                    rocblas_int n, const float* alpha, const float* a,
                                    rocblas_int lda, const float* x, rocblas_int ix,
                                    const float* beta, float* y, rocblas_int iy) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t t;
    if (!operation(op, t))
        return rocblas_status_invalid_value;
    if (m < 0 || n < 0 || !ix || !iy || !validLd(lda, m))
        return rocblas_status_invalid_size;
    return status(
        hipblasSgemv(aurora::rocblas::native(h), t, m, n, alpha, a, lda, x, ix, beta, y, iy));
}
inline rocblas_status rocblas_ssyr2k_strided_batched(
    rocblas_handle h, rocblas_fill uplo, rocblas_operation trans, rocblas_int n, rocblas_int k,
    const float* alpha, const float* a, rocblas_int lda, rocblas_stride sa,
    const float* b, rocblas_int ldb, rocblas_stride sb, const float* beta,
    float* c, rocblas_int ldc, rocblas_stride sc, rocblas_int batches) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t op;
    if (!operation(trans, op) || (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper))
        return rocblas_status_invalid_value;
    const int rows = op == HIPBLAS_OP_N ? n : k;
    if (n < 0 || k < 0 || batches < 0 || !validLd(lda, rows) || !validLd(ldb, rows) || !validLd(ldc, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    if (batches > 1 && n && (sa < 0 || sb < 0 || sc < rocblas_stride(n - 1) * ldc + n))
        return rocblas_status_invalid_size;
    return status(hipblasSsyr2kStridedBatched(native(h), fill, op, n, k, alpha, a, lda, sa,
                                             b, ldb, sb, beta, c, ldc, sc, batches));
}
inline rocblas_status rocblas_ssyr2k(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                     rocblas_int n, rocblas_int k, const float* alpha,
                                     const float* a, rocblas_int lda, const float* b, rocblas_int ldb,
                                     const float* beta, float* c, rocblas_int ldc) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t op;
    if (!operation(trans, op) || (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper))
        return rocblas_status_invalid_value;
    const int rows = op == HIPBLAS_OP_N ? n : k;
    if (n < 0 || k < 0 || !validLd(lda, rows) || !validLd(ldb, rows) || !validLd(ldc, n))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return status(hipblasSsyr2k(native(h), fill, op, n, k, alpha, a, lda, b, ldb, beta, c, ldc));
}
namespace aurora::rocblas {
enum class TriangleLayout { Dense, Band, Packed };

inline rocblas_status triangular_vector(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                        rocblas_diagonal diag, rocblas_int n, const float* a,
                                        rocblas_int lda, float* x, rocblas_int incx, bool solve,
                                        TriangleLayout layout = TriangleLayout::Dense, rocblas_int k = 0) {
    const bool banded = layout == TriangleLayout::Band;
    const bool packed = layout == TriangleLayout::Packed;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t op;
    if (!operation(trans, op) || (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper) ||
        (diag != rocblas_diagonal_unit && diag != rocblas_diagonal_non_unit))
        return rocblas_status_invalid_value;
    if (n < 0 || !incx || (banded ? (k < 0 || lda <= k) : (!packed && !validLd(lda, n))))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    auto diagonal = diag == rocblas_diagonal_unit ? HIPBLAS_DIAG_UNIT : HIPBLAS_DIAG_NON_UNIT;
    if (packed) {
        auto call = solve ? hipblasStpsv : hipblasStpmv;
        return status(call(native(h), fill, op, diagonal, n, a, x, incx));
    }
    if (banded) {
        auto call = solve ? hipblasStbsv : hipblasStbmv;
        return status(call(native(h), fill, op, diagonal, n, k, a, lda, x, incx));
    }
    auto call = solve ? hipblasStrsv : hipblasStrmv;
    return status(call(native(h), fill, op, diagonal, n, a, lda, x, incx));
}
} // namespace aurora::rocblas

inline rocblas_status rocblas_strmv(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                    rocblas_diagonal diag, rocblas_int n, const float* a,
                                    rocblas_int lda, float* x, rocblas_int incx) {
    return aurora::rocblas::triangular_vector(h, uplo, trans, diag, n, a, lda, x, incx, false);
}
inline rocblas_status rocblas_strsv(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                    rocblas_diagonal diag, rocblas_int n, const float* a,
                                    rocblas_int lda, float* x, rocblas_int incx) {
    return aurora::rocblas::triangular_vector(h, uplo, trans, diag, n, a, lda, x, incx, true);
}
inline rocblas_status rocblas_stbmv(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                    rocblas_diagonal diag, rocblas_int n, rocblas_int k, const float* a,
                                    rocblas_int lda, float* x, rocblas_int incx) {
    return aurora::rocblas::triangular_vector(h, uplo, trans, diag, n, a, lda, x, incx, false,
                                              aurora::rocblas::TriangleLayout::Band, k);
}
inline rocblas_status rocblas_stbsv(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                    rocblas_diagonal diag, rocblas_int n, rocblas_int k, const float* a,
                                    rocblas_int lda, float* x, rocblas_int incx) {
    return aurora::rocblas::triangular_vector(h, uplo, trans, diag, n, a, lda, x, incx, true,
                                              aurora::rocblas::TriangleLayout::Band, k);
}
inline rocblas_status rocblas_stpmv(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                    rocblas_diagonal diag, rocblas_int n, const float* a,
                                    float* x, rocblas_int incx) {
    return aurora::rocblas::triangular_vector(h, uplo, trans, diag, n, a, 0, x, incx, false,
                                              aurora::rocblas::TriangleLayout::Packed);
}
inline rocblas_status rocblas_stpsv(rocblas_handle h, rocblas_fill uplo, rocblas_operation trans,
                                    rocblas_diagonal diag, rocblas_int n, const float* a,
                                    float* x, rocblas_int incx) {
    return aurora::rocblas::triangular_vector(h, uplo, trans, diag, n, a, 0, x, incx, true,
                                              aurora::rocblas::TriangleLayout::Packed);
}
inline rocblas_status rocblas_strmm(rocblas_handle h, rocblas_side side, rocblas_fill uplo,
                                    rocblas_operation trans, rocblas_diagonal diag, rocblas_int m,
                                    rocblas_int n, const float* alpha, const float* a, rocblas_int lda,
                                    const float* b, rocblas_int ldb, float* c, rocblas_int ldc) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t op;
    if (!operation(trans, op) || (side != rocblas_side_left && side != rocblas_side_right) ||
        (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper) ||
        (diag != rocblas_diagonal_unit && diag != rocblas_diagonal_non_unit))
        return rocblas_status_invalid_value;
    const bool right = side == rocblas_side_right;
    if (m < 0 || n < 0 || !validLd(lda, right ? n : m) || !validLd(ldb, m) || !validLd(ldc, m))
        return rocblas_status_invalid_size;
    if (b && b == c && ldb != ldc)
        return rocblas_status_invalid_value;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    auto which = right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
    auto diagonal = diag == rocblas_diagonal_unit ? HIPBLAS_DIAG_UNIT : HIPBLAS_DIAG_NON_UNIT;
    return status(hipblasStrmm(native(h), which, fill, op, diagonal, m, n, alpha, a, lda,
                               b, ldb, c, ldc));
}
inline rocblas_status rocblas_sdgmm(rocblas_handle h, rocblas_side side, rocblas_int m,
                                    rocblas_int n, const float* a, rocblas_int lda, const float* x,
                                    rocblas_int incx, float* c, rocblas_int ldc) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (side != rocblas_side_left && side != rocblas_side_right)
        return rocblas_status_invalid_value;
    if (m < 0 || n < 0 || lda < m || ldc < m)
        return rocblas_status_invalid_size;
    auto which = side == rocblas_side_right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
    return aurora::rocblas::status(
        hipblasSdgmm(aurora::rocblas::native(h), which, m, n, a, lda, x, incx, c, ldc));
}
inline rocblas_status rocblas_ssymm(rocblas_handle h, rocblas_side side, rocblas_fill uplo,
                                    rocblas_int m, rocblas_int n, const float* alpha,
                                    const float* a, rocblas_int lda, const float* b, rocblas_int ldb,
                                    const float* beta, float* c, rocblas_int ldc) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    if ((side != rocblas_side_left && side != rocblas_side_right) ||
        (uplo != rocblas_fill_lower && uplo != rocblas_fill_upper))
        return rocblas_status_invalid_value;
    const bool right = side == rocblas_side_right;
    if (m < 0 || n < 0 || !validLd(lda, right ? n : m) || !validLd(ldb, m) || !validLd(ldc, m))
        return rocblas_status_invalid_size;
    auto fill = uplo == rocblas_fill_upper ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    auto which = right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
    return status(hipblasSsymm(native(h), which, fill, m, n, alpha, a, lda, b, ldb, beta, c, ldc));
}
inline rocblas_status rocblas_sgeam(rocblas_handle h, rocblas_operation opA, rocblas_operation opB,
                                    rocblas_int m, rocblas_int n, const float* alpha,
                                    const float* a, rocblas_int lda, const float* beta,
                                    const float* b, rocblas_int ldb, float* c, rocblas_int ldc) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t ta, tb;
    if (!operation(opA, ta) || !operation(opB, tb))
        return rocblas_status_invalid_value;
    if (m < 0 || n < 0 || !validLd(lda, ta == HIPBLAS_OP_N ? m : n) ||
        !validLd(ldb, tb == HIPBLAS_OP_N ? m : n) || !validLd(ldc, m))
        return rocblas_status_invalid_size;
    if (m && n && c &&
        ((a == c && (ta != HIPBLAS_OP_N || lda != ldc)) ||
         (b == c && (tb != HIPBLAS_OP_N || ldb != ldc))))
        return rocblas_status_invalid_size;
    return status(hipblasSgeam(aurora::rocblas::native(h), ta, tb, m, n, alpha, a, lda, beta, b,
                               ldb, c, ldc));
}
inline rocblas_status
rocblas_sgemm_strided_batched(rocblas_handle h, rocblas_operation opA, rocblas_operation opB,
                              rocblas_int m, rocblas_int n, rocblas_int k, const float* alpha,
                              const float* a, rocblas_int lda, rocblas_stride sa, const float* b,
                              rocblas_int ldb, rocblas_stride sb, const float* beta, float* c,
                              rocblas_int ldc, rocblas_stride sc, rocblas_int count) {
    using namespace aurora::rocblas;
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t ta, tb;
    if (!operation(opA, ta) || !operation(opB, tb))
        return rocblas_status_invalid_value;
    if (m < 0 || n < 0 || k < 0 || count < 0 || !validLd(lda, ta == HIPBLAS_OP_N ? m : k) ||
        !validLd(ldb, tb == HIPBLAS_OP_N ? k : n) || !validLd(ldc, m))
        return rocblas_status_invalid_size;
    if (count > 1 && m && n &&
        (sa < 0 || sb < 0 || sc < rocblas_stride(n - 1) * ldc + m || sa > UINT32_MAX ||
         sb > UINT32_MAX || sc > UINT32_MAX))
        return rocblas_status_invalid_size;
    return status(hipblasSgemmStridedBatched(aurora::rocblas::native(h), ta, tb, m, n, k, alpha, a,
                                             lda, sa, b, ldb, sb, beta, c, ldc, sc, count));
}
inline rocblas_status rocblas_sgemm(rocblas_handle h, rocblas_operation opA, rocblas_operation opB,
                                    rocblas_int m, rocblas_int n, rocblas_int k, const float* alpha,
                                    const float* a, rocblas_int lda, const float* b,
                                    rocblas_int ldb, const float* beta, float* c, rocblas_int ldc) {
    return rocblas_sgemm_strided_batched(h, opA, opB, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c,
                                         ldc, 0, 1);
}
