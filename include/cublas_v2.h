#pragma once

// Host source adapter for the operations implemented in Aurora hipBLAS.
// CUDA and HIP assign different integers to status and operation enums.
#include <cuda_runtime.h>
#include <hipblas/hipblas.h>
#include <cuComplex.h>

using cublasHandle_t = hipblasHandle_t;
using cublasPointerMode_t = hipblasPointerMode_t;
inline constexpr auto CUBLAS_POINTER_MODE_HOST = HIPBLAS_POINTER_MODE_HOST;
inline constexpr auto CUBLAS_POINTER_MODE_DEVICE = HIPBLAS_POINTER_MODE_DEVICE;

enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 };
enum cublasSideMode_t { CUBLAS_SIDE_LEFT = 0, CUBLAS_SIDE_RIGHT = 1 };
enum cublasFillMode_t { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1, CUBLAS_FILL_MODE_FULL = 2 };
enum cublasDiagType_t { CUBLAS_DIAG_NON_UNIT = 0, CUBLAS_DIAG_UNIT = 1 };
enum cublasStatus_t {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_MAPPING_ERROR = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15
};

namespace aurora::cublas {
inline cublasStatus_t status(hipblasStatus_t value) {
    switch (value) {
    case HIPBLAS_STATUS_SUCCESS: return CUBLAS_STATUS_SUCCESS;
    case HIPBLAS_STATUS_NOT_INITIALIZED:
    case HIPBLAS_STATUS_HANDLE_IS_NULLPTR: return CUBLAS_STATUS_NOT_INITIALIZED;
    case HIPBLAS_STATUS_ALLOC_FAILED: return CUBLAS_STATUS_ALLOC_FAILED;
    case HIPBLAS_STATUS_INVALID_VALUE:
    case HIPBLAS_STATUS_INVALID_ENUM: return CUBLAS_STATUS_INVALID_VALUE;
    case HIPBLAS_STATUS_ARCH_MISMATCH: return CUBLAS_STATUS_ARCH_MISMATCH;
    case HIPBLAS_STATUS_MAPPING_ERROR: return CUBLAS_STATUS_MAPPING_ERROR;
    case HIPBLAS_STATUS_EXECUTION_FAILED: return CUBLAS_STATUS_EXECUTION_FAILED;
    case HIPBLAS_STATUS_NOT_SUPPORTED: return CUBLAS_STATUS_NOT_SUPPORTED;
    default: return CUBLAS_STATUS_INTERNAL_ERROR;
    }
}

inline hipblasOperation_t operation(cublasOperation_t op) {
    switch (op) {
    case CUBLAS_OP_N: return HIPBLAS_OP_N;
    case CUBLAS_OP_T: return HIPBLAS_OP_T;
    case CUBLAS_OP_C: return HIPBLAS_OP_C;
    default: return static_cast<hipblasOperation_t>(0); // Rejected by hipBLAS.
    }
}

inline cublasStatus_t triangularVector(cublasHandle_t h, cublasFillMode_t uplo,
                                       cublasOperation_t op, cublasDiagType_t diag, int n,
                                       const float* a, int lda, float* x, int incx, bool solve,
                                       const int* bandwidth = nullptr, bool packed = false) {
    if ((uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT))
        return CUBLAS_STATUS_INVALID_VALUE;
    auto fill = uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    auto diagonal = diag == CUBLAS_DIAG_UNIT ? HIPBLAS_DIAG_UNIT : HIPBLAS_DIAG_NON_UNIT;
    if (packed) {
        auto fn = solve ? hipblasStpsv : hipblasStpmv;
        return status(fn(h, fill, operation(op), diagonal, n, a, x, incx));
    }
    if (bandwidth) {
        auto fn = solve ? hipblasStbsv : hipblasStbmv;
        return status(fn(h, fill, operation(op), diagonal, n, *bandwidth, a, lda, x, incx));
    }
    auto fn = solve ? hipblasStrsv : hipblasStrmv;
    return status(fn(h, fill, operation(op), diagonal, n, a, lda, x, incx));
}
} // namespace aurora::cublas

inline cublasStatus_t cublasSspmv(cublasHandle_t h, cublasFillMode_t uplo, int n,
                                  const float* alpha, const float* ap, const float* x,
                                  int incx, const float* beta, float* y, int incy) {
    if (uplo != CUBLAS_FILL_MODE_UPPER && uplo != CUBLAS_FILL_MODE_LOWER)
        return CUBLAS_STATUS_INVALID_VALUE;
    auto fill = uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::cublas::status(hipblasSspmv(h, fill, n, alpha, ap, x, incx, beta, y, incy));
}

inline cublasStatus_t cublasSspr2(cublasHandle_t h, cublasFillMode_t uplo, int n,
                                  const float* alpha, const float* x, int incx,
                                  const float* y, int incy, float* ap) {
    if (uplo != CUBLAS_FILL_MODE_UPPER && uplo != CUBLAS_FILL_MODE_LOWER)
        return CUBLAS_STATUS_INVALID_VALUE;
    auto fill = uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::cublas::status(hipblasSspr2(h, fill, n, alpha, x, incx, y, incy, ap));
}

inline cublasStatus_t cublasChemv(cublasHandle_t h, cublasFillMode_t uplo, int n,
                                  const cuComplex* alpha, const cuComplex* a, int lda,
                                  const cuComplex* x, int incx, const cuComplex* beta,
                                  cuComplex* y, int incy) {
    if (uplo != CUBLAS_FILL_MODE_UPPER && uplo != CUBLAS_FILL_MODE_LOWER)
        return CUBLAS_STATUS_INVALID_VALUE;
    auto fill = uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::cublas::status(hipblasChemv(h, fill, n, alpha, a, lda, x, incx, beta, y, incy));
}

inline cublasStatus_t cublasCher(cublasHandle_t h, cublasFillMode_t uplo, int n,
                                 const float* alpha, const cuComplex* x, int incx,
                                 cuComplex* a, int lda) {
    if (uplo != CUBLAS_FILL_MODE_UPPER && uplo != CUBLAS_FILL_MODE_LOWER)
        return CUBLAS_STATUS_INVALID_VALUE;
    auto fill = uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::cublas::status(hipblasCher(h, fill, n, alpha, x, incx, a, lda));
}

inline cublasStatus_t cublasSspr(cublasHandle_t h, cublasFillMode_t uplo, int n,
                                 const float* alpha, const float* x, int incx, float* ap) {
    if (uplo != CUBLAS_FILL_MODE_UPPER && uplo != CUBLAS_FILL_MODE_LOWER)
        return CUBLAS_STATUS_INVALID_VALUE;
    auto fill = uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::cublas::status(hipblasSspr(h, fill, n, alpha, x, incx, ap));
}

inline cublasStatus_t cublasSsbmv(cublasHandle_t h, cublasFillMode_t uplo, int n, int k,
                                  const float* alpha, const float* a, int lda, const float* x,
                                  int incx, const float* beta, float* y, int incy) {
    if (uplo != CUBLAS_FILL_MODE_UPPER && uplo != CUBLAS_FILL_MODE_LOWER)
        return CUBLAS_STATUS_INVALID_VALUE;
    auto fill = uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER;
    return aurora::cublas::status(hipblasSsbmv(h, fill, n, k, alpha, a, lda, x, incx, beta, y, incy));
}

inline cublasStatus_t cublasSgbmv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                  int kl, int ku, const float* alpha, const float* a, int lda,
                                  const float* x, int incx, const float* beta, float* y, int incy) {
    return aurora::cublas::status(hipblasSgbmv(h, aurora::cublas::operation(op), m, n, kl, ku,
                                             alpha, a, lda, x, incx, beta, y, incy));
}

inline cublasStatus_t cublasStpmv(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op,
                                  cublasDiagType_t diag, int n, const float* ap, float* x, int incx) {
    return aurora::cublas::triangularVector(h, uplo, op, diag, n, ap, 0, x, incx, false, nullptr, true);
}
inline cublasStatus_t cublasStpsv(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op,
                                  cublasDiagType_t diag, int n, const float* ap, float* x, int incx) {
    return aurora::cublas::triangularVector(h, uplo, op, diag, n, ap, 0, x, incx, true, nullptr, true);
}

inline cublasStatus_t cublasStbmv(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op,
                                  cublasDiagType_t diag, int n, int k, const float* a, int lda,
                                  float* x, int incx) {
    return aurora::cublas::triangularVector(h, uplo, op, diag, n, a, lda, x, incx, false, &k);
}
inline cublasStatus_t cublasStbsv(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op,
                                  cublasDiagType_t diag, int n, int k, const float* a, int lda,
                                  float* x, int incx) {
    return aurora::cublas::triangularVector(h, uplo, op, diag, n, a, lda, x, incx, true, &k);
}

inline cublasStatus_t cublasStrmv(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op,
                                  cublasDiagType_t diag, int n, const float* a, int lda,
                                  float* x, int incx) {
    return aurora::cublas::triangularVector(h, uplo, op, diag, n, a, lda, x, incx, false);
}

inline cublasStatus_t cublasStrsv(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op,
                                  cublasDiagType_t diag, int n, const float* a, int lda,
                                  float* x, int incx) {
    return aurora::cublas::triangularVector(h, uplo, op, diag, n, a, lda, x, incx, true);
}

inline const char* cublasGetStatusName(cublasStatus_t value) {
    switch (value) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

inline cublasStatus_t cublasCreate(cublasHandle_t* handle) {
    return aurora::cublas::status(hipblasCreate(handle));
}
inline cublasStatus_t cublasDestroy(cublasHandle_t h) {
    return aurora::cublas::status(hipblasDestroy(h));
}
inline cublasStatus_t cublasSetStream(cublasHandle_t h, cudaStream_t stream) {
    return aurora::cublas::status(hipblasSetStream(h, stream));
}
inline cublasStatus_t cublasGetStream(cublasHandle_t h, cudaStream_t* stream) {
    return aurora::cublas::status(hipblasGetStream(h, stream));
}
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t h, cublasPointerMode_t mode) {
    return aurora::cublas::status(hipblasSetPointerMode(h, mode));
}
inline cublasStatus_t cublasGetPointerMode(cublasHandle_t h, cublasPointerMode_t* mode) {
    return aurora::cublas::status(hipblasGetPointerMode(h, mode));
}

inline cublasStatus_t cublasCscal(cublasHandle_t h, int n, const cuComplex* alpha,
                                  cuComplex* x, int ix) {
    return aurora::cublas::status(hipblasCscal(h, n, alpha, x, ix));
}
inline cublasStatus_t cublasCaxpy(cublasHandle_t h, int n, const cuComplex* alpha,
                                  const cuComplex* x, int ix, cuComplex* y, int iy) {
    return aurora::cublas::status(hipblasCaxpy(h, n, alpha, x, ix, y, iy));
}
inline cublasStatus_t cublasCdotu(cublasHandle_t h, int n, const cuComplex* x, int ix,
                                  const cuComplex* y, int iy, cuComplex* result) {
    return aurora::cublas::status(hipblasCdotu(h, n, x, ix, y, iy, result));
}
inline cublasStatus_t cublasCdotc(cublasHandle_t h, int n, const cuComplex* x, int ix,
                                  const cuComplex* y, int iy, cuComplex* result) {
    return aurora::cublas::status(hipblasCdotc(h, n, x, ix, y, iy, result));
}
inline cublasStatus_t cublasScnrm2(cublasHandle_t h, int n, const cuComplex* x, int ix,
                                   float* result) {
    return aurora::cublas::status(hipblasScnrm2(h, n, x, ix, result));
}

inline cublasStatus_t cublasScopy(cublasHandle_t h, int n, const float* x, int ix, float* y, int iy) {
    return aurora::cublas::status(hipblasScopy(h, n, x, ix, y, iy));
}
inline cublasStatus_t cublasSswap(cublasHandle_t h, int n, float* x, int ix, float* y, int iy) {
    return aurora::cublas::status(hipblasSswap(h, n, x, ix, y, iy));
}
inline cublasStatus_t cublasSscal(cublasHandle_t h, int n, const float* alpha, float* x, int ix) {
    return aurora::cublas::status(hipblasSscal(h, n, alpha, x, ix));
}
inline cublasStatus_t cublasSaxpy(cublasHandle_t h, int n, const float* alpha,
                                  const float* x, int ix, float* y, int iy) {
    return aurora::cublas::status(hipblasSaxpy(h, n, alpha, x, ix, y, iy));
}
inline cublasStatus_t cublasSdot(cublasHandle_t h, int n, const float* x, int ix,
                                 const float* y, int iy, float* result) {
    return aurora::cublas::status(hipblasSdot(h, n, x, ix, y, iy, result));
}
inline cublasStatus_t cublasSasum(cublasHandle_t h, int n, const float* x, int ix, float* result) {
    return aurora::cublas::status(hipblasSasum(h, n, x, ix, result));
}
inline cublasStatus_t cublasSnrm2(cublasHandle_t h, int n, const float* x, int ix, float* result) {
    return aurora::cublas::status(hipblasSnrm2(h, n, x, ix, result));
}
inline cublasStatus_t cublasCgeru(cublasHandle_t h, int m, int n, const cuComplex* alpha,
                                  const cuComplex* x, int ix, const cuComplex* y, int iy,
                                  cuComplex* a, int lda) {
    return aurora::cublas::status(hipblasCgeru(h, m, n, alpha, x, ix, y, iy, a, lda));
}
inline cublasStatus_t cublasCgerc(cublasHandle_t h, int m, int n, const cuComplex* alpha,
                                  const cuComplex* x, int ix, const cuComplex* y, int iy,
                                  cuComplex* a, int lda) {
    return aurora::cublas::status(hipblasCgerc(h, m, n, alpha, x, ix, y, iy, a, lda));
}
inline cublasStatus_t cublasSger(cublasHandle_t h, int m, int n, const float* alpha,
                                 const float* x, int ix, const float* y, int iy, float* a, int lda) {
    return aurora::cublas::status(hipblasSger(h, m, n, alpha, x, ix, y, iy, a, lda));
}
inline cublasStatus_t cublasSgemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                  const float* alpha, const float* a, int lda, const float* x,
                                  int ix, const float* beta, float* y, int iy) {
    return aurora::cublas::status(hipblasSgemv(h, aurora::cublas::operation(op), m, n, alpha, a,
                                              lda, x, ix, beta, y, iy));
}
inline cublasStatus_t cublasSgemvStridedBatched(
    cublasHandle_t h, cublasOperation_t op, int m, int n, const float* alpha,
    const float* a, int lda, long long strideA, const float* x, int incx, long long strideX,
    const float* beta, float* y, int incy, long long strideY, int count) {
    return aurora::cublas::status(hipblasSgemvStridedBatched(
        h, aurora::cublas::operation(op), m, n, alpha, a, lda, strideA, x, incx, strideX,
        beta, y, incy, strideY, count));
}
inline cublasStatus_t cublasSgeam(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                  int m, int n, const float* alpha, const float* a, int lda,
                                  const float* beta, const float* b, int ldb, float* c, int ldc) {
    return aurora::cublas::status(hipblasSgeam(h, aurora::cublas::operation(ta),
        aurora::cublas::operation(tb), m, n, alpha, a, lda, beta, b, ldb, c, ldc));
}
inline cublasStatus_t cublasSsyrk(cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t op,
                                  int n, int k, const float* alpha, const float* a, int lda,
                                  const float* beta, float* c, int ldc) {
    if (uplo != CUBLAS_FILL_MODE_UPPER && uplo != CUBLAS_FILL_MODE_LOWER)
        return CUBLAS_STATUS_INVALID_VALUE;
    return aurora::cublas::status(hipblasSsyrk(
        h, uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER,
        aurora::cublas::operation(op), n, k, alpha, a, lda, beta, c, ldc));
}
inline cublasStatus_t cublasSdgmm(cublasHandle_t h, cublasSideMode_t side, int m, int n,
                                  const float* a, int lda, const float* x, int incx, float* c, int ldc) {
    if (side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) return CUBLAS_STATUS_INVALID_VALUE;
    return aurora::cublas::status(hipblasSdgmm(
        h, side == CUBLAS_SIDE_LEFT ? HIPBLAS_SIDE_LEFT : HIPBLAS_SIDE_RIGHT,
        m, n, a, lda, x, incx, c, ldc));
}

inline cublasStatus_t cublasStrmm(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                                  cublasOperation_t op, cublasDiagType_t diag, int m, int n,
                                  const float* alpha, const float* a, int lda, const float* b, int ldb,
                                  float* c, int ldc) {
    if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
        (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT))
        return CUBLAS_STATUS_INVALID_VALUE;
    return aurora::cublas::status(hipblasStrmm(
        h, side == CUBLAS_SIDE_LEFT ? HIPBLAS_SIDE_LEFT : HIPBLAS_SIDE_RIGHT,
        uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER,
        aurora::cublas::operation(op), diag == CUBLAS_DIAG_UNIT ? HIPBLAS_DIAG_UNIT : HIPBLAS_DIAG_NON_UNIT,
        m, n, alpha, a, lda, b, ldb, c, ldc));
}
inline cublasStatus_t cublasStrsm(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                                  cublasOperation_t op, cublasDiagType_t diag, int m, int n,
                                  const float* alpha, const float* a, int lda, float* b, int ldb) {
    if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
        (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT))
        return CUBLAS_STATUS_INVALID_VALUE;
    return aurora::cublas::status(hipblasStrsm(
        h, side == CUBLAS_SIDE_LEFT ? HIPBLAS_SIDE_LEFT : HIPBLAS_SIDE_RIGHT,
        uplo == CUBLAS_FILL_MODE_UPPER ? HIPBLAS_FILL_MODE_UPPER : HIPBLAS_FILL_MODE_LOWER,
        aurora::cublas::operation(op), diag == CUBLAS_DIAG_UNIT ? HIPBLAS_DIAG_UNIT : HIPBLAS_DIAG_NON_UNIT,
        m, n, alpha, a, lda, b, ldb));
}
inline cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                  int m, int n, int k, const float* alpha, const float* a, int lda,
                                  const float* b, int ldb, const float* beta, float* c, int ldc) {
    return aurora::cublas::status(hipblasSgemm(h, aurora::cublas::operation(ta),
                                              aurora::cublas::operation(tb), m, n, k, alpha,
                                              a, lda, b, ldb, beta, c, ldc));
}
inline cublasStatus_t cublasSgemmStridedBatched(
    cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
    const float* alpha, const float* a, int lda, long long strideA, const float* b, int ldb,
    long long strideB, const float* beta, float* c, int ldc, long long strideC, int count) {
    return aurora::cublas::status(hipblasSgemmStridedBatched(
        h, aurora::cublas::operation(ta), aurora::cublas::operation(tb), m, n, k, alpha,
        a, lda, strideA, b, ldb, strideB, beta, c, ldc, strideC, count));
}
inline cublasStatus_t cublasCgemv(cublasHandle_t h, cublasOperation_t op, int m, int n,
                                  const cuComplex* alpha, const cuComplex* a, int lda,
                                  const cuComplex* x, int incx, const cuComplex* beta,
                                  cuComplex* y, int incy) {
    return aurora::cublas::status(hipblasCgemv(h, aurora::cublas::operation(op), m, n,
                                             alpha, a, lda, x, incx, beta, y, incy));
}
inline cublasStatus_t cublasCgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                  int m, int n, int k, const cuComplex* alpha, const cuComplex* a, int lda,
                                  const cuComplex* b, int ldb, const cuComplex* beta, cuComplex* c, int ldc) {
    return aurora::cublas::status(hipblasCgemm(h, aurora::cublas::operation(ta),
                                              aurora::cublas::operation(tb), m, n, k, alpha,
                                              a, lda, b, ldb, beta, c, ldc));
}
inline cublasStatus_t cublasCgemmStridedBatched(
    cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
    const cuComplex* alpha, const cuComplex* a, int lda, long long strideA, const cuComplex* b, int ldb,
    long long strideB, const cuComplex* beta, cuComplex* c, int ldc, long long strideC, int count) {
    return aurora::cublas::status(hipblasCgemmStridedBatched(
        h, aurora::cublas::operation(ta), aurora::cublas::operation(tb), m, n, k, alpha,
        a, lda, strideA, b, ldb, strideB, beta, c, ldc, strideC, count));
}
inline cublasStatus_t cublasHgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                  int m, int n, int k, const __half* alpha, const __half* a, int lda,
                                  const __half* b, int ldb, const __half* beta, __half* c, int ldc) {
    return aurora::cublas::status(hipblasHgemm(h, aurora::cublas::operation(ta),
                                              aurora::cublas::operation(tb), m, n, k, alpha,
                                              a, lda, b, ldb, beta, c, ldc));
}
inline cublasStatus_t cublasHgemmStridedBatched(
    cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
    const __half* alpha, const __half* a, int lda, long long strideA, const __half* b, int ldb,
    long long strideB, const __half* beta, __half* c, int ldc, long long strideC, int count) {
    return aurora::cublas::status(hipblasHgemmStridedBatched(
        h, aurora::cublas::operation(ta), aurora::cublas::operation(tb), m, n, k, alpha,
        a, lda, strideA, b, ldb, strideB, beta, c, ldc, strideC, count));
}
