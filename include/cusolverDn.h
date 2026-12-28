#pragma once

// Source adapter for the FP32 dense Cholesky, QR and LU routines.
#include <cublas_v2.h>
#include <hipsolver/hipsolver.h>

using cusolverDnHandle_t = hipsolverDnHandle_t;
enum cusolverStatus_t {
    CUSOLVER_STATUS_SUCCESS = 0,
    CUSOLVER_STATUS_NOT_INITIALIZED = 1,
    CUSOLVER_STATUS_ALLOC_FAILED = 2,
    CUSOLVER_STATUS_INVALID_VALUE = 3,
    CUSOLVER_STATUS_ARCH_MISMATCH = 4,
    CUSOLVER_STATUS_MAPPING_ERROR = 5,
    CUSOLVER_STATUS_EXECUTION_FAILED = 6,
    CUSOLVER_STATUS_INTERNAL_ERROR = 7,
    CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
    CUSOLVER_STATUS_NOT_SUPPORTED = 9,
    CUSOLVER_STATUS_ZERO_PIVOT = 10,
    CUSOLVER_STATUS_INVALID_LICENSE = 11
};

namespace aurora::cusolver {
inline cusolverStatus_t status(hipsolverStatus_t value) {
    switch (value) {
    case HIPSOLVER_STATUS_SUCCESS: return CUSOLVER_STATUS_SUCCESS;
    case HIPSOLVER_STATUS_NOT_INITIALIZED: return CUSOLVER_STATUS_NOT_INITIALIZED;
    case HIPSOLVER_STATUS_ALLOC_FAILED: return CUSOLVER_STATUS_ALLOC_FAILED;
    case HIPSOLVER_STATUS_INVALID_VALUE:
    case HIPSOLVER_STATUS_INVALID_ENUM:
    case HIPSOLVER_STATUS_HANDLE_IS_NULLPTR: return CUSOLVER_STATUS_INVALID_VALUE;
    case HIPSOLVER_STATUS_ARCH_MISMATCH: return CUSOLVER_STATUS_ARCH_MISMATCH;
    case HIPSOLVER_STATUS_MAPPING_ERROR: return CUSOLVER_STATUS_MAPPING_ERROR;
    case HIPSOLVER_STATUS_EXECUTION_FAILED: return CUSOLVER_STATUS_EXECUTION_FAILED;
    case HIPSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    case HIPSOLVER_STATUS_NOT_SUPPORTED: return CUSOLVER_STATUS_NOT_SUPPORTED;
    case HIPSOLVER_STATUS_ZERO_PIVOT: return CUSOLVER_STATUS_ZERO_PIVOT;
    default: return CUSOLVER_STATUS_INTERNAL_ERROR;
    }
}

inline hipblasFillMode_t triangle(cublasFillMode_t uplo) {
    switch (uplo) {
    case CUBLAS_FILL_MODE_LOWER: return HIPBLAS_FILL_MODE_LOWER;
    case CUBLAS_FILL_MODE_UPPER: return HIPBLAS_FILL_MODE_UPPER;
    default: return HIPBLAS_FILL_MODE_FULL; // Rejected by POTRF and POTRS.
    }
}
} // namespace aurora::cusolver

inline cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t* handle) {
    return aurora::cusolver::status(hipsolverDnCreate(handle));
}
inline cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t h) {
    return aurora::cusolver::status(hipsolverDnDestroy(h));
}
inline cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t h, cudaStream_t stream) {
    return aurora::cusolver::status(hipsolverDnSetStream(h, stream));
}
inline cusolverStatus_t cusolverDnGetStream(cusolverDnHandle_t h, cudaStream_t* stream) {
    return aurora::cusolver::status(hipsolverDnGetStream(h, stream));
}

inline cusolverStatus_t cusolverDnSpotrf_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo,
    int n, float* a, int lda, int* lwork) {
    return aurora::cusolver::status(hipsolverDnSpotrf_bufferSize(
        h, aurora::cusolver::triangle(uplo), n, a, lda, lwork));
}
inline cusolverStatus_t cusolverDnSpotrf(cusolverDnHandle_t h, cublasFillMode_t uplo,
    int n, float* a, int lda, float* workspace, int lwork, int* info) {
    return aurora::cusolver::status(hipsolverDnSpotrf(
        h, aurora::cusolver::triangle(uplo), n, a, lda, workspace, lwork, info));
}
inline cusolverStatus_t cusolverDnSpotrs(cusolverDnHandle_t h, cublasFillMode_t uplo,
    int n, int nrhs, const float* a, int lda, float* b, int ldb, int* info) {
    return aurora::cusolver::status(hipsolverDnSpotrs(
        h, aurora::cusolver::triangle(uplo), n, nrhs, a, lda, b, ldb, info));
}

inline cusolverStatus_t cusolverDnSgetrf_bufferSize(cusolverDnHandle_t h,
    int m, int n, float* a, int lda, int* lwork) {
    return aurora::cusolver::status(hipsolverDnSgetrf_bufferSize(h, m, n, a, lda, lwork));
}
inline cusolverStatus_t cusolverDnSgetrf(cusolverDnHandle_t h, int m, int n,
    float* a, int lda, float* workspace, int* pivots, int* info) {
    return aurora::cusolver::status(hipsolverDnSgetrf(h, m, n, a, lda, workspace, pivots, info));
}
inline cusolverStatus_t cusolverDnSgetrs(cusolverDnHandle_t h, cublasOperation_t trans,
    int n, int nrhs, const float* a, int lda, const int* pivots, float* b, int ldb, int* info) {
    return aurora::cusolver::status(hipsolverDnSgetrs(
        h, aurora::cublas::operation(trans), n, nrhs, a, lda, pivots, b, ldb, info));
}

inline cusolverStatus_t cusolverDnSgeqrf_bufferSize(cusolverDnHandle_t h,
    int m, int n, float* a, int lda, int* lwork) {
    return aurora::cusolver::status(hipsolverDnSgeqrf_bufferSize(h, m, n, a, lda, lwork));
}
inline cusolverStatus_t cusolverDnSgeqrf(cusolverDnHandle_t h, int m, int n,
    float* a, int lda, float* tau, float* workspace, int lwork, int* info) {
    return aurora::cusolver::status(hipsolverDnSgeqrf(h, m, n, a, lda, tau, workspace, lwork, info));
}
inline cusolverStatus_t cusolverDnSorgqr_bufferSize(cusolverDnHandle_t h,
    int m, int n, int k, const float* a, int lda, const float* tau, int* lwork) {
    return aurora::cusolver::status(hipsolverDnSorgqr_bufferSize(h, m, n, k, a, lda, tau, lwork));
}
inline cusolverStatus_t cusolverDnSorgqr(cusolverDnHandle_t h, int m, int n, int k,
    float* a, int lda, const float* tau, float* workspace, int lwork, int* info) {
    return aurora::cusolver::status(hipsolverDnSorgqr(h, m, n, k, a, lda, tau, workspace, lwork, info));
}
