#pragma once

#include <hipblas/hipblas.h>

// Column-major, single-precision dense Cholesky, LU, QR and symmetric eigenproblems.
using hipsolverHandle_t = void*;
using hipsolverDnHandle_t = hipsolverHandle_t;
using hipsolverOperation_t = hipblasOperation_t;
#define HIPSOLVER_OP_N HIPBLAS_OP_N
#define HIPSOLVER_OP_T HIPBLAS_OP_T
#define HIPSOLVER_OP_C HIPBLAS_OP_C
using hipsolverFillMode_t = hipblasFillMode_t;
#define HIPSOLVER_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#define HIPSOLVER_FILL_MODE_LOWER HIPBLAS_FILL_MODE_LOWER

enum hipsolverEigMode_t {
    HIPSOLVER_EIG_MODE_NOVECTOR = 201,
    HIPSOLVER_EIG_MODE_VECTOR = 202
};

enum hipsolverStatus_t {
    HIPSOLVER_STATUS_SUCCESS = 0,
    HIPSOLVER_STATUS_NOT_INITIALIZED = 1,
    HIPSOLVER_STATUS_ALLOC_FAILED = 2,
    HIPSOLVER_STATUS_INVALID_VALUE = 3,
    HIPSOLVER_STATUS_MAPPING_ERROR = 4,
    HIPSOLVER_STATUS_EXECUTION_FAILED = 5,
    HIPSOLVER_STATUS_INTERNAL_ERROR = 6,
    HIPSOLVER_STATUS_NOT_SUPPORTED = 7,
    HIPSOLVER_STATUS_ARCH_MISMATCH = 8,
    HIPSOLVER_STATUS_HANDLE_IS_NULLPTR = 9,
    HIPSOLVER_STATUS_INVALID_ENUM = 10,
    HIPSOLVER_STATUS_UNKNOWN = 11,
    HIPSOLVER_STATUS_ZERO_PIVOT = 12,
    HIPSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 13
};

extern "C" {
hipsolverStatus_t hipsolverCreate(hipsolverHandle_t* handle);
hipsolverStatus_t hipsolverDestroy(hipsolverHandle_t handle);
hipsolverStatus_t hipsolverSetStream(hipsolverHandle_t handle, hipStream_t stream);
hipsolverStatus_t hipsolverGetStream(hipsolverHandle_t handle, hipStream_t* stream);

// Symmetric eigensolver for n <= 512. W is ascending. In vector mode
// column j of A contains the normalized eigenvector associated with W[j].
hipsolverStatus_t hipsolverSsyevd_bufferSize(hipsolverHandle_t handle, hipsolverEigMode_t jobz,
    hipsolverFillMode_t uplo, int n, float* A, int lda, float* W, int* lwork);
hipsolverStatus_t hipsolverSsyevd(hipsolverHandle_t handle, hipsolverEigMode_t jobz,
    hipsolverFillMode_t uplo, int n, float* A, int lda, float* W, float* work, int lwork, int* devInfo);
hipsolverStatus_t hipsolverDnSsyevd_bufferSize(hipsolverHandle_t handle, hipsolverEigMode_t jobz,
    hipblasFillMode_t uplo, int n, const float* A, int lda, const float* W, int* lwork);
hipsolverStatus_t hipsolverDnSsyevd(hipsolverHandle_t handle, hipsolverEigMode_t jobz,
    hipblasFillMode_t uplo, int n, float* A, int lda, float* W, float* work, int lwork, int* devInfo);

hipsolverStatus_t hipsolverSpotrf_bufferSize(hipsolverHandle_t handle, hipsolverFillMode_t uplo,
    int n, float* A, int lda, int* lwork);
hipsolverStatus_t hipsolverSpotrf(hipsolverHandle_t handle, hipsolverFillMode_t uplo,
    int n, float* A, int lda, float* work, int lwork, int* devInfo);
hipsolverStatus_t hipsolverSpotrs_bufferSize(hipsolverHandle_t handle, hipsolverFillMode_t uplo,
    int n, int nrhs, float* A, int lda, float* B, int ldb, int* lwork);
hipsolverStatus_t hipsolverSpotrs(hipsolverHandle_t handle, hipsolverFillMode_t uplo,
    int n, int nrhs, float* A, int lda, float* B, int ldb, float* work, int lwork, int* devInfo);

hipsolverStatus_t hipsolverDnCreate(hipsolverHandle_t* handle);
hipsolverStatus_t hipsolverDnDestroy(hipsolverHandle_t handle);
hipsolverStatus_t hipsolverDnSetStream(hipsolverHandle_t handle, hipStream_t stream);
hipsolverStatus_t hipsolverDnGetStream(hipsolverHandle_t handle, hipStream_t* stream);
hipsolverStatus_t hipsolverDnSpotrf_bufferSize(hipsolverHandle_t handle, hipblasFillMode_t uplo,
    int n, float* A, int lda, int* lwork);
hipsolverStatus_t hipsolverDnSpotrf(hipsolverHandle_t handle, hipblasFillMode_t uplo,
    int n, float* A, int lda, float* work, int lwork, int* devInfo);
hipsolverStatus_t hipsolverDnSpotrs(hipsolverHandle_t handle, hipblasFillMode_t uplo,
    int n, int nrhs, const float* A, int lda, float* B, int ldb, int* devInfo);

hipsolverStatus_t hipsolverSgetrf_bufferSize(hipsolverHandle_t handle, int m, int n,
    float* A, int lda, int* lwork);
hipsolverStatus_t hipsolverSgetrf(hipsolverHandle_t handle, int m, int n,
    float* A, int lda, float* work, int lwork, int* devIpiv, int* devInfo);
hipsolverStatus_t hipsolverSgetrs_bufferSize(hipsolverHandle_t handle, hipsolverOperation_t trans,
    int n, int nrhs, float* A, int lda, int* devIpiv, float* B, int ldb, int* lwork);
hipsolverStatus_t hipsolverSgetrs(hipsolverHandle_t handle, hipsolverOperation_t trans,
    int n, int nrhs, float* A, int lda, int* devIpiv, float* B, int ldb, float* work,
    int lwork, int* devInfo);
hipsolverStatus_t hipsolverDnSgetrf_bufferSize(hipsolverHandle_t handle, int m, int n,
    float* A, int lda, int* lwork);
hipsolverStatus_t hipsolverDnSgetrf(hipsolverHandle_t handle, int m, int n,
    float* A, int lda, float* work, int* devIpiv, int* devInfo);
hipsolverStatus_t hipsolverDnSgetrs(hipsolverHandle_t handle, hipblasOperation_t trans,
    int n, int nrhs, const float* A, int lda, const int* devIpiv, float* B, int ldb, int* devInfo);

hipsolverStatus_t hipsolverSgeqrf_bufferSize(hipsolverHandle_t handle,
    int m, int n, float* A, int lda, int* lwork);
hipsolverStatus_t hipsolverSgeqrf(hipsolverHandle_t handle,
    int m, int n, float* A, int lda, float* tau, float* work, int lwork, int* devInfo);
hipsolverStatus_t hipsolverSorgqr_bufferSize(hipsolverHandle_t handle,
    int m, int n, int k, float* A, int lda, float* tau, int* lwork);
hipsolverStatus_t hipsolverSorgqr(hipsolverHandle_t handle,
    int m, int n, int k, float* A, int lda, float* tau, float* work, int lwork, int* devInfo);
hipsolverStatus_t hipsolverDnSgeqrf_bufferSize(hipsolverHandle_t handle,
    int m, int n, float* A, int lda, int* lwork);
hipsolverStatus_t hipsolverDnSgeqrf(hipsolverHandle_t handle,
    int m, int n, float* A, int lda, float* tau, float* work, int lwork, int* devInfo);
hipsolverStatus_t hipsolverDnSorgqr_bufferSize(hipsolverHandle_t handle,
    int m, int n, int k, const float* A, int lda, const float* tau, int* lwork);
hipsolverStatus_t hipsolverDnSorgqr(hipsolverHandle_t handle,
    int m, int n, int k, float* A, int lda, const float* tau, float* work, int lwork, int* devInfo);
hipsolverStatus_t hipsolverSormqr_bufferSize(hipsolverHandle_t handle,
    hipblasSideMode_t side, hipblasOperation_t trans, int m, int n, int k,
    float* A, int lda, float* tau, float* C, int ldc, int* lwork);
hipsolverStatus_t hipsolverSormqr(hipsolverHandle_t handle,
    hipblasSideMode_t side, hipblasOperation_t trans, int m, int n, int k,
    float* A, int lda, float* tau, float* C, int ldc, float* work, int lwork, int* devInfo);
}
