#pragma once

#include <hip/hip_runtime.h>
#include <hip/library_types.h>

// Generic CSR and dense descriptors reference caller-owned storage.
using hipsparseHandle_t = void*;
using hipsparseSpMatDescr_t = struct hipsparseSpMatDescr_st*;
using hipsparseConstSpMatDescr_t = const hipsparseSpMatDescr_st*;
using hipsparseDnVecDescr_t = void*;
using hipsparseConstDnVecDescr_t = const void*;

using hipsparseDnMatDescr_t = void*;
using hipsparseConstDnMatDescr_t = const void*;

enum hipsparseOrder_t {
    HIPSPARSE_ORDER_COLUMN = 1,
    HIPSPARSE_ORDER_COL = 1,
    HIPSPARSE_ORDER_ROW = 2
};
enum hipsparseSDDMMAlg_t { HIPSPARSE_SDDMM_ALG_DEFAULT = 0 };
enum hipsparseSpMMAlg_t {
    HIPSPARSE_SPMM_ALG_DEFAULT = 0,
    HIPSPARSE_SPMM_COO_ALG1 = 1,
    HIPSPARSE_SPMM_COO_ALG2 = 2,
    HIPSPARSE_SPMM_COO_ALG3 = 3,
    HIPSPARSE_SPMM_CSR_ALG1 = 4,
    HIPSPARSE_SPMM_COO_ALG4 = 5,
    HIPSPARSE_SPMM_CSR_ALG2 = 6,
    HIPSPARSE_SPMM_CSR_ALG3 = 12,
    HIPSPARSE_SPMM_BLOCKED_ELL_ALG1 = 13,
    HIPSPARSE_SPMM_BSR_ALG1 = 14
};

enum hipsparseStatus_t {
    HIPSPARSE_STATUS_SUCCESS = 0,
    HIPSPARSE_STATUS_NOT_INITIALIZED = 1,
    HIPSPARSE_STATUS_ALLOC_FAILED = 2,
    HIPSPARSE_STATUS_INVALID_VALUE = 3,
    HIPSPARSE_STATUS_ARCH_MISMATCH = 4,
    HIPSPARSE_STATUS_MAPPING_ERROR = 5,
    HIPSPARSE_STATUS_EXECUTION_FAILED = 6,
    HIPSPARSE_STATUS_INTERNAL_ERROR = 7,
    HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
    HIPSPARSE_STATUS_ZERO_PIVOT = 9,
    HIPSPARSE_STATUS_NOT_SUPPORTED = 10,
    HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES = 11
};
enum hipsparsePointerMode_t { HIPSPARSE_POINTER_MODE_HOST = 0, HIPSPARSE_POINTER_MODE_DEVICE = 1 };
enum hipsparseIndexBase_t { HIPSPARSE_INDEX_BASE_ZERO = 0, HIPSPARSE_INDEX_BASE_ONE = 1 };
enum hipsparseIndexType_t { HIPSPARSE_INDEX_16U = 1, HIPSPARSE_INDEX_32I = 2, HIPSPARSE_INDEX_64I = 3 };
enum hipsparseOperation_t {
    HIPSPARSE_OPERATION_NON_TRANSPOSE = 0,
    HIPSPARSE_OPERATION_TRANSPOSE = 1,
    HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE = 2
};
enum hipsparseSpMVAlg_t {
    HIPSPARSE_SPMV_ALG_DEFAULT = 0,
    HIPSPARSE_SPMV_COO_ALG1 = 1,
    HIPSPARSE_SPMV_CSR_ALG1 = 2,
    HIPSPARSE_SPMV_CSR_ALG2 = 3,
    HIPSPARSE_SPMV_COO_ALG2 = 4
};

extern "C" {
hipsparseStatus_t hipsparseCreate(hipsparseHandle_t* handle);
hipsparseStatus_t hipsparseDestroy(hipsparseHandle_t handle);
hipsparseStatus_t hipsparseSetStream(hipsparseHandle_t handle, hipStream_t stream);
hipsparseStatus_t hipsparseGetStream(hipsparseHandle_t handle, hipStream_t* stream);
hipsparseStatus_t hipsparseSetPointerMode(hipsparseHandle_t handle, hipsparsePointerMode_t mode);
hipsparseStatus_t hipsparseGetPointerMode(hipsparseHandle_t handle, hipsparsePointerMode_t* mode);

hipsparseStatus_t hipsparseCreateCsr(hipsparseSpMatDescr_t* mat, int64_t rows, int64_t cols,
                                     int64_t nnz, void* offsets, void* columns, void* values,
                                     hipsparseIndexType_t offsetType, hipsparseIndexType_t columnType,
                                     hipsparseIndexBase_t base, hipDataType type);
hipsparseStatus_t hipsparseDestroySpMat(hipsparseConstSpMatDescr_t mat);
hipsparseStatus_t hipsparseSpMatGetSize(hipsparseConstSpMatDescr_t mat, int64_t* rows,
                                        int64_t* cols, int64_t* nnz);
hipsparseStatus_t hipsparseCsrSetPointers(hipsparseSpMatDescr_t mat, void* offsets,
                                          void* columns, void* values);
hipsparseStatus_t hipsparseSpMatSetValues(hipsparseSpMatDescr_t mat, void* values);
hipsparseStatus_t hipsparseSpMatGetValues(hipsparseSpMatDescr_t mat, void** values);

hipsparseStatus_t hipsparseCreateDnVec(hipsparseDnVecDescr_t* vec, int64_t size,
                                       void* values, hipDataType type);
hipsparseStatus_t hipsparseDestroyDnVec(hipsparseConstDnVecDescr_t vec);
hipsparseStatus_t hipsparseDnVecSetValues(hipsparseDnVecDescr_t vec, void* values);
hipsparseStatus_t hipsparseDnVecGetValues(hipsparseDnVecDescr_t vec, void** values);

hipsparseStatus_t hipsparseSpMV_bufferSize(
    hipsparseHandle_t handle, hipsparseOperation_t op, const void* alpha,
    hipsparseConstSpMatDescr_t mat, hipsparseConstDnVecDescr_t x, const void* beta,
    hipsparseDnVecDescr_t y, hipDataType compute, hipsparseSpMVAlg_t alg, size_t* bytes);
hipsparseStatus_t hipsparseSpMV_preprocess(
    hipsparseHandle_t handle, hipsparseOperation_t op, const void* alpha,
    hipsparseConstSpMatDescr_t mat, hipsparseConstDnVecDescr_t x, const void* beta,
    hipsparseDnVecDescr_t y, hipDataType compute, hipsparseSpMVAlg_t alg, void* workspace);
hipsparseStatus_t hipsparseSpMV(
    hipsparseHandle_t handle, hipsparseOperation_t op, const void* alpha,
    hipsparseConstSpMatDescr_t mat, hipsparseConstDnVecDescr_t x, const void* beta,
    hipsparseDnVecDescr_t y, hipDataType compute, hipsparseSpMVAlg_t alg, void* workspace);

hipsparseStatus_t hipsparseCreateDnMat(hipsparseDnMatDescr_t* mat, int64_t rows, int64_t cols,
                                       int64_t ld, void* values, hipDataType type, hipsparseOrder_t order);
hipsparseStatus_t hipsparseCreateConstDnMat(hipsparseConstDnMatDescr_t* mat, int64_t rows, int64_t cols,
                                            int64_t ld, const void* values, hipDataType type, hipsparseOrder_t order);
hipsparseStatus_t hipsparseDestroyDnMat(hipsparseConstDnMatDescr_t mat);
hipsparseStatus_t hipsparseDnMatGet(hipsparseDnMatDescr_t mat, int64_t* rows, int64_t* cols,
                                    int64_t* ld, void** values, hipDataType* type, hipsparseOrder_t* order);
hipsparseStatus_t hipsparseConstDnMatGet(hipsparseConstDnMatDescr_t mat, int64_t* rows, int64_t* cols,
                                         int64_t* ld, const void** values, hipDataType* type, hipsparseOrder_t* order);
hipsparseStatus_t hipsparseDnMatGetValues(hipsparseDnMatDescr_t mat, void** values);
hipsparseStatus_t hipsparseConstDnMatGetValues(hipsparseConstDnMatDescr_t mat, const void** values);
hipsparseStatus_t hipsparseDnMatSetValues(hipsparseDnMatDescr_t mat, void* values);

hipsparseStatus_t hipsparseSpMM_bufferSize(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseDnMatDescr_t matC, hipDataType compute, hipsparseSpMMAlg_t alg, size_t* bytes);
hipsparseStatus_t hipsparseSpMM_preprocess(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseDnMatDescr_t matC, hipDataType compute, hipsparseSpMMAlg_t alg, void* workspace);
hipsparseStatus_t hipsparseSpMM(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstSpMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseDnMatDescr_t matC, hipDataType compute, hipsparseSpMMAlg_t alg, void* workspace);

hipsparseStatus_t hipsparseSDDMM_bufferSize(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstDnMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseSpMatDescr_t matC, hipDataType compute, hipsparseSDDMMAlg_t alg, size_t* bytes);
hipsparseStatus_t hipsparseSDDMM_preprocess(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstDnMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseSpMatDescr_t matC, hipDataType compute, hipsparseSDDMMAlg_t alg, void* workspace);
hipsparseStatus_t hipsparseSDDMM(
    hipsparseHandle_t handle, hipsparseOperation_t opA, hipsparseOperation_t opB, const void* alpha,
    hipsparseConstDnMatDescr_t matA, hipsparseConstDnMatDescr_t matB, const void* beta,
    hipsparseSpMatDescr_t matC, hipDataType compute, hipsparseSDDMMAlg_t alg, void* workspace);
}
