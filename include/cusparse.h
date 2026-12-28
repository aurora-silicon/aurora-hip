#pragma once

// CUDA source adapter for the generic CSR operations in Aurora hipSPARSE.
#include <cuda_runtime.h>
#include <library_types.h>
#include <hipsparse/hipsparse.h>

using cusparseHandle_t = hipsparseHandle_t;
using cusparseSpMatDescr_t = hipsparseSpMatDescr_t;
using cusparseConstSpMatDescr_t = hipsparseConstSpMatDescr_t;
using cusparseDnVecDescr_t = hipsparseDnVecDescr_t;
using cusparseConstDnVecDescr_t = hipsparseConstDnVecDescr_t;
using cusparseStatus_t = hipsparseStatus_t;
using cusparsePointerMode_t = hipsparsePointerMode_t;
using cusparseIndexBase_t = hipsparseIndexBase_t;
using cusparseIndexType_t = hipsparseIndexType_t;
using cusparseOperation_t = hipsparseOperation_t;
using cusparseDnMatDescr_t = hipsparseDnMatDescr_t;
using cusparseConstDnMatDescr_t = hipsparseConstDnMatDescr_t;
using cusparseOrder_t = hipsparseOrder_t;
using cusparseSpMMAlg_t = hipsparseSpMMAlg_t;
using cusparseSpMVAlg_t = hipsparseSpMVAlg_t;

inline constexpr auto CUSPARSE_STATUS_SUCCESS = HIPSPARSE_STATUS_SUCCESS;
inline constexpr auto CUSPARSE_STATUS_NOT_INITIALIZED = HIPSPARSE_STATUS_NOT_INITIALIZED;
inline constexpr auto CUSPARSE_STATUS_ALLOC_FAILED = HIPSPARSE_STATUS_ALLOC_FAILED;
inline constexpr auto CUSPARSE_STATUS_INVALID_VALUE = HIPSPARSE_STATUS_INVALID_VALUE;
inline constexpr auto CUSPARSE_STATUS_ARCH_MISMATCH = HIPSPARSE_STATUS_ARCH_MISMATCH;
inline constexpr auto CUSPARSE_STATUS_MAPPING_ERROR = HIPSPARSE_STATUS_MAPPING_ERROR;
inline constexpr auto CUSPARSE_STATUS_EXECUTION_FAILED = HIPSPARSE_STATUS_EXECUTION_FAILED;
inline constexpr auto CUSPARSE_STATUS_INTERNAL_ERROR = HIPSPARSE_STATUS_INTERNAL_ERROR;
inline constexpr auto CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED = HIPSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
inline constexpr auto CUSPARSE_STATUS_ZERO_PIVOT = HIPSPARSE_STATUS_ZERO_PIVOT;
inline constexpr auto CUSPARSE_STATUS_NOT_SUPPORTED = HIPSPARSE_STATUS_NOT_SUPPORTED;
inline constexpr auto CUSPARSE_STATUS_INSUFFICIENT_RESOURCES = HIPSPARSE_STATUS_INSUFFICIENT_RESOURCES;

inline constexpr auto CUSPARSE_POINTER_MODE_HOST = HIPSPARSE_POINTER_MODE_HOST;
inline constexpr auto CUSPARSE_POINTER_MODE_DEVICE = HIPSPARSE_POINTER_MODE_DEVICE;
inline constexpr auto CUSPARSE_INDEX_BASE_ZERO = HIPSPARSE_INDEX_BASE_ZERO;
inline constexpr auto CUSPARSE_INDEX_BASE_ONE = HIPSPARSE_INDEX_BASE_ONE;
inline constexpr auto CUSPARSE_INDEX_16U = HIPSPARSE_INDEX_16U;
inline constexpr auto CUSPARSE_INDEX_32I = HIPSPARSE_INDEX_32I;
inline constexpr auto CUSPARSE_INDEX_64I = HIPSPARSE_INDEX_64I;
inline constexpr auto CUSPARSE_OPERATION_NON_TRANSPOSE = HIPSPARSE_OPERATION_NON_TRANSPOSE;
inline constexpr auto CUSPARSE_OPERATION_TRANSPOSE = HIPSPARSE_OPERATION_TRANSPOSE;
inline constexpr auto CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE = HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE;
inline constexpr auto CUSPARSE_ORDER_COL = HIPSPARSE_ORDER_COL;
inline constexpr auto CUSPARSE_ORDER_ROW = HIPSPARSE_ORDER_ROW;
inline constexpr auto CUSPARSE_SPMM_ALG_DEFAULT = HIPSPARSE_SPMM_ALG_DEFAULT;
inline constexpr auto CUSPARSE_SPMM_CSR_ALG1 = HIPSPARSE_SPMM_CSR_ALG1;
inline constexpr auto CUSPARSE_SPMM_CSR_ALG2 = HIPSPARSE_SPMM_CSR_ALG2;
inline constexpr auto CUSPARSE_SPMM_CSR_ALG3 = HIPSPARSE_SPMM_CSR_ALG3;
inline constexpr auto CUSPARSE_SPMM_COO_ALG1 = HIPSPARSE_SPMM_COO_ALG1;
inline constexpr auto CUSPARSE_SPMM_COO_ALG2 = HIPSPARSE_SPMM_COO_ALG2;
inline constexpr auto CUSPARSE_SPMM_COO_ALG3 = HIPSPARSE_SPMM_COO_ALG3;
inline constexpr auto CUSPARSE_SPMM_COO_ALG4 = HIPSPARSE_SPMM_COO_ALG4;
inline constexpr auto CUSPARSE_SPMM_BLOCKED_ELL_ALG1 = HIPSPARSE_SPMM_BLOCKED_ELL_ALG1;
inline constexpr auto CUSPARSE_SPMM_BSR_ALG1 = HIPSPARSE_SPMM_BSR_ALG1;
inline constexpr auto CUSPARSE_SPMV_ALG_DEFAULT = HIPSPARSE_SPMV_ALG_DEFAULT;
inline constexpr auto CUSPARSE_MV_ALG_DEFAULT = HIPSPARSE_SPMV_ALG_DEFAULT;
inline constexpr auto CUSPARSE_SPMV_COO_ALG1 = HIPSPARSE_SPMV_COO_ALG1;
inline constexpr auto CUSPARSE_SPMV_CSR_ALG1 = HIPSPARSE_SPMV_CSR_ALG1;
inline constexpr auto CUSPARSE_SPMV_CSR_ALG2 = HIPSPARSE_SPMV_CSR_ALG2;
inline constexpr auto CUSPARSE_SPMV_COO_ALG2 = HIPSPARSE_SPMV_COO_ALG2;

#define cusparseCreate hipsparseCreate
#define cusparseDestroy hipsparseDestroy
#define cusparseSetStream hipsparseSetStream
#define cusparseGetStream hipsparseGetStream
#define cusparseSetPointerMode hipsparseSetPointerMode
#define cusparseGetPointerMode hipsparseGetPointerMode
#define cusparseCreateCsr hipsparseCreateCsr
#define cusparseDestroySpMat hipsparseDestroySpMat
#define cusparseSpMatGetSize hipsparseSpMatGetSize
#define cusparseCsrSetPointers hipsparseCsrSetPointers
#define cusparseSpMatSetValues hipsparseSpMatSetValues
#define cusparseSpMatGetValues hipsparseSpMatGetValues
#define cusparseCreateDnVec hipsparseCreateDnVec
#define cusparseDestroyDnVec hipsparseDestroyDnVec
#define cusparseDnVecSetValues hipsparseDnVecSetValues
#define cusparseDnVecGetValues hipsparseDnVecGetValues
#define cusparseCreateDnMat hipsparseCreateDnMat
#define cusparseCreateConstDnMat hipsparseCreateConstDnMat
#define cusparseDestroyDnMat hipsparseDestroyDnMat
#define cusparseDnMatGet hipsparseDnMatGet
#define cusparseConstDnMatGet hipsparseConstDnMatGet
#define cusparseDnMatGetValues hipsparseDnMatGetValues
#define cusparseConstDnMatGetValues hipsparseConstDnMatGetValues
#define cusparseDnMatSetValues hipsparseDnMatSetValues
#define cusparseSpMM_bufferSize hipsparseSpMM_bufferSize
#define cusparseSpMM_preprocess hipsparseSpMM_preprocess
#define cusparseSpMM hipsparseSpMM
#define cusparseSpMV_bufferSize hipsparseSpMV_bufferSize
#define cusparseSpMV_preprocess hipsparseSpMV_preprocess
#define cusparseSpMV hipsparseSpMV

inline const char* cusparseGetErrorName(cusparseStatus_t status) {
    switch (status) {
    case CUSPARSE_STATUS_SUCCESS: return "CUSPARSE_STATUS_SUCCESS";
    case CUSPARSE_STATUS_NOT_INITIALIZED: return "CUSPARSE_STATUS_NOT_INITIALIZED";
    case CUSPARSE_STATUS_ALLOC_FAILED: return "CUSPARSE_STATUS_ALLOC_FAILED";
    case CUSPARSE_STATUS_INVALID_VALUE: return "CUSPARSE_STATUS_INVALID_VALUE";
    case CUSPARSE_STATUS_ARCH_MISMATCH: return "CUSPARSE_STATUS_ARCH_MISMATCH";
    case CUSPARSE_STATUS_MAPPING_ERROR: return "CUSPARSE_STATUS_MAPPING_ERROR";
    case CUSPARSE_STATUS_EXECUTION_FAILED: return "CUSPARSE_STATUS_EXECUTION_FAILED";
    case CUSPARSE_STATUS_INTERNAL_ERROR: return "CUSPARSE_STATUS_INTERNAL_ERROR";
    case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
    case CUSPARSE_STATUS_ZERO_PIVOT: return "CUSPARSE_STATUS_ZERO_PIVOT";
    case CUSPARSE_STATUS_NOT_SUPPORTED: return "CUSPARSE_STATUS_NOT_SUPPORTED";
    case CUSPARSE_STATUS_INSUFFICIENT_RESOURCES: return "CUSPARSE_STATUS_INSUFFICIENT_RESOURCES";
    default: return "CUSPARSE_STATUS_UNKNOWN";
    }
}

inline const char* cusparseGetErrorString(cusparseStatus_t status) {
    switch (status) {
    case CUSPARSE_STATUS_SUCCESS: return "Success";
    case CUSPARSE_STATUS_NOT_INITIALIZED: return "Missing sparse handle";
    case CUSPARSE_STATUS_ALLOC_FAILED: return "Allocation failed";
    case CUSPARSE_STATUS_INVALID_VALUE: return "Invalid argument or CSR structure";
    case CUSPARSE_STATUS_EXECUTION_FAILED: return "Device execution failed";
    case CUSPARSE_STATUS_NOT_SUPPORTED: return "Unsupported sparse operation or data type";
    default: return cusparseGetErrorName(status);
    }
}
