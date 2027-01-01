#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_complex.h>
#include <hip/library_types.h>

// Source-compatible subset. Handles and device pointers belong to Aurora.
using hipblasHandle_t = void*;
using hipblasStride = int64_t;
using hipblasHalf = __half;
using hipblasBfloat16 = hip_bfloat16;
using hipblasComplex = hipComplex;
enum hipblasStatus_t {
    HIPBLAS_STATUS_SUCCESS = 0,
    HIPBLAS_STATUS_NOT_INITIALIZED = 1,
    HIPBLAS_STATUS_ALLOC_FAILED = 2,
    HIPBLAS_STATUS_INVALID_VALUE = 3,
    HIPBLAS_STATUS_MAPPING_ERROR = 4,
    HIPBLAS_STATUS_EXECUTION_FAILED = 5,
    HIPBLAS_STATUS_INTERNAL_ERROR = 6,
    HIPBLAS_STATUS_NOT_SUPPORTED = 7,
    HIPBLAS_STATUS_ARCH_MISMATCH = 8,
    HIPBLAS_STATUS_HANDLE_IS_NULLPTR = 9,
    HIPBLAS_STATUS_INVALID_ENUM = 10,
    HIPBLAS_STATUS_UNKNOWN = 11
};
enum hipblasOperation_t { HIPBLAS_OP_N = 111, HIPBLAS_OP_T = 112, HIPBLAS_OP_C = 113 };
enum hipblasSideMode_t { HIPBLAS_SIDE_LEFT = 141, HIPBLAS_SIDE_RIGHT = 142, HIPBLAS_SIDE_BOTH = 143 };
enum hipblasFillMode_t {
    HIPBLAS_FILL_MODE_UPPER = 121, HIPBLAS_FILL_MODE_LOWER = 122, HIPBLAS_FILL_MODE_FULL = 123
};
enum hipblasDiagType_t { HIPBLAS_DIAG_NON_UNIT = 131, HIPBLAS_DIAG_UNIT = 132 };
enum hipblasPointerMode_t { HIPBLAS_POINTER_MODE_HOST, HIPBLAS_POINTER_MODE_DEVICE };

enum hipblasGemmAlgo_t { HIPBLAS_GEMM_DEFAULT = 160 };
enum hipblasComputeType_t {
    HIPBLAS_COMPUTE_16F = 0,
    HIPBLAS_COMPUTE_16F_PEDANTIC = 1,
    HIPBLAS_COMPUTE_32F = 2,
    HIPBLAS_COMPUTE_32F_PEDANTIC = 3,
    HIPBLAS_COMPUTE_32F_FAST_16F = 4,
    HIPBLAS_COMPUTE_32F_FAST_16BF = 5,
    HIPBLAS_COMPUTE_32F_FAST_TF32 = 6,
    HIPBLAS_COMPUTE_64F = 7,
    HIPBLAS_COMPUTE_64F_PEDANTIC = 8,
    HIPBLAS_COMPUTE_32I = 9,
    HIPBLAS_COMPUTE_32I_PEDANTIC = 10
};
inline constexpr auto HIPBLAS_R_16F = HIP_R_16F;
inline constexpr auto HIPBLAS_R_32F = HIP_R_32F;
inline constexpr auto HIPBLAS_R_64F = HIP_R_64F;
inline constexpr auto HIPBLAS_R_16B = HIP_R_16BF;
inline constexpr auto HIPBLAS_R_8I = HIP_R_8I;
inline constexpr auto HIPBLAS_R_32I = HIP_R_32I;

// Match hipBLASLt's default, ReLU, GELU and Swish (SiLU) epilogue IDs.
enum auroraGemmEpilogue_t {
    AURORA_EPILOGUE_NONE = 1,
    AURORA_EPILOGUE_RELU = 2,
    AURORA_EPILOGUE_BIAS = 4,
    AURORA_EPILOGUE_BIAS_RELU = 6,
    AURORA_EPILOGUE_GELU = 32,
    AURORA_EPILOGUE_BIAS_GELU = 36,
    AURORA_EPILOGUE_SILU = 65536,
    AURORA_EPILOGUE_BIAS_SILU = 65540
};

extern "C" {
hipblasStatus_t hipblasCreate(hipblasHandle_t* handle);
hipblasStatus_t hipblasDestroy(hipblasHandle_t handle);
hipblasStatus_t hipblasSetWorkspace(hipblasHandle_t handle, void* workspace, size_t bytes);
hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t stream);
hipblasStatus_t hipblasGetStream(hipblasHandle_t handle, hipStream_t* stream);
hipblasStatus_t hipblasSetPointerMode(hipblasHandle_t handle, hipblasPointerMode_t mode);
hipblasStatus_t hipblasGetPointerMode(hipblasHandle_t handle, hipblasPointerMode_t* mode);

hipblasStatus_t hipblasCscal(hipblasHandle_t handle, int n, const hipComplex* alpha,
                             hipComplex* x, int incx);
hipblasStatus_t hipblasCaxpy(hipblasHandle_t handle, int n, const hipComplex* alpha,
                             const hipComplex* x, int incx, hipComplex* y, int incy);
hipblasStatus_t hipblasCdotu(hipblasHandle_t handle, int n, const hipComplex* x, int incx,
                             const hipComplex* y, int incy, hipComplex* result);
hipblasStatus_t hipblasCdotc(hipblasHandle_t handle, int n, const hipComplex* x, int incx,
                             const hipComplex* y, int incy, hipComplex* result);
hipblasStatus_t hipblasScnrm2(hipblasHandle_t handle, int n, const hipComplex* x, int incx,
                              float* result);

hipblasStatus_t hipblasSaxpy(hipblasHandle_t handle, int n, const float* alpha,
                             const float* x, int incx, float* y, int incy);

hipblasStatus_t hipblasScopy(hipblasHandle_t handle, int n, const float* x, int incx,
                             float* y, int incy);
hipblasStatus_t hipblasSswap(hipblasHandle_t handle, int n, float* x, int incx,
                             float* y, int incy);
hipblasStatus_t hipblasSrot(hipblasHandle_t handle, int n, float* x, int incx, float* y, int incy,
                            const float* c, const float* s);
hipblasStatus_t hipblasSscal(hipblasHandle_t handle, int n, const float* alpha,
                             float* x, int incx);
hipblasStatus_t hipblasSdot(hipblasHandle_t handle, int n, const float* x, int incx,
                            const float* y, int incy, float* result);

hipblasStatus_t hipblasSasum(hipblasHandle_t handle, int n, const float* x, int incx, float* result);
hipblasStatus_t hipblasSnrm2(hipblasHandle_t handle, int n, const float* x, int incx, float* result);
hipblasStatus_t hipblasIsamax(hipblasHandle_t handle, int n, const float* x, int incx, int* result);
hipblasStatus_t hipblasIsamin(hipblasHandle_t handle, int n, const float* x, int incx, int* result);

// Matrices are column-major. Leading dimensions count elements, including padding.
hipblasStatus_t hipblasSger(hipblasHandle_t handle, int m, int n, const float* alpha,
                            const float* x, int incx, const float* y, int incy, float* a, int lda);
hipblasStatus_t hipblasSspr(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                            const float* alpha, const float* x, int incx, float* a);
hipblasStatus_t hipblasSspr2(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* x, int incx, const float* y,
                             int incy, float* a);
hipblasStatus_t hipblasSspmv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* a, const float* x,
                             int incx, const float* beta, float* y, int incy);
hipblasStatus_t hipblasSsyr(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                            const float* alpha, const float* x, int incx, float* a, int lda);
hipblasStatus_t hipblasSsyr2(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* x, int incx, const float* y,
                             int incy, float* a, int lda);
hipblasStatus_t hipblasSgbmv(hipblasHandle_t handle, hipblasOperation_t trans, int m, int n,
                             int kl, int ku, const float* alpha, const float* a, int lda,
                             const float* x, int incx, const float* beta, float* y, int incy);
hipblasStatus_t hipblasSsbmv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n, int k,
                             const float* alpha, const float* a, int lda, const float* x,
                             int incx, const float* beta, float* y, int incy);
hipblasStatus_t hipblasSsymv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const float* alpha, const float* a, int lda, const float* x,
                             int incx, const float* beta, float* y, int incy);
hipblasStatus_t hipblasSgemv(hipblasHandle_t handle, hipblasOperation_t trans, int m, int n,
                             const float* alpha, const float* a, int lda, const float* x,
                             int incx, const float* beta, float* y, int incy);
hipblasStatus_t hipblasSgemvStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t trans, int m, int n, const float* alpha,
    const float* a, int lda, hipblasStride strideA, const float* x, int incx, hipblasStride strideX,
    const float* beta, float* y, int incy, hipblasStride strideY, int batchCount);
hipblasStatus_t hipblasSdgmm(hipblasHandle_t handle, hipblasSideMode_t side, int m, int n,
                             const float* a, int lda, const float* x, int incx, float* c, int ldc);
hipblasStatus_t hipblasSsymm(hipblasHandle_t handle, hipblasSideMode_t side, hipblasFillMode_t uplo,
                             int m, int n, const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta, float* c, int ldc);
hipblasStatus_t hipblasSgeam(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, const float* alpha,
                             const float* a, int lda, const float* beta, const float* b, int ldb,
                             float* c, int ldc);
hipblasStatus_t hipblasSsyr2kStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, hipblasOperation_t transA,
    int n, int k, const float* alpha, const float* a, int lda, hipblasStride strideA,
    const float* b, int ldb, hipblasStride strideB, const float* beta, float* c,
    int ldc, hipblasStride strideC, int batchCount);
hipblasStatus_t hipblasSsyr2k(hipblasHandle_t handle, hipblasFillMode_t uplo,
                              hipblasOperation_t transA, int n, int k, const float* alpha,
                              const float* a, int lda, const float* b, int ldb,
                              const float* beta, float* c, int ldc);
hipblasStatus_t hipblasSsyrk(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, int n, int k, const float* alpha,
                             const float* a, int lda, const float* beta, float* c, int ldc);
hipblasStatus_t hipblasSsyrkStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, hipblasOperation_t transA,
    int n, int k, const float* alpha, const float* a, int lda, hipblasStride strideA,
    const float* beta, float* c, int ldc, hipblasStride strideC, int batchCount);
hipblasStatus_t hipblasStrmv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, int lda, float* x, int incx);
hipblasStatus_t hipblasStrsv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, int lda, float* x, int incx);
hipblasStatus_t hipblasStpmv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, float* x, int incx);
hipblasStatus_t hipblasStpsv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n,
                             const float* a, float* x, int incx);
hipblasStatus_t hipblasStbmv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n, int k,
                             const float* a, int lda, float* x, int incx);
hipblasStatus_t hipblasStbsv(hipblasHandle_t handle, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int n, int k,
                             const float* a, int lda, float* x, int incx);
hipblasStatus_t hipblasStrmm(hipblasHandle_t handle, hipblasSideMode_t side, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int m, int n,
                             const float* alpha, const float* a, int lda, const float* b, int ldb,
                             float* c, int ldc);
hipblasStatus_t hipblasStrsmBatched(hipblasHandle_t handle, hipblasSideMode_t side,
                                    hipblasFillMode_t uplo, hipblasOperation_t transA,
                                    hipblasDiagType_t diag, int m, int n, const float* alpha,
                                    const float* const a[], int lda, float* const b[], int ldb,
                                    int batchCount);

hipblasStatus_t hipblasStrsm(hipblasHandle_t handle, hipblasSideMode_t side, hipblasFillMode_t uplo,
                             hipblasOperation_t transA, hipblasDiagType_t diag, int m, int n,
                             const float* alpha, const float* a, int lda, float* b, int ldb);
hipblasStatus_t hipblasSgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta, float* c, int ldc);
// Pointer tables may reside in device, managed or host memory. They are
// read on the handle stream and cannot be snapshotted during graph capture.
hipblasStatus_t hipblasSgemmBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const float* alpha, const float* const a[], int lda,
    const float* const b[], int ldb, const float* beta, float* const c[], int ldc,
    int batchCount);
hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const float* alpha, const float* a, int lda, long long strideA,
    const float* b, int ldb, long long strideB, const float* beta, float* c, int ldc,
    long long strideC, int batchCount);

// Interleaved complex FP32 storage and coefficients.
hipblasStatus_t hipblasChemvStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, int n, const hipComplex* alpha,
    const hipComplex* a, int lda, hipblasStride strideA, const hipComplex* x, int incx,
    hipblasStride strideX, const hipComplex* beta, hipComplex* y, int incy,
    hipblasStride strideY, int batchCount);
hipblasStatus_t hipblasChemv(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* x, int incx, const hipComplex* beta,
                             hipComplex* y, int incy);
// Aurora extension. Select uplo from the caller's row-major view.
hipblasStatus_t auroraChemvRowMajorStridedBatched(
    hipblasHandle_t handle, hipblasFillMode_t uplo, int n, const hipComplex* alpha,
    const hipComplex* a, int lda, hipblasStride strideA, const hipComplex* x, int incx,
    hipblasStride strideX, const hipComplex* beta, hipComplex* y, int incy,
    hipblasStride strideY, int batchCount);
hipblasStatus_t auroraChemvRowMajor(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* x, int incx, const hipComplex* beta,
                             hipComplex* y, int incy);
hipblasStatus_t hipblasCher(hipblasHandle_t handle, hipblasFillMode_t uplo, int n,
                            const float* alpha, const hipComplex* x, int incx,
                            hipComplex* a, int lda);
hipblasStatus_t hipblasCgeru(hipblasHandle_t handle, int m, int n, const hipComplex* alpha,
                             const hipComplex* x, int incx, const hipComplex* y, int incy,
                             hipComplex* a, int lda);
hipblasStatus_t hipblasCgerc(hipblasHandle_t handle, int m, int n, const hipComplex* alpha,
                             const hipComplex* x, int incx, const hipComplex* y, int incy,
                             hipComplex* a, int lda);
hipblasStatus_t hipblasCgemv(hipblasHandle_t handle, hipblasOperation_t trans, int m, int n,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* x, int incx, const hipComplex* beta,
                             hipComplex* y, int incy);
hipblasStatus_t hipblasCgemvStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t trans, int m, int n, const hipComplex* alpha,
    const hipComplex* a, int lda, hipblasStride strideA, const hipComplex* x, int incx,
    hipblasStride strideX, const hipComplex* beta, hipComplex* y, int incy,
    hipblasStride strideY, int batchCount);
hipblasStatus_t hipblasCgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const hipComplex* alpha, const hipComplex* a, int lda,
                             const hipComplex* b, int ldb, const hipComplex* beta, hipComplex* c, int ldc);
hipblasStatus_t hipblasCgemmBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipComplex* alpha, const hipComplex* const a[], int lda,
    const hipComplex* const b[], int ldb, const hipComplex* beta, hipComplex* const c[], int ldc,
    int batchCount);
hipblasStatus_t hipblasCgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipComplex* alpha, const hipComplex* a, int lda, long long strideA,
    const hipComplex* b, int ldb, long long strideB, const hipComplex* beta, hipComplex* c, int ldc,
    long long strideC, int batchCount);

// FP16 storage and coefficients, FP32 accumulation.
hipblasStatus_t hipblasHgemm(hipblasHandle_t handle, hipblasOperation_t transA,
                             hipblasOperation_t transB, int m, int n, int k,
                             const hipblasHalf* alpha, const hipblasHalf* a, int lda,
                             const hipblasHalf* b, int ldb, const hipblasHalf* beta, hipblasHalf* c, int ldc);
hipblasStatus_t hipblasHgemmBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipblasHalf* alpha, const hipblasHalf* const a[], int lda,
    const hipblasHalf* const b[], int ldb, const hipblasHalf* beta, hipblasHalf* const c[], int ldc,
    int batchCount);
hipblasStatus_t hipblasHgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const hipblasHalf* alpha, const hipblasHalf* a, int lda, long long strideA,
    const hipblasHalf* b, int ldb, long long strideB, const hipblasHalf* beta, hipblasHalf* c, int ldc,
    long long strideC, int batchCount);

// Coefficients match the compute type, independently of matrix storage.
// INT8 inputs use INT32 coefficients and output. On devices without INT8
// cooperative matrices, pad input allocations to whole words for graph
// capture. Reading a final partial word otherwise requires a host copy.
hipblasStatus_t hipblasGemmEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* a, hipDataType aType, int lda,
    const void* b, hipDataType bType, int ldb, const void* beta, void* c, hipDataType cType,
    int ldc, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo);
// Apply activation(alpha * A B + beta * C + bias[row]) in FP32 before
// converting to C's storage type. Bias epilogues require m contiguous FP32
// device values. Other epilogues ignore bias. GELU uses the tanh approximation.
hipblasStatus_t auroraGemmFusedEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* a, hipDataType aType, int lda,
    const void* b, hipDataType bType, int ldb, const void* beta, void* c, hipDataType cType,
    int ldc, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo,
    auroraGemmEpilogue_t epilogue, const float* bias);
// Check shape and device support before building a fused autograd node.
// The launch still validates the actual addresses and alignment.
hipError_t auroraCanSwigluDxBF16(int m, int n, int k, bool* eligible);
// Dense column-major BF16 weight[m,k] times dy[k,n], rounded to BF16
// before SwiGLU backward. Gate, up and both disjoint outputs have shape
// [m,n]. On success with *launched=false use separate kernels.
hipError_t auroraTrySwigluDxBF16(int m, int n, int k, const void* weight, const void* dy,
                                 const void* gate, const void* up, void* dgate, void* dup,
                                 hipStream_t stream, bool* launched);
// Same contract, with separate BF16 SiLU and multiply rounding as in eager PyTorch.
hipError_t auroraTryEagerSwigluDxBF16(int m, int n, int k, const void* weight, const void* dy,
                                      const void* gate, const void* up, void* dgate, void* dup,
                                      hipStream_t stream, bool* launched);

// Try C[m,n] = BF16(op(W) X) + op(adapter) mid with dense column-major
// BF16 storage, X[k,n], mid[16,n] already scaled and a disjoint output.
// Forward transposes W[k,m] and adapter[16,m]. Input gradient uses W[m,k]
// and adapter[m,16] directly. On success with *launched=false, use GEMMs.
hipError_t auroraTryLoraGemmBF16(bool forward, int m, int n, int k, const void* weight,
                                 const void* x, const void* adapter, const void* mid,
                                 void* output, hipStream_t stream, bool* launched);

hipblasStatus_t hipblasGemmBatchedEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* const a[], hipDataType aType, int lda,
    const void* const b[], hipDataType bType, int ldb, const void* beta, void* const c[],
    hipDataType cType, int ldc, int batchCount, hipblasComputeType_t computeType,
    hipblasGemmAlgo_t algo);
hipblasStatus_t hipblasGemmStridedBatchedEx(
    hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB,
    int m, int n, int k, const void* alpha, const void* a, hipDataType aType, int lda,
    hipblasStride strideA, const void* b, hipDataType bType, int ldb, hipblasStride strideB,
    const void* beta, void* c, hipDataType cType, int ldc, hipblasStride strideC,
    int batchCount, hipblasComputeType_t computeType, hipblasGemmAlgo_t algo);
}
