#pragma once

// rocSOLVER uses a rocBLAS handle and returns rocBLAS statuses.
#include <hipsolver/hipsolver.h>
#include <rocblas/rocblas.h>

enum rocblas_evect {
    rocblas_evect_original = 211,
    rocblas_evect_tridiagonal = 212,
    rocblas_evect_none = 213
};

namespace aurora::rocsolver {
hipsolverStatus_t syevd(hipsolverHandle_t h, hipsolverEigMode_t mode, hipsolverFillMode_t fill,
                        int n, float* a, int lda, float* d, float* e, int* info);

inline rocblas_status status(hipsolverStatus_t rc) {
    switch (rc) {
    case HIPSOLVER_STATUS_SUCCESS:
        return rocblas_status_success;
    case HIPSOLVER_STATUS_NOT_INITIALIZED:
    case HIPSOLVER_STATUS_HANDLE_IS_NULLPTR:
        return rocblas_status_invalid_handle;
    case HIPSOLVER_STATUS_ALLOC_FAILED:
    case HIPSOLVER_STATUS_MAPPING_ERROR:
        return rocblas_status_memory_error;
    case HIPSOLVER_STATUS_INVALID_ENUM:
        return rocblas_status_invalid_value;
    case HIPSOLVER_STATUS_INVALID_VALUE:
        return rocblas_status_invalid_pointer;
    case HIPSOLVER_STATUS_NOT_SUPPORTED:
        return rocblas_status_not_implemented;
    case HIPSOLVER_STATUS_ARCH_MISMATCH:
        return rocblas_status_arch_mismatch;
    default:
        return rocblas_status_internal_error;
    }
}

inline bool triangle(rocblas_fill uplo, hipblasFillMode_t& fill) {
    if (uplo == rocblas_fill_lower)
        fill = HIPBLAS_FILL_MODE_LOWER;
    else if (uplo == rocblas_fill_upper)
        fill = HIPBLAS_FILL_MODE_UPPER;
    else
        return false;
    return true;
}

// Copy the rocBLAS stream to a temporary hipSOLVER handle so the caller's
// rocBLAS pointer mode and stream remain unchanged. Any internal workspace
// used by blocked routines is retained on captured graphs before destruction.
template <class Operation> inline rocblas_status submit(rocblas_handle h, int* info, Operation op) {
    hipStream_t stream{};
    auto rc = rocblas_get_stream(h, &stream);
    if (rc != rocblas_status_success)
        return rc;
    if (!info) {
        // hipSOLVER requires a device status even for operations whose
        // rocSOLVER signature has no info argument. Keep it for graph replay.
        if (!h->solverInfo && hipMalloc(&h->solverInfo, sizeof(int)) != hipSuccess)
            return rocblas_status_memory_error;
        info = h->solverInfo;
    }
    hipsolverHandle_t solver{};
    auto result = hipsolverCreate(&solver);
    if (result != HIPSOLVER_STATUS_SUCCESS)
        return status(result);
    result = hipsolverSetStream(solver, stream);
    if (result == HIPSOLVER_STATUS_SUCCESS)
        result = op(solver, info);
    auto release = hipsolverDestroy(solver);
    return status(result == HIPSOLVER_STATUS_SUCCESS ? release : result);
}
} // namespace aurora::rocsolver

inline rocblas_status rocsolver_ssyevd(rocblas_handle h, rocblas_evect evect, rocblas_fill uplo,
                                       rocblas_int n, float* a, rocblas_int lda, float* d, float* e,
                                       rocblas_int* info) {
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasFillMode_t fill;
    if (!aurora::rocsolver::triangle(uplo, fill) ||
        (evect != rocblas_evect_none && evect != rocblas_evect_original))
        return rocblas_status_invalid_value;
    if (n < 0 || lda < n)
        return rocblas_status_invalid_size;
    if (!info || (n && (!a || !d || !e)))
        return rocblas_status_invalid_pointer;
    auto mode = evect == rocblas_evect_none ? HIPSOLVER_EIG_MODE_NOVECTOR : HIPSOLVER_EIG_MODE_VECTOR;
    return aurora::rocsolver::submit(h, info, [&](hipsolverHandle_t solver, int* result) {
        return aurora::rocsolver::syevd(solver, mode, fill, n, a, std::max(1, lda), d, e, result);
    });
}

inline rocblas_status rocsolver_spotrf(rocblas_handle h, rocblas_fill uplo, rocblas_int n, float* a,
                                       rocblas_int lda, rocblas_int* info) {
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasFillMode_t fill;
    if (!aurora::rocsolver::triangle(uplo, fill))
        return rocblas_status_invalid_value;
    if (n < 0 || lda < n)
        return rocblas_status_invalid_size;
    if (!info || (n && !a))
        return rocblas_status_invalid_pointer;
    return aurora::rocsolver::submit(h, info, [&](hipsolverHandle_t solver, int* result) {
        return hipsolverSpotrf(solver, fill, n, a, std::max(1, lda), nullptr, 0, result);
    });
}

inline rocblas_status rocsolver_spotrs(rocblas_handle h, rocblas_fill uplo, rocblas_int n,
                                       rocblas_int nrhs, float* a, rocblas_int lda, float* b,
                                       rocblas_int ldb) {
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasFillMode_t fill;
    if (!aurora::rocsolver::triangle(uplo, fill))
        return rocblas_status_invalid_value;
    if (n < 0 || nrhs < 0 || lda < n || ldb < n)
        return rocblas_status_invalid_size;
    if (!n || !nrhs)
        return rocblas_status_success;
    if (!a || !b)
        return rocblas_status_invalid_pointer;
    return aurora::rocsolver::submit(h, nullptr, [&](hipsolverHandle_t solver, int* info) {
        return hipsolverDnSpotrs(solver, fill, n, nrhs, a, lda, b, ldb, info);
    });
}

inline rocblas_status rocsolver_sgetrf(rocblas_handle h, rocblas_int m, rocblas_int n, float* a,
                                       rocblas_int lda, rocblas_int* ipiv, rocblas_int* info) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (m < 0 || n < 0 || lda < m)
        return rocblas_status_invalid_size;
    if (!info || (m && n && (!a || !ipiv)))
        return rocblas_status_invalid_pointer;
    return aurora::rocsolver::submit(h, info, [&](hipsolverHandle_t solver, int* result) {
        return hipsolverDnSgetrf(solver, m, n, a, std::max(1, lda), nullptr, ipiv, result);
    });
}

inline rocblas_status rocsolver_sgetrs(rocblas_handle h, rocblas_operation trans, rocblas_int n,
                                       rocblas_int nrhs, float* a, rocblas_int lda,
                                       const rocblas_int* ipiv, float* b, rocblas_int ldb) {
    if (!h)
        return rocblas_status_invalid_handle;
    hipblasOperation_t op;
    if (!aurora::rocblas::operation(trans, op))
        return rocblas_status_invalid_value;
    if (n < 0 || nrhs < 0 || lda < n || ldb < n)
        return rocblas_status_invalid_size;
    if (!n || !nrhs)
        return rocblas_status_success;
    if (!a || !b || !ipiv)
        return rocblas_status_invalid_pointer;
    return aurora::rocsolver::submit(h, nullptr, [&](hipsolverHandle_t solver, int* info) {
        return hipsolverDnSgetrs(solver, op, n, nrhs, a, lda, ipiv, b, ldb, info);
    });
}

inline rocblas_status rocsolver_sgeqrf(rocblas_handle h, rocblas_int m, rocblas_int n, float* a,
                                       rocblas_int lda, float* ipiv) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (m < 0 || n < 0 || lda < m)
        return rocblas_status_invalid_size;
    if (!m || !n)
        return rocblas_status_success;
    if (!a || !ipiv)
        return rocblas_status_invalid_pointer;
    return aurora::rocsolver::submit(h, nullptr, [&](hipsolverHandle_t solver, int* info) {
        return hipsolverSgeqrf(solver, m, n, a, lda, ipiv, nullptr, 0, info);
    });
}

inline rocblas_status rocsolver_sorgqr(rocblas_handle h, rocblas_int m, rocblas_int n,
                                       rocblas_int k, float* a, rocblas_int lda, float* ipiv) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (m < 0 || n < 0 || n > m || k < 0 || k > n || lda < m)
        return rocblas_status_invalid_size;
    if (!n)
        return rocblas_status_success;
    if (!a || (k && !ipiv))
        return rocblas_status_invalid_pointer;
    return aurora::rocsolver::submit(h, nullptr, [&](hipsolverHandle_t solver, int* info) {
        return hipsolverSorgqr(solver, m, n, k, a, lda, ipiv, nullptr, 0, info);
    });
}

inline rocblas_status rocsolver_sormqr(rocblas_handle h, rocblas_side side,
                                       rocblas_operation trans, rocblas_int m, rocblas_int n,
                                       rocblas_int k, float* a, rocblas_int lda, float* tau,
                                       float* c, rocblas_int ldc) {
    if (!h)
        return rocblas_status_invalid_handle;
    if (side != rocblas_side_left && side != rocblas_side_right)
        return rocblas_status_invalid_value;
    hipblasOperation_t op;
    if (!aurora::rocblas::operation(trans, op))
        return rocblas_status_invalid_value;
    const rocblas_int rows = side == rocblas_side_left ? m : n;
    if (m < 0 || n < 0 || k < 0 || k > rows || lda < rows || ldc < m)
        return rocblas_status_invalid_size;
    if (!m || !n || !k)
        return rocblas_status_success;
    if (!a || !tau || !c)
        return rocblas_status_invalid_pointer;
    const auto which = side == rocblas_side_right ? HIPBLAS_SIDE_RIGHT : HIPBLAS_SIDE_LEFT;
    return aurora::rocsolver::submit(h, nullptr, [&](hipsolverHandle_t solver, int* info) {
        return hipsolverSormqr(solver, which, op, m, n, k, a, lda, tau, c, ldc, nullptr, 0, info);
    });
}
