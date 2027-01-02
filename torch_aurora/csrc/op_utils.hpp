#pragma once

#include <ATen/ATen.h>
#include <hipblas/hipblas.h>
#define TORCH_AURORA_DECLARATIONS
#include "aten_kernels.cu"
#undef TORCH_AURORA_DECLARATIONS

namespace ta {
using at::IntArrayRef;
using at::Scalar;
using at::ScalarType;
using at::Tensor;
using Shape = std::vector<int64_t>;
using Opt = std::optional<Tensor>;
inline constexpr auto key = at::kPrivateUse1;
hipStream_t stream();
void check(hipError_t);
hipblasHandle_t shared_blas_handle(hipStream_t);
void gemm_into(const Tensor &a, const Tensor &b, Tensor out, float alpha = 1, float beta = 0);

inline int type(const Tensor &t) {
    if (!t.defined())
        return -1;
    TORCH_CHECK(t.device().type() == key, "Expected Aurora tensor, got ", t.device());
    switch (t.scalar_type()) {
    case at::kFloat:
        return F32;
    case at::kHalf:
        return F16;
    case at::kBFloat16:
        return BF16;
    case at::kInt:
        return I32;
    case at::kLong:
        return I64;
    case at::kBool:
        return BOOL;
    case at::kByte:
        return BYTE;
    default:
        TORCH_CHECK(false, "Unsupported Aurora dtype ", t.scalar_type());
    }
}
inline Tensor make(IntArrayRef size, ScalarType dt) {
    return at::empty(size, at::TensorOptions().device(key).dtype(dt));
}
inline hipDataType blas_type(const Tensor &a) {
    switch (type(a)) {
    case F32:
        return HIP_R_32F;
    case F16:
        return HIP_R_16F;
    case BF16:
        return HIP_R_16BF;
    default:
        TORCH_CHECK(false, "Aurora GEMM requires float, half or bfloat16");
    }
}
} // namespace ta
