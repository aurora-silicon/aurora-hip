#pragma once

#include <hip/library_types.h>

// The supported HIP and CUDA library storage types share numeric identifiers.
using cudaDataType = hipDataType;
using cudaDataType_t = cudaDataType;
inline constexpr auto CUDA_R_32F = HIP_R_32F;
inline constexpr auto CUDA_R_64F = HIP_R_64F;
inline constexpr auto CUDA_R_16F = HIP_R_16F;
inline constexpr auto CUDA_R_8I = HIP_R_8I;
inline constexpr auto CUDA_C_32F = HIP_C_32F;
inline constexpr auto CUDA_C_64F = HIP_C_64F;
inline constexpr auto CUDA_C_16F = HIP_C_16F;
inline constexpr auto CUDA_R_8U = HIP_R_8U;
inline constexpr auto CUDA_R_32I = HIP_R_32I;
inline constexpr auto CUDA_R_32U = HIP_R_32U;
inline constexpr auto CUDA_R_16BF = HIP_R_16BF;
inline constexpr auto CUDA_C_16BF = HIP_C_16BF;
