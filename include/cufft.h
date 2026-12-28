#pragma once

#include <cuda_runtime.h>
#include <hipfft/hipfft.h>

using cufftHandle = hipfftHandle;
using cufftReal = hipfftReal;
using cufftComplex = hipfftComplex;
using cufftResult = hipfftResult;
using cufftType = hipfftType;

inline constexpr auto CUFFT_R2C = HIPFFT_R2C;
inline constexpr auto CUFFT_C2R = HIPFFT_C2R;
inline constexpr auto CUFFT_C2C = HIPFFT_C2C;
inline constexpr auto CUFFT_FORWARD = HIPFFT_FORWARD;
inline constexpr auto CUFFT_INVERSE = HIPFFT_BACKWARD;
inline constexpr auto CUFFT_SUCCESS = HIPFFT_SUCCESS;
inline constexpr auto CUFFT_INVALID_PLAN = HIPFFT_INVALID_PLAN;
inline constexpr auto CUFFT_ALLOC_FAILED = HIPFFT_ALLOC_FAILED;
inline constexpr auto CUFFT_INVALID_TYPE = HIPFFT_INVALID_TYPE;
inline constexpr auto CUFFT_INVALID_VALUE = HIPFFT_INVALID_VALUE;
inline constexpr auto CUFFT_INTERNAL_ERROR = HIPFFT_INTERNAL_ERROR;
inline constexpr auto CUFFT_EXEC_FAILED = HIPFFT_EXEC_FAILED;
inline constexpr auto CUFFT_SETUP_FAILED = HIPFFT_SETUP_FAILED;
inline constexpr auto CUFFT_INVALID_SIZE = HIPFFT_INVALID_SIZE;
inline constexpr auto CUFFT_NOT_SUPPORTED = HIPFFT_NOT_SUPPORTED;

#define cufftPlan1d hipfftPlan1d
#define cufftPlanMany hipfftPlanMany
#define cufftPlan2d hipfftPlan2d
#define cufftPlan3d hipfftPlan3d
#define cufftSetStream hipfftSetStream
#define cufftExecC2C hipfftExecC2C
#define cufftExecR2C hipfftExecR2C
#define cufftExecC2R hipfftExecC2R
#define cufftDestroy hipfftDestroy
