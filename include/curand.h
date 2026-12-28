#pragma once
#include <cuda_runtime.h>
#include <hiprand/hiprand.h>

using curandStatus_t = hiprandStatus_t;
using curandGenerator_t = hiprandGenerator_t;
using curandRngType_t = hiprandRngType_t;
inline constexpr auto CURAND_RNG_PSEUDO_DEFAULT = HIPRAND_RNG_PSEUDO_DEFAULT;
inline constexpr auto CURAND_RNG_PSEUDO_PHILOX4_32_10 = HIPRAND_RNG_PSEUDO_PHILOX4_32_10;
inline constexpr auto CURAND_STATUS_SUCCESS = HIPRAND_STATUS_SUCCESS;
inline constexpr auto CURAND_STATUS_NOT_INITIALIZED = HIPRAND_STATUS_NOT_INITIALIZED;
inline constexpr auto CURAND_STATUS_ALLOCATION_FAILED = HIPRAND_STATUS_ALLOCATION_FAILED;
inline constexpr auto CURAND_STATUS_TYPE_ERROR = HIPRAND_STATUS_TYPE_ERROR;
inline constexpr auto CURAND_STATUS_OUT_OF_RANGE = HIPRAND_STATUS_OUT_OF_RANGE;
inline constexpr auto CURAND_STATUS_LENGTH_NOT_MULTIPLE = HIPRAND_STATUS_LENGTH_NOT_MULTIPLE;
inline constexpr auto CURAND_STATUS_LAUNCH_FAILURE = HIPRAND_STATUS_LAUNCH_FAILURE;
#define curandCreateGenerator hiprandCreateGenerator
#define curandDestroyGenerator hiprandDestroyGenerator
#define curandSetStream hiprandSetStream
#define curandSetPseudoRandomGeneratorSeed hiprandSetPseudoRandomGeneratorSeed
#define curandSetGeneratorOffset hiprandSetGeneratorOffset
#define curandGenerate hiprandGenerate
#define curandGenerateUniform hiprandGenerateUniform
#define curandGenerateNormal hiprandGenerateNormal
