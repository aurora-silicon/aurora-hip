#pragma once

#include <hip/hip_runtime.h>

using hiprandGenerator_t = struct AuroraRandomGenerator*;

enum hiprandStatus_t {
    HIPRAND_STATUS_SUCCESS = 0,
    HIPRAND_STATUS_NOT_INITIALIZED = 101,
    HIPRAND_STATUS_ALLOCATION_FAILED = 102,
    HIPRAND_STATUS_TYPE_ERROR = 103,
    HIPRAND_STATUS_OUT_OF_RANGE = 104,
    HIPRAND_STATUS_LENGTH_NOT_MULTIPLE = 105,
    HIPRAND_STATUS_LAUNCH_FAILURE = 201,
    HIPRAND_STATUS_NOT_IMPLEMENTED = 1000
};
enum hiprandRngType_t { HIPRAND_RNG_PSEUDO_DEFAULT = 400, HIPRAND_RNG_PSEUDO_PHILOX4_32_10 = 405 };

extern "C" {
hiprandStatus_t hiprandCreateGenerator(hiprandGenerator_t* generator, hiprandRngType_t type);
hiprandStatus_t hiprandDestroyGenerator(hiprandGenerator_t generator);
hiprandStatus_t hiprandSetStream(hiprandGenerator_t generator, hipStream_t stream);
hiprandStatus_t hiprandSetPseudoRandomGeneratorSeed(hiprandGenerator_t generator,
                                                    unsigned long long seed);
hiprandStatus_t hiprandSetGeneratorOffset(hiprandGenerator_t generator, unsigned long long offset);
hiprandStatus_t hiprandGenerate(hiprandGenerator_t generator, unsigned* output, size_t n);
hiprandStatus_t hiprandGenerateUniform(hiprandGenerator_t generator, float* output, size_t n);
hiprandStatus_t hiprandGenerateNormal(hiprandGenerator_t generator, float* output, size_t n,
                                      float mean, float stddev);
hiprandStatus_t hiprandGenerateLogNormal(hiprandGenerator_t generator, float* output, size_t n,
                                         float mean, float stddev);
}
