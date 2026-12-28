#pragma once

#include <hiprand/hiprand.h>

// rocRAND and hipRAND use different IDs for Philox and launch errors.
using rocrand_generator = hiprandGenerator_t;
enum rocrand_status : int {
    ROCRAND_STATUS_SUCCESS = 0,
    ROCRAND_STATUS_VERSION_MISMATCH = 100,
    ROCRAND_STATUS_NOT_CREATED = 101,
    ROCRAND_STATUS_ALLOCATION_FAILED = 102,
    ROCRAND_STATUS_TYPE_ERROR = 103,
    ROCRAND_STATUS_OUT_OF_RANGE = 104,
    ROCRAND_STATUS_LENGTH_NOT_MULTIPLE = 105,
    ROCRAND_STATUS_DOUBLE_PRECISION_REQUIRED = 106,
    ROCRAND_STATUS_LAUNCH_FAILURE = 107,
    ROCRAND_STATUS_INTERNAL_ERROR = 108
};
enum rocrand_rng_type : int {
    ROCRAND_RNG_PSEUDO_DEFAULT = 400,
    ROCRAND_RNG_PSEUDO_XORWOW = 401,
    ROCRAND_RNG_PSEUDO_MRG32K3A = 402,
    ROCRAND_RNG_PSEUDO_MTGP32 = 403,
    ROCRAND_RNG_PSEUDO_PHILOX4_32_10 = 404,
    ROCRAND_RNG_PSEUDO_MRG31K3P = 405,
    ROCRAND_RNG_PSEUDO_LFSR113 = 406,
    ROCRAND_RNG_PSEUDO_MT19937 = 407,
    ROCRAND_RNG_PSEUDO_THREEFRY2_32_20 = 408,
    ROCRAND_RNG_PSEUDO_THREEFRY2_64_20 = 409,
    ROCRAND_RNG_PSEUDO_THREEFRY4_32_20 = 410,
    ROCRAND_RNG_PSEUDO_THREEFRY4_64_20 = 411,
    ROCRAND_RNG_QUASI_DEFAULT = 500,
    ROCRAND_RNG_QUASI_SOBOL32 = 501,
    ROCRAND_RNG_QUASI_SCRAMBLED_SOBOL32 = 502,
    ROCRAND_RNG_QUASI_SOBOL64 = 504,
    ROCRAND_RNG_QUASI_SCRAMBLED_SOBOL64 = 505
};

namespace aurora::rocrand {
inline rocrand_status status(hiprandStatus_t s) {
    switch (s) {
    case HIPRAND_STATUS_SUCCESS:
        return ROCRAND_STATUS_SUCCESS;
    case HIPRAND_STATUS_NOT_INITIALIZED:
        return ROCRAND_STATUS_NOT_CREATED;
    case HIPRAND_STATUS_ALLOCATION_FAILED:
        return ROCRAND_STATUS_ALLOCATION_FAILED;
    case HIPRAND_STATUS_TYPE_ERROR:
        return ROCRAND_STATUS_TYPE_ERROR;
    case HIPRAND_STATUS_OUT_OF_RANGE:
        return ROCRAND_STATUS_OUT_OF_RANGE;
    case HIPRAND_STATUS_LENGTH_NOT_MULTIPLE:
        return ROCRAND_STATUS_LENGTH_NOT_MULTIPLE;
    case HIPRAND_STATUS_LAUNCH_FAILURE:
        return ROCRAND_STATUS_LAUNCH_FAILURE;
    default:
        return ROCRAND_STATUS_INTERNAL_ERROR;
    }
}
} // namespace aurora::rocrand

inline rocrand_status rocrand_create_generator(rocrand_generator* generator,
                                               rocrand_rng_type type) {
    if (type != ROCRAND_RNG_PSEUDO_DEFAULT && type != ROCRAND_RNG_PSEUDO_PHILOX4_32_10)
        return ROCRAND_STATUS_TYPE_ERROR;
    return aurora::rocrand::status(hiprandCreateGenerator(
        generator, type == ROCRAND_RNG_PSEUDO_DEFAULT ? HIPRAND_RNG_PSEUDO_DEFAULT
                                                      : HIPRAND_RNG_PSEUDO_PHILOX4_32_10));
}
inline rocrand_status rocrand_destroy_generator(rocrand_generator generator) {
    return aurora::rocrand::status(hiprandDestroyGenerator(generator));
}
inline rocrand_status rocrand_initialize_generator(rocrand_generator generator) {
    // Counter-based Philox needs no persistent device state.
    return generator ? ROCRAND_STATUS_SUCCESS : ROCRAND_STATUS_NOT_CREATED;
}
inline rocrand_status rocrand_set_stream(rocrand_generator generator, hipStream_t stream) {
    return aurora::rocrand::status(hiprandSetStream(generator, stream));
}
inline rocrand_status rocrand_set_seed(rocrand_generator generator, unsigned long long seed) {
    return aurora::rocrand::status(hiprandSetPseudoRandomGeneratorSeed(generator, seed));
}
inline rocrand_status rocrand_set_offset(rocrand_generator generator, unsigned long long offset) {
    return aurora::rocrand::status(hiprandSetGeneratorOffset(generator, offset));
}
inline rocrand_status rocrand_generate(rocrand_generator generator, unsigned int* output_data,
                                       size_t n) {
    return aurora::rocrand::status(hiprandGenerate(generator, output_data, n));
}
inline rocrand_status rocrand_generate_uniform(rocrand_generator generator, float* output_data,
                                               size_t n) {
    return aurora::rocrand::status(hiprandGenerateUniform(generator, output_data, n));
}
inline rocrand_status rocrand_generate_normal(rocrand_generator generator, float* output_data,
                                              size_t n, float mean, float stddev) {
    return aurora::rocrand::status(hiprandGenerateNormal(generator, output_data, n, mean, stddev));
}
inline rocrand_status rocrand_generate_log_normal(rocrand_generator generator, float* output_data,
                                                  size_t n, float mean, float stddev) {
    return aurora::rocrand::status(
        hiprandGenerateLogNormal(generator, output_data, n, mean, stddev));
}
