#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_complex.h>

// Single-precision complex arrays are packed real, imaginary, real, imaginary.
using hipfftComplex = hipComplex;
using hipfftReal = float;
using hipfftHandle = struct AuroraFftPlan*;
enum hipfftType { HIPFFT_C2C = 0x29, HIPFFT_R2C = 0x2a, HIPFFT_C2R = 0x2c };
enum hipfftResult {
    HIPFFT_SUCCESS = 0,
    HIPFFT_INVALID_PLAN = 1,
    HIPFFT_ALLOC_FAILED = 2,
    HIPFFT_INVALID_TYPE = 3,
    HIPFFT_INVALID_VALUE = 4,
    HIPFFT_INTERNAL_ERROR = 5,
    HIPFFT_EXEC_FAILED = 6,
    HIPFFT_SETUP_FAILED = 7,
    HIPFFT_INVALID_SIZE = 8,
    HIPFFT_NOT_SUPPORTED = 16
};
constexpr int HIPFFT_FORWARD = -1, HIPFFT_BACKWARD = 1, HIPFFT_INVERSE = HIPFFT_BACKWARD;

extern "C" {
hipfftResult hipfftPlan1d(hipfftHandle* plan, int nx, hipfftType type, int batch);
// Row-major nx by ny matrix. Real transforms store nx by (ny / 2 + 1)
// complex bins. In-place real rows occupy 2 * (ny / 2 + 1) floats.
hipfftResult hipfftPlan2d(hipfftHandle* plan, int nx, int ny, hipfftType type);
// Row-major nx by ny by nz volume. The last axis is contiguous.
hipfftResult hipfftPlan3d(hipfftHandle* plan, int nx, int ny, int nz, hipfftType type);
hipfftResult hipfftPlanMany(hipfftHandle* plan, int rank, int* n, int* inembed, int istride,
                            int idist, int* onembed, int ostride, int odist, hipfftType type,
                            int batch);
hipfftResult hipfftSetStream(hipfftHandle plan, hipStream_t stream);
hipfftResult hipfftExecC2C(hipfftHandle plan, hipfftComplex* input, hipfftComplex* output,
                           int direction);
hipfftResult hipfftExecR2C(hipfftHandle plan, hipfftReal* input, hipfftComplex* output);
hipfftResult hipfftExecC2R(hipfftHandle plan, hipfftComplex* input, hipfftReal* output);
hipfftResult hipfftDestroy(hipfftHandle plan);
}
