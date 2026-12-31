// SPDX-License-Identifier: MIT
#pragma once

#include <aurora/ane.h>
#include <cstddef>
#include <cstdint>

namespace aurora::ane {

class AneRuntimeProgram;

hipError_t gpuLinearRows(hipblasHandle_t blas, bool transposeWeight,
                         const void* xDev, const void* gpuWeightsDev,
                         const void* gpuBiasDev, void* yDev, hipDataType dtype,
                         size_t m, size_t inCols, size_t outCols,
                         hipStream_t stream);

void invalidateCalibrationForProgram(uint64_t progId);
void clearCalibrationCache();
void getCachedSplitDecision(uint64_t progId, size_t m, hipDataType dtype,
                            AuroraAneSplitDecision& out, int& outFound);

hipError_t runSplitLinear(AneRuntimeProgram* prog, bool transposeWeight,
                          hipblasHandle_t blas,
                          const void* xDev, const void* gpuWeightsDev,
                          const void* gpuBiasDev, void* yDev,
                          hipDataType dtype, size_t m,
                          size_t inCols, size_t outCols,
                          AuroraAneSplitPolicy policy, double explicitAneShare,
                          hipStream_t stream);

} // namespace aurora::ane
