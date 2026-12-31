// SPDX-License-Identifier: MIT
#pragma once

#include "backend_lily.hpp"

#include <aurora/ane.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace aurora::ane {

bool isValidDtype(hipDataType dt);
bool isValidQuant(AuroraAneQuant q);
size_t dtypeBytes(hipDataType dt);

uint16_t floatToF16Bits(float v);
float f16BitsToFloat(uint16_t bits);
uint16_t floatToBf16Bits(float v);
float bf16BitsToFloat(uint16_t bits);

std::vector<float> convertHostToFloat(const void* src, size_t count, hipDataType dtype);
std::vector<uint16_t> convertHostToF16(const void* src, size_t count, hipDataType dtype);
std::vector<float> transposeMatrixF32(const std::vector<float>& src, size_t rows, size_t cols);

// Holds converted/quantized host weight storage for the duration of HWX compile.
struct PreparedWeights {
    AuroraAneQuant quant = AURORA_ANE_QUANT_FP16;
    size_t rows = 0;
    size_t cols = 0;
    std::vector<uint16_t> f16;
    std::vector<int8_t> q8;
    std::vector<float> scales;
    std::vector<uint16_t> biasF16;

    WeightMatrixDesc asDesc() const;
};

hipError_t prepareWeights(const void* weightsHost, const void* biasHost,
                          size_t rows, size_t cols, hipDataType weightDtype,
                          AuroraAneQuant quant, PreparedWeights& out);

hipError_t prepareWeightsFromF32(const std::vector<float>& wf32, size_t rows, size_t cols,
                                 AuroraAneQuant quant, PreparedWeights& out);

hipError_t compileLinearHwx(uint32_t chipFamily, size_t chunkM, const PreparedWeights& w,
                            CompiledHwx& out);

void packSurfaceFromHostF16(const uint16_t* srcRowMajor, size_t m, size_t channels,
                            size_t strideBytes, uint8_t* dstSurface);

void unpackSurfaceToHostF16(const uint8_t* srcSurface, size_t m, size_t channels,
                            size_t strideBytes, uint16_t* dstRowMajor);

} // namespace aurora::ane
