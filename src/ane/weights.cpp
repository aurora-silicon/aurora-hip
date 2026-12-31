// SPDX-License-Identifier: MIT
// Pure CPU weight conversion, quantization, transposition, HWX linear compile
// dispatch, and FP16 ANE surface pack/unpack helpers. Zero Vulkan or ANE
// runtime dependencies.
#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <limits>

namespace aurora::ane {

bool isValidDtype(hipDataType dt) {
    return dt == HIP_R_32F || dt == HIP_R_16F || dt == HIP_R_16BF;
}

bool isValidQuant(AuroraAneQuant q) {
    return q == AURORA_ANE_QUANT_FP16 ||
           q == AURORA_ANE_QUANT_INT8 ||
           q == AURORA_ANE_QUANT_INT4;
}

size_t dtypeBytes(hipDataType dt) {
    return dt == HIP_R_32F ? 4u : 2u;
}

uint16_t floatToF16Bits(float v) {
    if (!std::isnan(v)) {
        v = std::clamp(v, -65504.0f, 65504.0f);
    }
    const _Float16 h = static_cast<_Float16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16BitsToFloat(uint16_t bits) {
    _Float16 h = 0;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

uint16_t floatToBf16Bits(float v) {
    return hip_bfloat16::round_to_bfloat16(v).data;
}

float bf16BitsToFloat(uint16_t bits) {
    return static_cast<float>(hip_bfloat16(__hip_bfloat16_raw{bits}));
}

std::vector<float> convertHostToFloat(const void* src, size_t count, hipDataType dtype) {
    std::vector<float> out(count);
    if (dtype == HIP_R_32F) {
        std::memcpy(out.data(), src, count * sizeof(float));
    } else if (dtype == HIP_R_16F) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = f16BitsToFloat(p[i]);
        }
    } else {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = bf16BitsToFloat(p[i]);
        }
    }
    return out;
}

std::vector<uint16_t> convertHostToF16(const void* src, size_t count, hipDataType dtype) {
    std::vector<uint16_t> out(count);
    if (dtype == HIP_R_16F) {
        std::memcpy(out.data(), src, count * sizeof(uint16_t));
    } else if (dtype == HIP_R_32F) {
        const auto* p = static_cast<const float*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = floatToF16Bits(p[i]);
        }
    } else {
        const auto* p = static_cast<const uint16_t*>(src);
        for (size_t i = 0; i < count; ++i) {
            out[i] = floatToF16Bits(bf16BitsToFloat(p[i]));
        }
    }
    return out;
}

std::vector<float> transposeMatrixF32(const std::vector<float>& src, size_t rows, size_t cols) {
    std::vector<float> dst(rows * cols);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    return dst;
}

WeightMatrixDesc PreparedWeights::asDesc() const {
    WeightMatrixDesc d{};
    d.rows = rows;
    d.cols = cols;
    d.bias_f16 = biasF16.empty() ? nullptr : biasF16.data();
    switch (quant) {
    case AURORA_ANE_QUANT_FP16:
        d.quant = LILY_ANE_QUANT_FP16;
        d.weights_f16 = f16.data();
        break;
    case AURORA_ANE_QUANT_INT8:
        d.quant = LILY_ANE_QUANT_INT8;
        d.weights_i8 = q8.data();
        d.scales_f32 = scales.data();
        d.scale_count = scales.size();
        break;
    case AURORA_ANE_QUANT_INT4:
        d.quant = LILY_ANE_QUANT_INT4;
        d.weights_i8 = q8.data();
        d.scales_f32 = scales.data();
        d.scale_count = scales.size();
        break;
    }
    return d;
}

hipError_t prepareWeights(const void* weightsHost, const void* biasHost,
                          size_t rows, size_t cols, hipDataType weightDtype,
                          AuroraAneQuant quant, PreparedWeights& out) {
    if (!weightsHost || rows == 0 || cols == 0 || !isValidDtype(weightDtype) ||
        !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }
    if (rows > std::numeric_limits<size_t>::max() / cols) {
        return hipErrorInvalidValue;
    }
    const size_t count = rows * cols;
    out = PreparedWeights{};
    out.quant = quant;
    out.rows = rows;
    out.cols = cols;

    if (biasHost) {
        out.biasF16 = convertHostToF16(biasHost, rows, weightDtype);
    }
    if (quant == AURORA_ANE_QUANT_FP16) {
        out.f16 = convertHostToF16(weightsHost, count, weightDtype);
        return hipSuccess;
    }
    const std::vector<float> wf32 = convertHostToFloat(weightsHost, count, weightDtype);
    out.q8.resize(count);
    out.scales.resize(rows);
    if (quant == AURORA_ANE_QUANT_INT8) {
        return quantizePerChannelInt8(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
    }
    return quantizePerChannelInt4(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
}

hipError_t prepareWeightsFromF32(const std::vector<float>& wf32, size_t rows, size_t cols,
                                 AuroraAneQuant quant, PreparedWeights& out) {
    if (rows == 0 || cols == 0 || !isValidQuant(quant) ||
        rows > std::numeric_limits<size_t>::max() / cols ||
        wf32.size() != rows * cols) {
        return hipErrorInvalidValue;
    }
    out = PreparedWeights{};
    out.quant = quant;
    out.rows = rows;
    out.cols = cols;
    if (quant == AURORA_ANE_QUANT_FP16) {
        out.f16.resize(wf32.size());
        for (size_t i = 0; i < wf32.size(); ++i) {
            out.f16[i] = floatToF16Bits(wf32[i]);
        }
        return hipSuccess;
    }
    out.q8.resize(wf32.size());
    out.scales.resize(rows);
    if (quant == AURORA_ANE_QUANT_INT8) {
        return quantizePerChannelInt8(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
    }
    return quantizePerChannelInt4(wf32.data(), rows, cols, out.q8.data(), out.scales.data());
}

hipError_t compileLinearHwx(uint32_t chipFamily, size_t chunkM, const PreparedWeights& w,
                            CompiledHwx& out) {
    const uint16_t* bias = w.biasF16.empty() ? nullptr : w.biasF16.data();
    switch (w.quant) {
    case AURORA_ANE_QUANT_FP16:
        return CompiledHwx::compileLinearFp16(chipFamily, chunkM, w.cols, w.rows,
                                              w.f16.data(), bias, out);
    case AURORA_ANE_QUANT_INT8:
        return CompiledHwx::compileLinearInt8(chipFamily, chunkM, w.cols, w.rows,
                                              w.q8.data(), w.scales.data(), w.scales.size(),
                                              bias, out);
    case AURORA_ANE_QUANT_INT4:
        return CompiledHwx::compileLinearInt4(chipFamily, chunkM, w.cols, w.rows,
                                              w.q8.data(), w.scales.data(), w.scales.size(),
                                              bias, out);
    }
    return hipErrorInvalidValue;
}

void packSurfaceFromHostF16(const uint16_t* srcRowMajor, size_t m, size_t channels,
                            size_t strideBytes, uint8_t* dstSurface) {
    const size_t strideU16 = strideBytes / 2u;
    auto* dst = reinterpret_cast<uint16_t*>(dstSurface);
    for (size_t c = 0; c < channels; ++c) {
        uint16_t* dstRow = dst + c * strideU16;
        for (size_t r = 0; r < m; ++r) {
            dstRow[r] = srcRowMajor[r * channels + c];
        }
    }
}

void unpackSurfaceToHostF16(const uint8_t* srcSurface, size_t m, size_t channels,
                            size_t strideBytes, uint16_t* dstRowMajor) {
    const size_t strideU16 = strideBytes / 2u;
    const auto* src = reinterpret_cast<const uint16_t*>(srcSurface);
    for (size_t c = 0; c < channels; ++c) {
        const uint16_t* srcRow = src + c * strideU16;
        for (size_t r = 0; r < m; ++r) {
            dstRowMajor[r * channels + c] = srcRow[r];
        }
    }
}

} // namespace aurora::ane
