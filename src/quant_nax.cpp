// SPDX-License-Identifier: MIT
// Quantized NAX small-M (`skinny_cmat`), INT8-activation cooperative-matrix
// GEMM (`iGeMM16x16x16`), and portable Vulkan fallbacks.
#include <aurora/quant_nax.h>
#include "quant_nax_shaders.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace aurora::quant_nax_spv;

bool coopDisabled() {
    const char* env = std::getenv("AURORA_HIP_DISABLE_COOPMAT");
    return env && std::strcmp(env, "0") != 0;
}

int dtypeIndex(hipDataType dtype) {
    switch (dtype) {
    case HIP_R_32F:
        return 0;
    case HIP_R_16F:
        return 1;
    case HIP_R_16BF:
        return 2;
    default:
        return -1;
    }
}

size_t dtypeBytes(hipDataType dtype) {
    return dtype == HIP_R_32F ? 4u : 2u;
}

bool validSpan(const void* ptr, size_t bytes, size_t alignment) {
    if (!bytes) return true;
    if (!ptr || uintptr_t(ptr) % alignment != 0) return false;
    void* base = nullptr;
    size_t size = 0;
    if (hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)) != hipSuccess)
        return false;
    const size_t off = uintptr_t(ptr) - uintptr_t(base);
    return bytes <= size && off <= size - bytes;
}

bool fitsU32Mul(int64_t a, int64_t b) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) return true;
    return a <= int64_t(UINT32_MAX) / b;
}

bool validQuantParams(int bits, int groupSize, int64_t rows, int64_t cols) {
    if (bits != 4 && bits != 8) return false;
    if (groupSize != 32 && groupSize != 64) return false;
    if (rows < 0 || cols <= 0 || cols % groupSize != 0) return false;
    if (cols > INT32_MAX || rows > INT32_MAX) return false;
    if (!fitsU32Mul(rows, cols)) return false;
    return true;
}

bool grid1D(uint64_t items, dim3& out) {
    constexpr uint64_t kMax = 65535u;
    if (items > kMax * kMax) return false;
    const uint32_t x = uint32_t(std::min<uint64_t>(kMax, std::max<uint64_t>(1u, items)));
    const uint64_t y = (items + x - 1u) / x;
    if (y > kMax) return false;
    out = dim3(x, uint32_t(std::max<uint64_t>(1u, y)), 1u);
    return true;
}

bool hasSubgroupBasic(const aurora::CoopMatrixCaps& caps) {
    return caps.subgroupSize == 32 || caps.subgroupSize == 64;
}

} // namespace

extern "C" {

hipError_t auroraAffineQuantize(const void* src, uint32_t* packedWords, float* scales,
                                float* biases, hipDataType srcDtype, int64_t rows, int64_t cols,
                                int bits, int groupSize, hipStream_t stream) {
    const int dt = dtypeIndex(srcDtype);
    if (dt < 0 || !validQuantParams(bits, groupSize, rows, cols))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(srcDtype);
    const uint64_t cpw = uint64_t(32 / bits);
    const uint64_t nGroups = uint64_t(cols / groupSize);
    const uint64_t totalGroups = uint64_t(rows) * nGroups;
    const uint64_t totalWords = uint64_t(rows) * uint64_t(cols) / cpw;
    if (!validSpan(src, uint64_t(rows) * uint64_t(cols) * eb, eb) ||
        !validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalGroups * sizeof(float), 4) ||
        !validSpan(biases, totalGroups * sizeof(float), 4))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const Shader& sh = (bits == 4 ? affine_quant_q4 : affine_quant_q8)[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D(totalGroups, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? 1u : 0u;
    return aurora::launch(grid, dim3(64), 0, stream, sh.words, sh.bytes,
                          {src, packedWords, scales, biases},
                          {uint32_t(rows), uint32_t(cols), uint32_t(groupSize)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraAffineDequantize(const uint32_t* packedWords, const float* scales,
                                  const float* biases, void* dst, hipDataType dstDtype,
                                  int64_t rows, int64_t cols, int bits, int groupSize,
                                  hipStream_t stream) {
    const int dt = dtypeIndex(dstDtype);
    if (dt < 0 || !validQuantParams(bits, groupSize, rows, cols))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(dstDtype);
    const uint64_t cpw = uint64_t(32 / bits);
    const uint64_t totalGroups = uint64_t(rows) * uint64_t(cols / groupSize);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalWords = totalElems / cpw;
    if (!validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalGroups * sizeof(float), 4) ||
        !validSpan(biases, totalGroups * sizeof(float), 4) ||
        !validSpan(dst, totalElems * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const Shader& sh = (bits == 4 ? affine_dequant_q4 : affine_dequant_q8)[dt];
    const uint32_t halfMask = (dt != 0) ? (1u << 3) : 0u;
    const uint64_t wgs = (totalElems + 127u) / 128u;
    dim3 grid{};
    if (!grid1D(wgs, grid)) return hipErrorInvalidConfiguration;
    return aurora::launch(grid, dim3(128), 0, stream, sh.words, sh.bytes,
                          {packedWords, scales, biases, dst},
                          {uint32_t(rows), uint32_t(cols), uint32_t(groupSize)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraLinearAffineForward(const void* x, const uint32_t* wPacked, const float* wScales,
                                     const float* wBiases, const void* outBias, void* y,
                                     hipDataType dtype, int64_t m, int64_t n, int64_t k, int bits,
                                     int groupSize, hipStream_t stream) {
    const int dt = dtypeIndex(dtype);
    if (dt < 0 || m < 0 || n < 0 || !validQuantParams(bits, groupSize, n, k))
        return hipErrorInvalidValue;
    if (m == 0 || n == 0) return hipSuccess;
    if (m > INT32_MAX) return hipErrorInvalidValue;

    const size_t eb = dtypeBytes(dtype);
    const int64_t cpw = 32 / bits;
    const int64_t nGroups = k / groupSize;
    const int64_t wordsPerRow = k / cpw;
    if (!fitsU32Mul(m, k) || !fitsU32Mul(m, n) || !fitsU32Mul(n, wordsPerRow) ||
        !fitsU32Mul(n, nGroups))
        return hipErrorInvalidValue;
    if (!validSpan(x, uint64_t(m) * uint64_t(k) * eb, eb) ||
        !validSpan(wPacked, uint64_t(n) * uint64_t(wordsPerRow) * sizeof(uint32_t), 4) ||
        !validSpan(wScales, uint64_t(n) * uint64_t(nGroups) * sizeof(float), 4) ||
        !validSpan(wBiases, uint64_t(n) * uint64_t(nGroups) * sizeof(float), 4) ||
        (outBias && !validSpan(outBias, uint64_t(n) * eb, eb)) ||
        !validSpan(y, uint64_t(m) * uint64_t(n) * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const uint32_t hasBias = outBias ? 1u : 0u;
    const uint32_t halfMask = (dt != 0) ? ((1u << 0) | (1u << 4) | (1u << 5)) : 0u;
    const uint32_t nullMask = outBias ? 0u : (1u << 4);
    const std::vector<const void*> ptrs{x, wPacked, wScales, wBiases, outBias, y};
    const std::vector<uint32_t> scalars{
        uint32_t(m), uint32_t(n), uint32_t(k), uint32_t(groupSize), hasBias,
    };

    const auto caps = aurora::coopMatrixCaps();
    const bool tryNax = !coopDisabled() && dt != 0 && m >= 1 && m <= 16 &&
                        hasSubgroupBasic(caps) && caps.maxInvocations >= 128;
    const uint32_t feat = (dt == 2) ? aurora::CoopMatBF16_16x16x16_F32
                                    : aurora::CoopMatFP16_16x16x16_F32;
    if (tryNax && (caps.mask & feat)) {
        const Shader& sh = (bits == 4)
            ? (dt == 2 ? skinny_cmat_q4_bf16 : skinny_cmat_q4_f16)
            : (dt == 2 ? skinny_cmat_q8_bf16 : skinny_cmat_q8_f16);
        if (sh.shared <= props.sharedMemPerBlock) {
            const uint32_t gridX = uint32_t(std::min<int64_t>(65535, (n + 15) / 16));
            auto rc = aurora::launch(dim3(gridX, 1u, 1u), dim3(128), 0, stream,
                                     sh.words, sh.bytes, ptrs, scalars, sh.shared,
                                     /*dynamic=*/false, /*subviews=*/true, halfMask,
                                     /*needsHalf=*/true, /*subgroupOps=*/0x01u,
                                     /*minWarpSize=*/caps.subgroupSize, 0u, 0u,
                                     nullptr, nullptr, nullMask);
            if (rc != hipErrorNotSupported) return rc;
        }
    }

    const Shader& sh = (bits == 4 ? affine_linear_port_q4 : affine_linear_port_q8)[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    const uint64_t gx = (uint64_t(n) + 3u) / 4u;
    const uint64_t gy = (uint64_t(m) + 7u) / 8u;
    if (gx > 65535u || gy > 65535u) return hipErrorInvalidConfiguration;
    return aurora::launch(dim3(uint32_t(gx), uint32_t(gy), 1u), dim3(128), 0, stream,
                          sh.words, sh.bytes, ptrs, scalars, sh.shared,
                          /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0, 0u, 0u, 0u, 0u,
                          nullptr, nullptr, nullMask);
}

hipError_t auroraQuantizeInt8Symmetric(const void* src, int8_t* dstI8, float* scales,
                                       hipDataType srcDtype, int64_t rows, int64_t cols,
                                       int groupSize, hipStream_t stream) {
    const int dt = dtypeIndex(srcDtype);
    if (dt < 0 || !validQuantParams(8, groupSize, rows, cols))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(srcDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t nGroups = uint64_t(cols / groupSize);
    const uint64_t totalGroups = uint64_t(rows) * nGroups;
    if (!validSpan(src, totalElems * eb, eb) ||
        !validSpan(dstI8, totalElems, 4) ||
        !validSpan(scales, totalGroups * sizeof(float), 4))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const Shader& sh = quant_i8_sym[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D(totalGroups, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? 1u : 0u;
    return aurora::launch(grid, dim3(64), 0, stream, sh.words, sh.bytes,
                          {src, dstI8, scales},
                          {uint32_t(rows), uint32_t(cols), uint32_t(groupSize)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraLinearInt8ActForward(const void* x, const int8_t* wI8, const float* wScales,
                                      const void* outBias, void* y, hipDataType dtype, int64_t m,
                                      int64_t n, int64_t k, int groupSize, hipStream_t stream) {
    const int dt = dtypeIndex(dtype);
    if (dt < 0 || m < 0 || n < 0 || !validQuantParams(8, groupSize, n, k))
        return hipErrorInvalidValue;
    if (m == 0 || n == 0) return hipSuccess;
    if (m > INT32_MAX) return hipErrorInvalidValue;

    const size_t eb = dtypeBytes(dtype);
    const int64_t nGroups = k / groupSize;
    if (!fitsU32Mul(m, k) || !fitsU32Mul(m, n) || !fitsU32Mul(n, nGroups))
        return hipErrorInvalidValue;
    if (!validSpan(x, uint64_t(m) * uint64_t(k) * eb, eb) ||
        !validSpan(wI8, uint64_t(n) * uint64_t(k), 4) ||
        !validSpan(wScales, uint64_t(n) * uint64_t(nGroups) * sizeof(float), 4) ||
        (outBias && !validSpan(outBias, uint64_t(n) * eb, eb)) ||
        !validSpan(y, uint64_t(m) * uint64_t(n) * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const uint32_t hasBias = outBias ? 1u : 0u;
    const uint32_t halfMask = (dt != 0) ? ((1u << 0) | (1u << 3) | (1u << 4)) : 0u;
    const uint32_t nullMask = outBias ? 0u : (1u << 3);
    const std::vector<const void*> ptrs{x, wI8, wScales, outBias, y};
    const std::vector<uint32_t> scalars{
        uint32_t(m), uint32_t(n), uint32_t(k), uint32_t(groupSize), hasBias,
    };

    const auto caps = aurora::coopMatrixCaps();
    const bool tryNax = !coopDisabled() && (caps.mask & aurora::CoopMatINT8_16x16x16_I32) &&
                        hasSubgroupBasic(caps) && caps.subgroupSize * 4 <= caps.maxInvocations;
    if (tryNax) {
        const Shader& sh = linear_i8_nax[dt];
        // linear_i8_nax indexes binding 1 as int8_t[] via (w0 << 2u), so any
        // 4-byte-aligned subview offset passed by aurora::launch is handled exactly.
        const uint64_t gx = (uint64_t(n) + 63u) / 64u;
        const uint64_t gy = (uint64_t(m) + 31u) / 32u;
        if (sh.shared <= props.sharedMemPerBlock && gx <= 65535u && gy <= 65535u) {
            auto rc = aurora::launch(dim3(uint32_t(gx), uint32_t(gy), 1u),
                                     dim3(caps.subgroupSize * 4u), 0, stream,
                                     sh.words, sh.bytes, ptrs, scalars, sh.shared,
                                     /*dynamic=*/false, /*subviews=*/true, halfMask,
                                     /*needsHalf=*/dt != 0, /*subgroupOps=*/0x01u,
                                     /*minWarpSize=*/caps.subgroupSize, 0u, 0u,
                                     nullptr, nullptr, nullMask);
            if (rc != hipErrorNotSupported) return rc;
        }
    }

    const Shader& sh = linear_i8_port[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    const uint64_t gx = (uint64_t(n) + 3u) / 4u;
    const uint64_t gy = (uint64_t(m) + 7u) / 8u;
    if (gx > 65535u || gy > 65535u) return hipErrorInvalidConfiguration;
    return aurora::launch(dim3(uint32_t(gx), uint32_t(gy), 1u), dim3(128), 0, stream,
                          sh.words, sh.bytes, ptrs, scalars, sh.shared,
                          /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0, 0u, 0u, 0u, 0u,
                          nullptr, nullptr, nullMask);
}

} // extern "C"
