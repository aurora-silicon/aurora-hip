// SPDX-License-Identifier: MIT
// NVFP4 block-16 (E2M1 + unsigned E4M3FN) quantization, dequantization,
// 256-point orthonormal Walsh-Hadamard hardened transforms, and linear GEMM.
#include <aurora/nvfp4.h>
#include "nvfp4_shaders.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace aurora::nvfp4_spv;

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

// Reserve headroom for Vulkan minStorageBufferOffsetAlignment subview prefixes
// added in 32-bit element indices inside the shaders.
constexpr uint64_t kMaxNvfp4Elems = uint64_t(UINT32_MAX) - 65536u;

bool fitsU32Mul(int64_t a, int64_t b) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) return true;
    return a <= int64_t(UINT32_MAX) / b;
}

bool fitsCapMul(int64_t a, int64_t b, uint64_t cap = kMaxNvfp4Elems) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) return true;
    return uint64_t(a) <= cap / uint64_t(b);
}

bool validNvfp4Params(int64_t rows, int64_t cols, int64_t align) {
    if (rows < 0 || cols <= 0 || cols % align != 0) return false;
    if (rows > INT32_MAX || cols > INT32_MAX) return false;
    return fitsCapMul(rows, cols);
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

hipError_t auroraNvfp4Quantize(const void* src, uint32_t* packedWords, uint8_t* scales,
                               hipDataType srcDtype, int64_t rows, int64_t cols,
                               hipStream_t stream) {
    const int dt = dtypeIndex(srcDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 16))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(srcDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    if (!validSpan(src, totalElems * eb, eb) ||
        !validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const Shader& sh = nvfp4_quant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D((totalBlocks + 3u) / 4u, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? 1u : 0u;
    return aurora::launch(grid, dim3(64), 0, stream, sh.words, sh.bytes,
                          {src, packedWords, scales},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraNvfp4Dequantize(const uint32_t* packedWords, const uint8_t* scales, void* dst,
                                 hipDataType dstDtype, int64_t rows, int64_t cols,
                                 hipStream_t stream) {
    const int dt = dtypeIndex(dstDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 16))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(dstDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    if (!validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4) ||
        !validSpan(dst, totalElems * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const Shader& sh = nvfp4_dequant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D((totalElems + 127u) / 128u, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? (1u << 2) : 0u;
    return aurora::launch(grid, dim3(128), 0, stream, sh.words, sh.bytes,
                          {packedWords, scales, dst},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraNvfp4WhtQuantize(const void* src, uint32_t* packedWords, uint8_t* scales,
                                  hipDataType srcDtype, int64_t rows, int64_t cols,
                                  hipStream_t stream) {
    const int dt = dtypeIndex(srcDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 256))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(srcDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    const uint64_t totalSegs = totalElems / 256u;
    if (!validSpan(src, totalElems * eb, eb) ||
        !validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;
    if (props.maxThreadsPerBlock < 256) return hipErrorNotSupported;

    const Shader& sh = nvfp4_wht_quant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D(totalSegs, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? 1u : 0u;
    return aurora::launch(grid, dim3(256), 0, stream, sh.words, sh.bytes,
                          {src, packedWords, scales},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraNvfp4WhtDequantize(const uint32_t* packedWords, const uint8_t* scales, void* dst,
                                    hipDataType dstDtype, int64_t rows, int64_t cols,
                                    hipStream_t stream) {
    const int dt = dtypeIndex(dstDtype);
    if (dt < 0 || !validNvfp4Params(rows, cols, 256))
        return hipErrorInvalidValue;
    if (rows == 0) return hipSuccess;

    const size_t eb = dtypeBytes(dstDtype);
    const uint64_t totalElems = uint64_t(rows) * uint64_t(cols);
    const uint64_t totalBlocks = totalElems / 16u;
    const uint64_t totalWords = totalElems / 8u;
    const uint64_t totalSegs = totalElems / 256u;
    if (!validSpan(packedWords, totalWords * sizeof(uint32_t), 4) ||
        !validSpan(scales, totalBlocks, 4) ||
        !validSpan(dst, totalElems * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;
    if (props.maxThreadsPerBlock < 256) return hipErrorNotSupported;

    const Shader& sh = nvfp4_wht_dequant[dt];
    if (sh.shared > props.sharedMemPerBlock) return hipErrorInvalidConfiguration;
    dim3 grid{};
    if (!grid1D(totalSegs, grid)) return hipErrorInvalidConfiguration;
    const uint32_t halfMask = (dt != 0) ? (1u << 2) : 0u;
    return aurora::launch(grid, dim3(256), 0, stream, sh.words, sh.bytes,
                          {packedWords, scales, dst},
                          {uint32_t(rows), uint32_t(cols)},
                          sh.shared, /*dynamic=*/false, /*subviews=*/true, halfMask,
                          /*needsHalf=*/dt != 0);
}

hipError_t auroraLinearNvfp4Forward(const void* x, const uint32_t* wPacked, const uint8_t* wScales,
                                    const void* outBias, void* y, hipDataType dtype, int64_t m,
                                    int64_t n, int64_t k, hipStream_t stream) {
    const int dt = dtypeIndex(dtype);
    if (dt < 0 || m < 0 || n < 0 || k <= 0 || k % 16 != 0)
        return hipErrorInvalidValue;
    if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX)
        return hipErrorInvalidValue;
    if (m == 0 || n == 0) return hipSuccess;

    const int64_t nBlocks = k / 16;
    const int64_t wordsPerRow = k / 8;
    if (!fitsCapMul(m, k) || !fitsCapMul(m, n) || !fitsCapMul(n, k) ||
        !fitsU32Mul(n, wordsPerRow) || !fitsU32Mul(n, nBlocks))
        return hipErrorInvalidValue;

    const size_t eb = dtypeBytes(dtype);
    if (!validSpan(x, uint64_t(m) * uint64_t(k) * eb, eb) ||
        !validSpan(wPacked, uint64_t(n) * uint64_t(wordsPerRow) * sizeof(uint32_t), 4) ||
        !validSpan(wScales, uint64_t(n) * uint64_t(nBlocks), 4) ||
        (outBias && !validSpan(outBias, uint64_t(n) * eb, eb)) ||
        !validSpan(y, uint64_t(m) * uint64_t(n) * eb, eb))
        return hipErrorInvalidDevicePointer;

    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    if (dt != 0 && !props.hasHalf) return hipErrorNotSupported;

    const uint32_t hasBias = outBias ? 1u : 0u;
    const uint32_t halfMask = (dt != 0) ? ((1u << 0) | (1u << 3) | (1u << 4)) : 0u;
    const uint32_t nullMask = outBias ? 0u : (1u << 3);
    const std::vector<const void*> ptrs{x, wPacked, wScales, outBias, y};
    const std::vector<uint32_t> scalars{
        uint32_t(m), uint32_t(n), uint32_t(k), hasBias,
    };

    const auto caps = aurora::coopMatrixCaps();
    const uint32_t feat = (dt == 2) ? aurora::CoopMatBF16_16x16x16_F32
                                    : aurora::CoopMatFP16_16x16x16_F32;
    // Live M5 Max measurements show linear_nvfp4_port (512 B SMEM, 4 warps x 8 rows)
    // beats the 16x16x16 cooperative-matrix tile by 1.7x-2.1x for decode-sized M <= 16,
    // while NAX pulls cleanly ahead for M > 16 (4.70 TFLOPS vs 3.21 TFLOPS at M=64).
    // Still use NAX when N exceeds the portable 4-col grid limit (e.g. 256K-vocab heads).
    const bool portGridOverflow = (uint64_t(n) + 3u) / 4u > 65535u;
    const bool tryNax = !coopDisabled() && dt != 0 && (m > 16 || portGridOverflow) &&
                        hasSubgroupBasic(caps) && caps.maxInvocations >= 128 &&
                        (caps.mask & feat);
    if (tryNax) {
        const Shader& sh = (dt == 2) ? linear_nvfp4_nax_bf16 : linear_nvfp4_nax_f16;
        const uint64_t gx = (uint64_t(n) + 15u) / 16u;
        const uint64_t gy = (uint64_t(m) + 15u) / 16u;
        if (sh.shared <= props.sharedMemPerBlock && gx <= 65535u && gy <= 65535u) {
            auto rc = aurora::launch(dim3(uint32_t(gx), uint32_t(gy), 1u), dim3(128), 0, stream,
                                     sh.words, sh.bytes, ptrs, scalars, sh.shared,
                                     /*dynamic=*/false, /*subviews=*/true, halfMask,
                                     /*needsHalf=*/true, /*subgroupOps=*/0x01u,
                                     /*minWarpSize=*/caps.subgroupSize, 0u, 0u,
                                     nullptr, nullptr, nullMask);
            if (rc != hipErrorNotSupported) return rc;
        }
    }

    const Shader& sh = linear_nvfp4_port[dt];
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
