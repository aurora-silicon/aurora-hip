// Fast GEMM dispatch using VK_KHR_cooperative_matrix (16x16x16 FP16->FP32 and
// 8x8x8 FP32->FP32) with a portable Vulkan 1.1 shared-memory tiled SGEMM fallback.
#include <hip/hip_runtime.h>
#include "gemm_shaders.hpp"

#include <cstdint>
#include <vector>

namespace aurora {

namespace {

hipError_t launchGemm(const gemm_spv::Shader& shader, dim3 grid, dim3 block, size_t staticBytes,
                      bool needsHalf, hipStream_t stream,
                      const void* baseA, unsigned offA, int lda, long long strideA,
                      const void* baseB, unsigned offB, int ldb, long long strideB,
                      void* baseC, unsigned offC, int ldc, long long strideC,
                      int k, int batchCount, float alpha, float beta) {
    const uint32_t sa = batchCount > 1 ? static_cast<uint32_t>(strideA) : 0u;
    const uint32_t sb = batchCount > 1 ? static_cast<uint32_t>(strideB) : 0u;
    const uint32_t sc = batchCount > 1 ? static_cast<uint32_t>(strideC) : 0u;
    std::vector<uint32_t> scalars = {
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(lda),
        static_cast<uint32_t>(ldb),
        static_cast<uint32_t>(ldc),
        offA,
        offB,
        offC,
        sa,
        sb,
        sc,
        aurora::bits(alpha),
        aurora::bits(beta),
        grid.x,
        grid.y,
    };
    return aurora::launch(grid, block, 0, stream, shader.words, shader.bytes,
                          {baseA, baseB, baseC}, std::move(scalars), staticBytes,
                          /*dynamic=*/false, /*subviews=*/false, /*halfMask=*/0, needsHalf);
}

} // namespace

hipError_t fastGemm(bool isHalfIn, bool isHalfOut, bool ta, bool tb,
                    int m, int n, int k, float alpha,
                    const void* baseA, unsigned offA, int lda, long long strideA,
                    const void* baseB, unsigned offB, int ldb, long long strideB,
                    float beta, void* baseC, unsigned offC, int ldc, long long strideC,
                    int batchCount, hipStream_t stream, bool& handled) {
    handled = false;
    if (k <= 0 || batchCount < 1 || batchCount > 65535)
        return hipSuccess;

    const auto caps = aurora::coopMatrixCaps();
    const uint32_t sg = caps.subgroupSize;
    const int mode = (ta ? 2 : 0) | (tb ? 1 : 0);

    // FP16 inputs (FP16 or FP32 output) via 16x16x16 cooperative matrix.
    if (isHalfIn) {
        if (!(caps.mask & aurora::CoopMatFP16_16x16x16_F32) || sg < 16 || sg > 64)
            return hipSuccess;

        const bool alignedA8 = (offA % 8 == 0) && (lda % 8 == 0) && (batchCount == 1 || strideA % 8 == 0);
        const bool alignedB8 = (offB % 8 == 0) && (ldb % 8 == 0) && (batchCount == 1 || strideB % 8 == 0);
        const uint32_t cAlign = isHalfOut ? 8u : 4u;
        const bool alignedC = (offC % cAlign == 0) && (ldc % cAlign == 0) &&
                              (batchCount == 1 || strideC % cAlign == 0);
        if (!alignedA8 || !alignedB8 || !alignedC)
            return hipSuccess;

        // Direct swizzled + register-prefetched 64x64 path (no shared memory or barriers).
        // Wins across all sizes 1024^3..4096^3 on both Apple M5 (Wave32) and RDNA3.5 (Wave64).
        if (m % 64 == 0 && n % 64 == 0 && k % 16 == 0 &&
            m / 64 <= 65535 && n / 64 <= 65535) {
            if (sg == 32 && 64 <= caps.maxInvocations) {
                static const gemm_spv::Shader hDir32[4] = {
                    gemm_spv::h_coop_dir_4x2_2sg_nn, gemm_spv::h_coop_dir_4x2_2sg_nt,
                    gemm_spv::h_coop_dir_4x2_2sg_tn, gemm_spv::h_coop_dir_4x2_2sg_tt,
                };
                static const gemm_spv::Shader hfDir32[4] = {
                    gemm_spv::hf_coop_dir_4x2_2sg_nn, gemm_spv::hf_coop_dir_4x2_2sg_nt,
                    gemm_spv::hf_coop_dir_4x2_2sg_tn, gemm_spv::hf_coop_dir_4x2_2sg_tt,
                };
                handled = true;
                return launchGemm(isHalfOut ? hDir32[mode] : hfDir32[mode],
                                  dim3(m / 64, n / 64, batchCount), dim3(64, 1, 1), 0, true,
                                  stream, baseA, offA, lda, strideA, baseB, offB, ldb, strideB,
                                  baseC, offC, ldc, strideC, k, batchCount, alpha, beta);
            }
            if (sg == 64 && 64 <= caps.maxInvocations) {
                static const gemm_spv::Shader hDir64[4] = {
                    gemm_spv::h_coop_dir_4x4_1sg_nn, gemm_spv::h_coop_dir_4x4_1sg_nt,
                    gemm_spv::h_coop_dir_4x4_1sg_tn, gemm_spv::h_coop_dir_4x4_1sg_tt,
                };
                static const gemm_spv::Shader hfDir64[4] = {
                    gemm_spv::hf_coop_dir_4x4_1sg_nn, gemm_spv::hf_coop_dir_4x4_1sg_nt,
                    gemm_spv::hf_coop_dir_4x4_1sg_tn, gemm_spv::hf_coop_dir_4x4_1sg_tt,
                };
                handled = true;
                return launchGemm(isHalfOut ? hDir64[mode] : hfDir64[mode],
                                  dim3(m / 64, n / 64, batchCount), dim3(64, 1, 1), 0, true,
                                  stream, baseA, offA, lda, strideA, baseB, offB, ldb, strideB,
                                  baseC, offC, ldc, strideC, k, batchCount, alpha, beta);
            }
        }

        // Shared-memory tiled 32x64 fallback when M is a multiple of 32 but not 64.
        if (m % 32 == 0 && n % 64 == 0 && k % 32 == 0 &&
            m / 32 <= 65535 && n / 64 <= 65535 && sg * 4 <= caps.maxInvocations) {
            static const gemm_spv::Shader hSm[4] = {
                gemm_spv::h_coop_sm_nn, gemm_spv::h_coop_sm_nt,
                gemm_spv::h_coop_sm_tn, gemm_spv::h_coop_sm_tt,
            };
            static const gemm_spv::Shader hfSm[4] = {
                gemm_spv::hf_coop_sm_nn, gemm_spv::hf_coop_sm_nt,
                gemm_spv::hf_coop_sm_tn, gemm_spv::hf_coop_sm_tt,
            };
            handled = true;
            return launchGemm(isHalfOut ? hSm[mode] : hfSm[mode],
                              dim3(m / 32, n / 64, batchCount), dim3(sg * 4, 1, 1), 7680, true,
                              stream, baseA, offA, lda, strideA, baseB, offB, ldb, strideB,
                              baseC, offC, ldc, strideC, k, batchCount, alpha, beta);
        }
        return hipSuccess;
    }

    // FP32 inputs & FP32 output.
    if (isHalfOut)
        return hipSuccess;

    const bool alignedA4 = (offA % 4 == 0) && (lda % 4 == 0) && (batchCount == 1 || strideA % 4 == 0);
    const bool alignedB4 = (offB % 4 == 0) && (ldb % 4 == 0) && (batchCount == 1 || strideB % 4 == 0);
    const bool alignedC4 = (offC % 4 == 0) && (ldc % 4 == 0) && (batchCount == 1 || strideC % 4 == 0);
    if (!alignedA4 || !alignedB4)
        return hipSuccess;

    // Tier 1: FP32 8x8x8 cooperative matrix (Apple M5 Neural Accelerators).
    if ((caps.mask & aurora::CoopMatFP32_8x8x8_F32) && alignedC4 && sg >= 16 && sg <= 64) {
        if (m % 64 == 0 && n % 32 == 0 && k % 8 == 0 &&
            m / 64 <= 65535 && n / 32 <= 65535 && sg * 4 <= caps.maxInvocations) {
            static const gemm_spv::Shader sDir[4] = {
                gemm_spv::s_coop_dir_4x2_4sg_nn, gemm_spv::s_coop_dir_4x2_4sg_nt,
                gemm_spv::s_coop_dir_4x2_4sg_tn, gemm_spv::s_coop_dir_4x2_4sg_tt,
            };
            handled = true;
            return launchGemm(sDir[mode], dim3(m / 64, n / 32, batchCount), dim3(sg * 4, 1, 1), 0,
                              false, stream, baseA, offA, lda, strideA, baseB, offB, ldb, strideB,
                              baseC, offC, ldc, strideC, k, batchCount, alpha, beta);
        }
        if (m % 32 == 0 && n % 32 == 0 && k % 16 == 0 &&
            m / 32 <= 65535 && n / 32 <= 65535 && sg * 2 <= caps.maxInvocations) {
            static const gemm_spv::Shader sCoop[4] = {
                gemm_spv::s_coop_sm_nn, gemm_spv::s_coop_sm_nt,
                gemm_spv::s_coop_sm_tn, gemm_spv::s_coop_sm_tt,
            };
            handled = true;
            return launchGemm(sCoop[mode], dim3(m / 32, n / 32, batchCount), dim3(sg * 2, 1, 1), 4864,
                              false, stream, baseA, offA, lda, strideA, baseB, offB, ldb, strideB,
                              baseC, offC, ldc, strideC, k, batchCount, alpha, beta);
        }
    }

    // Tier 2: Portable Vulkan 1.1 shared-memory 64x64 SGEMM (Radeon 8060S, M1, M4).
    if (m % 64 == 0 && n % 64 == 0 && k % 16 == 0 &&
        m / 64 <= 65535 && n / 64 <= 65535 && 256 <= caps.maxInvocations) {
        static const gemm_spv::Shader sPort[4] = {
            gemm_spv::s_port_sm_nn, gemm_spv::s_port_sm_nt,
            gemm_spv::s_port_sm_tn, gemm_spv::s_port_sm_tt,
        };
        handled = true;
        return launchGemm(sPort[mode], dim3(m / 64, n / 64, batchCount), dim3(16, 16, 1), 9472,
                          false, stream, baseA, offA, lda, strideA, baseB, offB, ldb, strideB,
                          baseC, offC, ldc, strideC, k, batchCount, alpha, beta);
    }

    return hipSuccess;
}

} // namespace aurora
