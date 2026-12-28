// Cooperative matrices for dense GEMM, portable shared-memory tiles for
// other devices, and parallel reductions for narrow projections and GEMV.
#include <hip/hip_runtime.h>
#include <hip/library_types.h>
#include "gemm_shaders.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace aurora {

hipError_t fastGemm(hipDataType input, bool isHalfOut, bool ta, bool tb,
                    int m, int n, int k, float alpha,
                    const void* baseA, unsigned offA, int lda, long long strideA,
                    const void* baseB, unsigned offB, int ldb, long long strideB,
                    float beta, void* baseC, unsigned offC, int ldc, long long strideC,
                    int batchCount, hipStream_t stream, bool& handled) {
    handled = false;
    if (k <= 0 || batchCount < 1 || batchCount > 65535)
        return hipSuccess;

    using namespace gemm_spv;
    const auto caps = coopMatrixCaps();
    const uint32_t sg = caps.subgroupSize;
    const bool bf = input == HIP_R_16BF;
    const bool fp32 = input == HIP_R_32F;
    const auto feature = fp32 ? CoopMatFP32_8x8x8_F32 :
                         bf ? CoopMatBF16_16x16x16_F32 : CoopMatFP16_16x16x16_F32;
    const bool coop = (caps.mask & feature) && sg >= 16 && sg <= 64;
    const int mode = (ta ? 2 : 0) | (tb ? 1 : 0);
    auto launchTile = [&](const Shader& shader, unsigned bm, unsigned bn, dim3 block,
                          size_t shared, bool skinny = false, bool transC = false) {
        dim3 grid((m + bm - 1) / bm, (n + bn - 1) / bn, batchCount);
        if (skinny) std::swap(grid.x, grid.y);
        if (grid.x > 65535 || grid.y > 65535) return hipSuccess;
        auto stride = [batchCount](long long s) { return batchCount > 1 ? uint32_t(s) : 0u; };
        std::vector<uint32_t> scalars = {
            uint32_t(k), uint32_t(lda), uint32_t(ldb), uint32_t(ldc),
            offA, offB, offC, stride(strideA), stride(strideB), stride(strideC),
            bits(alpha), bits(beta), grid.x, grid.y,
            uint32_t(m), uint32_t(n), uint32_t(ta), uint32_t(transC),
        };
        handled = true;
        return launch(grid, block, 0, stream, shader.words, shader.bytes,
                      {baseA, baseB, baseC}, std::move(scalars), shared,
                      /*dynamic=*/false, /*subviews=*/false, /*halfMask=*/0, !fp32);
    };

    auto aligned = [batchCount](unsigned off, int ld, long long stride, unsigned width) {
        return off % width == 0 && ld % width == 0 && (batchCount == 1 || stride % width == 0);
    };
    const unsigned width = fp32 ? 4 : 8;
    const bool alignedAB = aligned(offA, lda, strideA, width) && aligned(offB, ldb, strideB, width);
    const bool alignedC = aligned(offC, ldc, strideC, isHalfOut ? 8 : 4);
    if (coop && alignedAB && alignedC) {
        // Preserve the barrier-free swizzled kernels and the vectorized
        // shared-memory kernels for complete, aligned tiles.
        if (!fp32) {
            if (m % 64 == 0 && n % 64 == 0 && k % 16 == 0 && caps.maxInvocations >= 64) {
                if (sg == 32) {
                    const auto* dir = bf ? bf_coop_dir_4x2_2sg :
                                      isHalfOut ? h_coop_dir_4x2_2sg : hf_coop_dir_4x2_2sg;
                    return launchTile(dir[mode], 64, 64, dim3(64), 0);
                }
                if (sg == 64 && !bf) {
                    const auto* dir = isHalfOut ? h_coop_dir_4x4_1sg : hf_coop_dir_4x4_1sg;
                    return launchTile(dir[mode], 64, 64, dim3(64), 0);
                }
            }
            if (!bf && m % 32 == 0 && n % 64 == 0 && k % 32 == 0 && sg * 4 <= caps.maxInvocations)
                return launchTile((isHalfOut ? h_coop_sm : hf_coop_sm)[mode],
                                  32, 64, dim3(sg * 4), 7680);
        } else {
            if (m % 64 == 0 && n % 32 == 0 && k % 8 == 0 && sg * 4 <= caps.maxInvocations)
                return launchTile(s_coop_dir_4x2_4sg[mode], 64, 32, dim3(sg * 4), 0);
            if (m % 32 == 0 && n % 32 == 0 && k % 16 == 0 && sg * 2 <= caps.maxInvocations)
                return launchTile(s_coop_sm[mode], 32, 32, dim3(sg * 2), 4864);
        }
    }

    if (k >= 64 && std::min(m, n) <= 32 && caps.maxInvocations >= 128) {
        // Normalize the short axis to M via C^T = B^T A^T. For GEMV this
        // makes the input vector A and the original matrix the weights B.
        const bool transC = n < m;
        if (transC) {
            std::swap(m, n);
            std::swap(baseA, baseB);
            std::swap(offA, offB);
            std::swap(lda, ldb);
            std::swap(strideA, strideB);
            std::swap(ta, tb);
            ta = !ta;
            tb = !tb;
        }
        const auto* variants = fp32 ? s_skinny : bf ? bf_skinny : isHalfOut ? h_skinny : hf_skinny;
        const auto& tile = variants[(m == 1 ? 0 : m <= 8 ? 2 : 4) + int(tb)];
        return launchTile(tile.shader, tile.rows, tile.cols, dim3(128),
                          128 * tile.rows * sizeof(float), true, transC);
    }

    if (coop && !fp32 && !isHalfOut && (caps.mask & CoopMat2) && caps.maxInvocations >= 64)
        return launchTile((bf ? bf_tensor : hf_tensor)[mode], 64, 32, dim3(64), 0);

    if (m < 16 || n < 16 || k < (fp32 ? 8 : 16)) return hipSuccess;
    // Sliding the last tile inward must preserve the 16-byte alignment
    // of both inputs and C. The K remainder is staged once per tile.
    if (coop && !fp32 && alignedAB && alignedC && m >= 64 && n >= 64 &&
        m % 8 == 0 && n % 8 == 0 && sg >= 32 && sg <= caps.maxInvocations) {
        const auto* edge = bf ? bf_coop_edge : isHalfOut ? h_coop_edge : hf_coop_edge;
        return launchTile(edge[mode], 64, 64, dim3(sg), 5120);
    }
    // Shared A and B have a 16-byte pad per K step. C is staged in FP32
    // so that alpha/beta and FP16 rounding happen only for valid outputs.
    if (coop && fp32 && sg * 2 <= caps.maxInvocations)
        return launchTile(s_coop_tail[mode], 32, 32, dim3(sg * 2), 8704);
    if (coop && !fp32 && sg * 4 <= caps.maxInvocations) {
        const auto* tail = bf ? bf_coop_tail : isHalfOut ? h_coop_tail : hf_coop_tail;
        return launchTile(tail[mode], 32, 64, dim3(sg * 4), 15360);
    }

    if (caps.maxInvocations < 256) return hipSuccess;
    if (fp32 && alignedAB && m % 64 == 0 && n % 64 == 0 && k % 16 == 0)
        return launchTile(s_port_sm[mode], 64, 64, dim3(16, 16), 9472);
    const auto* tail = fp32 ? s_port_tail : bf ? bf_port_tail : isHalfOut ? h_port_tail : hf_port_tail;
    return launchTile(tail[mode], 64, 64, dim3(16, 16), 8704);
}

} // namespace aurora
