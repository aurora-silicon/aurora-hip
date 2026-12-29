// Cooperative matrices for dense GEMM, portable shared-memory tiles for
// other devices, and parallel reductions for narrow projections and GEMV.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include "gemm_shaders.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aurora {

hipError_t syrkTiles(bool trans, bool upper, unsigned count, unsigned k, float alpha,
                     const float* a, unsigned offA, unsigned lda,
                     float beta, float* c, unsigned offC, unsigned ldc, hipStream_t stream) {
    const auto& shader = trans ? gemm_spv::s_syrk_1 : gemm_spv::s_syrk_0;
    dim3 grid(count + (count % 2 == 0), (count + 1) / 2);
    return launch(grid, dim3(16, 16), 0, stream, shader.words, shader.bytes,
                  {a, a, c}, {k, lda, lda, ldc, offA, offA, offC, 0, 0, 0,
                              bits(alpha), bits(beta), count, count, upper}, 9472);
}

// The public GEMM API snapshots device coefficients on the host. Blocked
// BLAS operations must instead observe their values on every graph replay.
hipError_t blockUpdate(bool ta, bool tb, unsigned m, unsigned n, unsigned k,
                       const float* a, unsigned offA, unsigned lda,
                       const float* b, unsigned offB, unsigned ldb,
                       float* c, unsigned offC, unsigned ldc,
                       const float* alpha, unsigned offAlpha, const float* beta, unsigned offBeta,
                       bool solve, bool scaleC, hipStream_t stream) {
    const auto& shader = gemm_spv::s_block[2 * ta + tb];
    dim3 grid((m + 63) / 64, (n + 31) / 32);
    return launch(grid, dim3(16, 8), 0, stream, shader.words, shader.bytes,
                  {a, b, c, alpha, beta},
                  {k, lda, ldb, ldc, offA, offB, offC, 0, 0, 0, 0, 0, grid.x, grid.y, m, n,
                   offAlpha, offBeta, solve, scaleC}, 6656, false, false, 0, false);
}

hipError_t fastGemm(hipDataType input, bool isHalfOut, bool ta, bool tb,
                    int m, int n, int k, uint32_t alpha,
                    const void* baseA, unsigned offA, int lda, long long strideA,
                    const void* baseB, unsigned offB, int ldb, long long strideB,
                    uint32_t beta, void* baseC, unsigned offC, int ldc, long long strideC,
                    int batchCount, hipStream_t stream, bool& handled,
                    auroraGemmEpilogue_t epilogue, const float* bias, unsigned offBias) {
    handled = false;
    const bool integer = input == HIP_R_8I;
    const bool fused = epilogue != AURORA_EPILOGUE_NONE;
    if ((!k && !integer && !fused) || batchCount < 1 || batchCount > 65535)
        return hipSuccess;

    using namespace gemm_spv;
    const auto caps = coopMatrixCaps();
    const uint32_t sg = caps.subgroupSize;
    const bool bf = input == HIP_R_16BF;
    const bool bfb = bf && isHalfOut;
    const bool fp32 = input == HIP_R_32F;
    const auto feature = integer ? CoopMatINT8_16x16x16_I32 :
                         fp32 ? CoopMatFP32_8x8x8_F32 :
                         bf ? CoopMatBF16_16x16x16_F32 : CoopMatFP16_16x16x16_F32;
    const bool coop = (caps.mask & feature) && sg >= 16 && sg <= 64;
    const int mode = (ta ? 2 : 0) | (tb ? 1 : 0);
    // Packed loads cannot read across the end of a Vulkan descriptor.
    // Only the portable integer path needs the final partial words.
    uint32_t endA = UINT32_MAX, endB = UINT32_MAX, lastA = 0, lastB = 0;
    auto launchTile = [&](const Shader& shader, unsigned bm, unsigned bn, dim3 block,
                          size_t shared, bool skinny = false, bool transC = false) {
        dim3 grid((m + bm - 1) / bm, (n + bn - 1) / bn, batchCount);
        if (skinny) {
            std::swap(grid.x, grid.y);
            grid.x = std::min(grid.x, 65535u);
        }
        if (grid.x > 65535 || grid.y > 65535) return hipSuccess;
        auto stride = [batchCount](long long s) { return batchCount > 1 ? uint32_t(s) : 0u; };
        std::vector<uint32_t> scalars = {
            uint32_t(k), uint32_t(lda), uint32_t(ldb), uint32_t(ldc),
            offA, offB, offC, stride(strideA), stride(strideB), stride(strideC),
            alpha, beta, grid.x, grid.y,
            uint32_t(m), uint32_t(n), uint32_t(ta), uint32_t(transC),
        };
        std::vector<const void*> buffers{baseA, baseB, baseC};
        if (fused) {
            buffers.push_back(bias ? static_cast<const void*>(bias) : baseC);
            scalars[16] = epilogue;
            scalars[17] = offBias;
        } else if (integer) {
            scalars[16] = endA;
            scalars[17] = lastA;
            scalars.push_back(endB);
            scalars.push_back(lastB);
        }
        handled = true;
        return launch(grid, block, 0, stream, shader.words, shader.bytes,
                      buffers, std::move(scalars), shared,
                      /*dynamic=*/false, /*subviews=*/false, /*halfMask=*/0, !fp32 && !integer);
    };

    auto aligned = [batchCount](unsigned off, int ld, long long stride, unsigned width) {
        return off % width == 0 && ld % width == 0 && (batchCount == 1 || stride % width == 0);
    };
    const unsigned width = integer ? 16 : fp32 ? 4 : 8;
    const bool alignedAB = aligned(offA, lda, strideA, width) && aligned(offB, ldb, strideB, width);
    const bool alignedC = aligned(offC, ldc, strideC, isHalfOut ? 8 : 4);
    if (integer) {
        if (coop && alignedAB && alignedC && m % 64 == 0 && n % 64 == 0 &&
            k % 16 == 0 && sg * 2 <= caps.maxInvocations) {
            // On the 8060S one wave per tile wins for larger NN products,
            // except at 2 KiB pitches where two waves improve throughput.
            if (sg == 64 && !ta && !tb && std::min(m, n) >= 768 && lda % 2048 && ldb % 2048)
                return launchTile(i8_coop_wave64, 64, 64, dim3(sg), 0);
            return launchTile(i8_coop_dir[mode], 64, 64, dim3(sg * 2), 0);
        }
        if (coop && sg * 4 <= caps.maxInvocations)
            return launchTile(i8_coop_tail[mode], 32, 64, dim3(sg * 4), 12288);

        auto partial = [&](const void* base, unsigned off, int rows, int cols, int ld,
                           long long stride, uint32_t& end, uint32_t& last) {
            if (!k) return hipSuccess;
            uint64_t used = off + uint64_t(cols - 1) * ld + rows;
            if (batchCount > 1) used += uint64_t(batchCount - 1) * stride;
            if (used % 4 == 0) return hipSuccess;
            size_t bytes;
            if (auto err = hipMemGetAddressRange(nullptr, &bytes, const_cast<void*>(base)))
                return err;
            if (used <= (bytes & ~size_t(3))) return hipSuccess;
            // A pageable host copy completes before returning. Do not
            // capture a snapshot of data that may change on replay.
            hipStreamCaptureStatus capture;
            if (auto err = hipStreamIsCapturing(stream, &capture)) return err;
            if (capture != hipStreamCaptureStatusNone) return hipErrorNotSupported;
            end = uint32_t(used & ~uint64_t(3));
            return hipMemcpyAsync(&last, static_cast<const uint8_t*>(base) + end,
                                  used - end, hipMemcpyDeviceToHost, stream);
        };
        if (auto err = partial(baseA, offA, ta ? k : m, ta ? m : k, lda, strideA, endA, lastA))
            return err;
        if (auto err = partial(baseB, offB, tb ? n : k, tb ? k : n, ldb, strideB, endB, lastB))
            return err;
        return launchTile(i8_port_tail[mode], 64, 32, dim3(16, 8), 6656);
    }

    if (fused) {
        // Direct kernels broadcast a column of bias with a zero stride.
        // The matrix load needs the same 16-byte alignment as C.
        if (k && coop && alignedAB && alignedC && offBias % 4 == 0 && m % 64 == 0) {
            if (fp32 && n % 32 == 0 && k % 8 == 0 && sg * 4 <= caps.maxInvocations)
                return launchTile(s_fused_dir[mode], 64, 32, dim3(sg * 4), 0);
            if (!fp32 && !bfb && n % 64 == 0 && k % 16 == 0 && caps.maxInvocations >= 64) {
                if (sg == 32) {
                    const auto* tile = bf ? bf_fused_dir : isHalfOut ? h_fused_dir : hf_fused_dir;
                    return launchTile(tile[mode], 64, 64, dim3(64), 0);
                }
                if (sg == 64) {
                    const auto* tile = bf ? bf_fused_wave64 :
                                       isHalfOut ? h_fused_wave64 : hf_fused_wave64;
                    return launchTile(tile[mode], 64, 64, dim3(64), 0);
                }
            }
        }
        // Guarded cooperative kernels stage FP32 fragments in shared memory
        // to recover row indices, then activate before the only global store.
        if (coop && fp32 && sg * 2 <= caps.maxInvocations)
            return launchTile(s_fused_coop[mode], 32, 32, dim3(sg * 2), 8704);
        if (coop && !fp32 && sg * 4 <= caps.maxInvocations) {
            const auto* tile = bfb ? bfb_fused_coop : bf ? bf_fused_coop :
                               isHalfOut ? h_fused_coop : hf_fused_coop;
            return launchTile(tile[mode], 32, 64, dim3(sg * 4), 15360);
        }
        if (fp32 && alignedAB && m % 64 == 0 && n % 64 == 0 && k % 16 == 0 &&
            caps.maxInvocations >= 256)
            return launchTile(s_fused_sm[mode], 64, 64, dim3(16, 16), 9472);
        const auto* tile = fp32 ? s_fused_port : bfb ? bfb_fused_port : bf ? bf_fused_port :
                           isHalfOut ? h_fused_port : hf_fused_port;
        return launchTile(tile[mode], 64, 32, dim3(16, 8), 6656);
    }

    const bool hasCm2 = (caps.mask & CoopMat2) != 0;
    if (coop && alignedAB && alignedC) {
        // Preserve the barrier-free swizzled kernels for complete, aligned tiles.
        // Skip shared-memory coop_sm on CoopMat2 devices where tensor views stay barrier-free.
        if (!fp32 && !bfb) {
            if (m % 64 == 0 && n % 64 == 0 && k % 16 == 0 && caps.maxInvocations >= 64) {
                if (sg == 32) {
                    const auto* dir = bf ? bf_coop_dir_4x2_2sg :
                                      isHalfOut ? h_coop_dir_4x2_2sg : hf_coop_dir_4x2_2sg;
                    return launchTile(dir[mode], 64, 64, dim3(64), 0);
                }
                if (sg == 64) {
                    const auto* dir = bf ? bf_coop_dir_4x4_1sg :
                                      isHalfOut ? h_coop_dir_4x4_1sg : hf_coop_dir_4x4_1sg;
                    return launchTile(dir[mode], 64, 64, dim3(64), 0);
                }
            }
            if ((!hasCm2 || sg == 64) && k % 16 == 0 && sg <= caps.maxInvocations) {
                if (m % 64 == 0 && n % 32 == 0) {
                    const auto* dir = bf ? bf_coop_dir_4x2_1sg :
                                      isHalfOut ? h_coop_dir_4x2_1sg : hf_coop_dir_4x2_1sg;
                    return launchTile(dir[mode], 64, 32, dim3(sg), 0);
                }
                if (m % 64 == 0 && n % 16 == 0) {
                    const auto* dir = bf ? bf_coop_dir_4x1_1sg :
                                      isHalfOut ? h_coop_dir_4x1_1sg : hf_coop_dir_4x1_1sg;
                    return launchTile(dir[mode], 64, 16, dim3(sg), 0);
                }
                if (m % 32 == 0 && n % 64 == 0) {
                    const auto* dir = bf ? bf_coop_dir_2x4_1sg :
                                      isHalfOut ? h_coop_dir_2x4_1sg : hf_coop_dir_2x4_1sg;
                    return launchTile(dir[mode], 32, 64, dim3(sg), 0);
                }
            }
            if (!hasCm2 && !bf && m % 32 == 0 && n % 64 == 0 && k % 32 == 0 &&
                sg * 4 <= caps.maxInvocations)
                return launchTile((isHalfOut ? h_coop_sm : hf_coop_sm)[mode],
                                  32, 64, dim3(sg * 4), 7680);
        } else if (fp32) {
            if (m % 64 == 0 && n % 32 == 0 && k % 8 == 0 && sg * 4 <= caps.maxInvocations)
                return launchTile(s_coop_dir_4x2_4sg[mode], 64, 32, dim3(sg * 4), 0);
            if (!hasCm2 && m % 32 == 0 && n % 32 == 0 && k % 16 == 0 &&
                sg * 2 <= caps.maxInvocations)
                return launchTile(s_coop_sm[mode], 32, 32, dim3(sg * 2), 4864);
        }
    }

    // Route narrow memory-bound GEMV / tiny-batch shapes to the split-K reduction,
    // while sending n >= 16 (or n >= 9 on CoopMat2) to hardware matrix cores.
    const int skinnyMax = (coop && !fp32) ? (hasCm2 ? 8 : 15) : 32;
    if (k >= 64 && std::min(m, n) <= skinnyMax && caps.maxInvocations >= 128) {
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
        const auto* variants = fp32 ? s_skinny : bfb ? bfb_skinny : bf ? bf_skinny :
                               isHalfOut ? h_skinny : hf_skinny;
        const auto& tile = variants[(m == 1 ? 0 : m <= 8 ? 2 : 4) + int(tb)];
        return launchTile(tile.shader, tile.rows, tile.cols, dim3(128),
                          128 * tile.rows * sizeof(float), true, transC);
    }

    if (coop && hasCm2) {
        if (fp32 && caps.maxInvocations >= 128)
            return launchTile(s_tensor[mode], 64, 32, dim3(128), 0);
        if (!fp32 && caps.maxInvocations >= 64) {
            const size_t cm2Shared = bfb ? 2048 : 0;
            const char* tile = std::getenv("AURORA_HIP_CM2_TILE");
            const bool force32 = tile && std::strcmp(tile, "32") == 0;
            const bool force64 = tile && std::strcmp(tile, "64") == 0;
            if (force64 || (!force32 && m >= 48 && n >= 48)) {
                const auto* wide = bfb ? bfb_tensor64 : bf ? bf_tensor64 :
                                   isHalfOut ? h_tensor64 : hf_tensor64;
                return launchTile(wide[mode], 64, 64, dim3(64), cm2Shared);
            }
            if (!force32 && m < 48 && n >= 48) {
                const auto* tall = bfb ? bfb_tensor_32x64 : bf ? bf_tensor_32x64 :
                                   isHalfOut ? h_tensor_32x64 : hf_tensor_32x64;
                return launchTile(tall[mode], 32, 64, dim3(64), cm2Shared);
            }
            const auto* tensor = bfb ? bfb_tensor : bf ? bf_tensor :
                                 isHalfOut ? h_tensor : hf_tensor;
            return launchTile(tensor[mode], 64, 32, dim3(64), cm2Shared);
        }
    }

    if (m < 16 || n < 16 || k < (fp32 ? 8 : 16)) return hipSuccess;
    // Hybrid cooperative tail: aligned interior tiles load and store directly
    // without barriers or shared-memory staging; only boundary/unaligned tiles stage.
    if (coop && fp32 && sg * 2 <= caps.maxInvocations)
        return launchTile(s_coop_tail[mode], 32, 32, dim3(sg * 2), 8704);
    if (coop && !fp32 && sg * 2 <= caps.maxInvocations) {
        if (n <= 32) {
            const auto* tail = bfb ? bfb_coop_tail_64x32 : bf ? bf_coop_tail_64x32 :
                               isHalfOut ? h_coop_tail_64x32 : hf_coop_tail_64x32;
            return launchTile(tail[mode], 64, 32, dim3(sg * 2), 11776);
        }
        const auto* tail = bfb ? bfb_coop_tail : bf ? bf_coop_tail :
                           isHalfOut ? h_coop_tail : hf_coop_tail;
        return launchTile(tail[mode], 64, 64, dim3(sg * 2), 20992);
    }
    if (coop && !fp32 && !bfb && alignedAB && alignedC && m >= 64 && n >= 64 &&
        m % 8 == 0 && n % 8 == 0 && sg >= 32 && sg <= caps.maxInvocations) {
        const auto* edge = bf ? bf_coop_edge : isHalfOut ? h_coop_edge : hf_coop_edge;
        return launchTile(edge[mode], 64, 64, dim3(sg), 5120);
    }

    if (caps.maxInvocations < 256) return hipSuccess;
    if (fp32 && alignedAB && m % 64 == 0 && n % 64 == 0 && k % 16 == 0)
        return launchTile(s_port_sm[mode], 64, 64, dim3(16, 16), 9472);
    const auto* tail = fp32 ? s_port_tail : bfb ? bfb_port_tail : bf ? bf_port_tail :
                       isHalfOut ? h_port_tail : hf_port_tail;
    return launchTile(tail[mode], 64, 64, dim3(16, 16), 8704);
}

} // namespace aurora
