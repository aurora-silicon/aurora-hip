// Cooperative matrices for dense GEMM, portable shared-memory tiles for
// other devices, and parallel reductions for narrow projections and GEMV.
#include <aurora/dispatch_hints.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include "blas_workspace.hpp"
#include "gemm_shaders.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aurora {

namespace {
// Borealis reports activeComputeUnitCount through multiProcessorCount.
// Tune near one active unit per tile of the 32-tile strip, up to the
// largest tested winning width. Unknown and wider GPUs keep eight tiles.
constexpr bool wideTnUnits(int units) {
    constexpr int stripTiles = 32;
    constexpr int maxTunedUnits = 40;
    return units >= stripTiles && units <= maxTunedUnits;
}
static_assert(wideTnUnits(32) && wideTnUnits(40));
static_assert(!wideTnUnits(0) && !wideTnUnits(1) && !wideTnUnits(80));

bool preferWideTn() {
    // Aurora exposes a single device. Query it only for eligible products.
    static const bool enabled = [] {
        hipDeviceProp_t props{};
        return hipGetDeviceProperties(&props, 0) == hipSuccess &&
               std::strncmp(props.name, "Apple ", 6) == 0 && wideTnUnits(props.multiProcessorCount);
    }();
    return enabled;
}

// Compute an exact sub-slab byte span for a column-major (possibly strided-batched)
// matrix starting at base + off * elemSize. Falls back conservatively to {base, 0}
// (remainder of underlying allocation) on zero dimensions or any arithmetic overflow,
// and to {nullptr, 0} (opaque) on negative batch strides which can address memory
// before base.
AuroraAccessHint makeMatrixHint(const void* base, unsigned off, int rows, int cols, int ld,
                                int batchCount, long long batchStride, size_t elemSize,
                                bool write) {
    const uint8_t w = static_cast<uint8_t>(write ? 1u : 0u);
    if (!base || rows <= 0 || cols <= 0 || ld <= 0 || batchCount <= 0 || elemSize == 0)
        return {base, 0, w};
    if (batchCount > 1 && batchStride < 0)
        return {nullptr, 0, w};
    if (uint64_t(off) > UINT64_MAX / elemSize)
        return {base, 0, w};
    const uint64_t offBytes = uint64_t(off) * elemSize;
    if (offBytes > SIZE_MAX)
        return {base, 0, w};

    const uint64_t colSpan = uint64_t(cols - 1);
    if (colSpan > 0 && uint64_t(ld) > (UINT64_MAX - uint64_t(rows)) / colSpan)
        return {base, 0, w};
    uint64_t elems = colSpan * uint64_t(ld) + uint64_t(rows);
    if (batchCount > 1) {
        const uint64_t batches = uint64_t(batchCount - 1);
        const uint64_t stride = static_cast<uint64_t>(batchStride);
        if (stride > (UINT64_MAX - elems) / batches)
            return {base, 0, w};
        elems += batches * stride;
    }
    if (elems > SIZE_MAX / elemSize)
        return {base, 0, w};
    const void* ptr = static_cast<const uint8_t*>(base) + static_cast<size_t>(offBytes);
    return {ptr, static_cast<size_t>(elems * elemSize), w};
}

AuroraAccessHint makeVectorHint(const void* base, unsigned off, int count, size_t elemSize,
                                bool write) {
    return makeMatrixHint(base, off, count, 1, count > 0 ? count : 1, 1, 0, elemSize, write);
}
} // namespace

hipError_t syrkTiles(bool trans, bool upper, unsigned count, unsigned k, float alpha,
                     const float* a, unsigned offA, unsigned lda,
                     float beta, float* c, unsigned offC, unsigned ldc, hipStream_t stream) {
    const auto& shader = trans ? gemm_spv::s_syrk_1 : gemm_spv::s_syrk_0;
    dim3 grid(count + (count % 2 == 0), (count + 1) / 2);
    const auto toInt = [](unsigned v) { return v <= uint32_t(INT32_MAX) ? int(v) : 0; };
    const int n = (count <= UINT32_MAX / 64u) ? toInt(count * 64u) : 0;
    const int ik = toInt(k);
    const int rowsA = trans ? ik : n;
    const int colsA = trans ? n : ik;
    const AuroraAccessHint hints[2] = {
        makeMatrixHint(a, offA, rowsA, colsA, toInt(lda), 1, 0, sizeof(float), false),
        makeMatrixHint(c, offC, n, n, toInt(ldc), 1, 0, sizeof(float), true),
    };
    ScopedLaunchAccessHints scope(hints, 2);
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
    const auto toInt = [](unsigned v) { return v <= uint32_t(INT32_MAX) ? int(v) : 0; };
    const int im = toInt(m);
    const int in = toInt(n);
    const int ik = toInt(k);
    const AuroraAccessHint hints[5] = {
        makeMatrixHint(a, offA, ta ? ik : im, ta ? im : ik, toInt(lda), 1, 0, sizeof(float), false),
        makeMatrixHint(b, offB, tb ? in : ik, tb ? ik : in, toInt(ldb), 1, 0, sizeof(float), false),
        makeMatrixHint(c, offC, im, in, toInt(ldc), 1, 0, sizeof(float), true),
        makeVectorHint(alpha, offAlpha, 1, sizeof(float), false),
        makeVectorHint(beta, offBeta, 1, sizeof(float), false),
    };
    ScopedLaunchAccessHints scope(hints, 5);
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
                    auroraGemmEpilogue_t epilogue, const float* bias, unsigned offBias,
                    SplitKWorkspace* workspace) {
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
    const size_t elemIn = integer ? 1u : fp32 ? 4u : 2u;
    const size_t elemOut = isHalfOut ? 2u : 4u;
    const auto feature = integer ? CoopMatINT8_16x16x16_I32 :
                         fp32 ? CoopMatFP32_8x8x8_F32 :
                         bf ? CoopMatBF16_16x16x16_F32 : CoopMatFP16_16x16x16_F32;
    const char* disableCoopEnv = std::getenv("AURORA_HIP_DISABLE_COOPMAT");
    const bool disableCoop = disableCoopEnv && std::strcmp(disableCoopEnv, "0") != 0;
    const bool coop = !disableCoop && (caps.mask & feature) && sg >= 16 && sg <= 64;
    const bool coop8 = !coop && !disableCoop && !fp32 && !integer && !fused &&
                       (bf ? (caps.mask & CoopMatBF16_8x8x8_F32)
                           : (caps.mask & CoopMatFP16_8x8x8_F32)) &&
                       sg == 32 && caps.maxInvocations >= 128;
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
        const int rowsC = transC ? n : m;
        const int colsC = transC ? m : n;
        AuroraAccessHint hints[4];
        size_t hintCount = 3;
        hints[0] = makeMatrixHint(baseA, offA, ta ? k : m, ta ? m : k, lda, batchCount, strideA,
                                  elemIn, false);
        hints[1] = makeMatrixHint(baseB, offB, tb ? n : k, tb ? k : n, ldb, batchCount, strideB,
                                  elemIn, false);
        hints[2] = makeMatrixHint(baseC, offC, rowsC, colsC, ldc, batchCount, strideC, elemOut,
                                  true);
        if (fused && bias) {
            hints[hintCount++] = makeVectorHint(bias, offBias, rowsC, sizeof(float), false);
        }
        ScopedLaunchAccessHints scope(hints, hintCount);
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
    const char* splitkEnv = std::getenv("AURORA_HIP_GEMM_SPLITK");
    const bool splitKEnabled = !splitkEnv || std::strcmp(splitkEnv, "0") != 0;

    // Two-stage deterministic Split-K: Stage 1 computes K slices into a cached
    // per-handle FP32 scratch buffer; Stage 2 reduces slices in fixed ascending
    // order, applies alpha/beta, and converts to FP32/FP16/BF16.
    auto trySplitK = [&](const Shader& stage1, unsigned bm, unsigned bn, unsigned kAlign,
                         dim3 block, size_t shared, bool& launched, hipError_t& errOut) -> bool {
        launched = false;
        errOut = hipSuccess;
        if (!splitKEnabled || !workspace || k < 1024) return false;
        const uint32_t tilesM = uint32_t((m + int(bm) - 1) / int(bm));
        const uint32_t tilesN = uint32_t((n + int(bn) - 1) / int(bn));
        if (tilesM == 0 || tilesN == 0 || tilesM > 65535 || tilesN > 65535) return false;
        const uint64_t baseTiles = uint64_t(batchCount) * tilesM * tilesN;
        // Pad scratch column stride to 4 floats (16 bytes) so every column and slice
        // is 16-byte aligned for direct cooperative-matrix stores.
        const uint32_t lds = (uint32_t(m) + 3u) & ~3u;
        const uint64_t sliceElems = uint64_t(lds) * uint64_t(n);
        constexpr uint64_t kMaxScratchBytes = 64u << 20;
        if (sliceElems == 0 || sliceElems * sizeof(float) > kMaxScratchBytes / 2) return false;
        const bool skinnySlice = uint64_t(batchCount) * sliceElems * sizeof(float) <= (2u << 20);
        // Allow Split-K up to 256 base tiles on skinny LoRA/MLP shapes (e.g. M=16, N=11264..16384)
        // where the scratch footprint is tiny (<= 2 MiB) and K is large.
        const uint64_t maxBaseTiles = (k >= 2048 && skinnySlice) ? 256u : 160u;
        if (baseTiles >= maxBaseTiles) return false;
        const uint32_t sliceStride = uint32_t(sliceElems);
        const uint64_t targetWGs = (k >= 4096 && skinnySlice) ? 512u : 256u;
        uint32_t splitK = 1;
        for (uint32_t s : {2u, 4u, 8u, 16u, 32u}) {
            if (uint32_t(k) / s < 256u) break;
            if (uint64_t(batchCount) * s > 65535u) break;
            const uint64_t bytes = uint64_t(batchCount) * s * sliceElems * sizeof(float);
            if (bytes > kMaxScratchBytes) break;
            const uint32_t kBlocks = (uint32_t(k) + kAlign - 1u) / kAlign;
            if (kBlocks < s) break;
            splitK = s;
            if (baseTiles * s >= targetWGs) break;
        }
        if (splitK <= 1) return false;

        const size_t neededBytes = size_t(batchCount) * splitK * size_t(sliceElems) * sizeof(float);
        float* scratch = workspace->current;
        const bool grow = workspace->bytes < neededBytes;
        // Once captured, reuse is independent of stream capture state.
        // Check only selected split-K launches, never the regular GEMM path.
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        if ((grow || !workspace->captured) && hipStreamIsCapturing(stream, &capture) != hipSuccess)
            return false;
        if (grow) {
            if (capture != hipStreamCaptureStatusNone) return false;
            constexpr size_t kGran = 4u << 20;
            size_t allocBytes = std::max(neededBytes, kGran);
            allocBytes = (allocBytes + kGran - 1) & ~(kGran - 1);
            if (workspace->bytes > 0) allocBytes = std::max(allocBytes, workspace->bytes * 2);
            allocBytes = std::min(allocBytes, size_t(kMaxScratchBytes));
            if (allocBytes < neededBytes) return false;
            if (workspace->captured && workspace->count == 4) return false;
            float* next = nullptr;
            if (hipMalloc(&next, allocBytes) != hipSuccess) return false;
            if (workspace->captured) {
                workspace->retained[workspace->count++] = scratch;
            } else if (scratch) {
                if (hipStreamSynchronize(stream) != hipSuccess || hipFree(scratch) != hipSuccess) {
                    hipFree(next);
                    return false;
                }
            }
            workspace->current = scratch = next;
            workspace->bytes = allocBytes;
            workspace->captured = false;
        } else if (capture == hipStreamCaptureStatusActive) {
            workspace->captured = true;
        }

        auto stride = [batchCount](long long s) { return batchCount > 1 ? uint32_t(s) : 0u; };
        dim3 grid1(tilesM, tilesN, uint32_t(batchCount) * splitK);
        std::vector<uint32_t> scalars1 = {
            uint32_t(k), uint32_t(lda), uint32_t(ldb), lds,
            offA, offB, 0u, stride(strideA), stride(strideB), sliceStride,
            bits(1.0f), bits(0.0f), tilesM, tilesN,
            uint32_t(m), uint32_t(n), splitK, 0u,
        };
        handled = true;
        launched = true;
        {
            const AuroraAccessHint hints1[3] = {
                makeMatrixHint(baseA, offA, ta ? k : m, ta ? m : k, lda, batchCount, strideA,
                               elemIn, false),
                makeMatrixHint(baseB, offB, tb ? n : k, tb ? k : n, ldb, batchCount, strideB,
                               elemIn, false),
                {scratch, neededBytes, 1u},
            };
            ScopedLaunchAccessHints scope1(hints1, 3);
            errOut = launch(grid1, block, 0, stream, stage1.words, stage1.bytes,
                            {baseA, baseB, scratch}, std::move(scalars1), shared,
                            /*dynamic=*/false, /*subviews=*/false, /*halfMask=*/0, !fp32);
        }
        if (errOut != hipSuccess) return true;

        const bool vec2Bf16 = bfb &&
            (((uint32_t(m) | uint32_t(ldc) | offC | stride(strideC)) & 1u) == 0u);
        const Shader& stage2 = bfb ? (vec2Bf16 ? splitk_reduce_bf16_vec2 : splitk_reduce_bf16)
                                   : (isHalfOut ? splitk_reduce_f16 : splitk_reduce_f32);
        const bool stage2Half = isHalfOut && !vec2Bf16;
        const uint64_t workItems = vec2Bf16 ? (uint64_t(m / 2) * uint64_t(n))
                                            : (uint64_t(m) * uint64_t(n));
        const uint32_t gridX2 = uint32_t(std::min<uint64_t>(65535u, (workItems + 127u) / 128u));
        dim3 grid2(std::max(1u, gridX2), 1u, uint32_t(batchCount));
        std::vector<uint32_t> scalars2 = {
            uint32_t(m), uint32_t(n), uint32_t(ldc), offC, stride(strideC),
            lds, sliceStride, splitK, uint32_t(batchCount), alpha, beta,
        };
        {
            const AuroraAccessHint hints2[2] = {
                {scratch, neededBytes, 0u},
                makeMatrixHint(baseC, offC, m, n, ldc, batchCount, strideC, elemOut, true),
            };
            ScopedLaunchAccessHints scope2(hints2, 2);
            errOut = launch(grid2, dim3(128), 0, stream, stage2.words, stage2.bytes,
                            {scratch, baseC}, std::move(scalars2), 0,
                            /*dynamic=*/false, /*subviews=*/false, /*halfMask=*/0, stage2Half);
        }
        return true;
    };

    if (coop && alignedAB) {
        // Preserve the barrier-free swizzled kernels for complete, aligned tiles.
        // Skip shared-memory coop_sm on CoopMat2 devices where tensor views stay barrier-free.
        if (!fp32) {
            const char* tnOptEnv = std::getenv("AURORA_HIP_GEMM_TN_OPT");
            const bool tnOpt = hasCm2 && sg == 32 && mode == 2 &&
                               (!tnOptEnv || std::strcmp(tnOptEnv, "0") != 0);
            if (m % 64 == 0 && n % 64 == 0 && k % 16 == 0 && caps.maxInvocations >= 64) {
                if (sg == 32) {
                    // Use 4-subgroup 2x2_4sg_k4 only for tiny-K (e.g. LoRA rank r=16/32/64 up-proj)
                    // where 128 threads/WG beat 64 threads (+20% at k=16); large-K 64x64 TN stays on
                    // 4x2_2sg (~61.9 TFLOP/s on M5 Max vs ~49.3 TFLOP/s with 4x K-unroll).
                    if (tnOpt && k <= 64 && alignedC && caps.maxInvocations >= 128) {
                        const Shader& dir = bfb ? bfb_coop_dir_2x2_4sg_k4_tn
                                          : bf ? bf_coop_dir_2x2_4sg_k4_tn
                                          : isHalfOut ? h_coop_dir_2x2_4sg_k4_tn
                                                      : hf_coop_dir_2x2_4sg_k4_tn;
                        return launchTile(dir, 64, 64, dim3(128), bfb ? 8192 : 0);
                    }
                    bool launched = false;
                    hipError_t err = hipSuccess;
                    const auto* sk = bf ? bf_coop_dir_4x2_2sg_splitk : hf_coop_dir_4x2_2sg_splitk;
                    if (trySplitK(sk[mode], 64, 64, 16, dim3(64), 0, launched, err)) return err;
                    if (alignedC) {
                        // For large BF16 weights and long token batches the eight-tile
                        // swizzle and register prefetch lose to a linear grid. Keep
                        // smaller projections (including attention) on the original tile.
                        if (tnOpt && bfb && n >= 1024 && std::min(m, k) >= 8192 &&
                            uint64_t(m) * k >= (192ull << 20))
                            return launchTile(bfb_coop_dir_4x2_2sg_linear_tn, 64, 64, dim3(64), 8192);
                        // For long K and wide weights, visit 32 token tiles per
                        // weight tile instead of eight. Require four full strips
                        // of tokens and keep the larger linear case above.
                        if (tnOpt && bfb && std::min({m, n, k}) >= 8192 && preferWideTn())
                            return launchTile(bfb_coop_dir_4x2_2sg_wide_tn, 64, 64, dim3(64), 8192);
                        // Short projections spend a larger fraction of each tile
                        // staging FP32 results through shared memory. Keep the
                        // original epilogue for scaled or accumulating products.
                        if (bfb && hasCm2 && (caps.mask & CoopMatBF16_16x16x16_BF16) &&
                            alpha == bits(1.0f) && beta == 0 && k >= 128 &&
                            std::max({m, n, k}) <= 2048)
                            return launchTile(bfb_direct[mode], 64, 64, dim3(64), 0);
                        const auto* dir = bfb ? bfb_coop_dir_4x2_2sg : bf ? bf_coop_dir_4x2_2sg :
                                          isHalfOut ? h_coop_dir_4x2_2sg : hf_coop_dir_4x2_2sg;
                        return launchTile(dir[mode], 64, 64, dim3(64), bfb ? 8192 : 0);
                    }
                }
                if (sg == 64) {
                    bool launched = false;
                    hipError_t err = hipSuccess;
                    const auto* sk = bf ? bf_coop_dir_4x4_1sg_splitk : hf_coop_dir_4x4_1sg_splitk;
                    if (trySplitK(sk[mode], 64, 64, 16, dim3(64), 0, launched, err)) return err;
                    if (alignedC) {
                        const auto* dir = bfb ? bfb_coop_dir_4x4_1sg : bf ? bf_coop_dir_4x4_1sg :
                                          isHalfOut ? h_coop_dir_4x4_1sg : hf_coop_dir_4x4_1sg;
                        return launchTile(dir[mode], 64, 64, dim3(64), bfb ? 4096 : 0);
                    }
                }
            }
            if (k % 16 == 0 && sg <= caps.maxInvocations) {
                const bool use2sg = (sg == 32 && caps.maxInvocations >= 64);
                auto launchDirOne = [&](unsigned bm, unsigned bn,
                                        const Shader& skHf, const Shader& skBf,
                                        const Shader& dirH, const Shader& dirHf,
                                        const Shader& dirBf, const Shader& dirBfb,
                                        dim3 blk, size_t bfbShared, hipError_t& errOut) -> bool {
                    bool launched = false;
                    if (trySplitK(bf ? skBf : skHf, bm, bn, 16, blk, 0, launched, errOut))
                        return true;
                    if (alignedC) {
                        const Shader& dir = bfb ? dirBfb : bf ? dirBf : isHalfOut ? dirH : dirHf;
                        errOut = launchTile(dir, bm, bn, blk, bfb ? bfbShared : 0);
                        return true;
                    }
                    return false;
                };
                auto launchDir = [&](unsigned bm, unsigned bn,
                                     const Shader* skHf, const Shader* skBf,
                                     const Shader* dirH, const Shader* dirHf,
                                     const Shader* dirBf, const Shader* dirBfb,
                                     dim3 blk, size_t bfbShared, hipError_t& errOut) -> bool {
                    return launchDirOne(bm, bn, skHf[mode], skBf[mode],
                                        dirH[mode], dirHf[mode], dirBf[mode], dirBfb[mode],
                                        blk, bfbShared, errOut);
                };
                hipError_t err = hipSuccess;
                if (m % 64 == 0 && n % 32 == 0) {
                    if (use2sg ? (tnOpt ? launchDirOne(64, 32,
                                                       hf_coop_dir_2x2_2sg_m_k4_splitk_tn, bf_coop_dir_2x2_2sg_m_k4_splitk_tn,
                                                       h_coop_dir_2x2_2sg_m_k4_tn, hf_coop_dir_2x2_2sg_m_k4_tn,
                                                       bf_coop_dir_2x2_2sg_m_k4_tn, bfb_coop_dir_2x2_2sg_m_k4_tn,
                                                       dim3(64), 4096, err)
                                        : launchDir(64, 32,
                                                    hf_coop_dir_2x2_2sg_m_splitk, bf_coop_dir_2x2_2sg_m_splitk,
                                                    h_coop_dir_2x2_2sg_m, hf_coop_dir_2x2_2sg_m,
                                                    bf_coop_dir_2x2_2sg_m, bfb_coop_dir_2x2_2sg_m,
                                                    dim3(64), 4096, err))
                               : launchDir(64, 32,
                                           hf_coop_dir_4x2_1sg_splitk, bf_coop_dir_4x2_1sg_splitk,
                                           h_coop_dir_4x2_1sg, hf_coop_dir_4x2_1sg,
                                           bf_coop_dir_4x2_1sg, bfb_coop_dir_4x2_1sg,
                                           dim3(sg), 4096, err))
                        return err;
                } else if (m % 64 == 0 && n % 16 == 0) {
                    if (use2sg ? (tnOpt ? launchDirOne(64, 16,
                                                       hf_coop_dir_2x1_2sg_k4_splitk_tn, bf_coop_dir_2x1_2sg_k4_splitk_tn,
                                                       h_coop_dir_2x1_2sg_k4_tn, hf_coop_dir_2x1_2sg_k4_tn,
                                                       bf_coop_dir_2x1_2sg_k4_tn, bfb_coop_dir_2x1_2sg_k4_tn,
                                                       dim3(64), 4096, err)
                                        : launchDir(64, 16,
                                                    hf_coop_dir_2x1_2sg_splitk, bf_coop_dir_2x1_2sg_splitk,
                                                    h_coop_dir_2x1_2sg, hf_coop_dir_2x1_2sg,
                                                    bf_coop_dir_2x1_2sg, bfb_coop_dir_2x1_2sg,
                                                    dim3(64), 4096, err))
                               : launchDir(64, 16,
                                           hf_coop_dir_4x1_1sg_splitk, bf_coop_dir_4x1_1sg_splitk,
                                           h_coop_dir_4x1_1sg, hf_coop_dir_4x1_1sg,
                                           bf_coop_dir_4x1_1sg, bfb_coop_dir_4x1_1sg,
                                           dim3(sg), 4096, err))
                        return err;
                } else if (m % 32 == 0 && n % 64 == 0) {
                    if (use2sg ? (tnOpt ? launchDirOne(32, 64,
                                                       hf_coop_dir_2x2_2sg_n_k4_splitk_tn, bf_coop_dir_2x2_2sg_n_k4_splitk_tn,
                                                       h_coop_dir_2x2_2sg_n_k4_tn, hf_coop_dir_2x2_2sg_n_k4_tn,
                                                       bf_coop_dir_2x2_2sg_n_k4_tn, bfb_coop_dir_2x2_2sg_n_k4_tn,
                                                       dim3(64), 4096, err)
                                        : launchDir(32, 64,
                                                    hf_coop_dir_2x2_2sg_n_splitk, bf_coop_dir_2x2_2sg_n_splitk,
                                                    h_coop_dir_2x2_2sg_n, hf_coop_dir_2x2_2sg_n,
                                                    bf_coop_dir_2x2_2sg_n, bfb_coop_dir_2x2_2sg_n,
                                                    dim3(64), 4096, err))
                               : launchDir(32, 64,
                                           hf_coop_dir_2x4_1sg_splitk, bf_coop_dir_2x4_1sg_splitk,
                                           h_coop_dir_2x4_1sg, hf_coop_dir_2x4_1sg,
                                           bf_coop_dir_2x4_1sg, bfb_coop_dir_2x4_1sg,
                                           dim3(sg), 2048, err))
                        return err;
                } else if (m % 16 == 0 && n % 64 == 0) {
                    if (use2sg ? (tnOpt ? launchDirOne(16, 64,
                                                       hf_coop_dir_1x2_2sg_k4_splitk_tn, bf_coop_dir_1x2_2sg_k4_splitk_tn,
                                                       h_coop_dir_1x2_2sg_k4_tn, hf_coop_dir_1x2_2sg_k4_tn,
                                                       bf_coop_dir_1x2_2sg_k4_tn, bfb_coop_dir_1x2_2sg_k4_tn,
                                                       dim3(64), 2048, err)
                                        : launchDir(16, 64,
                                                    hf_coop_dir_1x2_2sg_splitk, bf_coop_dir_1x2_2sg_splitk,
                                                    h_coop_dir_1x2_2sg, hf_coop_dir_1x2_2sg,
                                                    bf_coop_dir_1x2_2sg, bfb_coop_dir_1x2_2sg,
                                                    dim3(64), 2048, err))
                               : launchDir(16, 64,
                                           hf_coop_dir_1x4_1sg_splitk, bf_coop_dir_1x4_1sg_splitk,
                                           h_coop_dir_1x4_1sg, hf_coop_dir_1x4_1sg,
                                           bf_coop_dir_1x4_1sg, bfb_coop_dir_1x4_1sg,
                                           dim3(sg), 1024, err))
                        return err;
                }
            }
            if (!hasCm2 && !bf && !bfb && alignedC && m % 32 == 0 && n % 64 == 0 && k % 32 == 0 &&
                sg * 4 <= caps.maxInvocations)
                return launchTile((isHalfOut ? h_coop_sm : hf_coop_sm)[mode],
                                  32, 64, dim3(sg * 4), 7680);
        } else {
            if (m % 64 == 0 && n % 32 == 0 && k % 8 == 0 && sg * 4 <= caps.maxInvocations) {
                bool launched = false;
                hipError_t err = hipSuccess;
                if (trySplitK(s_coop_dir_4x2_4sg_splitk[mode], 64, 32, 8, dim3(sg * 4), 0, launched, err))
                    return err;
                if (alignedC)
                    return launchTile(s_coop_dir_4x2_4sg[mode], 64, 32, dim3(sg * 4), 0);
            }
            if (!hasCm2 && alignedC && m % 32 == 0 && n % 32 == 0 && k % 16 == 0 &&
                sg * 2 <= caps.maxInvocations)
                return launchTile(s_coop_sm[mode], 32, 32, dim3(sg * 2), 4864);
        }
    }

    // Route narrow memory-bound GEMV / tiny-batch shapes (n=1..4 decode, etc.)
    // to the scalar SKINNY reduction, while sending LoRA r>=8 shapes with large K
    // and M4 8x8x8 tiles (min(m, n) >= 8 or k < 64) to hardware matrix cores.
    const bool loraMatrix = coop && !fp32 && std::min(m, n) >= 8 &&
                            std::max(m, n) >= 256 && k >= 512;
    const bool fp32LoraMatrix = coop && hasCm2 && fp32 && std::min(m, n) >= 16 &&
                                std::max(m, n) >= 256 && k >= 512;
    const int skinnyMax = (coop && !fp32) ? (loraMatrix ? 7 : (hasCm2 ? 8 : 15))
                                          : coop8 ? 7
                                          : (fp32LoraMatrix ? 15 : 32);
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
        // Contiguous K on both operands permits paired BF16 loads. Long
        // reductions (e.g. K=14336) still favor the shared-memory path.
        if (bfb && coop && hasCm2 && sg == 32 && (caps.mask & SubgroupArithmetic) &&
            m == 4 && ta && !tb && n >= 256 && k >= 512 && k <= 8192 && k % 2 == 0 &&
            aligned(offA, lda, strideA, 2) && aligned(offB, ldb, strideB, 2)) {
            const char* flag = std::getenv("AURORA_HIP_DECODE4");
            if (flag && std::strcmp(flag, "1") == 0)
                return launchTile(bfb_decode4, 4, 4, dim3(128), 0, true, transC);
        }
        const auto* variants = fp32 ? s_skinny : bfb ? bfb_skinny : bf ? bf_skinny :
                               isHalfOut ? h_skinny : hf_skinny;
        const auto& tile = variants[(m == 1 ? 0 : m <= 8 ? 2 : 4) + int(tb)];
        return launchTile(tile.shader, tile.rows, tile.cols, dim3(128),
                          128 * tile.rows * sizeof(float), true, transC);
    }
    if (coop8 && k >= 1 && m >= 1 && n >= 1) {
        const char* smallM8Env = std::getenv("AURORA_HIP_COOP_M8_SMALL");
        const bool smallM8Enabled = (!smallM8Env || std::strcmp(smallM8Env, "0") != 0) &&
                                    k >= 16;
        if (smallM8Enabled && m <= 16) {
            const auto* m8s = bfb ? bfb_coop_m8_s16 : bf ? bf_coop_m8_s16 :
                              isHalfOut ? h_coop_m8_s16 : hf_coop_m8_s16;
            return launchTile(m8s[mode], 16, 32, dim3(64), 4352);
        }
        if (smallM8Enabled && n <= 16) {
            const auto* m8n = bfb ? bfb_coop_m8_n16 : bf ? bf_coop_m8_n16 :
                              isHalfOut ? h_coop_m8_n16 : hf_coop_m8_n16;
            return launchTile(m8n[mode], 32, 16, dim3(64), 4352);
        }
        const auto* m8 = bfb ? bfb_coop_m8 : bf ? bf_coop_m8 :
                         isHalfOut ? h_coop_m8 : hf_coop_m8;
        return launchTile(m8[mode], 64, 64, dim3(128), 11264);
    }

    if (coop && hasCm2) {
        if (fp32) {
            if (m <= 16 && n > 16 && caps.maxInvocations >= 64) {
                bool launched = false;
                hipError_t err = hipSuccess;
                if (trySplitK(s_tensor_16x64_splitk[mode], 16, 64, 8, dim3(64), 0, launched, err))
                    return err;
                return launchTile(s_tensor_16x64[mode], 16, 64, dim3(64), 0);
            }
            if (n <= 16 && m > 16 && caps.maxInvocations >= 64) {
                bool launched = false;
                hipError_t err = hipSuccess;
                if (trySplitK(s_tensor_64x16_splitk[mode], 64, 16, 8, dim3(64), 0, launched, err))
                    return err;
                return launchTile(s_tensor_64x16[mode], 64, 16, dim3(64), 0);
            }
            if (caps.maxInvocations >= 128) {
                bool launched = false;
                hipError_t err = hipSuccess;
                if (trySplitK(s_tensor_splitk[mode], 64, 32, 8, dim3(128), 0, launched, err))
                    return err;
                return launchTile(s_tensor[mode], 64, 32, dim3(128), 0);
            }
        }
        if (!fp32 && caps.maxInvocations >= 64) {
            const char* tile = std::getenv("AURORA_HIP_CM2_TILE");
            const bool force32 = tile && std::strcmp(tile, "32") == 0;
            const bool force64 = tile && std::strcmp(tile, "64") == 0;
            unsigned bm = 64, bn = 32, rm = 2;
            const Shader* direct = bfb ? bfb_tensor : bf ? bf_tensor :
                                   isHalfOut ? h_tensor : hf_tensor;
            const Shader* splitk = bf ? bf_tensor_splitk : hf_tensor_splitk;
            if (force64) {
                bm = 64; bn = 64; rm = 4;
                direct = bfb ? bfb_tensor64 : bf ? bf_tensor64 :
                         isHalfOut ? h_tensor64 : hf_tensor64;
                splitk = bf ? bf_tensor64_splitk : hf_tensor64_splitk;
            } else if (!force32) {
                if (m <= 16 && n > 16) {
                    bm = 16; bn = 64; rm = 1;
                    direct = bfb ? bfb_tensor_16x64 : bf ? bf_tensor_16x64 :
                             isHalfOut ? h_tensor_16x64 : hf_tensor_16x64;
                    splitk = bf ? bf_tensor_16x64_splitk : hf_tensor_16x64_splitk;
                } else if (n <= 16 && m > 16) {
                    bm = 64; bn = 16; rm = 2;
                    direct = bfb ? bfb_tensor_64x16 : bf ? bf_tensor_64x16 :
                             isHalfOut ? h_tensor_64x16 : hf_tensor_64x16;
                    splitk = bf ? bf_tensor_64x16_splitk : hf_tensor_64x16_splitk;
                } else if (m <= 16 && n <= 16) {
                    bm = 16; bn = 64; rm = 1;
                    direct = bfb ? bfb_tensor_16x64 : bf ? bf_tensor_16x64 :
                             isHalfOut ? h_tensor_16x64 : hf_tensor_16x64;
                    splitk = bf ? bf_tensor_16x64_splitk : hf_tensor_16x64_splitk;
                } else if (m >= 48 && n >= 48) {
                    bm = 64; bn = 64; rm = 4;
                    direct = bfb ? bfb_tensor64 : bf ? bf_tensor64 :
                             isHalfOut ? h_tensor64 : hf_tensor64;
                    splitk = bf ? bf_tensor64_splitk : hf_tensor64_splitk;
                } else if (m < 48 && n >= 48) {
                    bm = 32; bn = 64; rm = 2;
                    direct = bfb ? bfb_tensor_32x64 : bf ? bf_tensor_32x64 :
                             isHalfOut ? h_tensor_32x64 : hf_tensor_32x64;
                    splitk = bf ? bf_tensor_32x64_splitk : hf_tensor_32x64_splitk;
                }
            }
            bool launched = false;
            hipError_t err = hipSuccess;
            if (trySplitK(splitk[mode], bm, bn, 16, dim3(64), 0, launched, err)) return err;
            const size_t cm2Shared = bfb ? size_t(2u * rm * 16u * 16u * sizeof(float)) : 0;
            return launchTile(direct[mode], bm, bn, dim3(64), cm2Shared);
        }
    }

    if (((m < 16 || n < 16) && !loraMatrix) || k < (fp32 ? 8 : 16)) return hipSuccess;
    // Hybrid cooperative tail: aligned interior tiles load and store directly
    // without barriers or shared-memory staging; only boundary/unaligned tiles stage.
    if (coop && fp32 && sg * 2 <= caps.maxInvocations) {
        bool launched = false;
        hipError_t err = hipSuccess;
        if (trySplitK(s_coop_tail_splitk[mode], 32, 32, 16, dim3(sg * 2), 8704, launched, err))
            return err;
        return launchTile(s_coop_tail[mode], 32, 32, dim3(sg * 2), 8704);
    }
    if (coop && !fp32 && sg * 2 <= caps.maxInvocations) {
        bool launched = false;
        hipError_t err = hipSuccess;
        if (n <= 16) {
            const auto* sk = bf ? bf_coop_tail_64x16_splitk : hf_coop_tail_64x16_splitk;
            if (trySplitK(sk[mode], 64, 16, 16, dim3(sg * 2), 7168, launched, err)) return err;
        } else if (m <= 16) {
            const auto* sk = bf ? bf_coop_tail_16x64_splitk : hf_coop_tail_16x64_splitk;
            if (trySplitK(sk[mode], 16, 64, 16, dim3(sg * 2), 7168, launched, err)) return err;
        } else if (n <= 32) {
            const auto* sk = bf ? bf_coop_tail_64x32_splitk : hf_coop_tail_64x32_splitk;
            if (trySplitK(sk[mode], 64, 32, 16, dim3(sg * 2), 11776, launched, err)) return err;
        } else {
            const auto* sk = bf ? bf_coop_tail_splitk : hf_coop_tail_splitk;
            if (trySplitK(sk[mode], 64, 64, 16, dim3(sg * 2), 20992, launched, err)) return err;
        }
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
    if (fp32) {
        bool launched = false;
        hipError_t err = hipSuccess;
        if (trySplitK(s_port_tail_splitk[mode], 64, 64, 16, dim3(16, 16), 8704, launched, err))
            return err;
        if (alignedAB && m % 64 == 0 && n % 64 == 0 && k % 16 == 0)
            return launchTile(s_port_sm[mode], 64, 64, dim3(16, 16), 9472);
    }
    const auto* tail = fp32 ? s_port_tail : bfb ? bfb_port_tail : bf ? bf_port_tail :
                       isHalfOut ? h_port_tail : hf_port_tail;
    return launchTile(tail[mode], 64, 64, dim3(16, 16), 8704);
}

} // namespace aurora

// Keep this dispatch separate so ordinary GEMMs never carry adapter
// descriptors, access hints or a branch in the inner loop.
extern "C" hipError_t auroraTryLoraGemmBF16(bool forward, int m, int n, int k, const void* weight,
                                            const void* x, const void* adapter, const void* mid,
                                            void* output, hipStream_t stream, bool* launched) {
    using namespace aurora;
    if (!launched || m < 0 || n < 0 || k < 0) return hipErrorInvalidValue;
    *launched = false;
    if (!m || !n || m % 64 || n % 64 || k <= 64 || k % 16 ||
        m / 64 > 65535 || n / 64 > 65535)
        return hipSuccess;
    // Don't replace the parallel K reduction or change its summation order.
    // trySplitK can only select grids smaller than 256 output tiles.
    const dim3 grid(m / 64, n / 64);
    if (k >= 1024 && grid.x * grid.y < 256) return hipSuccess;
    const char* disabled = std::getenv("AURORA_HIP_DISABLE_COOPMAT");
    if (disabled && std::strcmp(disabled, "0") != 0) return hipSuccess;
    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    constexpr unsigned required = CoopMatBF16_16x16x16_F32 | CoopMat2;
    if ((props.coopMatMask & required) != required || props.warpSize != 32 ||
        props.maxThreadsPerBlock < 64 || props.sharedMemPerBlock < 8192)
        return hipSuccess;

    const AuroraAccessHint hints[] = {
        {weight, size_t(m) * k * 2, 0}, {x, size_t(k) * n * 2, 0},
        {output, size_t(m) * n * 2, 1}, {adapter, size_t(m) * 16 * 2, 0},
        {mid, size_t(n) * 16 * 2, 0},
    };
    for (const auto& h : hints) {
        // Reserve space for the descriptor alignment prefix. Leave large
        // spans to hipBLAS's descriptor tiling and misaligned views to tails.
        if (h.bytes + 4096 > props.memPitch) return hipSuccess;
        void* base = nullptr;
        size_t size = 0;
        if (auto err = hipMemGetAddressRange(&base, &size, const_cast<void*>(h.ptr))) return err;
        const size_t offset = uintptr_t(h.ptr) - uintptr_t(base);
        if (h.bytes > size || offset > size - h.bytes) return hipErrorInvalidValue;
        if (offset % 16) return hipSuccess;
    }

    const auto& shader = forward ? gemm_spv::bfb_lora16_fwd : gemm_spv::bfb_lora16_dx;
    ScopedLaunchAccessHints scope(hints, 5);
    const auto err = launch(grid, dim3(64), 0, stream, shader.words, shader.bytes,
                            {weight, x, output, adapter, mid},
                            {unsigned(k), unsigned(forward ? k : m), unsigned(k), unsigned(m),
                             grid.x, grid.y}, 8192, false, /*subviews=*/true, /*halfMask=*/0x1f);
    *launched = err == hipSuccess;
    return err;
}

extern "C" hipError_t auroraCanSwigluDxBF16(int m, int n, int k, bool* eligible) {
    using namespace aurora;
    if (!eligible || m < 0 || n < 0 || k < 0) return hipErrorInvalidValue;
    *eligible = false;
    if (!m || !n || m % 64 || n % 64 || k <= 64 || k % 16 ||
        m / 64 > 65535 || n / 64 > 65535)
        return hipSuccess;
    const dim3 grid(m / 64, n / 64);
    // Leave small grids eligible for split-K on the original reduction path.
    if (k >= 1024 && grid.x * grid.y < 256) return hipSuccess;
    const char* disabled = std::getenv("AURORA_HIP_DISABLE_COOPMAT");
    if (disabled && std::strcmp(disabled, "0") != 0) return hipSuccess;
    hipDeviceProp_t props{};
    if (auto err = hipGetDeviceProperties(&props, 0)) return err;
    constexpr unsigned required = CoopMatBF16_16x16x16_F32 | CoopMatBF16_16x16x16_BF16 | CoopMat2;
    if ((props.coopMatMask & required) != required || props.warpSize != 32 ||
        props.maxThreadsPerBlock < 64)
        return hipSuccess;

    const size_t largest = std::max({size_t(m) * n, size_t(m) * k, size_t(n) * k});
    *eligible = largest * 2 + 4096 <= props.memPitch;
    return hipSuccess;
}

// The down projection's input gradient is consumed only by SwiGLU. Keep
// that rounded BF16 product in registers and write both gradients directly.
static hipError_t trySwigluDxBF16(int m, int n, int k, const void* weight, const void* dy,
                                  const void* gate, const void* up, void* dgate, void* dup,
                                  hipStream_t stream, bool* launched, bool eager) {
    using namespace aurora;
    if (!launched) return hipErrorInvalidValue;
    *launched = false;
    bool eligible;
    if (auto err = auroraCanSwigluDxBF16(m, n, k, &eligible)) return err;
    if (!eligible) return hipSuccess;
    const dim3 grid(m / 64, n / 64);
    const size_t span = size_t(m) * n * 2;
    const AuroraAccessHint hints[] = {
        {weight, size_t(m) * k * 2, 0}, {dy, size_t(k) * n * 2, 0},
        {dgate, span, 1}, {gate, span, 0}, {up, span, 0}, {dup, span, 1},
    };
    for (const auto& h : hints) {
        if (!h.ptr) return hipErrorInvalidValue;
        void* base = nullptr;
        size_t size = 0;
        if (auto err = hipMemGetAddressRange(&base, &size, const_cast<void*>(h.ptr))) return err;
        const size_t offset = uintptr_t(h.ptr) - uintptr_t(base);
        if (h.bytes > size || offset > size - h.bytes) return hipErrorInvalidValue;
        if (offset % 16) return hipSuccess;
    }
    const auto& shader = eager ? gemm_spv::bfb_eager_swiglu_dx : gemm_spv::bfb_swiglu_dx;
    ScopedLaunchAccessHints scope(hints, 6);
    auto err = launch(grid, dim3(64), 0, stream, shader.words, shader.bytes,
                      {weight, dy, dgate, gate, up, dup},
                      {unsigned(k), unsigned(m), unsigned(k), unsigned(m), grid.x, grid.y},
                      0, false, /*subviews=*/true, /*halfMask=*/0x3f);
    *launched = err == hipSuccess;
    return err;
}

extern "C" hipError_t auroraTrySwigluDxBF16(int m, int n, int k, const void* weight, const void* dy,
                                             const void* gate, const void* up, void* dgate, void* dup,
                                             hipStream_t stream, bool* launched) {
    return trySwigluDxBF16(m, n, k, weight, dy, gate, up, dgate, dup, stream, launched, false);
}

extern "C" hipError_t auroraTryEagerSwigluDxBF16(int m, int n, int k, const void* weight, const void* dy,
                                                  const void* gate, const void* up, void* dgate, void* dup,
                                                  hipStream_t stream, bool* launched) {
    return trySwigluDxBF16(m, n, k, weight, dy, gate, up, dgate, dup, stream, launched, true);
}
