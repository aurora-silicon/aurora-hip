// SPDX-License-Identifier: MIT
// Concurrent GPU+ANE token-split execution, GPU linear dispatch with fused
// bias epilogue, and live 2-point GPU-timestamp auto-calibration cache.
#include "split_dispatch.hpp"

#include "calibration.hpp"
#include "interop_kernels.hpp"
#include "runtime_program.hpp"
#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace aurora::ane {

namespace {

constexpr size_t kDefaultGpuTile = 64;
constexpr size_t kDefaultMinSplitRows = 128;
// Fractional speedup threshold expected by auroraAneSolveTwoPointSplit
// (bestNs <= (1.0 - minGain) * gpuOnlyNs, i.e., ~2% faster than GPU-alone).
constexpr double kAutoCalibMinGain = 0.02;
constexpr int kCalibReps = 2;
constexpr uint64_t kSplitStateMagic = 0x414E4553504C4954ULL; // "ANESPLIT"

struct CalibCacheKey {
    uint64_t progId = 0;
    size_t m = 0;
    int dtype = 0;

    bool operator==(const CalibCacheKey& o) const {
        return progId == o.progId && m == o.m && dtype == o.dtype;
    }
};

struct CalibCacheKeyHash {
    size_t operator()(const CalibCacheKey& k) const noexcept {
        size_t h = std::hash<uint64_t>{}(k.progId);
        h ^= std::hash<size_t>{}(k.m) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.dtype) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct CalibCacheState {
    std::mutex mu;
    std::unordered_map<CalibCacheKey, AuroraAneSplitDecision, CalibCacheKeyHash> entries;
};

CalibCacheState& calibCache() {
    static auto* state = new CalibCacheState();
    return *state;
}

hipError_t hipblasToHipError(hipblasStatus_t st) {
    switch (st) {
    case HIPBLAS_STATUS_SUCCESS:
        return hipSuccess;
    case HIPBLAS_STATUS_ALLOC_FAILED:
        return hipErrorOutOfMemory;
    case HIPBLAS_STATUS_INVALID_VALUE:
    case HIPBLAS_STATUS_INVALID_ENUM:
        return hipErrorInvalidValue;
    case HIPBLAS_STATUS_NOT_SUPPORTED:
    case HIPBLAS_STATUS_ARCH_MISMATCH:
        return hipErrorNotSupported;
    default:
        return hipErrorLaunchFailure;
    }
}

struct StreamRestoreGuard {
    hipblasHandle_t handle = nullptr;
    hipStream_t prev = nullptr;
    bool active = false;

    hipError_t set(hipblasHandle_t h, hipStream_t stream) {
        handle = h;
        auto st = hipblasGetStream(handle, &prev);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            return hipblasToHipError(st);
        }
        st = hipblasSetStream(handle, stream);
        if (st != HIPBLAS_STATUS_SUCCESS) {
            return hipblasToHipError(st);
        }
        active = true;
        return hipSuccess;
    }

    ~StreamRestoreGuard() {
        if (active && handle) {
            (void)hipblasSetStream(handle, prev);
        }
    }
};

const void* rowPtrConst(const void* base, size_t row, size_t width, size_t elemBytes) {
    return static_cast<const uint8_t*>(base) + row * width * elemBytes;
}

void* rowPtrMut(void* base, size_t row, size_t width, size_t elemBytes) {
    return static_cast<uint8_t*>(base) + row * width * elemBytes;
}

hipError_t runAneOnlyChunks(AneRuntimeProgram* prog, const void* xDev, void* yDev,
                            hipDataType dtype, size_t aneRows, size_t inCols, size_t outCols,
                            hipStream_t stream) {
    const size_t elemBytes = dtypeBytes(dtype);
    const size_t chunkM = prog->chunkM();
    for (size_t start = 0; start < aneRows; start += chunkM) {
        const size_t len = std::min(chunkM, aneRows - start);
        if (auto rc = prog->kick(rowPtrConst(xDev, start, inCols, elemBytes), dtype, len, stream)) {
            return rc;
        }
        if (auto rc = prog->finish(rowPtrMut(yDev, start, outCols, elemBytes), dtype, len, 0,
                                   stream)) {
            return rc;
        }
    }
    return hipSuccess;
}

hipError_t gpuLinearRowsEx(hipblasHandle_t blas, bool transposeWeight,
                           const void* xDev, const void* gpuWeightsDev,
                           const void* gpuBiasDev, void* yDev, hipDataType dtype,
                           size_t m, size_t inCols, size_t outCols,
                           bool accumulate, hipStream_t stream) {
    if (m == 0 || inCols == 0 || outCols == 0) {
        return hipSuccess;
    }
    if (!blas || !xDev || !gpuWeightsDev || !yDev || !isValidDtype(dtype)) {
        return hipErrorInvalidValue;
    }
    if (m > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        inCols > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        outCols > static_cast<size_t>(std::numeric_limits<int>::max())) {
        return hipErrorInvalidValue;
    }

    StreamRestoreGuard guard;
    if (auto rc = guard.set(blas, stream)) {
        return rc;
    }

    // Column-major view of row-major matrices:
    //   forward:  Y^T[outCols, m] = W_row[outCols, inCols] @ X^T[inCols, m]
    //             W_col is [inCols, outCols] (lda=inCols), op_A=T
    //             X_col is [inCols, m] (ldb=inCols), op_B=N
    //   backward: dX^T[outCols, m] = W_row^T[outCols, inCols] @ dY^T[inCols, m]
    //             W_col is [outCols, inCols] (lda=outCols), op_A=N
    //             dY_col is [inCols, m] (ldb=inCols), op_B=N
    const hipblasOperation_t transA = transposeWeight ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    const int lda = static_cast<int>(transposeWeight ? outCols : inCols);
    const int ldb = static_cast<int>(inCols);
    const int ldc = static_cast<int>(outCols);
    const float alpha = 1.0f;
    const float beta = accumulate ? 1.0f : 0.0f;

    if (gpuBiasDev && !transposeWeight && dtype == HIP_R_32F) {
        return hipblasToHipError(auroraGemmFusedEx(
            blas, transA, HIPBLAS_OP_N,
            static_cast<int>(outCols), static_cast<int>(m), static_cast<int>(inCols),
            &alpha, gpuWeightsDev, dtype, lda,
            xDev, dtype, ldb,
            &beta, yDev, dtype, ldc,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT,
            AURORA_EPILOGUE_BIAS, static_cast<const float*>(gpuBiasDev)));
    }

    hipError_t rc = hipblasToHipError(hipblasGemmEx(
        blas, transA, HIPBLAS_OP_N,
        static_cast<int>(outCols), static_cast<int>(m), static_cast<int>(inCols),
        &alpha, gpuWeightsDev, dtype, lda,
        xDev, dtype, ldb,
        &beta, yDev, dtype, ldc,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    if (rc == hipSuccess && gpuBiasDev && !transposeWeight) {
        rc = addBiasRows(yDev, gpuBiasDev, dtype, m, outCols, stream);
    }
    return rc;
}

hipError_t runConcurrentSplitEx(AneRuntimeProgram* prog, bool transposeWeight,
                                hipblasHandle_t blas,
                                const void* xDev, const void* gpuWeightsDev,
                                const void* gpuBiasDev, void* yDev,
                                hipDataType dtype, size_t m, size_t aneRows,
                                size_t inCols, size_t outCols, bool canSplit,
                                bool firstChunkAlreadyKicked, bool accumulate,
                                hipStream_t stream) {
    const size_t elemBytes = dtypeBytes(dtype);
    const size_t chunkM = prog->chunkM();
    const size_t launchCount = (aneRows + chunkM - 1u) / chunkM;
    const int accFlag = accumulate ? 1 : 0;
    size_t gpuCursor = aneRows;

    for (size_t idx = 0; idx < launchCount; ++idx) {
        const size_t aneStart = idx * chunkM;
        const size_t aneLen = std::min(chunkM, aneRows - aneStart);
        const size_t remainingGpu = m - gpuCursor;
        const size_t launchesLeft = launchCount - idx;
        size_t gpuLen = 0;
        if (remainingGpu > 0 && canSplit) {
            if (launchesLeft == 1) {
                gpuLen = remainingGpu;
            } else {
                const size_t raw = (remainingGpu + launchesLeft - 1u) / launchesLeft;
                gpuLen = std::min(
                    remainingGpu,
                    ((raw + kDefaultGpuTile - 1u) / kDefaultGpuTile) * kDefaultGpuTile);
            }
        }
        const size_t gpuStart = gpuCursor;

        // Phase 1: Kick ANE on [aneStart .. aneStart + aneLen), unless chunk 0
        // was already kicked asynchronously by kickSplitLinear().
        if (!(idx == 0 && firstChunkAlreadyKicked)) {
            hipError_t aneRc =
                prog->kick(rowPtrConst(xDev, aneStart, inCols, elemBytes), dtype, aneLen, stream);
            if (aneRc != hipSuccess) {
                if (!canSplit) {
                    return aneRc;
                }
                if (auto rc = gpuLinearRowsEx(blas, transposeWeight,
                                              rowPtrConst(xDev, aneStart, inCols, elemBytes),
                                              gpuWeightsDev, gpuBiasDev,
                                              rowPtrMut(yDev, aneStart, outCols, elemBytes),
                                              dtype, aneRows - aneStart, inCols, outCols,
                                              accumulate, stream)) {
                    return rc;
                }
                if (gpuCursor < m) {
                    return gpuLinearRowsEx(blas, transposeWeight,
                                           rowPtrConst(xDev, gpuCursor, inCols, elemBytes),
                                           gpuWeightsDev, gpuBiasDev,
                                           rowPtrMut(yDev, gpuCursor, outCols, elemBytes),
                                           dtype, m - gpuCursor, inCols, outCols,
                                           accumulate, stream);
                }
                return hipSuccess;
            }
        }

        // Phase 2: Execute complementary GPU slice concurrently while ANE runs.
        if (gpuLen > 0) {
            if (auto rc = gpuLinearRowsEx(blas, transposeWeight,
                                          rowPtrConst(xDev, gpuStart, inCols, elemBytes),
                                          gpuWeightsDev, gpuBiasDev,
                                          rowPtrMut(yDev, gpuStart, outCols, elemBytes),
                                          dtype, gpuLen, inCols, outCols,
                                          accumulate, stream)) {
                (void)prog->finish(rowPtrMut(yDev, aneStart, outCols, elemBytes), dtype, aneLen,
                                   accFlag, stream);
                return rc;
            }
            gpuCursor += gpuLen;
        }

        // Phase 3: Join ANE output directly into [aneStart .. aneStart + aneLen).
        hipError_t aneRc = prog->finish(rowPtrMut(yDev, aneStart, outCols, elemBytes), dtype,
                                        aneLen, accFlag, stream);
        if (aneRc != hipSuccess) {
            if (!canSplit) {
                return aneRc;
            }
            if (auto rc = gpuLinearRowsEx(blas, transposeWeight,
                                          rowPtrConst(xDev, aneStart, inCols, elemBytes),
                                          gpuWeightsDev, gpuBiasDev,
                                          rowPtrMut(yDev, aneStart, outCols, elemBytes),
                                          dtype, aneRows - aneStart, inCols, outCols,
                                          accumulate, stream)) {
                return rc;
            }
            if (gpuCursor < m) {
                return gpuLinearRowsEx(blas, transposeWeight,
                                       rowPtrConst(xDev, gpuCursor, inCols, elemBytes),
                                       gpuWeightsDev, gpuBiasDev,
                                       rowPtrMut(yDev, gpuCursor, outCols, elemBytes),
                                       dtype, m - gpuCursor, inCols, outCols,
                                       accumulate, stream);
            }
            return hipSuccess;
        }
    }

    if (gpuCursor < m && canSplit) {
        return gpuLinearRowsEx(blas, transposeWeight,
                               rowPtrConst(xDev, gpuCursor, inCols, elemBytes),
                               gpuWeightsDev, gpuBiasDev,
                               rowPtrMut(yDev, gpuCursor, outCols, elemBytes),
                               dtype, m - gpuCursor, inCols, outCols,
                               accumulate, stream);
    }
    return hipSuccess;
}

hipError_t runConcurrentSplit(AneRuntimeProgram* prog, bool transposeWeight,
                              hipblasHandle_t blas,
                              const void* xDev, const void* gpuWeightsDev,
                              const void* gpuBiasDev, void* yDev,
                              hipDataType dtype, size_t m, size_t aneRows,
                              size_t inCols, size_t outCols, bool canSplit,
                              hipStream_t stream) {
    return runConcurrentSplitEx(prog, transposeWeight, blas, xDev, gpuWeightsDev, gpuBiasDev, yDev,
                                dtype, m, aneRows, inCols, outCols, canSplit,
                                /*firstChunkAlreadyKicked=*/false, /*accumulate=*/false, stream);
}

struct CalibResources {
    void* yCalib = nullptr;
    hipEvent_t evStart = nullptr;
    hipEvent_t evStop = nullptr;
    hipStream_t stream = nullptr;
    bool needsSync = false;

    ~CalibResources() {
        if (needsSync) {
            (void)hipStreamSynchronize(stream);
        }
        if (evStart) {
            (void)hipEventDestroy(evStart);
        }
        if (evStop) {
            (void)hipEventDestroy(evStop);
        }
        if (yCalib) {
            (void)hipFree(yCalib);
        }
    }
};

void storeCalibrationDecision(uint64_t progId, size_t m, hipDataType dtype,
                              const AuroraAneSplitDecision& decision) {
    auto& state = calibCache();
    std::lock_guard<std::mutex> lock(state.mu);
    state.entries[CalibCacheKey{progId, m, static_cast<int>(dtype)}] = decision;
}

bool probeAndCacheSplitDecision(AneRuntimeProgram* prog, bool transposeWeight,
                                hipblasHandle_t blas,
                                const void* xDev, const void* gpuWeightsDev,
                                const void* gpuBiasDev, hipDataType dtype,
                                size_t m, size_t inCols, size_t outCols,
                                double defaultShare, hipStream_t stream,
                                AuroraAneSplitDecision& outDecision) {
    const size_t chunkM = prog->chunkM();
    auto alignChunk = [chunkM, m](double share) -> size_t {
        const size_t target = static_cast<size_t>(std::floor(static_cast<double>(m) * share));
        const size_t chunks = std::max<size_t>(1u, target / chunkM);
        return std::min(m - chunkM, chunks * chunkM);
    };

    size_t aneRowsLow = 0;
    size_t aneRowsHigh = 0;
    if (m >= 4u * chunkM) {
        aneRowsLow = alignChunk(0.25);
        aneRowsHigh = alignChunk(0.75);
    } else if (m >= 3u * chunkM) {
        aneRowsLow = chunkM;
        aneRowsHigh = ((m - chunkM) / chunkM) * chunkM;
    } else if (m >= kDefaultMinSplitRows) {
        // Support live 2-point auto-calibration for large chunkM (e.g. 256 or
        // 512 at seq=256/512) using tile-aligned sub-chunk probe points so both
        // H16 split tuning and M5 Max NAX GPU-only protection work at any chunkM.
        const size_t tile = (m >= 4u * kDefaultGpuTile) ? kDefaultGpuTile : 32u;
        auto alignTile = [tile, m](double share) -> size_t {
            const size_t target = static_cast<size_t>(std::floor(static_cast<double>(m) * share));
            const size_t aligned = std::max<size_t>(tile, (target / tile) * tile);
            return std::min(m - tile, aligned);
        };
        aneRowsLow = alignTile(0.25);
        aneRowsHigh = alignTile(0.75);
    }
    if (!(aneRowsLow > 0 && aneRowsLow < aneRowsHigh && aneRowsHigh < m)) {
        return false;
    }

    const size_t elemBytes = dtypeBytes(dtype);
    if (m > std::numeric_limits<size_t>::max() / outCols) {
        return false;
    }
    const size_t outElems = m * outCols;
    if (outElems > std::numeric_limits<size_t>::max() / elemBytes) {
        return false;
    }
    const size_t yBytes = outElems * elemBytes;

    CalibResources res;
    res.stream = stream;
    if (hipMalloc(&res.yCalib, yBytes) != hipSuccess || !res.yCalib) {
        return false;
    }
    if (hipEventCreate(&res.evStart) != hipSuccess ||
        hipEventCreate(&res.evStop) != hipSuccess) {
        return false;
    }

    auto timeMinNs = [&](auto&& fn, double& outNs) -> bool {
        double best = std::numeric_limits<double>::infinity();
        for (int rep = 0; rep < kCalibReps; ++rep) {
            if (hipEventRecord(res.evStart, stream) != hipSuccess) {
                res.needsSync = true;
                return false;
            }
            res.needsSync = true;
            if (fn() != hipSuccess) {
                return false;
            }
            if (hipEventRecord(res.evStop, stream) != hipSuccess) {
                return false;
            }
            if (hipEventSynchronize(res.evStop) != hipSuccess) {
                return false;
            }
            res.needsSync = false;
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, res.evStart, res.evStop) != hipSuccess) {
                return false;
            }
            const double ns = static_cast<double>(ms) * 1.0e6;
            if (ns < best) {
                best = ns;
            }
        }
        outNs = best;
        return std::isfinite(best) && best > 0.0;
    };

    // Untimed warmup to avoid cold GPU pipeline / ANE wakeup skew.
    res.needsSync = true;
    if (gpuLinearRows(blas, transposeWeight, xDev, gpuWeightsDev, gpuBiasDev,
                      res.yCalib, dtype, m, inCols, outCols, stream) != hipSuccess) {
        return false;
    }
    const size_t warmupAneRows = std::min(chunkM, m);
    if (runAneOnlyChunks(prog, xDev, res.yCalib, dtype, warmupAneRows, inCols, outCols,
                         stream) != hipSuccess) {
        return false;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    res.needsSync = false;

    double gpuOnlyNs = 0.0;
    if (!timeMinNs([&]() {
            return gpuLinearRows(blas, transposeWeight, xDev, gpuWeightsDev, gpuBiasDev,
                                 res.yCalib, dtype, m, inCols, outCols, stream);
        }, gpuOnlyNs)) {
        return false;
    }

    auto measurePoint = [&](size_t aneRows, AuroraAneCalibrationPoint& pt) -> bool {
        pt.share = static_cast<double>(aneRows) / static_cast<double>(m);
        if (!timeMinNs([&]() {
                return runAneOnlyChunks(prog, xDev, res.yCalib, dtype, aneRows,
                                        inCols, outCols, stream);
            }, pt.aneNs)) {
            return false;
        }
        if (!timeMinNs([&]() {
                return gpuLinearRows(blas, transposeWeight,
                                     rowPtrConst(xDev, aneRows, inCols, elemBytes),
                                     gpuWeightsDev, gpuBiasDev,
                                     rowPtrMut(res.yCalib, aneRows, outCols, elemBytes),
                                     dtype, m - aneRows, inCols, outCols, stream);
            }, pt.gpuNs)) {
            return false;
        }
        if (!timeMinNs([&]() {
                return runConcurrentSplit(prog, transposeWeight, blas, xDev, gpuWeightsDev,
                                          gpuBiasDev, res.yCalib, dtype, m, aneRows,
                                          inCols, outCols, /*canSplit=*/true, stream);
            }, pt.combinedNs)) {
            return false;
        }
        return !prog->isFaulted();
    };

    AuroraAneCalibrationPoint lowPt{};
    AuroraAneCalibrationPoint highPt{};
    if (!measurePoint(aneRowsLow, lowPt) || !measurePoint(aneRowsHigh, highPt)) {
        return false;
    }

    AuroraAneSplitDecision decision{};
    const hipError_t solveRc =
        auroraAneSolveTwoPointSplit(gpuOnlyNs, &lowPt, &highPt, kAutoCalibMinGain, &decision);
    if (solveRc != hipSuccess) {
        // Never force ANE when both measured split points were slower than GPU-only
        // (protects fast matrix-unit GPUs such as M5 Max NAX against noisy probes).
        if (lowPt.combinedNs > gpuOnlyNs && highPt.combinedNs > gpuOnlyNs) {
            const double bestCombined = std::min(lowPt.combinedNs, highPt.combinedNs);
            decision = AuroraAneSplitDecision{
                0.0, 0.0, bestCombined > 0.0 ? (gpuOnlyNs / bestCombined) : 0.0, 0};
        } else {
            // Store static heuristic fallback so noisy probes do not re-run on every forward call.
            decision = AuroraAneSplitDecision{defaultShare, 0.0, 1.0, 1};
        }
    }

    storeCalibrationDecision(prog->id(), m, dtype, decision);
    outDecision = decision;
    return true;
}

size_t resolveSplitAneRows(AneRuntimeProgram* prog, bool transposeWeight,
                           hipblasHandle_t blas,
                           const void* xDev, const void* gpuWeightsDev,
                           const void* gpuBiasDev, hipDataType dtype,
                           size_t m, size_t inCols, size_t outCols,
                           AuroraAneSplitPolicy policy, double explicitAneShare,
                           bool canSplit, hipStream_t stream) {
    size_t aneRows = m;
    if (!canSplit || policy == AURORA_ANE_SPLIT_FULL_ANE) {
        return aneRows;
    }

    AuroraExternalInteropCaps caps{};
    const int hasGpuMatrixUnits =
        (auroraGetExternalInteropCaps(&caps) == hipSuccess && caps.hasCoopMat16x16x16) ? 1 : 0;
    const double defaultShare =
        auroraAneDefaultTokenShare(prog->chipFamily(), hasGpuMatrixUnits);

    if (policy == AURORA_ANE_SPLIT_AUTO &&
        envFlagDefaultOn("AURORA_ANE_AUTOCALIB") &&
        prog->usesDmaBuf() &&
        m >= kDefaultMinSplitRows) {
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &capture) == hipSuccess &&
            capture == hipStreamCaptureStatusNone) {
            AuroraAneSplitDecision decision{};
            int found = 0;
            getCachedSplitDecision(prog->id(), m, dtype, decision, found);
            if (!found) {
                found = probeAndCacheSplitDecision(
                            prog, transposeWeight, blas, xDev, gpuWeightsDev, gpuBiasDev,
                            dtype, m, inCols, outCols, defaultShare, stream, decision)
                            ? 1
                            : 0;
            }
            if (prog->isFaulted()) {
                return 0u;
            }
            if (found) {
                return decision.useAne
                           ? computeTokenSplitAneRows(prog->usesDmaBuf(),
                                                      AURORA_ANE_SPLIT_EXPLICIT,
                                                      defaultShare, decision.aneShare,
                                                      prog->chunkM(), kDefaultGpuTile,
                                                      kDefaultMinSplitRows, m)
                           : 0u;
            }
        }
    }

    return computeTokenSplitAneRows(prog->usesDmaBuf(), policy, defaultShare,
                                    explicitAneShare, prog->chunkM(),
                                    kDefaultGpuTile, kDefaultMinSplitRows, m);
}

} // namespace

hipError_t gpuLinearRows(hipblasHandle_t blas, bool transposeWeight,
                         const void* xDev, const void* gpuWeightsDev,
                         const void* gpuBiasDev, void* yDev, hipDataType dtype,
                         size_t m, size_t inCols, size_t outCols,
                         hipStream_t stream) {
    return gpuLinearRowsEx(blas, transposeWeight, xDev, gpuWeightsDev, gpuBiasDev, yDev,
                           dtype, m, inCols, outCols, /*accumulate=*/false, stream);
}

void invalidateCalibrationForProgram(uint64_t progId) {
    auto& state = calibCache();
    std::lock_guard<std::mutex> lock(state.mu);
    for (auto it = state.entries.begin(); it != state.entries.end();) {
        if (it->first.progId == progId) {
            it = state.entries.erase(it);
        } else {
            ++it;
        }
    }
}

void clearCalibrationCache() {
    auto& state = calibCache();
    std::lock_guard<std::mutex> lock(state.mu);
    state.entries.clear();
}

void getCachedSplitDecision(uint64_t progId, size_t m, hipDataType dtype,
                            AuroraAneSplitDecision& out, int& outFound) {
    out = AuroraAneSplitDecision{};
    outFound = 0;
    auto& state = calibCache();
    std::lock_guard<std::mutex> lock(state.mu);
    const auto it = state.entries.find(CalibCacheKey{progId, m, static_cast<int>(dtype)});
    if (it != state.entries.end()) {
        out = it->second;
        outFound = 1;
    }
}

hipError_t runSplitLinear(AneRuntimeProgram* prog, bool transposeWeight,
                          hipblasHandle_t blas,
                          const void* xDev, const void* gpuWeightsDev,
                          const void* gpuBiasDev, void* yDev,
                          hipDataType dtype, size_t m,
                          size_t inCols, size_t outCols,
                          AuroraAneSplitPolicy policy, double explicitAneShare,
                          hipStream_t stream) {
    if (m == 0) {
        return hipSuccess;
    }
    if (!xDev || !yDev || !isValidDtype(dtype)) {
        return hipErrorInvalidValue;
    }

    const bool canUseAne = prog && !prog->isFaulted() && policy != AURORA_ANE_SPLIT_GPU_ONLY;
    if (!canUseAne) {
        if (!blas || !gpuWeightsDev) {
            return hipErrorNotSupported;
        }
        return gpuLinearRowsEx(blas, transposeWeight, xDev, gpuWeightsDev, gpuBiasDev, yDev,
                               dtype, m, inCols, outCols, /*accumulate=*/false, stream);
    }

    const bool canSplit = blas != nullptr && gpuWeightsDev != nullptr;
    const size_t aneRows = resolveSplitAneRows(
        prog, transposeWeight, blas, xDev, gpuWeightsDev, gpuBiasDev, dtype, m,
        inCols, outCols, policy, explicitAneShare, canSplit, stream);

    if (aneRows == 0) {
        if (!canSplit) {
            return hipErrorLaunchFailure;
        }
        return gpuLinearRowsEx(blas, transposeWeight, xDev, gpuWeightsDev, gpuBiasDev, yDev,
                               dtype, m, inCols, outCols, /*accumulate=*/false, stream);
    }

    return runConcurrentSplitEx(prog, transposeWeight, blas, xDev, gpuWeightsDev, gpuBiasDev, yDev,
                                dtype, m, aneRows, inCols, outCols, canSplit,
                                /*firstChunkAlreadyKicked=*/false, /*accumulate=*/false, stream);
}

hipError_t kickSplitLinear(AneRuntimeProgram* prog, bool transposeWeight,
                           hipblasHandle_t blas,
                           const void* xDev, const void* gpuWeightsDev,
                           const void* gpuBiasDev, hipDataType dtype, size_t m,
                           size_t inCols, size_t outCols,
                           AuroraAneSplitPolicy policy, double explicitAneShare,
                           hipStream_t stream, AuroraAneSplitState* outState) {
    if (!outState) {
        return hipErrorInvalidValue;
    }
    *outState = AuroraAneSplitState{};
    if (m == 0) {
        outState->magic = kSplitStateMagic;
        outState->tokens = 0;
        outState->inCols = inCols;
        outState->outCols = outCols;
        outState->dtype = dtype;
        outState->stream = stream;
        outState->transposeWeight = transposeWeight ? 1 : 0;
        outState->canSplit = (blas != nullptr && gpuWeightsDev != nullptr) ? 1 : 0;
        outState->active = 1;
        return hipSuccess;
    }
    if (!xDev || !isValidDtype(dtype)) {
        return hipErrorInvalidValue;
    }

    const bool canSplit = blas != nullptr && gpuWeightsDev != nullptr;
    const bool canUseAne = prog && !prog->isFaulted() && policy != AURORA_ANE_SPLIT_GPU_ONLY;
    if (!canUseAne && !canSplit) {
        return hipErrorNotSupported;
    }

    size_t aneRows = 0;
    if (canUseAne) {
        aneRows = resolveSplitAneRows(prog, transposeWeight, blas, xDev, gpuWeightsDev,
                                      gpuBiasDev, dtype, m, inCols, outCols, policy,
                                      explicitAneShare, canSplit, stream);
    }
    if (prog && prog->isFaulted()) {
        if (!canSplit) {
            return hipErrorLaunchFailure;
        }
        aneRows = 0;
    }

    size_t firstChunkRows = 0;
    int kickedFirst = 0;
    if (aneRows > 0) {
        firstChunkRows = std::min(prog->chunkM(), aneRows);
        const hipError_t aneRc = prog->kick(xDev, dtype, firstChunkRows, stream);
        if (aneRc != hipSuccess) {
            if (!canSplit) {
                return aneRc;
            }
            // Fall back cleanly to full GPU in finishSplitLinear().
            aneRows = 0;
            firstChunkRows = 0;
            kickedFirst = 0;
        } else {
            kickedFirst = 1;
        }
    }

    outState->magic = kSplitStateMagic;
    outState->tokens = m;
    outState->inCols = inCols;
    outState->outCols = outCols;
    outState->aneRows = aneRows;
    outState->firstChunkRows = firstChunkRows;
    outState->dtype = dtype;
    outState->stream = stream;
    outState->transposeWeight = transposeWeight ? 1 : 0;
    outState->canSplit = canSplit ? 1 : 0;
    outState->kickedFirst = kickedFirst;
    outState->active = 1;
    return hipSuccess;
}

hipError_t finishSplitLinear(AneRuntimeProgram* prog, AuroraAneSplitState* state,
                             bool expectedTransposeWeight,
                             hipblasHandle_t blas,
                             const void* xDev, const void* gpuWeightsDev,
                             const void* gpuBiasDev, void* yDev,
                             int accumulate, hipStream_t stream) {
    if (!state || state->magic != kSplitStateMagic || state->active == 0) {
        return hipErrorInvalidValue;
    }
    if ((state->transposeWeight != 0) != expectedTransposeWeight) {
        return hipErrorInvalidValue;
    }
    if (state->stream != stream) {
        return hipErrorInvalidValue;
    }
    if (state->tokens == 0) {
        state->active = 0;
        state->stream = nullptr;
        return hipSuccess;
    }
    if (!xDev || !yDev || !isValidDtype(state->dtype)) {
        return hipErrorInvalidValue;
    }
    const bool canSplit = blas != nullptr && gpuWeightsDev != nullptr;
    if (state->aneRows == 0 && !canSplit) {
        return hipErrorNotSupported;
    }
    if (state->kickedFirst != 0 && !prog) {
        return hipErrorInvalidValue;
    }

    const size_t m = state->tokens;
    const size_t inCols = state->inCols;
    const size_t outCols = state->outCols;
    const size_t aneRows = state->aneRows;
    const hipDataType dtype = state->dtype;
    const bool kickedFirst = state->kickedFirst != 0;
    const bool acc = accumulate != 0;
    state->active = 0;
    state->kickedFirst = 0;
    state->stream = nullptr;

    if (aneRows == 0) {
        return gpuLinearRowsEx(blas, expectedTransposeWeight, xDev, gpuWeightsDev, gpuBiasDev,
                               yDev, dtype, m, inCols, outCols, acc, stream);
    }
    return runConcurrentSplitEx(prog, expectedTransposeWeight, blas, xDev, gpuWeightsDev,
                                gpuBiasDev, yDev, dtype, m, aneRows, inCols, outCols, canSplit,
                                kickedFirst, acc, stream);
}

hipError_t abortSplitLinear(AneRuntimeProgram* prog, AuroraAneSplitState* state,
                            hipStream_t /*stream*/) {
    if (!state) {
        return hipErrorInvalidValue;
    }
    if (state->magic != kSplitStateMagic || state->active == 0) {
        return hipSuccess;
    }
    const bool kickedFirst = state->kickedFirst != 0;
    state->active = 0;
    state->kickedFirst = 0;
    state->stream = nullptr;

    if (!kickedFirst || !prog) {
        return hipSuccess;
    }
    return prog->abortPending();
}

} // namespace aurora::ane
