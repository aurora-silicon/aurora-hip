// SPDX-License-Identifier: MIT
// Benchmark harness for Aurora ANE (shared surfaces, multi-output QKV, live
// 2-point auto-calibration, frozen-base LoRA), libaurora_quant (affine Q4/Q8,
// dynamic INT8-activation CoopMat, NVFP4 block-16, sorted grouped MoE), and
// small-M BF16/FP16 hipblasGemmEx.
//
// Build with:
//   cmake --build <build-dir> --target bench_ane_kernels
// Run with:
//   ./bench_ane_kernels [--iters N] [--warmup N] [--quick]
#include <aurora/ane.h>
#include <aurora/interop.h>
#include <aurora/nvfp4.h>
#include <aurora/quant_nax.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                                            \
    do {                                                                                           \
        const hipError_t _rc = (call);                                                             \
        if (_rc != hipSuccess) {                                                                   \
            std::fprintf(stderr, "HIP error at %s:%d: %s -> %s (%d)\n", __FILE__, __LINE__, #call, \
                         hipGetErrorString(_rc), int(_rc));                                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define BLAS_CHECK(call)                                                                           \
    do {                                                                                           \
        const hipblasStatus_t _rc = (call);                                                        \
        if (_rc != HIPBLAS_STATUS_SUCCESS) {                                                       \
            std::fprintf(stderr, "hipBLAS error at %s:%d: %s -> %d\n", __FILE__, __LINE__, #call,  \
                         int(_rc));                                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct Config {
    int iters = 20;
    int warmup = 5;
    bool quick = false;
    bool itersExplicit = false;
    bool warmupExplicit = false;
};

struct TimingResult {
    double gpuMsMedian = 0.0;
    double gpuMsMean = 0.0;
    double wallMsMedian = 0.0;
    double wallMsMean = 0.0;
};

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit DeviceBuffer(size_t nBytes) : bytes(nBytes) {
        HIP_CHECK(hipMalloc(&ptr, std::max<size_t>(1, nBytes)));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), bytes(other.bytes) {
        other.ptr = nullptr;
        other.bytes = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr) {
                (void)hipFree(ptr);
            }
            ptr = other.ptr;
            bytes = other.bytes;
            other.ptr = nullptr;
            other.bytes = 0;
        }
        return *this;
    }
    ~DeviceBuffer() {
        if (ptr) {
            (void)hipFree(ptr);
        }
    }

    void upload(const void* src, size_t nBytes) const {
        if (nBytes > 0) {
            HIP_CHECK(hipMemcpy(ptr, src, nBytes, hipMemcpyHostToDevice));
        }
    }

    void zero() const { HIP_CHECK(hipMemset(ptr, 0, std::max<size_t>(1, bytes))); }
};

uint16_t f32ToBf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

std::vector<float> makeRandomFloats(size_t n, uint32_t seed, float amp = 0.5f) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        seed = 1664525u * seed + 1013904223u;
        out[i] = (static_cast<float>(seed >> 8) / 8388608.0f - 1.0f) * amp;
    }
    return out;
}

std::vector<uint8_t> packDtype(const std::vector<float>& src, hipDataType dtype) {
    std::vector<uint8_t> out;
    if (dtype == HIP_R_32F) {
        out.resize(src.size() * sizeof(float));
        std::memcpy(out.data(), src.data(), out.size());
    } else if (dtype == HIP_R_16F) {
        out.resize(src.size() * sizeof(__half));
        auto* dst = reinterpret_cast<__half*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = __float2half_rn(src[i]);
        }
    } else {
        out.resize(src.size() * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < src.size(); ++i) {
            dst[i] = f32ToBf16(src[i]);
        }
    }
    return out;
}

const char* dtypeName(hipDataType dtype) {
    switch (dtype) {
    case HIP_R_32F:
        return "fp32";
    case HIP_R_16F:
        return "fp16";
    case HIP_R_16BF:
        return "bf16";
    default:
        return "unknown";
    }
}

const char* quantName(AuroraAneQuant q) {
    switch (q) {
    case AURORA_ANE_QUANT_FP16:
        return "fp16";
    case AURORA_ANE_QUANT_INT8:
        return "int8";
    case AURORA_ANE_QUANT_INT4:
        return "int4";
    default:
        return "unknown";
    }
}

double median(std::vector<double> vals) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const size_t mid = vals.size() / 2;
    if ((vals.size() & 1u) != 0) {
        return vals[mid];
    }
    return 0.5 * (vals[mid - 1] + vals[mid]);
}

double mean(const std::vector<double>& vals) {
    if (vals.empty()) {
        return 0.0;
    }
    return std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
}

double computeTflops(double flops, double ms) {
    if (ms <= 0.0) {
        return 0.0;
    }
    return flops / (ms * 1e9);
}

template <class Fn>
TimingResult runBenchmark(hipStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    hipEvent_t startEvt{};
    hipEvent_t stopEvt{};
    HIP_CHECK(hipEventCreate(&startEvt));
    HIP_CHECK(hipEventCreate(&stopEvt));

    std::vector<double> gpuMs;
    std::vector<double> wallMs;
    gpuMs.reserve(static_cast<size_t>(iters));
    wallMs.reserve(static_cast<size_t>(iters));

    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        HIP_CHECK(hipEventRecord(startEvt, stream));
        fn();
        HIP_CHECK(hipEventRecord(stopEvt, stream));
        HIP_CHECK(hipEventSynchronize(stopEvt));
        const auto t1 = std::chrono::steady_clock::now();

        float elapsed = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&elapsed, startEvt, stopEvt));
        gpuMs.push_back(static_cast<double>(elapsed));
        wallMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    HIP_CHECK(hipEventDestroy(stopEvt));
    HIP_CHECK(hipEventDestroy(startEvt));

    TimingResult res{};
    res.gpuMsMedian = median(gpuMs);
    res.gpuMsMean = mean(gpuMs);
    res.wallMsMedian = median(wallMs);
    res.wallMsMean = mean(wallMs);
    return res;
}

void runGpuGemmRowMajor(hipblasHandle_t blas, const void* xDev, const void* wDev, void* yDev,
                        hipDataType dtype, int m, int k, int n) {
    // Row-major Y[M, N] = X[M, K] @ W[N, K]^T == col-major C[N, M] = W^T[N, K] @ X[K, M].
    const float alpha = 1.0f;
    const float beta = 0.0f;
    BLAS_CHECK(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &alpha, wDev, dtype, k,
                             xDev, dtype, k, &beta, yDev, dtype, n, HIPBLAS_COMPUTE_32F,
                             HIPBLAS_GEMM_DEFAULT));
}

void printUsage(const char* prog) {
    std::printf("Usage: %s [--iters N] [--warmup N] [--quick]\n"
                "  --iters N   Measured iterations per kernel (default: 20, quick: 6)\n"
                "  --warmup N  Warmup iterations per kernel (default: 5, quick: 2)\n"
                "  --quick     Use smaller matrix shapes and fewer iterations\n",
                prog);
}

Config parseArgs(int argc, char** argv) {
    Config cfg{};
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--quick") {
            cfg.quick = true;
        } else if (arg == "--iters" && i + 1 < argc) {
            cfg.iters = std::max(1, std::atoi(argv[++i]));
            cfg.itersExplicit = true;
        } else if (arg == "--warmup" && i + 1 < argc) {
            cfg.warmup = std::max(0, std::atoi(argv[++i]));
            cfg.warmupExplicit = true;
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            printUsage(argv[0]);
            std::exit(2);
        }
    }
    if (cfg.quick) {
        if (!cfg.itersExplicit) {
            cfg.iters = 6;
        }
        if (!cfg.warmupExplicit) {
            cfg.warmup = 2;
        }
    }
    return cfg;
}

void printDeviceSummary() {
    hipDeviceProp_t props{};
    HIP_CHECK(hipGetDeviceProperties(&props, 0));

    AuroraExternalInteropCaps icaps{};
    const hipError_t icapsRc = auroraGetExternalInteropCaps(&icaps);

    AuroraAneDeviceInfo aneInfo{};
    const hipError_t aneRc = auroraAneGetDeviceInfo(&aneInfo);

    std::printf("=== Device Summary ===\n");
    std::printf("gpu_name=%s coop_mask=0x%x subgroup_size=%d\n", props.name, props.coopMatMask,
                props.warpSize);
    if (icapsRc == hipSuccess) {
        std::printf("interop: has_dmabuf=%d has_pageable_device_local=%d "
                    "has_sync_file_import=%d has_sync_file_export=%d "
                    "has_ext_mem_host=%d coop_bf16_8=%d coop_fp16_8=%d "
                    "coop_i8_16=%d coop_16=%d\n",
                    icaps.hasDmaBuf, icaps.hasPageableDeviceLocalMemory, icaps.hasSyncFileImport,
                    icaps.hasSyncFileExport, icaps.hasExternalMemoryHost,
                    icaps.hasCoopMatBf16_8x8x8, icaps.hasCoopMatFp16_8x8x8,
                    icaps.hasCoopMatInt8_16x16x16, icaps.hasCoopMat16x16x16);
    } else {
        std::printf("interop: query_failed=%s (%d)\n", hipGetErrorString(icapsRc), int(icapsRc));
    }
    if (aneRc == hipSuccess) {
        std::printf("ane: available=%d compiled_with_lily_ane=%d device=%s abi=%u "
                    "chip=H%u tiles=%u dmabuf_sync=%d ext_surfaces=%d drops_replay=%d\n",
                    aneInfo.available, aneInfo.compiledWithLilyAne,
                    aneInfo.devicePath[0] ? aneInfo.devicePath : "none", aneInfo.abiVersion,
                    aneInfo.chipFamily, aneInfo.tileCount, aneInfo.supportsDmaBufSync,
                    aneInfo.supportsExternalSurfaces, aneInfo.dropsReplaySnapshot);
    } else {
        std::printf("ane: query_failed=%s (%d)\n", hipGetErrorString(aneRc), int(aneRc));
    }
#ifdef AURORA_HAS_LILY_ANE
    std::printf("build: AURORA_HAS_LILY_ANE=1\n");
#else
    std::printf("build: AURORA_HAS_LILY_ANE=0\n");
#endif
    const char* coopM8Env = std::getenv("AURORA_HIP_COOP_M8_SMALL");
    const char* autoCalibEnv = std::getenv("AURORA_ANE_AUTOCALIB");
    std::printf("env: AURORA_HIP_COOP_M8_SMALL=%s AURORA_ANE_AUTOCALIB=%s\n\n",
                coopM8Env ? coopM8Env : "(unset)", autoCalibEnv ? autoCalibEnv : "(unset)");
}

void benchSection1AneLinear(const Config& cfg, hipblasHandle_t blas, hipStream_t stream) {
    std::printf("=== Section 1: ANE vs GPU Linear & Live 2-Point Auto-Calibration ===\n");
    if (!auroraAneAvailable()) {
        std::printf("[skip] ANE unavailable on this host\n\n");
        return;
    }

    struct Shape {
        size_t m;
        size_t k;
        size_t n;
    };
    const std::vector<Shape> shapes = cfg.quick
                                          ? std::vector<Shape>{{256, 1024, 1024}}
                                          : std::vector<Shape>{{256, 2048, 2048},
                                                               {512, 2048, 2048}};
    const size_t chunkM = 64;
    const hipDataType dtype = HIP_R_16F;
    const AuroraAneQuant quants[] = {AURORA_ANE_QUANT_FP16, AURORA_ANE_QUANT_INT8};

    std::printf("%-14s %-6s %10s %10s %10s %10s %10s %10s %8s %8s %8s %7s %8s\n", "shape",
                "quant", "gpu_ms", "gpu_wall", "ane_ms", "ane_wall", "auto_ms", "auto_wall",
                "share", "u_cont", "pred_gn", "use_ane", "speedup");

    for (const auto& s : shapes) {
        const auto hX = packDtype(makeRandomFloats(s.m * s.k, 101u), dtype);
        const auto hW = packDtype(makeRandomFloats(s.n * s.k, 202u), dtype);
        DeviceBuffer dX(hX.size());
        DeviceBuffer dW(hW.size());
        DeviceBuffer dY(s.m * s.n * sizeof(__half));
        dX.upload(hX.data(), hX.size());
        dW.upload(hW.data(), hW.size());
        dY.zero();

        const TimingResult gpuT = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
            runGpuGemmRowMajor(blas, dX.ptr, dW.ptr, dY.ptr, dtype, int(s.m), int(s.k), int(s.n));
        });

        char shapeBuf[32];
        std::snprintf(shapeBuf, sizeof(shapeBuf), "%zux%zux%zu", s.m, s.k, s.n);

        for (AuroraAneQuant q : quants) {
            auroraAneLinear_t lin = nullptr;
            const hipError_t crc =
                auroraAneLinearCreate(chunkM, s.k, s.n, hW.data(), nullptr, dtype, q, &lin);
            if (crc != hipSuccess || !lin) {
                std::printf("%-14s %-6s [skip: create failed %s (%d)]\n", shapeBuf, quantName(q),
                            hipGetErrorString(crc), int(crc));
                continue;
            }

            const TimingResult aneT = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
                HIP_CHECK(auroraAneLinearForward(lin, blas, dX.ptr, dW.ptr, nullptr, dY.ptr, dtype,
                                                 s.m, AURORA_ANE_SPLIT_FULL_ANE, 1.0, stream));
            });

            auroraAneClearCalibrationCache();
            const int autoWarmup = std::max(cfg.warmup, 3);
            const TimingResult autoT = runBenchmark(stream, autoWarmup, cfg.iters, [&]() {
                HIP_CHECK(auroraAneLinearForward(lin, blas, dX.ptr, dW.ptr, nullptr, dY.ptr, dtype,
                                                 s.m, AURORA_ANE_SPLIT_AUTO, 0.0, stream));
            });

            AuroraAneSplitDecision dec{};
            int found = 0;
            const hipError_t drc =
                auroraAneGetCachedSplitDecision(lin, s.m, dtype, &dec, &found);
            const double share = (drc == hipSuccess && found) ? dec.aneShare : -1.0;
            const double uCont = (drc == hipSuccess && found) ? dec.contentionFactor : -1.0;
            const double predGain = (drc == hipSuccess && found) ? dec.predictedGain : -1.0;
            const int useAne = (drc == hipSuccess && found) ? dec.useAne : -1;
            const double speedup =
                (autoT.wallMsMedian > 0.0) ? (gpuT.wallMsMedian / autoT.wallMsMedian) : 0.0;

            std::printf("%-14s %-6s %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f %8.3f %8.3f %8.3f "
                        "%7d %7.3fx\n",
                        shapeBuf, quantName(q), gpuT.gpuMsMedian, gpuT.wallMsMedian,
                        aneT.gpuMsMedian, aneT.wallMsMedian, autoT.gpuMsMedian, autoT.wallMsMedian,
                        share, uCont, predGain, useAne, speedup);

            auroraAneLinearDestroy(lin);
        }
    }
    std::printf("\n");
}

void benchSection2MultiLinearAndShared(const Config& cfg, hipStream_t stream) {
    std::printf("=== Section 2: Fused AneMultiLinear QKV vs 3x Separate AneLinear ===\n");
    if (!auroraAneAvailable()) {
        std::printf("[skip] ANE unavailable on this host\n\n");
        return;
    }

    const size_t chunkM = 64;
    const size_t m = chunkM;
    const size_t k = 1024;
    const size_t outs[3] = {1024, 256, 256};
    const hipDataType dtype = HIP_R_16F;

    const auto hX = packDtype(makeRandomFloats(m * k, 303u), dtype);
    const auto hQ = packDtype(makeRandomFloats(outs[0] * k, 404u), dtype);
    const auto hK = packDtype(makeRandomFloats(outs[1] * k, 505u), dtype);
    const auto hV = packDtype(makeRandomFloats(outs[2] * k, 606u), dtype);

    DeviceBuffer dX(hX.size());
    DeviceBuffer dQ(m * outs[0] * sizeof(__half));
    DeviceBuffer dK(m * outs[1] * sizeof(__half));
    DeviceBuffer dV(m * outs[2] * sizeof(__half));
    dX.upload(hX.data(), hX.size());
    dQ.zero();
    dK.zero();
    dV.zero();
    void* const yDevs[3] = {dQ.ptr, dK.ptr, dV.ptr};

    AuroraAneProjectionSpec specs[3]{};
    specs[0] = {outs[0], hQ.data(), nullptr};
    specs[1] = {outs[1], hK.data(), nullptr};
    specs[2] = {outs[2], hV.data(), nullptr};

    auroraAneMultiLinear_t multi = nullptr;
    const hipError_t mrc =
        auroraAneMultiLinearCreate(chunkM, k, 3, specs, dtype, nullptr, nullptr, &multi);
    const bool multiOk = (mrc == hipSuccess && multi != nullptr);
    if (!multiOk) {
        std::printf("[note: fused 3-output multi-linear unavailable (%s); measuring 3x separate + shared surface]\n",
                    hipGetErrorString(mrc));
    }

    auroraAneLinear_t sep[3] = {nullptr, nullptr, nullptr};
    bool sepOk = true;
    for (int i = 0; i < 3; ++i) {
        const hipError_t rc = auroraAneLinearCreate(chunkM, k, outs[i], specs[i].weightsHost,
                                                    nullptr, dtype, AURORA_ANE_QUANT_FP16, &sep[i]);
        if (rc != hipSuccess || !sep[i]) {
            std::printf("[skip: separate linear[%d] create failed %s (%d)]\n", i,
                        hipGetErrorString(rc), int(rc));
            sepOk = false;
            break;
        }
    }

    if (sepOk) {
        const TimingResult sepT = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
            for (int i = 0; i < 3; ++i) {
                HIP_CHECK(auroraAneLinearKick(sep[i], dX.ptr, dtype, m, stream));
                HIP_CHECK(auroraAneLinearFinish(sep[i], yDevs[i], dtype, m, 0, stream));
            }
        });

        const size_t sepBytes = auroraAneLinearResidentBytes(sep[0]) +
                                auroraAneLinearResidentBytes(sep[1]) +
                                auroraAneLinearResidentBytes(sep[2]);
        std::printf("shape=chunkM=%zu,K=%zu,outs=[%zu,%zu,%zu] dmabuf=%d\n", chunkM, k, outs[0],
                    outs[1], outs[2],
                    multiOk ? auroraAneMultiLinearUsesDmaBuf(multi)
                            : auroraAneLinearUsesDmaBuf(sep[0]));
        std::printf("%-16s %10s %10s %14s\n", "mode", "gpu_ms", "wall_ms", "resident_bytes");
        if (multiOk) {
            const TimingResult fusedT = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
                HIP_CHECK(auroraAneMultiLinearKick(multi, dX.ptr, dtype, m, stream));
                HIP_CHECK(auroraAneMultiLinearFinish(multi, yDevs, dtype, m, 0, stream));
            });
            const double speedup =
                (fusedT.wallMsMedian > 0.0) ? (sepT.wallMsMedian / fusedT.wallMsMedian) : 0.0;
            const size_t multiBytes = auroraAneMultiLinearResidentBytes(multi);
            std::printf("%-16s %10.4f %10.4f %14zu\n", "fused_qkv", fusedT.gpuMsMedian,
                        fusedT.wallMsMedian, multiBytes);
            std::printf("%-16s %10.4f %10.4f %14zu\n", "3x_separate", sepT.gpuMsMedian,
                        sepT.wallMsMedian, sepBytes);
            std::printf("fused_speedup=%.3fx\n", speedup);
        } else {
            std::printf("%-16s %10.4f %10.4f %14zu\n", "3x_separate", sepT.gpuMsMedian,
                        sepT.wallMsMedian, sepBytes);
        }

        // Shared external input surface resident-byte savings check.
        const size_t inSurfBytes = auroraAneSurfaceAllocBytes(k, chunkM);
        auroraAneSharedSurface_t sharedIn = nullptr;
        const hipError_t ssrc = auroraAneSharedSurfaceCreate(inSurfBytes, &sharedIn);
        if (ssrc == hipSuccess && sharedIn) {
            auroraAneLinear_t sh[3] = {nullptr, nullptr, nullptr};
            bool shOk = true;
            for (int i = 0; i < 3; ++i) {
                const hipError_t rc = auroraAneLinearCreateShared(
                    chunkM, k, outs[i], specs[i].weightsHost, nullptr, dtype,
                    AURORA_ANE_QUANT_FP16, sharedIn, nullptr, &sh[i]);
                if (rc != hipSuccess || !sh[i]) {
                    shOk = false;
                    break;
                }
            }
            if (shOk) {
                const size_t shSumBytes = auroraAneLinearResidentBytes(sh[0]) +
                                          auroraAneLinearResidentBytes(sh[1]) +
                                          auroraAneLinearResidentBytes(sh[2]);
                const size_t sharedTotal =
                    shSumBytes + auroraAneSharedSurfaceSizeBytes(sharedIn);
                const long long saved = static_cast<long long>(sepBytes) -
                                        static_cast<long long>(sharedTotal);
                const double pct =
                    sepBytes > 0 ? (100.0 * static_cast<double>(saved) / double(sepBytes)) : 0.0;
                std::printf("shared_in_surface: dedicated_bytes=%zu shared_bytes=%zu "
                            "shared_in_bytes=%zu saved_bytes=%lld (%.2f%%)\n",
                            sepBytes, sharedTotal, auroraAneSharedSurfaceSizeBytes(sharedIn), saved,
                            pct);
            } else {
                std::printf("shared_in_surface: [skip: createShared unavailable]\n");
            }
            for (int i = 0; i < 3; ++i) {
                if (sh[i]) {
                    auroraAneLinearDestroy(sh[i]);
                }
            }
            auroraAneSharedSurfaceDestroy(sharedIn);
        } else {
            std::printf("shared_in_surface: [skip: %s (%d)]\n", hipGetErrorString(ssrc),
                        int(ssrc));
        }
    }

    for (int i = 0; i < 3; ++i) {
        if (sep[i]) {
            auroraAneLinearDestroy(sep[i]);
        }
    }
    auroraAneMultiLinearDestroy(multi);
    std::printf("\n");
}

void benchSection3FrozenLora(const Config& cfg, hipblasHandle_t blas, hipStream_t stream) {
    std::printf("=== Section 3: AneFrozenLoraLinear Forward + Backward-dX ===\n");
    if (!auroraAneAvailable()) {
        std::printf("[skip] ANE unavailable on this host\n\n");
        return;
    }

    const size_t m = cfg.quick ? 256 : 512;
    const size_t k = cfg.quick ? 1024 : 2048;
    const size_t n = cfg.quick ? 1024 : 2048;
    const size_t chunkM = 64;
    const hipDataType dtype = HIP_R_16F;

    const auto hX = packDtype(makeRandomFloats(m * k, 707u), dtype);
    const auto hW = packDtype(makeRandomFloats(n * k, 808u), dtype);
    const auto hDy = packDtype(makeRandomFloats(m * n, 909u), dtype);

    DeviceBuffer dX(hX.size());
    DeviceBuffer dW(hW.size());
    DeviceBuffer dY(m * n * sizeof(__half));
    DeviceBuffer dDy(hDy.size());
    DeviceBuffer dDx(m * k * sizeof(__half));
    dX.upload(hX.data(), hX.size());
    dW.upload(hW.data(), hW.size());
    dDy.upload(hDy.data(), hDy.size());
    dY.zero();
    dDx.zero();

    auroraAneFrozenLinear_t fl = nullptr;
    const hipError_t crc = auroraAneFrozenLinearCreate(
        chunkM, k, n, hW.data(), nullptr, dtype, AURORA_ANE_QUANT_FP16, 1, 64, &fl);
    if (crc != hipSuccess || !fl) {
        std::printf("[skip: frozen linear create failed %s (%d)]\n\n", hipGetErrorString(crc),
                    int(crc));
        return;
    }

    const TimingResult fwdGpu = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
        HIP_CHECK(auroraAneFrozenLinearForward(fl, blas, dX.ptr, dW.ptr, nullptr, dY.ptr, dtype, m,
                                               AURORA_ANE_SPLIT_GPU_ONLY, 0.0, stream));
    });
    const TimingResult fwdSplit = runBenchmark(stream, std::max(cfg.warmup, 3), cfg.iters, [&]() {
        HIP_CHECK(auroraAneFrozenLinearForward(fl, blas, dX.ptr, dW.ptr, nullptr, dY.ptr, dtype, m,
                                               AURORA_ANE_SPLIT_AUTO, 0.0, stream));
    });

    const TimingResult bwdGpu = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
        HIP_CHECK(auroraAneFrozenLinearBackwardInput(fl, blas, dDy.ptr, dW.ptr, dDx.ptr, dtype, m,
                                                     AURORA_ANE_SPLIT_GPU_ONLY, 0.0, stream));
    });
    const TimingResult bwdSplit = runBenchmark(stream, std::max(cfg.warmup, 3), cfg.iters, [&]() {
        HIP_CHECK(auroraAneFrozenLinearBackwardInput(fl, blas, dDy.ptr, dW.ptr, dDx.ptr, dtype, m,
                                                     AURORA_ANE_SPLIT_AUTO, 0.0, stream));
    });

    std::printf("shape=%zux%zux%zu chunkM=%zu dtype=%s\n", m, k, n, chunkM, dtypeName(dtype));
    std::printf("%-10s %10s %10s %10s %10s %8s\n", "op", "gpu_ms", "gpu_wall", "split_ms",
                "spl_wall", "speedup");
    std::printf("%-10s %10.4f %10.4f %10.4f %10.4f %7.3fx\n", "forward", fwdGpu.gpuMsMedian,
                fwdGpu.wallMsMedian, fwdSplit.gpuMsMedian, fwdSplit.wallMsMedian,
                fwdSplit.wallMsMedian > 0.0 ? fwdGpu.wallMsMedian / fwdSplit.wallMsMedian : 0.0);
    std::printf("%-10s %10.4f %10.4f %10.4f %10.4f %7.3fx\n\n", "bwd_dx", bwdGpu.gpuMsMedian,
                bwdGpu.wallMsMedian, bwdSplit.gpuMsMedian, bwdSplit.wallMsMedian,
                bwdSplit.wallMsMedian > 0.0 ? bwdGpu.wallMsMedian / bwdSplit.wallMsMedian : 0.0);

    auroraAneFrozenLinearDestroy(fl);
}

void benchSection4QuantAndMoe(const Config& cfg, hipStream_t stream) {
    std::printf("=== Section 4: Quantized Linear & MoE (libaurora_quant) ===\n");
    const int64_t k = cfg.quick ? 1024 : 2048;
    const int64_t n = cfg.quick ? 1024 : 2048;
    const hipDataType dtype = HIP_R_16F;

    const auto hW = packDtype(makeRandomFloats(size_t(n) * size_t(k), 1111u), dtype);
    DeviceBuffer dW(hW.size());
    dW.upload(hW.data(), hW.size());

    std::printf("%-20s %6s %10s %10s %10s\n", "kernel", "M", "gpu_ms", "wall_ms", "tflops");

    // 4a. Affine Q4 / Q8
    const int64_t affineMs[] = {1, 8, 16, 64};
    const int groupSize = 64;
    for (int bits : {4, 8}) {
        const size_t wordsPerRow = size_t(k) / size_t(32 / bits);
        const size_t groupsPerRow = size_t(k) / size_t(groupSize);
        DeviceBuffer dPacked(size_t(n) * wordsPerRow * sizeof(uint32_t));
        DeviceBuffer dScales(size_t(n) * groupsPerRow * sizeof(float));
        DeviceBuffer dBiases(size_t(n) * groupsPerRow * sizeof(float));
        HIP_CHECK(auroraAffineQuantize(dW.ptr, static_cast<uint32_t*>(dPacked.ptr),
                                       static_cast<float*>(dScales.ptr),
                                       static_cast<float*>(dBiases.ptr), dtype, n, k, bits,
                                       groupSize, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        const char* label = bits == 4 ? "affine_q4_g64" : "affine_q8_g64";
        for (int64_t m : affineMs) {
            const auto hX = packDtype(makeRandomFloats(size_t(m) * size_t(k), 2222u + uint32_t(m)),
                                      dtype);
            DeviceBuffer dX(hX.size());
            DeviceBuffer dY(size_t(m) * size_t(n) * sizeof(__half));
            dX.upload(hX.data(), hX.size());
            dY.zero();

            const TimingResult t = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
                HIP_CHECK(auroraLinearAffineForward(
                    dX.ptr, static_cast<const uint32_t*>(dPacked.ptr),
                    static_cast<const float*>(dScales.ptr), static_cast<const float*>(dBiases.ptr),
                    nullptr, dY.ptr, dtype, m, n, k, bits, groupSize, stream));
            });
            const double flops = 2.0 * double(m) * double(n) * double(k);
            std::printf("%-20s %6lld %10.4f %10.4f %10.3f\n", label, static_cast<long long>(m),
                        t.gpuMsMedian, t.wallMsMedian, computeTflops(flops, t.gpuMsMedian));
        }
    }

    // 4b. Dynamic INT8 activation GEMM
    {
        const int i8Group = 32;
        const size_t groupsPerRow = size_t(k) / size_t(i8Group);
        DeviceBuffer dWi8(size_t(n) * size_t(k) * sizeof(int8_t));
        DeviceBuffer dWscales(size_t(n) * groupsPerRow * sizeof(float));
        HIP_CHECK(auroraQuantizeInt8Symmetric(dW.ptr, static_cast<int8_t*>(dWi8.ptr),
                                              static_cast<float*>(dWscales.ptr), dtype, n, k,
                                              i8Group, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        const int64_t i8Ms[] = {16, 64};
        for (int64_t m : i8Ms) {
            const auto hX = packDtype(makeRandomFloats(size_t(m) * size_t(k), 3333u + uint32_t(m)),
                                      dtype);
            DeviceBuffer dX(hX.size());
            DeviceBuffer dY(size_t(m) * size_t(n) * sizeof(__half));
            dX.upload(hX.data(), hX.size());
            dY.zero();

            const TimingResult t = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
                HIP_CHECK(auroraLinearInt8ActForward(
                    dX.ptr, static_cast<const int8_t*>(dWi8.ptr),
                    static_cast<const float*>(dWscales.ptr), nullptr, dY.ptr, dtype, m, n, k,
                    i8Group, stream));
            });
            const double flops = 2.0 * double(m) * double(n) * double(k);
            std::printf("%-20s %6lld %10.4f %10.4f %10.3f\n", "int8_act_g32",
                        static_cast<long long>(m), t.gpuMsMedian, t.wallMsMedian,
                        computeTflops(flops, t.gpuMsMedian));
        }
    }

    // 4c. NVFP4 block-16 linear forward
    {
        DeviceBuffer dPacked(size_t(n) * (size_t(k) / 8) * sizeof(uint32_t));
        DeviceBuffer dScales(size_t(n) * (size_t(k) / 16) * sizeof(uint8_t));
        HIP_CHECK(auroraNvfp4Quantize(dW.ptr, static_cast<uint32_t*>(dPacked.ptr),
                                      static_cast<uint8_t*>(dScales.ptr), dtype, n, k, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        const int64_t nvfp4Ms[] = {1, 8, 16, 64};
        for (int64_t m : nvfp4Ms) {
            const auto hX = packDtype(makeRandomFloats(size_t(m) * size_t(k), 4444u + uint32_t(m)),
                                      dtype);
            DeviceBuffer dX(hX.size());
            DeviceBuffer dY(size_t(m) * size_t(n) * sizeof(__half));
            dX.upload(hX.data(), hX.size());
            dY.zero();

            const TimingResult t = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
                HIP_CHECK(auroraLinearNvfp4Forward(dX.ptr,
                                                   static_cast<const uint32_t*>(dPacked.ptr),
                                                   static_cast<const uint8_t*>(dScales.ptr),
                                                   nullptr, dY.ptr, dtype, m, n, k, stream));
            });
            const double flops = 2.0 * double(m) * double(n) * double(k);
            std::printf("%-20s %6lld %10.4f %10.4f %10.3f\n", "nvfp4_b16",
                        static_cast<long long>(m), t.gpuMsMedian, t.wallMsMedian,
                        computeTflops(flops, t.gpuMsMedian));
        }
    }

    // 4d. Two-bucket sorted grouped MoE (32 experts, mixed small + wide buckets)
    {
        const int numExperts = 32;
        const int moeK = cfg.quick ? 512 : 1024;
        const int moeN = cfg.quick ? 512 : 1024;
        const int smallThreshold = 16;
        std::vector<int32_t> offsets(static_cast<size_t>(numExperts + 1), 0);
        const int pattern[8] = {1, 2, 4, 8, 24, 32, 48, 64};
        for (int e = 0; e < numExperts; ++e) {
            offsets[static_cast<size_t>(e + 1)] =
                offsets[static_cast<size_t>(e)] + pattern[e & 7];
        }
        const int totalTokens = offsets.back();

        const auto hA = packDtype(makeRandomFloats(size_t(totalTokens) * size_t(moeK), 5555u),
                                  dtype);
        const auto hB = packDtype(
            makeRandomFloats(size_t(numExperts) * size_t(moeN) * size_t(moeK), 6666u, 0.25f),
            dtype);
        DeviceBuffer dA(hA.size());
        DeviceBuffer dB(hB.size());
        DeviceBuffer dC(size_t(totalTokens) * size_t(moeN) * sizeof(__half));
        DeviceBuffer dOff(offsets.size() * sizeof(int32_t));
        dA.upload(hA.data(), hA.size());
        dB.upload(hB.data(), hB.size());
        dOff.upload(offsets.data(), offsets.size() * sizeof(int32_t));
        dC.zero();

        const TimingResult t = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
            HIP_CHECK(auroraMoeSortedGroupedGemm(dA.ptr, dB.ptr, dC.ptr,
                                                 static_cast<const int32_t*>(dOff.ptr), dtype,
                                                 numExperts, moeK, moeN, 1.0f, 0.0f,
                                                 smallThreshold, stream));
        });
        const double flops = 2.0 * double(totalTokens) * double(moeN) * double(moeK);
        std::printf("%-20s %6d %10.4f %10.4f %10.3f  (E=%d K=%d N=%d thr=%d)\n", "moe_sorted_e32",
                    totalTokens, t.gpuMsMedian, t.wallMsMedian,
                    computeTflops(flops, t.gpuMsMedian), numExperts, moeK, moeN, smallThreshold);
    }

    std::printf("\n");
}

void benchSection5SmallMGemm(const Config& cfg, hipblasHandle_t blas, hipStream_t stream) {
    std::printf("=== Section 5: Small-M BF16/FP16 GEMM (hipblasGemmEx) ===\n");
    const int k = cfg.quick ? 1024 : 2048;
    const int n = cfg.quick ? 1024 : 2048;
    const int ms[] = {4, 8, 12, 16};
    const hipDataType dtypes[] = {HIP_R_16BF, HIP_R_16F};

    std::printf("%-8s %6s %6s %6s %10s %10s %10s\n", "dtype", "M", "K", "N", "gpu_ms", "wall_ms",
                "tflops");
    for (hipDataType dt : dtypes) {
        const auto hW = packDtype(makeRandomFloats(size_t(n) * size_t(k), 7777u), dt);
        DeviceBuffer dW(hW.size());
        dW.upload(hW.data(), hW.size());

        for (int m : ms) {
            const auto hX = packDtype(makeRandomFloats(size_t(m) * size_t(k), 8888u + uint32_t(m)),
                                      dt);
            DeviceBuffer dX(hX.size());
            DeviceBuffer dY(size_t(m) * size_t(n) * sizeof(uint16_t));
            dX.upload(hX.data(), hX.size());
            dY.zero();

            const TimingResult t = runBenchmark(stream, cfg.warmup, cfg.iters, [&]() {
                runGpuGemmRowMajor(blas, dX.ptr, dW.ptr, dY.ptr, dt, m, k, n);
            });
            const double flops = 2.0 * double(m) * double(n) * double(k);
            std::printf("%-8s %6d %6d %6d %10.4f %10.4f %10.3f\n", dtypeName(dt), m, k, n,
                        t.gpuMsMedian, t.wallMsMedian, computeTflops(flops, t.gpuMsMedian));
        }
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    const Config cfg = parseArgs(argc, argv);
    std::printf("bench_ane_kernels: iters=%d warmup=%d quick=%d\n\n", cfg.iters, cfg.warmup,
                cfg.quick ? 1 : 0);

    printDeviceSummary();

    hipStream_t stream{};
    HIP_CHECK(hipStreamCreate(&stream));

    hipblasHandle_t blas{};
    BLAS_CHECK(hipblasCreate(&blas));
    BLAS_CHECK(hipblasSetStream(blas, stream));

    benchSection1AneLinear(cfg, blas, stream);
    benchSection2MultiLinearAndShared(cfg, stream);
    benchSection3FrozenLora(cfg, blas, stream);
    benchSection4QuantAndMoe(cfg, stream);
    benchSection5SmallMGemm(cfg, blas, stream);

    BLAS_CHECK(hipblasDestroy(blas));
    HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
