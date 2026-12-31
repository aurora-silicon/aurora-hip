// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <hip/hip_runtime.h>
#include <hip/library_types.h>
#include <hipblas/hipblas.h>
extern "C" {
#else
typedef int hipError_t;
typedef int hipDataType;
typedef struct ihipStream_t* hipStream_t;
typedef void* hipblasHandle_t;
enum { HIP_R_32F = 0, HIP_R_16F = 2, HIP_R_16BF = 14 };
#endif

// Apple Neural Engine (accel/ane ABI v3) acceleration library for Aurora HIP,
// powered by Aurora Lily's pure-Rust H16/H17 HWX compiler (`liblily_ane`),
// zero-copy Vulkan DMA-BUF + SYNC_FILE interop, and analytical GPU+ANE
// bandwidth-contention splitting.

typedef enum AuroraAneQuant {
    AURORA_ANE_QUANT_FP16 = 0,
    AURORA_ANE_QUANT_INT8 = 1,
    AURORA_ANE_QUANT_INT4 = 2,
} AuroraAneQuant;

typedef enum AuroraAneSplitPolicy {
    AURORA_ANE_SPLIT_AUTO = 0,
    AURORA_ANE_SPLIT_FULL_ANE = 1,
    AURORA_ANE_SPLIT_GPU_ONLY = 2,
    AURORA_ANE_SPLIT_EXPLICIT = 3,
} AuroraAneSplitPolicy;

typedef struct AuroraAneDeviceInfo {
    int available;
    int compiledWithLilyAne;
    char devicePath[256];
    uint32_t abiVersion;
    uint32_t chipFamily; /* 16 = H16 (M4), 17 = H17 (M5) */
    uint32_t tileCount;
    int supportsDmaBufSync;
    int supportsExternalSurfaces;
    int dropsReplaySnapshot;
} AuroraAneDeviceInfo;

typedef struct AuroraAneCalibrationPoint {
    double share;       /* ANE fraction s in (0, 1) */
    double aneNs;       /* measured ANE runtime on share s */
    double gpuNs;       /* measured GPU runtime on share (1 - s) */
    double combinedNs;  /* measured concurrent GPU+ANE wall runtime */
} AuroraAneCalibrationPoint;

typedef struct AuroraAneSplitDecision {
    double aneShare;          /* chosen ANE share in [0, 1] */
    double contentionFactor;  /* estimated memory contention u >= 0 */
    double predictedGain;     /* predicted speedup over GPU-alone */
    int useAne;               /* 0 if GPU-alone is predicted faster */
} AuroraAneSplitDecision;

typedef struct AuroraAneSharedSurface* auroraAneSharedSurface_t;
typedef struct AuroraAneLinear* auroraAneLinear_t;
typedef struct AuroraAneMultiLinear* auroraAneMultiLinear_t;
typedef struct AuroraAneSubgraph* auroraAneSubgraph_t;
typedef struct AuroraAneFrozenLinear* auroraAneFrozenLinear_t;

typedef struct AuroraAneProjectionSpec {
    size_t outChannels;
    const void* weightsHost; /* row-major [outChannels, inChannels] */
    const void* biasHost;    /* optional [outChannels], or NULL */
} AuroraAneProjectionSpec;

// Device capability queries (safe to call on any host, including non-Apple Linux).
int auroraAneAvailable(void);
hipError_t auroraAneGetDeviceInfo(AuroraAneDeviceInfo* out);

// Analytical GPU+ANE contention split model (ported from aurora-lily
// src/ane/ffn/calibration.rs). Pure host math; safe without ANE hardware.
double auroraAneDefaultChannelShare(uint32_t chipFamily, int hasGpuMatrixUnits);
double auroraAneDefaultTokenShare(uint32_t chipFamily, int hasGpuMatrixUnits);
hipError_t auroraAneSolveTwoPointSplit(double gpuOnlyNs,
                                       const AuroraAneCalibrationPoint* lowPoint,
                                       const AuroraAneCalibrationPoint* highPoint,
                                       double minGain,
                                       AuroraAneSplitDecision* out);
size_t auroraAneAlignSplitUnits(size_t total, double share, size_t unit);

// -------------------------------------------------------------------------
// Zero-copy Borealis <-> ANE surface layout & fused activation GPU kernels.
// Surfaces store [1, C, 1, chunkM] FP16 with 64-byte-aligned row strides.
// Work on any Vulkan 1.2+ device (including RADV and M1-M4 non-NAX GPUs).
// -------------------------------------------------------------------------
size_t auroraAneSurfaceRowStrideBytes(size_t chunkM);
size_t auroraAneSurfaceAllocBytes(size_t channels, size_t chunkM);

hipError_t auroraAnePackSurface(const void* srcRowMajor, void* dstSurfaceF16, hipDataType srcDtype,
                                size_t m, size_t channels, size_t rowStrideBytes,
                                hipStream_t stream);

hipError_t auroraAneUnpackSurface(const void* srcSurfaceF16, void* dstRowMajor,
                                  hipDataType dstDtype, size_t m, size_t channels,
                                  size_t rowStrideBytes, int accumulate, hipStream_t stream);

hipError_t auroraAneSurfaceSwiglu(const void* gateSurfF16, size_t gateStrideBytes,
                                  const void* upSurfF16, size_t upStrideBytes,
                                  size_t upChannelOffset, void* dstSurfF16, size_t dstStrideBytes,
                                  size_t m, size_t channels, hipStream_t stream);

hipError_t auroraAneSurfaceGeglu(const void* gateSurfF16, size_t gateStrideBytes,
                                 const void* upSurfF16, size_t upStrideBytes,
                                 size_t upChannelOffset, void* dstSurfF16, size_t dstStrideBytes,
                                 size_t m, size_t channels, hipStream_t stream);

hipError_t auroraAneSurfaceGeluErf(const void* srcSurfF16, size_t srcStrideBytes, void* dstSurfF16,
                                   size_t dstStrideBytes, size_t m, size_t channels,
                                   hipStream_t stream);

// -------------------------------------------------------------------------
// Shared external ANE surfaces (reusable across multiple compiled programs)
// -------------------------------------------------------------------------
// Allocates an ANE external surface that can be bound into multiple compiled
// programs (e.g., all 32-48 transformer layers sharing one input/output
// surface pair) to reduce resident DMA-BUF and ANE surface memory.
// Callers must keep a shared surface alive until all programs bound to it
// are destroyed, and must not execute two programs sharing the same surface
// concurrently.
hipError_t auroraAneSharedSurfaceCreate(size_t sizeBytes, auroraAneSharedSurface_t* out);
void auroraAneSharedSurfaceDestroy(auroraAneSharedSurface_t surface);
size_t auroraAneSharedSurfaceSizeBytes(const auroraAneSharedSurface_t surface);

// -------------------------------------------------------------------------
// Compiled ANE linear projections & fused MLP subgraphs
// -------------------------------------------------------------------------

// Compiles a static-weight projection Y[M, N] = X[M, K] @ W[N, K]^T (+ bias)
// into a resident H16/H17 HWX program with zero-copy DMA-BUF + SYNC_FILE
// interop (falling back to in-place mmap if dma-buf sync is unavailable).
// Host weights `weightsHost` have shape [N, K] in `weightDtype` (FP32/FP16/BF16);
// optional `biasHost` has shape [N] in `weightDtype`.
hipError_t auroraAneLinearCreate(size_t chunkM, size_t k, size_t n, const void* weightsHost,
                                 const void* biasHost, hipDataType weightDtype,
                                 AuroraAneQuant quant, auroraAneLinear_t* out);

// Variant of auroraAneLinearCreate binding optional caller-owned shared
// external input and/or output surfaces (either may be NULL to allocate a
// dedicated surface for that slot).
hipError_t auroraAneLinearCreateShared(size_t chunkM, size_t k, size_t n, const void* weightsHost,
                                       const void* biasHost, hipDataType weightDtype,
                                       AuroraAneQuant quant, auroraAneSharedSurface_t sharedInput,
                                       auroraAneSharedSurface_t sharedOutput,
                                       auroraAneLinear_t* out);

void auroraAneLinearDestroy(auroraAneLinear_t linear);
size_t auroraAneLinearResidentBytes(const auroraAneLinear_t linear);
int auroraAneLinearUsesDmaBuf(const auroraAneLinear_t linear);
size_t auroraAneLinearChunkM(const auroraAneLinear_t linear);

// Async two-phase execution so the GPU can run concurrent work (attention,
// routed MoE, or tail rows) between Kick and Finish with zero CPU waits.
hipError_t auroraAneLinearKick(auroraAneLinear_t linear, const void* xDev, hipDataType dtype,
                               size_t m, hipStream_t stream);
hipError_t auroraAneLinearFinish(auroraAneLinear_t linear, void* yDev, hipDataType dtype, size_t m,
                                 int accumulate, hipStream_t stream);

// Runs Y[M, N] = X[M, K] @ W^T (+ bias), automatically chunking over M and
// optionally running [0..split) on ANE concurrently with [split..M) on GPU
// via `blas` when `gpuWeightsDev != NULL` and `policy != FULL_ANE`.
// Under AURORA_ANE_SPLIT_AUTO, caches a live 2-point GPU-timestamp calibration
// decision per (program, m, dtype) unless AURORA_ANE_AUTOCALIB=0.
hipError_t auroraAneLinearForward(auroraAneLinear_t linear, hipblasHandle_t blas,
                                  const void* xDev, const void* gpuWeightsDev,
                                  const void* gpuBiasDev, void* yDev, hipDataType dtype, size_t m,
                                  AuroraAneSplitPolicy policy, double explicitAneShare,
                                  hipStream_t stream);

// Inspect or clear cached live 2-point auto-calibration decisions.
hipError_t auroraAneGetCachedSplitDecision(const auroraAneLinear_t linear, size_t m,
                                           hipDataType dtype, AuroraAneSplitDecision* out,
                                           int* outFound);
void auroraAneClearCalibrationCache(void);

// Multi-output FP16 projections sharing a single input surface and a single
// ANE execution kick (e.g. fused Q/K/V or Gate+Up projections).
// `numOutputs` must be in [1, 15]. `sharedInput` and `sharedOutputs` (array of
// length `numOutputs`, individual entries may be NULL) are optional.
hipError_t auroraAneMultiLinearCreate(size_t chunkM, size_t inChannels, size_t numOutputs,
                                      const AuroraAneProjectionSpec* projections,
                                      hipDataType weightDtype,
                                      auroraAneSharedSurface_t sharedInput,
                                      const auroraAneSharedSurface_t* sharedOutputs,
                                      auroraAneMultiLinear_t* out);
void auroraAneMultiLinearDestroy(auroraAneMultiLinear_t multi);
size_t auroraAneMultiLinearOutputCount(const auroraAneMultiLinear_t multi);
size_t auroraAneMultiLinearResidentBytes(const auroraAneMultiLinear_t multi);
int auroraAneMultiLinearUsesDmaBuf(const auroraAneMultiLinear_t multi);
size_t auroraAneMultiLinearChunkM(const auroraAneMultiLinear_t multi);
hipError_t auroraAneMultiLinearKick(auroraAneMultiLinear_t multi, const void* xDev,
                                    hipDataType dtype, size_t m, hipStream_t stream);
hipError_t auroraAneMultiLinearFinish(auroraAneMultiLinear_t multi, void* const* yDevs,
                                      hipDataType dtype, size_t m, int accumulate,
                                      hipStream_t stream);

// Fused SwiGLU, GeGLU, and GELU-ERF MLP subgraphs compiled into a single
// L2-chained HWX program (`Y = act(X @ W_gate^T) * (X @ W_up^T) @ W_down^T`).
hipError_t auroraAneSubgraphCreateSwiglu(size_t chunkM, size_t hidden, size_t ff,
                                         const void* gateHost, const void* upHost,
                                         const void* downHost, hipDataType weightDtype,
                                         AuroraAneQuant quant, auroraAneSubgraph_t* out);

hipError_t auroraAneSubgraphCreateGeglu(size_t chunkM, size_t hidden, size_t ff,
                                        const void* gateHost, const void* upHost,
                                        const void* downHost, hipDataType weightDtype,
                                        AuroraAneQuant quant, auroraAneSubgraph_t* out);

hipError_t auroraAneSubgraphCreateGeluMlp(size_t chunkM, size_t hidden, size_t ff,
                                          const void* upHost, const void* downHost,
                                          hipDataType weightDtype, AuroraAneQuant quant,
                                          auroraAneSubgraph_t* out);

void auroraAneSubgraphDestroy(auroraAneSubgraph_t sub);
size_t auroraAneSubgraphResidentBytes(const auroraAneSubgraph_t sub);
hipError_t auroraAneSubgraphKick(auroraAneSubgraph_t sub, const void* xDev, hipDataType dtype,
                                 size_t m, hipStream_t stream);
hipError_t auroraAneSubgraphFinish(auroraAneSubgraph_t sub, void* yDev, hipDataType dtype, size_t m,
                                   int accumulate, hipStream_t stream);

// -------------------------------------------------------------------------
// Frozen-base LoRA/QLoRA ANE accelerator
// -------------------------------------------------------------------------
// Opaque caller-owned state passed between auroraAneFrozenLinearKick* and
// auroraAneFrozenLinearFinish* / auroraAneFrozenLinearAbortSplit so GPU work
// (such as LoRA adapter GEMMs) overlaps with resident ANE execution.
typedef struct AuroraAneSplitState {
    uint64_t magic;
    size_t tokens;
    size_t inCols;
    size_t outCols;
    size_t aneRows;
    size_t firstChunkRows;
    hipDataType dtype;
    hipStream_t stream;
    int transposeWeight;
    int canSplit;
    int kickedFirst;
    int active;
} AuroraAneSplitState;

// Compiles frozen base weight W[outFeatures, inFeatures] for forward X @ W^T
// and optionally W^T[inFeatures, outFeatures] for backward dX = dY @ W.
// Always falls back cleanly to GPU `hipBLAS` if ANE is unavailable, faulted,
// or `tokens < minAneTokens`.
hipError_t auroraAneFrozenLinearCreate(size_t chunkM, size_t inFeatures, size_t outFeatures,
                                       const void* weightsHost, const void* biasHost,
                                       hipDataType weightDtype, AuroraAneQuant quant,
                                       int compileBackwardTranspose, size_t minAneTokens,
                                       auroraAneFrozenLinear_t* out);
void auroraAneFrozenLinearDestroy(auroraAneFrozenLinear_t fl);
size_t auroraAneFrozenLinearChunkM(const auroraAneFrozenLinear_t fl);
int auroraAneFrozenLinearHasForwardAne(const auroraAneFrozenLinear_t fl);
int auroraAneFrozenLinearHasBackwardAne(const auroraAneFrozenLinear_t fl);
hipError_t auroraAneFrozenLinearForward(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                        const void* xDev, const void* gpuWeightsDev,
                                        const void* gpuBiasDev, void* yDev, hipDataType dtype,
                                        size_t tokens, AuroraAneSplitPolicy policy,
                                        double explicitAneShare, hipStream_t stream);
hipError_t auroraAneFrozenLinearBackwardInput(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                              const void* dyDev, const void* gpuWeightsDev,
                                              void* dxDev, hipDataType dtype, size_t tokens,
                                              AuroraAneSplitPolicy policy, double explicitAneShare,
                                              hipStream_t stream);

// Non-blocking two-phase split execution for frozen-base LoRA/QLoRA:
//   1. Kick resolves the ANE/GPU token split (including live 2-point
//      auto-calibration under AURORA_ANE_SPLIT_AUTO) and, when aneRows > 0,
//      packs and kicks the first ANE chunk [0..firstChunkRows) asynchronously.
//   2. Caller enqueues concurrent GPU work on `stream` (e.g. LoRA adapter
//      forward/backward GEMMs) while ANE runs in parallel.
//   3. Finish runs the complementary GPU base slice [aneRows..tokens) (with
//      beta = accumulate ? 1.0 : 0.0) while ANE is in flight, then waits on
//      ANE outSem and unpacks ANE rows [0..aneRows) with `accumulate`.
// If the caller aborts between Kick and Finish, it must call
// auroraAneFrozenLinearAbortSplit to drain any in-flight ANE kick cleanly.
hipError_t auroraAneFrozenLinearKickForward(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                            const void* xDev, const void* gpuWeightsDev,
                                            const void* gpuBiasDev, hipDataType dtype,
                                            size_t tokens, AuroraAneSplitPolicy policy,
                                            double explicitAneShare, hipStream_t stream,
                                            AuroraAneSplitState* outState);
hipError_t auroraAneFrozenLinearFinishForward(auroraAneFrozenLinear_t fl,
                                              AuroraAneSplitState* state, hipblasHandle_t blas,
                                              const void* xDev, const void* gpuWeightsDev,
                                              const void* gpuBiasDev, void* yDev, int accumulate,
                                              hipStream_t stream);
hipError_t auroraAneFrozenLinearKickBackwardInput(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                                  const void* dyDev, const void* gpuWeightsDev,
                                                  hipDataType dtype, size_t tokens,
                                                  AuroraAneSplitPolicy policy,
                                                  double explicitAneShare, hipStream_t stream,
                                                  AuroraAneSplitState* outState);
hipError_t auroraAneFrozenLinearFinishBackwardInput(auroraAneFrozenLinear_t fl,
                                                    AuroraAneSplitState* state,
                                                    hipblasHandle_t blas, const void* dyDev,
                                                    const void* gpuWeightsDev, void* dxDev,
                                                    int accumulate, hipStream_t stream);
hipError_t auroraAneFrozenLinearAbortSplit(auroraAneFrozenLinear_t fl, AuroraAneSplitState* state,
                                           hipStream_t stream);

#ifdef __cplusplus
}
#endif
