// SPDX-License-Identifier: MIT
// Aurora ANE acceleration C API facade. Delegates weight preparation, runtime
// surface/DMA-BUF transport, and concurrent GPU+ANE split dispatch to focused
// helper modules (`weights`, `runtime_program`, `split_dispatch`,
// `calibration`, and `interop_kernels`).
#include "backend_lily.hpp"
#include "runtime_program.hpp"
#include "split_dispatch.hpp"
#include "weights.hpp"

#include <aurora/ane.h>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

struct AuroraAneSharedSurface {
    aurora::ane::SharedSurface surface;
    size_t sizeBytes = 0;
    std::shared_ptr<aurora::ane::SharedForeignState> foreignState =
        std::make_shared<aurora::ane::SharedForeignState>();
};

struct AuroraAneLinear {
    std::unique_ptr<aurora::ane::AneRuntimeProgram> prog;
};

struct AuroraAneMultiLinear {
    std::unique_ptr<aurora::ane::AneRuntimeProgram> prog;
};

struct AuroraAneSubgraph {
    std::unique_ptr<aurora::ane::AneRuntimeProgram> prog;
};

namespace aurora::ane {

hipError_t kickSplitLinear(AneRuntimeProgram* prog, bool transposeWeight,
                           hipblasHandle_t blas,
                           const void* xDev, const void* gpuWeightsDev,
                           const void* gpuBiasDev, hipDataType dtype, size_t m,
                           size_t inCols, size_t outCols,
                           AuroraAneSplitPolicy policy, double explicitAneShare,
                           hipStream_t stream, AuroraAneSplitState* outState);

hipError_t finishSplitLinear(AneRuntimeProgram* prog, AuroraAneSplitState* state,
                             bool expectedTransposeWeight,
                             hipblasHandle_t blas,
                             const void* xDev, const void* gpuWeightsDev,
                             const void* gpuBiasDev, void* yDev,
                             int accumulate, hipStream_t stream);

hipError_t abortSplitLinear(AneRuntimeProgram* prog, AuroraAneSplitState* state,
                            hipStream_t stream);

} // namespace aurora::ane

struct AuroraAneFrozenLinear {
    size_t chunkM = 0;
    size_t inFeatures = 0;
    size_t outFeatures = 0;
    size_t minAneTokens = 0;
    std::unique_ptr<aurora::ane::AneRuntimeProgram> fwd;
    std::unique_ptr<aurora::ane::AneRuntimeProgram> bwd;
};

namespace {

using namespace aurora::ane;

ExternalSurfaceRef toExternalRef(const auroraAneSharedSurface_t surface) {
    if (!surface) {
        return {};
    }
    return ExternalSurfaceRef{surface->surface.rawFd(), surface->sizeBytes,
                              surface->foreignState};
}

hipError_t createSubgraphInternal(size_t chunkM, size_t hidden, size_t ff,
                                  const void* gateHost, const void* upHost,
                                  const void* downHost, hipDataType weightDtype,
                                  AuroraAneQuant quant, int mode,
                                  auroraAneSubgraph_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (chunkM == 0 || hidden == 0 || ff == 0 || !upHost || !downHost ||
        (mode != 2 && !gateHost) || !isValidDtype(weightDtype) || !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }

    AuroraAneDeviceInfo info{};
    if (auto rc = auroraAneGetDeviceInfo(&info)) {
        return rc;
    }
    if (!info.available || !info.compiledWithLilyAne) {
        return hipErrorNotSupported;
    }

    PreparedWeights gateW;
    PreparedWeights upW;
    PreparedWeights downW;
    if (mode != 2) {
        if (auto rc = prepareWeights(gateHost, nullptr, ff, hidden, weightDtype, quant, gateW)) {
            return rc;
        }
    }
    if (auto rc = prepareWeights(upHost, nullptr, ff, hidden, weightDtype, quant, upW)) {
        return rc;
    }
    if (auto rc = prepareWeights(downHost, nullptr, hidden, ff, weightDtype, quant, downW)) {
        return rc;
    }

    CompiledHwx hwx;
    hipError_t compileRc = hipErrorInvalidValue;
    if (mode == 0) {
        compileRc = CompiledHwx::compileSwigluFfn(info.chipFamily, chunkM, hidden, ff,
                                                  gateW.asDesc(), upW.asDesc(), downW.asDesc(), hwx);
    } else if (mode == 1) {
        compileRc = CompiledHwx::compileGegluFfn(info.chipFamily, chunkM, hidden, ff,
                                                 gateW.asDesc(), upW.asDesc(), downW.asDesc(), hwx);
    } else {
        compileRc = CompiledHwx::compileGeluMlp(info.chipFamily, chunkM, hidden, ff,
                                                upW.asDesc(), downW.asDesc(), hwx);
    }
    if (compileRc != hipSuccess) {
        return compileRc;
    }

    std::unique_ptr<AneRuntimeProgram> prog;
    if (auto rc = AneRuntimeProgram::create(info, hwx, chunkM, hidden, hidden, prog)) {
        return rc;
    }
    *out = new AuroraAneSubgraph{std::move(prog)};
    return hipSuccess;
}

} // namespace

extern "C" {

int auroraAneAvailable(void) {
    AuroraAneDeviceInfo info{};
    if (auroraAneGetDeviceInfo(&info) != hipSuccess) {
        return 0;
    }
    return (info.available && info.compiledWithLilyAne) ? 1 : 0;
}

hipError_t auroraAneGetDeviceInfo(AuroraAneDeviceInfo* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = AuroraAneDeviceInfo{};
    out->compiledWithLilyAne = kCompiledWithLilyAne ? 1 : 0;
    if (!kCompiledWithLilyAne) {
        return hipSuccess;
    }

    DeviceInfoRecord dev{};
    if (!getCachedAneDevice(dev)) {
        return hipSuccess;
    }

    out->available = 1;
    std::snprintf(out->devicePath, sizeof(out->devicePath), "%s", dev.path);
    out->abiVersion = dev.abi_version;
    out->chipFamily = dev.chip_family;
    out->tileCount = dev.tile_count;
    out->supportsDmaBufSync = queryDmaBufSyncUsable(dev) ? 1 : 0;
    out->supportsExternalSurfaces = dev.supports_h16_external_surfaces ? 1 : 0;
    out->dropsReplaySnapshot = dev.drops_h16_replay_snapshot ? 1 : 0;
    return hipSuccess;
}

hipError_t auroraAneSharedSurfaceCreate(size_t sizeBytes, auroraAneSharedSurface_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (sizeBytes == 0) {
        return hipErrorInvalidValue;
    }

    AuroraAneDeviceInfo info{};
    if (auto rc = auroraAneGetDeviceInfo(&info)) {
        return rc;
    }
    if (!info.available || !info.compiledWithLilyAne || !info.supportsExternalSurfaces) {
        return hipErrorNotSupported;
    }

    SharedSurface surf;
    if (auto rc = SharedSurface::create(info.devicePath, sizeBytes, surf)) {
        return rc;
    }
    const size_t actualSize = surf.byteLen() > 0 ? surf.byteLen() : sizeBytes;
    *out = new AuroraAneSharedSurface{std::move(surf), actualSize,
                                      std::make_shared<SharedForeignState>()};
    return hipSuccess;
}

void auroraAneSharedSurfaceDestroy(auroraAneSharedSurface_t surface) {
    delete surface;
}

size_t auroraAneSharedSurfaceSizeBytes(const auroraAneSharedSurface_t surface) {
    return surface ? surface->sizeBytes : 0u;
}

hipError_t auroraAneLinearCreate(size_t chunkM, size_t k, size_t n, const void* weightsHost,
                                 const void* biasHost, hipDataType weightDtype,
                                 AuroraAneQuant quant, auroraAneLinear_t* out) {
    return auroraAneLinearCreateShared(chunkM, k, n, weightsHost, biasHost, weightDtype, quant,
                                       nullptr, nullptr, out);
}

hipError_t auroraAneLinearCreateShared(size_t chunkM, size_t k, size_t n, const void* weightsHost,
                                       const void* biasHost, hipDataType weightDtype,
                                       AuroraAneQuant quant, auroraAneSharedSurface_t sharedInput,
                                       auroraAneSharedSurface_t sharedOutput,
                                       auroraAneLinear_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (chunkM == 0 || k == 0 || n == 0 || !weightsHost ||
        !isValidDtype(weightDtype) || !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }

    AuroraAneDeviceInfo info{};
    if (auto rc = auroraAneGetDeviceInfo(&info)) {
        return rc;
    }
    if (!info.available || !info.compiledWithLilyAne) {
        return hipErrorNotSupported;
    }
    if ((sharedInput || sharedOutput) && !info.supportsExternalSurfaces) {
        return hipErrorNotSupported;
    }

    PreparedWeights w;
    if (auto rc = prepareWeights(weightsHost, biasHost, n, k, weightDtype, quant, w)) {
        return rc;
    }
    CompiledHwx hwx;
    if (auto rc = compileLinearHwx(info.chipFamily, chunkM, w, hwx)) {
        return rc;
    }

    const ExternalSurfaceRef inRef = toExternalRef(sharedInput);
    const ExternalSurfaceRef* inRefPtr = sharedInput ? &inRef : nullptr;
    std::vector<ExternalSurfaceRef> outRefs;
    if (sharedOutput) {
        outRefs.push_back(toExternalRef(sharedOutput));
    }

    std::unique_ptr<AneRuntimeProgram> prog;
    if (auto rc = AneRuntimeProgram::create(info, hwx, chunkM, k, std::vector<size_t>{n},
                                            inRefPtr, outRefs, prog)) {
        return rc;
    }
    *out = new AuroraAneLinear{std::move(prog)};
    return hipSuccess;
}

void auroraAneLinearDestroy(auroraAneLinear_t linear) {
    delete linear;
}

size_t auroraAneLinearResidentBytes(const auroraAneLinear_t linear) {
    return (linear && linear->prog) ? linear->prog->residentBytes() : 0u;
}

int auroraAneLinearUsesDmaBuf(const auroraAneLinear_t linear) {
    return (linear && linear->prog && linear->prog->usesDmaBuf()) ? 1 : 0;
}

size_t auroraAneLinearChunkM(const auroraAneLinear_t linear) {
    return (linear && linear->prog) ? linear->prog->chunkM() : 0u;
}

hipError_t auroraAneLinearKick(auroraAneLinear_t linear, const void* xDev, hipDataType dtype,
                               size_t m, hipStream_t stream) {
    if (!linear || !linear->prog) {
        return hipErrorInvalidValue;
    }
    return linear->prog->kick(xDev, dtype, m, stream);
}

hipError_t auroraAneLinearFinish(auroraAneLinear_t linear, void* yDev, hipDataType dtype, size_t m,
                                 int accumulate, hipStream_t stream) {
    if (!linear || !linear->prog) {
        return hipErrorInvalidValue;
    }
    return linear->prog->finish(yDev, dtype, m, accumulate, stream);
}

hipError_t auroraAneLinearForward(auroraAneLinear_t linear, hipblasHandle_t blas,
                                  const void* xDev, const void* gpuWeightsDev,
                                  const void* gpuBiasDev, void* yDev, hipDataType dtype, size_t m,
                                  AuroraAneSplitPolicy policy, double explicitAneShare,
                                  hipStream_t stream) {
    if (!linear || !linear->prog) {
        return hipErrorInvalidValue;
    }
    return runSplitLinear(linear->prog.get(), /*transposeWeight=*/false, blas,
                          xDev, gpuWeightsDev, gpuBiasDev, yDev, dtype, m,
                          linear->prog->inChannels(), linear->prog->outChannels(),
                          policy, explicitAneShare, stream);
}

hipError_t auroraAneGetCachedSplitDecision(const auroraAneLinear_t linear, size_t m,
                                           hipDataType dtype, AuroraAneSplitDecision* out,
                                           int* outFound) {
    if (!linear || !linear->prog || !out || !outFound || !isValidDtype(dtype)) {
        return hipErrorInvalidValue;
    }
    getCachedSplitDecision(linear->prog->id(), m, dtype, *out, *outFound);
    return hipSuccess;
}

void auroraAneClearCalibrationCache(void) {
    clearCalibrationCache();
}

hipError_t auroraAneMultiLinearCreate(size_t chunkM, size_t inChannels, size_t numOutputs,
                                      const AuroraAneProjectionSpec* projections,
                                      hipDataType weightDtype,
                                      auroraAneSharedSurface_t sharedInput,
                                      const auroraAneSharedSurface_t* sharedOutputs,
                                      auroraAneMultiLinear_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (chunkM == 0 || inChannels == 0 || numOutputs == 0 || numOutputs > kMaxMultiOutputs ||
        !projections || !isValidDtype(weightDtype)) {
        return hipErrorInvalidValue;
    }
    for (size_t i = 0; i < numOutputs; ++i) {
        if (projections[i].outChannels == 0 || !projections[i].weightsHost ||
            projections[i].outChannels > std::numeric_limits<size_t>::max() / inChannels) {
            return hipErrorInvalidValue;
        }
    }

    AuroraAneDeviceInfo info{};
    if (auto rc = auroraAneGetDeviceInfo(&info)) {
        return rc;
    }
    if (!info.available || !info.compiledWithLilyAne) {
        return hipErrorNotSupported;
    }

    bool anyShared = sharedInput != nullptr;
    if (!anyShared && sharedOutputs) {
        for (size_t i = 0; i < numOutputs; ++i) {
            if (sharedOutputs[i] != nullptr) {
                anyShared = true;
                break;
            }
        }
    }
    if (anyShared && !info.supportsExternalSurfaces) {
        return hipErrorNotSupported;
    }

    std::vector<size_t> outChannelsVec(numOutputs);
    std::vector<std::vector<uint16_t>> weightStorage(numOutputs);
    std::vector<std::vector<uint16_t>> biasStorage(numOutputs);
    std::vector<Fp16ProjectionDesc> descs(numOutputs);
    for (size_t i = 0; i < numOutputs; ++i) {
        const auto& spec = projections[i];
        outChannelsVec[i] = spec.outChannels;
        weightStorage[i] = convertHostToF16(spec.weightsHost, spec.outChannels * inChannels,
                                            weightDtype);
        if (spec.biasHost) {
            biasStorage[i] = convertHostToF16(spec.biasHost, spec.outChannels, weightDtype);
        }
        descs[i] = Fp16ProjectionDesc{
            /*input_index=*/0,
            spec.outChannels,
            weightStorage[i].data(),
            biasStorage[i].empty() ? nullptr : biasStorage[i].data(),
        };
    }

    CompiledHwx hwx;
    if (auto rc = CompiledHwx::compileFp16Projections(info.chipFamily, chunkM, 1u, &inChannels,
                                                      numOutputs, descs.data(), hwx)) {
        return rc;
    }

    const ExternalSurfaceRef inRef = toExternalRef(sharedInput);
    const ExternalSurfaceRef* inRefPtr = sharedInput ? &inRef : nullptr;
    std::vector<ExternalSurfaceRef> outRefs;
    if (sharedOutputs) {
        outRefs.resize(numOutputs);
        for (size_t i = 0; i < numOutputs; ++i) {
            outRefs[i] = toExternalRef(sharedOutputs[i]);
        }
    }

    std::unique_ptr<AneRuntimeProgram> prog;
    if (auto rc = AneRuntimeProgram::create(info, hwx, chunkM, inChannels, outChannelsVec,
                                            inRefPtr, outRefs, prog)) {
        return rc;
    }
    *out = new AuroraAneMultiLinear{std::move(prog)};
    return hipSuccess;
}

void auroraAneMultiLinearDestroy(auroraAneMultiLinear_t multi) {
    delete multi;
}

size_t auroraAneMultiLinearOutputCount(const auroraAneMultiLinear_t multi) {
    return (multi && multi->prog) ? multi->prog->outputCount() : 0u;
}

size_t auroraAneMultiLinearResidentBytes(const auroraAneMultiLinear_t multi) {
    return (multi && multi->prog) ? multi->prog->residentBytes() : 0u;
}

int auroraAneMultiLinearUsesDmaBuf(const auroraAneMultiLinear_t multi) {
    return (multi && multi->prog && multi->prog->usesDmaBuf()) ? 1 : 0;
}

size_t auroraAneMultiLinearChunkM(const auroraAneMultiLinear_t multi) {
    return (multi && multi->prog) ? multi->prog->chunkM() : 0u;
}

hipError_t auroraAneMultiLinearKick(auroraAneMultiLinear_t multi, const void* xDev,
                                    hipDataType dtype, size_t m, hipStream_t stream) {
    if (!multi || !multi->prog) {
        return hipErrorInvalidValue;
    }
    return multi->prog->kick(xDev, dtype, m, stream);
}

hipError_t auroraAneMultiLinearFinish(auroraAneMultiLinear_t multi, void* const* yDevs,
                                      hipDataType dtype, size_t m, int accumulate,
                                      hipStream_t stream) {
    if (!multi || !multi->prog) {
        return hipErrorInvalidValue;
    }
    return multi->prog->finishMulti(yDevs, dtype, m, accumulate, stream);
}

hipError_t auroraAneSubgraphCreateSwiglu(size_t chunkM, size_t hidden, size_t ff,
                                         const void* gateHost, const void* upHost,
                                         const void* downHost, hipDataType weightDtype,
                                         AuroraAneQuant quant, auroraAneSubgraph_t* out) {
    return createSubgraphInternal(chunkM, hidden, ff, gateHost, upHost, downHost,
                                  weightDtype, quant, /*mode=*/0, out);
}

hipError_t auroraAneSubgraphCreateGeglu(size_t chunkM, size_t hidden, size_t ff,
                                        const void* gateHost, const void* upHost,
                                        const void* downHost, hipDataType weightDtype,
                                        AuroraAneQuant quant, auroraAneSubgraph_t* out) {
    return createSubgraphInternal(chunkM, hidden, ff, gateHost, upHost, downHost,
                                  weightDtype, quant, /*mode=*/1, out);
}

hipError_t auroraAneSubgraphCreateGeluMlp(size_t chunkM, size_t hidden, size_t ff,
                                          const void* upHost, const void* downHost,
                                          hipDataType weightDtype, AuroraAneQuant quant,
                                          auroraAneSubgraph_t* out) {
    return createSubgraphInternal(chunkM, hidden, ff, nullptr, upHost, downHost,
                                  weightDtype, quant, /*mode=*/2, out);
}

void auroraAneSubgraphDestroy(auroraAneSubgraph_t sub) {
    delete sub;
}

size_t auroraAneSubgraphResidentBytes(const auroraAneSubgraph_t sub) {
    return (sub && sub->prog) ? sub->prog->residentBytes() : 0u;
}

hipError_t auroraAneSubgraphKick(auroraAneSubgraph_t sub, const void* xDev, hipDataType dtype,
                                 size_t m, hipStream_t stream) {
    if (!sub || !sub->prog) {
        return hipErrorInvalidValue;
    }
    return sub->prog->kick(xDev, dtype, m, stream);
}

hipError_t auroraAneSubgraphFinish(auroraAneSubgraph_t sub, void* yDev, hipDataType dtype, size_t m,
                                   int accumulate, hipStream_t stream) {
    if (!sub || !sub->prog) {
        return hipErrorInvalidValue;
    }
    return sub->prog->finish(yDev, dtype, m, accumulate, stream);
}

hipError_t auroraAneFrozenLinearCreate(size_t chunkM, size_t inFeatures, size_t outFeatures,
                                       const void* weightsHost, const void* biasHost,
                                       hipDataType weightDtype, AuroraAneQuant quant,
                                       int compileBackwardTranspose, size_t minAneTokens,
                                       auroraAneFrozenLinear_t* out) {
    if (!out) {
        return hipErrorInvalidValue;
    }
    *out = nullptr;
    if (chunkM == 0 || inFeatures == 0 || outFeatures == 0 || !weightsHost ||
        !isValidDtype(weightDtype) || !isValidQuant(quant)) {
        return hipErrorInvalidValue;
    }

    auto handle = std::make_unique<AuroraAneFrozenLinear>();
    handle->chunkM = chunkM;
    handle->inFeatures = inFeatures;
    handle->outFeatures = outFeatures;
    handle->minAneTokens = minAneTokens;

    AuroraAneDeviceInfo info{};
    if (auroraAneGetDeviceInfo(&info) == hipSuccess &&
        info.available && info.compiledWithLilyAne) {
        PreparedWeights fwdW;
        if (prepareWeights(weightsHost, biasHost, outFeatures, inFeatures,
                           weightDtype, quant, fwdW) == hipSuccess) {
            CompiledHwx fwdHwx;
            if (compileLinearHwx(info.chipFamily, chunkM, fwdW, fwdHwx) == hipSuccess) {
                (void)AneRuntimeProgram::create(info, fwdHwx, chunkM, inFeatures,
                                                outFeatures, handle->fwd);
            }
        }
        if (compileBackwardTranspose != 0 && handle->fwd) {
            const std::vector<float> wf32 =
                convertHostToFloat(weightsHost, outFeatures * inFeatures, weightDtype);
            const std::vector<float> wt32 =
                transposeMatrixF32(wf32, outFeatures, inFeatures);
            PreparedWeights bwdW;
            if (prepareWeightsFromF32(wt32, inFeatures, outFeatures, quant, bwdW) == hipSuccess) {
                CompiledHwx bwdHwx;
                if (compileLinearHwx(info.chipFamily, chunkM, bwdW, bwdHwx) == hipSuccess) {
                    (void)AneRuntimeProgram::create(info, bwdHwx, chunkM, outFeatures,
                                                    inFeatures, handle->bwd);
                }
            }
        }
    }

    *out = handle.release();
    return hipSuccess;
}

void auroraAneFrozenLinearDestroy(auroraAneFrozenLinear_t fl) {
    delete fl;
}

size_t auroraAneFrozenLinearChunkM(const auroraAneFrozenLinear_t fl) {
    return fl ? fl->chunkM : 0u;
}

int auroraAneFrozenLinearHasForwardAne(const auroraAneFrozenLinear_t fl) {
    return (fl && fl->fwd && !fl->fwd->isFaulted()) ? 1 : 0;
}

int auroraAneFrozenLinearHasBackwardAne(const auroraAneFrozenLinear_t fl) {
    return (fl && fl->bwd && !fl->bwd->isFaulted()) ? 1 : 0;
}

hipError_t auroraAneFrozenLinearForward(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                        const void* xDev, const void* gpuWeightsDev,
                                        const void* gpuBiasDev, void* yDev, hipDataType dtype,
                                        size_t tokens, AuroraAneSplitPolicy policy,
                                        double explicitAneShare, hipStream_t stream) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    AneRuntimeProgram* prog =
        (fl->fwd && (tokens >= fl->minAneTokens || !gpuWeightsDev)) ? fl->fwd.get() : nullptr;
    return runSplitLinear(prog, /*transposeWeight=*/false, blas,
                          xDev, gpuWeightsDev, gpuBiasDev, yDev, dtype, tokens,
                          fl->inFeatures, fl->outFeatures, policy, explicitAneShare, stream);
}

hipError_t auroraAneFrozenLinearBackwardInput(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                              const void* dyDev, const void* gpuWeightsDev,
                                              void* dxDev, hipDataType dtype, size_t tokens,
                                              AuroraAneSplitPolicy policy, double explicitAneShare,
                                              hipStream_t stream) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    AneRuntimeProgram* prog =
        (fl->bwd && (tokens >= fl->minAneTokens || !gpuWeightsDev)) ? fl->bwd.get() : nullptr;
    return runSplitLinear(prog, /*transposeWeight=*/true, blas,
                          dyDev, gpuWeightsDev, /*gpuBiasDev=*/nullptr, dxDev, dtype, tokens,
                          fl->outFeatures, fl->inFeatures, policy, explicitAneShare, stream);
}

hipError_t auroraAneFrozenLinearKickForward(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                            const void* xDev, const void* gpuWeightsDev,
                                            const void* gpuBiasDev, hipDataType dtype,
                                            size_t tokens, AuroraAneSplitPolicy policy,
                                            double explicitAneShare, hipStream_t stream,
                                            AuroraAneSplitState* outState) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    AneRuntimeProgram* prog =
        (fl->fwd && (tokens >= fl->minAneTokens || !gpuWeightsDev)) ? fl->fwd.get() : nullptr;
    return kickSplitLinear(prog, /*transposeWeight=*/false, blas,
                           xDev, gpuWeightsDev, gpuBiasDev, dtype, tokens,
                           fl->inFeatures, fl->outFeatures, policy, explicitAneShare,
                           stream, outState);
}

hipError_t auroraAneFrozenLinearFinishForward(auroraAneFrozenLinear_t fl,
                                              AuroraAneSplitState* state, hipblasHandle_t blas,
                                              const void* xDev, const void* gpuWeightsDev,
                                              const void* gpuBiasDev, void* yDev, int accumulate,
                                              hipStream_t stream) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    return finishSplitLinear(fl->fwd.get(), state, /*expectedTransposeWeight=*/false, blas,
                             xDev, gpuWeightsDev, gpuBiasDev, yDev, accumulate, stream);
}

hipError_t auroraAneFrozenLinearKickBackwardInput(auroraAneFrozenLinear_t fl, hipblasHandle_t blas,
                                                  const void* dyDev, const void* gpuWeightsDev,
                                                  hipDataType dtype, size_t tokens,
                                                  AuroraAneSplitPolicy policy,
                                                  double explicitAneShare, hipStream_t stream,
                                                  AuroraAneSplitState* outState) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    AneRuntimeProgram* prog =
        (fl->bwd && (tokens >= fl->minAneTokens || !gpuWeightsDev)) ? fl->bwd.get() : nullptr;
    return kickSplitLinear(prog, /*transposeWeight=*/true, blas,
                           dyDev, gpuWeightsDev, /*gpuBiasDev=*/nullptr, dtype, tokens,
                           fl->outFeatures, fl->inFeatures, policy, explicitAneShare,
                           stream, outState);
}

hipError_t auroraAneFrozenLinearFinishBackwardInput(auroraAneFrozenLinear_t fl,
                                                    AuroraAneSplitState* state,
                                                    hipblasHandle_t blas, const void* dyDev,
                                                    const void* gpuWeightsDev, void* dxDev,
                                                    int accumulate, hipStream_t stream) {
    if (!fl) {
        return hipErrorInvalidValue;
    }
    return finishSplitLinear(fl->bwd.get(), state, /*expectedTransposeWeight=*/true, blas,
                             dyDev, gpuWeightsDev, /*gpuBiasDev=*/nullptr, dxDev, accumulate,
                             stream);
}

hipError_t auroraAneFrozenLinearAbortSplit(auroraAneFrozenLinear_t fl, AuroraAneSplitState* state,
                                           hipStream_t stream) {
    if (!fl || !state) {
        return hipErrorInvalidValue;
    }
    AneRuntimeProgram* prog =
        (state->transposeWeight != 0) ? fl->bwd.get() : fl->fwd.get();
    return abortSplitLinear(prog, state, stream);
}

} // extern "C"
