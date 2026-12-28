// Keep the public per-attribute queries consistent with the property snapshot.
#include "internal.hpp"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <dlfcn.h>

hipError_t hipDeviceComputeCapability(int* major, int* minor, hipDevice_t device) {
    if (!major || !minor) return aurora::recordError(hipErrorInvalidValue);
    hipDeviceProp_t props;
    if (auto rc = hipGetDeviceProperties(&props, device)) return rc;
    *major = props.major;
    *minor = props.minor;
    return hipSuccess;
}

hipError_t hipChooseDevice(int* device, const hipDeviceProp_t* props) {
    if (!props) return aurora::recordError(hipErrorInvalidValue);
    return hipGetDevice(device);
}

hipError_t hipDeviceGetPCIBusId(char* id, int len, int device) {
    if (!id || len <= 0) return aurora::recordError(hipErrorInvalidValue);
    hipDeviceProp_t p;
    if (auto rc = hipGetDeviceProperties(&p, device)) return rc;
    int n = std::snprintf(id, len, "%04x:%02x:%02x.%x", p.pciDomainID, p.pciBusID,
                          p.pciDeviceID, p.pciFunction);
    return n >= 0 && n < len ? hipSuccess : aurora::recordError(hipErrorInvalidValue);
}

hipError_t hipDeviceGetByPCIBusId(int* device, const char* id) {
    if (!device || !id) return aurora::recordError(hipErrorInvalidValue);
    unsigned domain, bus, slot, function;
    int end = 0;
    if (std::sscanf(id, "%4x:%2x:%2x.%1x%n", &domain, &bus, &slot, &function, &end) != 4 || id[end])
        return aurora::recordError(hipErrorInvalidValue);
    hipDeviceProp_t p;
    if (auto rc = hipGetDeviceProperties(&p, 0)) return rc;
    if (domain != unsigned(p.pciDomainID) || bus != unsigned(p.pciBusID) ||
        slot != unsigned(p.pciDeviceID) || function != p.pciFunction)
        return aurora::recordError(hipErrorInvalidDevice);
    *device = 0;
    return hipSuccess;
}

hipError_t hipRuntimeGetVersion(int* version) {
    if (!version) return aurora::recordError(hipErrorInvalidValue);
    *version = HIP_VERSION;
    return hipSuccess;
}
hipError_t hipDriverGetVersion(int* version) { return hipRuntimeGetVersion(version); }

hipError_t hipGetProcAddress(const char* name, void** out, int version, uint64_t flags,
                             hipDriverProcAddressQueryResult* status) {
    if (!name || !*name || !out || flags > HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM || version < 0)
        return aurora::recordError(hipErrorInvalidValue);
    *out = nullptr;
    if (version > HIP_VERSION) {
        if (status) *status = HIP_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        return aurora::recordError(hipErrorNotFound);
    }
    // The historical exports have different struct sizes and attribute IDs.
    if (!std::strcmp(name, "hipGetDeviceProperties")) name = "auroraHipGetDevicePropertiesV4";
    if (!std::strcmp(name, "hipDeviceGetAttribute")) name = "auroraHipDeviceGetAttributeV2";
    if (flags == HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) {
        char perThread[128];
        int n = std::snprintf(perThread, sizeof(perThread), "%s_spt", name);
        if (n > 0 && size_t(n) < sizeof(perThread)) *out = dlsym(RTLD_DEFAULT, perThread);
    }
    if (!*out) *out = dlsym(RTLD_DEFAULT, name);
    if (status) *status = *out ? HIP_GET_PROC_ADDRESS_SUCCESS : HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    return *out ? hipSuccess : aurora::recordError(hipErrorNotFound);
}

hipError_t hipGetProcAddress_spt(const char* name, void** out, int version, uint64_t flags,
                                 hipDriverProcAddressQueryResult* status) {
    return hipGetProcAddress(name, out, version,
                             flags ? flags : HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, status);
}
hipError_t hipMemcpy_spt(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    if (auto rc = hipMemcpyAsync(dst, src, bytes, kind, hipStreamPerThread)) return rc;
    return hipStreamSynchronize(hipStreamPerThread);
}

hipError_t hipDeviceCanAccessPeer(int* access, int device, int peer) {
    if (!access) return aurora::recordError(hipErrorInvalidValue);
    if (device || peer) return aurora::recordError(hipErrorInvalidDevice);
    *access = 0;
    return hipInit(0);
}
hipError_t hipDeviceEnablePeerAccess(int, unsigned flags) {
    if (flags) return aurora::recordError(hipErrorInvalidValue);
    return aurora::recordError(hipErrorInvalidDevice);
}
hipError_t hipDeviceDisablePeerAccess(int) {
    return aurora::recordError(hipErrorInvalidDevice);
}
hipError_t hipMemcpyPeer(void* dst, int to, const void* src, int from, size_t bytes) {
    if (to || from) return aurora::recordError(hipErrorInvalidDevice);
    return hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice);
}
hipError_t hipMemcpyPeerAsync(void* dst, int to, const void* src, int from, size_t bytes, hipStream_t stream) {
    if (to || from) return aurora::recordError(hipErrorInvalidDevice);
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
}

// Vulkan provides no cache split or shared-memory bank width controls.
hipError_t hipDeviceSetCacheConfig(hipFuncCache_t config) {
    return unsigned(config) <= hipFuncCachePreferEqual ? hipInit(0) : aurora::recordError(hipErrorInvalidValue);
}
hipError_t hipDeviceGetCacheConfig(hipFuncCache_t* config) {
    if (!config) return aurora::recordError(hipErrorInvalidValue);
    *config = hipFuncCachePreferNone;
    return hipInit(0);
}
hipError_t hipDeviceSetSharedMemConfig(hipSharedMemConfig config) {
    return unsigned(config) <= hipSharedMemBankSizeEightByte ? hipInit(0) : aurora::recordError(hipErrorInvalidValue);
}
hipError_t hipDeviceGetSharedMemConfig(hipSharedMemConfig* config) {
    if (!config) return aurora::recordError(hipErrorInvalidValue);
    *config = hipSharedMemBankSizeFourByte;
    return hipInit(0);
}
hipError_t hipCtxGetCacheConfig(hipFuncCache_t* out) { return hipDeviceGetCacheConfig(out); }
hipError_t hipCtxSetCacheConfig(hipFuncCache_t config) { return hipDeviceSetCacheConfig(config); }
hipError_t hipCtxGetSharedMemConfig(hipSharedMemConfig* out) { return hipDeviceGetSharedMemConfig(out); }
hipError_t hipCtxSetSharedMemConfig(hipSharedMemConfig config) { return hipDeviceSetSharedMemConfig(config); }


hipError_t hipDeviceGet(hipDevice_t* device, int ordinal) {
    if (!device)
        return aurora::recordError(hipErrorInvalidValue);
    if (ordinal) return aurora::recordError(hipErrorInvalidDevice);
    if (auto e = hipInit(0)) return e;
    *device = ordinal;
    return hipSuccess;
}

hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t device) {
    if (!uuid) return aurora::recordError(hipErrorInvalidValue);
    hipDeviceProp_t props;
    if (auto rc = hipGetDeviceProperties(&props, device)) return rc;
    *uuid = props.uuid;
    return hipSuccess;
}

hipError_t hipDeviceGetLuid(char* luid, unsigned* mask, hipDevice_t device) {
    if (!luid || !mask) return aurora::recordError(hipErrorInvalidValue);
    if (device) return aurora::recordError(hipErrorInvalidDevice);
    if (auto rc = hipInit(0)) return rc;
    // HIP reserves adapter LUIDs for Windows. Linux callers use UUIDs.
    return aurora::recordError(hipErrorNotSupported);
}

hipError_t hipDeviceGetName(char* name, int len, hipDevice_t device) {
    if (!name || len <= 0)
        return aurora::recordError(hipErrorInvalidValue);
    hipDeviceProp_t props;
    if (auto e = hipGetDeviceProperties(&props, device))
        return e;
    const auto count = std::min<size_t>(len - 1, std::strlen(props.name));
    std::memcpy(name, props.name, count);
    name[count] = 0;
    return hipSuccess;
}

hipError_t hipDeviceTotalMem(size_t* bytes, hipDevice_t device) {
    if (!bytes)
        return aurora::recordError(hipErrorInvalidValue);
    hipDeviceProp_t props;
    if (auto e = hipGetDeviceProperties(&props, device))
        return e;
    *bytes = props.totalGlobalMem;
    return hipSuccess;
}

hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int device) {
    if (!value)
        return aurora::recordError(hipErrorInvalidValue);
    hipDeviceProp_t p;
    if (auto e = hipGetDeviceProperties(&p, device))
        return e;
    switch (attr) {
    case hipDeviceAttributeCanUseStreamWaitValue: *value = 1; break;
    case hipDeviceAttributeEccEnabled: *value = int(p.ECCEnabled); break;
    case hipDeviceAttributeAccessPolicyMaxWindowSize: *value = int(p.accessPolicyMaxWindowSize); break;
    case hipDeviceAttributeAsyncEngineCount: *value = int(p.asyncEngineCount); break;
    case hipDeviceAttributeCanMapHostMemory: *value = int(p.canMapHostMemory); break;
    case hipDeviceAttributeCanUseHostPointerForRegisteredMem: *value = int(p.canUseHostPointerForRegisteredMem); break;
    case hipDeviceAttributeClockRate: *value = int(p.clockRate); break;
    case hipDeviceAttributeComputeMode: *value = int(p.computeMode); break;
    case hipDeviceAttributeComputePreemptionSupported: *value = int(p.computePreemptionSupported); break;
    case hipDeviceAttributeConcurrentKernels: *value = int(p.concurrentKernels); break;
    case hipDeviceAttributeConcurrentManagedAccess: *value = int(p.concurrentManagedAccess); break;
    case hipDeviceAttributeCooperativeLaunch: *value = int(p.cooperativeLaunch); break;
    case hipDeviceAttributeCooperativeMultiDeviceLaunch: *value = int(p.cooperativeMultiDeviceLaunch); break;
    case hipDeviceAttributeDeviceOverlap: *value = int(p.deviceOverlap); break;
    case hipDeviceAttributeDirectManagedMemAccessFromHost: *value = int(p.directManagedMemAccessFromHost); break;
    case hipDeviceAttributeGlobalL1CacheSupported: *value = int(p.globalL1CacheSupported); break;
    case hipDeviceAttributeHostNativeAtomicSupported: *value = int(p.hostNativeAtomicSupported); break;
    case hipDeviceAttributeIntegrated: *value = int(p.integrated); break;
    case hipDeviceAttributeIsMultiGpuBoard: *value = int(p.isMultiGpuBoard); break;
    case hipDeviceAttributeKernelExecTimeout: *value = int(p.kernelExecTimeoutEnabled); break;
    case hipDeviceAttributeL2CacheSize: *value = int(p.l2CacheSize); break;
    case hipDeviceAttributeLocalL1CacheSupported: *value = int(p.localL1CacheSupported); break;
    case hipDeviceAttributeLuidDeviceNodeMask: *value = int(p.luidDeviceNodeMask); break;
    case hipDeviceAttributeComputeCapabilityMajor: *value = int(p.major); break;
    case hipDeviceAttributeManagedMemory: *value = int(p.managedMemory); break;
    case hipDeviceAttributeMaxBlocksPerMultiProcessor: *value = int(p.maxBlocksPerMultiProcessor); break;
    case hipDeviceAttributeMaxBlockDimX: *value = int(p.maxThreadsDim[0]); break;
    case hipDeviceAttributeMaxBlockDimY: *value = int(p.maxThreadsDim[1]); break;
    case hipDeviceAttributeMaxBlockDimZ: *value = int(p.maxThreadsDim[2]); break;
    case hipDeviceAttributeMaxGridDimX: *value = int(p.maxGridSize[0]); break;
    case hipDeviceAttributeMaxGridDimY: *value = int(p.maxGridSize[1]); break;
    case hipDeviceAttributeMaxGridDimZ: *value = int(p.maxGridSize[2]); break;
    case hipDeviceAttributeMaxSurface1D: *value = int(p.maxSurface1D); break;
    case hipDeviceAttributeMaxSurface1DLayered: *value = int(p.maxSurface1DLayered[0]); break;
    case hipDeviceAttributeMaxSurface2D: *value = int(p.maxSurface2D[0]); break;
    case hipDeviceAttributeMaxSurface2DLayered: *value = int(p.maxSurface2DLayered[0]); break;
    case hipDeviceAttributeMaxSurface3D: *value = int(p.maxSurface3D[0]); break;
    case hipDeviceAttributeMaxSurfaceCubemap: *value = int(p.maxSurfaceCubemap); break;
    case hipDeviceAttributeMaxSurfaceCubemapLayered: *value = int(p.maxSurfaceCubemapLayered[0]); break;
    case hipDeviceAttributeMaxTexture1DWidth: *value = int(p.maxTexture1D); break;
    case hipDeviceAttributeMaxTexture1DLayered: *value = int(p.maxTexture1DLayered[0]); break;
    case hipDeviceAttributeMaxTexture1DLinear: *value = int(p.maxTexture1DLinear); break;
    case hipDeviceAttributeMaxTexture1DMipmap: *value = int(p.maxTexture1DMipmap); break;
    case hipDeviceAttributeMaxTexture2DWidth: *value = int(p.maxTexture2D[0]); break;
    case hipDeviceAttributeMaxTexture2DHeight: *value = int(p.maxTexture2D[1]); break;
    case hipDeviceAttributeMaxTexture2DGather: *value = int(p.maxTexture2DGather[0]); break;
    case hipDeviceAttributeMaxTexture2DLayered: *value = int(p.maxTexture2DLayered[0]); break;
    case hipDeviceAttributeMaxTexture2DLinear: *value = int(p.maxTexture2DLinear[0]); break;
    case hipDeviceAttributeMaxTexture2DMipmap: *value = int(p.maxTexture2DMipmap[0]); break;
    case hipDeviceAttributeMaxTexture3DWidth: *value = int(p.maxTexture3D[0]); break;
    case hipDeviceAttributeMaxTexture3DHeight: *value = int(p.maxTexture3D[1]); break;
    case hipDeviceAttributeMaxTexture3DDepth: *value = int(p.maxTexture3D[2]); break;
    case hipDeviceAttributeMaxTexture3DAlt: *value = int(p.maxTexture3DAlt[0]); break;
    case hipDeviceAttributeMaxTextureCubemap: *value = int(p.maxTextureCubemap); break;
    case hipDeviceAttributeMaxTextureCubemapLayered: *value = int(p.maxTextureCubemapLayered[0]); break;
    case hipDeviceAttributeMaxThreadsDim: *value = p.maxThreadsDim[0]; break;
    case hipDeviceAttributeMaxThreadsPerBlock: *value = int(p.maxThreadsPerBlock); break;
    case hipDeviceAttributeMaxThreadsPerMultiProcessor: *value = int(p.maxThreadsPerMultiProcessor); break;
    case hipDeviceAttributeMaxPitch: *value = int(p.memPitch); break;
    case hipDeviceAttributeMemoryBusWidth: *value = int(p.memoryBusWidth); break;
    case hipDeviceAttributeMemoryClockRate: *value = int(p.memoryClockRate); break;
    case hipDeviceAttributeComputeCapabilityMinor: *value = int(p.minor); break;
    case hipDeviceAttributeMultiGpuBoardGroupID: *value = int(p.multiGpuBoardGroupID); break;
    case hipDeviceAttributeMultiprocessorCount: *value = int(p.multiProcessorCount); break;
    case hipDeviceAttributePageableMemoryAccess: *value = int(p.pageableMemoryAccess); break;
    case hipDeviceAttributePageableMemoryAccessUsesHostPageTables: *value = int(p.pageableMemoryAccessUsesHostPageTables); break;
    case hipDeviceAttributePciBusId: *value = int(p.pciBusID); break;
    case hipDeviceAttributePciDeviceId: *value = int(p.pciDeviceID); break;
    case hipDeviceAttributePciDomainId: *value = int(p.pciDomainID); break;
    case hipDeviceAttributePersistingL2CacheMaxSize: *value = int(p.persistingL2CacheMaxSize); break;
    case hipDeviceAttributeMaxRegistersPerBlock: *value = int(p.regsPerBlock); break;
    case hipDeviceAttributeMaxRegistersPerMultiprocessor: *value = int(p.regsPerMultiprocessor); break;
    case hipDeviceAttributeReservedSharedMemPerBlock: *value = int(p.reservedSharedMemPerBlock); break;
    case hipDeviceAttributeMaxSharedMemoryPerBlock: *value = int(p.sharedMemPerBlock); break;
    case hipDeviceAttributeSharedMemPerBlockOptin: *value = int(p.sharedMemPerBlockOptin); break;
    case hipDeviceAttributeSharedMemPerMultiprocessor: *value = int(p.sharedMemPerMultiprocessor); break;
    case hipDeviceAttributeSingleToDoublePrecisionPerfRatio: *value = int(p.singleToDoublePrecisionPerfRatio); break;
    case hipDeviceAttributeStreamPrioritiesSupported: *value = int(p.streamPrioritiesSupported); break;
    case hipDeviceAttributeSurfaceAlignment: *value = int(p.surfaceAlignment); break;
    case hipDeviceAttributeTccDriver: *value = int(p.tccDriver); break;
    case hipDeviceAttributeTextureAlignment: *value = int(p.textureAlignment); break;
    case hipDeviceAttributeTexturePitchAlignment: *value = int(p.texturePitchAlignment); break;
    case hipDeviceAttributeTotalConstantMemory: *value = int(p.totalConstMem); break;
    case hipDeviceAttributeTotalGlobalMem: *value = int(p.totalGlobalMem); break;
    case hipDeviceAttributeUnifiedAddressing: *value = int(p.unifiedAddressing); break;
    case hipDeviceAttributeWarpSize: *value = int(p.warpSize); break;
    case hipDeviceAttributeMemoryPoolsSupported: *value = int(p.memoryPoolsSupported); break;
    case hipDeviceAttributeHostRegisterSupported: *value = int(p.hostRegisterSupported); break;
    case hipDeviceAttributeMemoryPoolSupportedHandleTypes: *value = int(p.memoryPoolSupportedHandleTypes); break;
    case hipDeviceAttributeGPUDirectRDMASupported: *value = int(p.gpuDirectRDMASupported); break;
    case hipDeviceAttributeGPUDirectRDMAFlushWritesOptions: *value = int(p.gpuDirectRDMAFlushWritesOptions); break;
    case hipDeviceAttributeGPUDirectRDMAWritesOrdering: *value = int(p.gpuDirectRDMAWritesOrdering); break;
    case hipDeviceAttributeClockInstructionRate: *value = int(p.clockInstructionRate); break;
    case hipDeviceAttributeMaxSharedMemoryPerMultiprocessor: *value = int(p.maxSharedMemoryPerMultiProcessor); break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc: *value = int(p.cooperativeMultiDeviceUnmatchedFunc); break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim: *value = int(p.cooperativeMultiDeviceUnmatchedGridDim); break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim: *value = int(p.cooperativeMultiDeviceUnmatchedBlockDim); break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem: *value = int(p.cooperativeMultiDeviceUnmatchedSharedMem); break;
    case hipDeviceAttributeIsLargeBar: *value = int(p.isLargeBar); break;
    case hipDeviceAttributeAsicRevision: *value = int(p.asicRevision); break;
    case hipDeviceAttributePhysicalMultiProcessorCount: *value = int(p.multiProcessorCount); break;
    case hipDeviceAttributeImageSupport:
    case hipDeviceAttributeVirtualMemoryManagementSupported:
    case hipDeviceAttributeNumberOfXccs: *value = 1; break;
    case hipDeviceAttributeFineGrainSupport: *value = p.managedMemory; break;
    default:
        // Unavailable hardware capabilities and reserved fields read as zero.
        if (unsigned(attr) > hipDeviceAttributeGPUDirectRDMAWritesOrdering &&
            (attr < hipDeviceAttributeAmdSpecificBegin || attr > hipDeviceAttributeMaxDynDataPrefetchRegions))
            return aurora::recordError(hipErrorInvalidValue);
        *value = 0;
    }
    return hipSuccess;
}

// Keep the previous attribute numbering for binaries built before the
// SDK enum alignment. In particular, 88 used to request the warp size.
#undef hipDeviceGetAttribute
extern "C" hipError_t hipDeviceGetAttribute(int* value, int attr, int device) {
    switch (attr) {
    case 75: attr = hipDeviceAttributeMaxSharedMemoryPerBlock; break;
    case 86: attr = hipDeviceAttributeUnifiedAddressing; break;
    case 88: attr = hipDeviceAttributeWarpSize; break;
    case 89: attr = hipDeviceAttributeMemoryPoolsSupported; break;
    }
    return auroraHipDeviceGetAttributeV2(value, static_cast<hipDeviceAttribute_t>(attr), device);
}
