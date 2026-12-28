// Keep the public per-attribute queries consistent with the property snapshot.
#include "internal.hpp"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <string>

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

// A static runtime leaves no dynamic symbols for dlsym, and in a process with
// several HIP libraries dlsym may return another one's. Name every entry point
// instead. Weak references resolve an API this build does not define to null.
// This file's own definitions need a separate list: a weak reference in the
// same object would make the definition weak too.
#define AURORA_LOCAL_API(X) \
    X(hipChooseDevice) X(hipCtxGetCacheConfig) X(hipCtxGetSharedMemConfig) X(hipCtxSetCacheConfig) \
    X(hipCtxSetSharedMemConfig) X(hipDeviceCanAccessPeer) X(hipDeviceComputeCapability) \
    X(hipDeviceDisablePeerAccess) X(hipDeviceEnablePeerAccess) X(hipDeviceGet) \
    X(hipDeviceGetByPCIBusId) X(hipDeviceGetCacheConfig) X(hipDeviceGetLuid) X(hipDeviceGetName) \
    X(hipDeviceGetPCIBusId) X(hipDeviceGetSharedMemConfig) X(hipDeviceGetUuid) \
    X(hipDeviceSetCacheConfig) X(hipDeviceSetSharedMemConfig) X(hipDeviceTotalMem) \
    X(hipDriverGetVersion) X(hipGetDriverEntryPoint) X(hipGetDriverEntryPoint_spt) \
    X(hipGetProcAddress) X(hipGetProcAddress_spt) X(hipMemcpyPeer) X(hipMemcpyPeerAsync) \
    X(hipMemcpy_spt) X(hipRuntimeGetVersion)
#define AURORA_API(X) \
    X(__hipPopCallConfiguration) X(__hipPushCallConfiguration) X(hipApiName) X(hipArray3DCreate) \
    X(hipArray3DGetDescriptor) X(hipArrayCreate) X(hipArrayDestroy) X(hipArrayGetDescriptor) \
    X(hipArrayGetInfo) X(hipBindTexture) X(hipBindTexture2D) X(hipBindTextureToArray) \
    X(hipBindTextureToMipmappedArray) X(hipChooseDeviceR0000) X(hipChooseDeviceR0600) \
    X(hipConfigureCall) X(hipCreateChannelDesc) X(hipCreateSurfaceObject) X(hipCreateTextureObject) \
    X(hipCtxCreate) X(hipCtxDestroy) X(hipCtxDisablePeerAccess) X(hipCtxEnablePeerAccess) \
    X(hipCtxGetApiVersion) X(hipCtxGetCurrent) X(hipCtxGetDevice) X(hipCtxGetFlags) \
    X(hipCtxPopCurrent) X(hipCtxPushCurrent) X(hipCtxSetCurrent) X(hipCtxSynchronize) \
    X(hipDestroyExternalMemory) X(hipDestroyExternalSemaphore) X(hipDestroySurfaceObject) \
    X(hipDestroyTextureObject) X(hipDevResourceGenerateDesc) X(hipDevSmResourceSplit) \
    X(hipDevSmResourceSplitByCount) X(hipDeviceFlushGPUDirectRDMAWrites) \
    X(hipDeviceGetDefaultMemPool) X(hipDeviceGetDevResource) X(hipDeviceGetExecutionCtx) \
    X(hipDeviceGetGraphMemAttribute) X(hipDeviceGetLimit) X(hipDeviceGetMemPool) \
    X(hipDeviceGetP2PAttribute) X(hipDeviceGetStreamPriorityRange) \
    X(hipDeviceGetTexture1DLinearMaxWidth) X(hipDeviceGraphMemTrim) X(hipDevicePrimaryCtxGetState) \
    X(hipDevicePrimaryCtxRelease) X(hipDevicePrimaryCtxReset) X(hipDevicePrimaryCtxRetain) \
    X(hipDevicePrimaryCtxSetFlags) X(hipDeviceReset) X(hipDeviceSetGraphMemAttribute) \
    X(hipDeviceSetLimit) X(hipDeviceSetMemPool) X(hipDeviceSynchronize) X(hipDrvGetErrorName) \
    X(hipDrvGetErrorString) X(hipDrvGraphAddMemFreeNode) X(hipDrvGraphAddMemcpyNode) \
    X(hipDrvGraphAddMemsetNode) X(hipDrvGraphExecMemcpyNodeSetParams) \
    X(hipDrvGraphExecMemsetNodeSetParams) X(hipDrvGraphMemcpyNodeGetParams) \
    X(hipDrvGraphMemcpyNodeSetParams) X(hipDrvLaunchKernelEx) \
    X(hipDrvMemDiscardAndPrefetchBatchAsync) X(hipDrvMemDiscardBatchAsync) \
    X(hipDrvMemcpy2DUnaligned) X(hipDrvMemcpy3D) X(hipDrvMemcpy3DAsync) \
    X(hipDrvPointerGetAttributes) X(hipEventCreate) X(hipEventCreateWithFlags) X(hipEventDestroy) \
    X(hipEventElapsedTime) X(hipEventQuery) X(hipEventRecord) X(hipEventRecordWithFlags) \
    X(hipEventRecord_spt) X(hipEventSynchronize) X(hipExecutionCtxDestroy) \
    X(hipExecutionCtxGetDevResource) X(hipExecutionCtxGetDevice) X(hipExecutionCtxGetId) \
    X(hipExecutionCtxRecordEvent) X(hipExecutionCtxStreamCreate) X(hipExecutionCtxSynchronize) \
    X(hipExecutionCtxWaitEvent) X(hipExtDisableLogging) X(hipExtEnableLogging) X(hipExtGetLastError) \
    X(hipExtGetLinkTypeAndHopCount) X(hipExtLaunchKernel) X(hipExtLaunchMultiKernelMultiDevice) \
    X(hipExtMallocWithFlags) X(hipExtModuleLaunchKernel) X(hipExtSetLoggingParams) \
    X(hipExtStreamCreateWithCUMask) X(hipExtStreamGetCUMask) X(hipExternalMemoryGetMappedBuffer) \
    X(hipExternalMemoryGetMappedMipmappedArray) X(hipFree) X(hipFreeArray) X(hipFreeAsync) \
    X(hipFreeHost) X(hipFreeMipmappedArray) X(hipFuncGetAttribute) X(hipFuncGetAttributes) \
    X(hipFuncSetAttribute) X(hipFuncSetCacheConfig) X(hipFuncSetSharedMemConfig) \
    X(hipGetChannelDesc) X(hipGetDevice) X(hipGetDeviceCount) X(hipGetDeviceFlags) \
    X(hipGetDeviceProperties) X(hipGetDevicePropertiesR0000) X(hipGetDevicePropertiesR0600) \
    X(hipGetErrorName) X(hipGetErrorString) X(hipGetFuncBySymbol) X(hipGetLastError) \
    X(hipGetMipmappedArrayLevel) X(hipGetStreamDeviceId) X(hipGetSurfaceObjectResourceDesc) \
    X(hipGetSymbolAddress) X(hipGetSymbolSize) X(hipGetTextureAlignmentOffset) \
    X(hipGetTextureObjectResourceDesc) X(hipGetTextureObjectResourceViewDesc) \
    X(hipGetTextureObjectTextureDesc) X(hipGetTextureReference) X(hipGraphAddBatchMemOpNode) \
    X(hipGraphAddChildGraphNode) X(hipGraphAddDependencies) X(hipGraphAddEmptyNode) \
    X(hipGraphAddEventRecordNode) X(hipGraphAddEventWaitNode) \
    X(hipGraphAddExternalSemaphoresSignalNode) X(hipGraphAddExternalSemaphoresWaitNode) \
    X(hipGraphAddHostNode) X(hipGraphAddKernelNode) X(hipGraphAddMemAllocNode) \
    X(hipGraphAddMemFreeNode) X(hipGraphAddMemcpyNode) X(hipGraphAddMemcpyNode1D) \
    X(hipGraphAddMemcpyNodeFromSymbol) X(hipGraphAddMemcpyNodeToSymbol) X(hipGraphAddMemsetNode) \
    X(hipGraphAddNode) X(hipGraphBatchMemOpNodeGetParams) X(hipGraphBatchMemOpNodeSetParams) \
    X(hipGraphChildGraphNodeGetGraph) X(hipGraphClone) X(hipGraphCreate) X(hipGraphDebugDotPrint) \
    X(hipGraphDestroy) X(hipGraphDestroyNode) X(hipGraphEventRecordNodeGetEvent) \
    X(hipGraphEventRecordNodeSetEvent) X(hipGraphEventWaitNodeGetEvent) \
    X(hipGraphEventWaitNodeSetEvent) X(hipGraphExecBatchMemOpNodeSetParams) \
    X(hipGraphExecChildGraphNodeSetParams) X(hipGraphExecDestroy) \
    X(hipGraphExecEventRecordNodeSetEvent) X(hipGraphExecEventWaitNodeSetEvent) \
    X(hipGraphExecExternalSemaphoresSignalNodeSetParams) \
    X(hipGraphExecExternalSemaphoresWaitNodeSetParams) X(hipGraphExecGetFlags) \
    X(hipGraphExecHostNodeSetParams) X(hipGraphExecKernelNodeSetParams) \
    X(hipGraphExecMemcpyNodeSetParams) X(hipGraphExecMemcpyNodeSetParams1D) \
    X(hipGraphExecMemcpyNodeSetParamsFromSymbol) X(hipGraphExecMemcpyNodeSetParamsToSymbol) \
    X(hipGraphExecMemsetNodeSetParams) X(hipGraphExecNodeSetParams) X(hipGraphExecUpdate) \
    X(hipGraphExternalSemaphoresSignalNodeGetParams) \
    X(hipGraphExternalSemaphoresSignalNodeSetParams) X(hipGraphExternalSemaphoresWaitNodeGetParams) \
    X(hipGraphExternalSemaphoresWaitNodeSetParams) X(hipGraphGetEdges) X(hipGraphGetNodes) \
    X(hipGraphGetRootNodes) X(hipGraphHostNodeGetParams) X(hipGraphHostNodeSetParams) \
    X(hipGraphInstantiate) X(hipGraphInstantiateWithFlags) X(hipGraphInstantiateWithParams) \
    X(hipGraphKernelNodeCopyAttributes) X(hipGraphKernelNodeGetAttribute) \
    X(hipGraphKernelNodeGetParams) X(hipGraphKernelNodeSetAttribute) X(hipGraphKernelNodeSetParams) \
    X(hipGraphLaunch) X(hipGraphLaunch_spt) X(hipGraphMemAllocNodeGetParams) \
    X(hipGraphMemFreeNodeGetParams) X(hipGraphMemcpyNodeGetParams) X(hipGraphMemcpyNodeSetParams) \
    X(hipGraphMemcpyNodeSetParams1D) X(hipGraphMemcpyNodeSetParamsFromSymbol) \
    X(hipGraphMemcpyNodeSetParamsToSymbol) X(hipGraphMemsetNodeGetParams) \
    X(hipGraphMemsetNodeSetParams) X(hipGraphNodeFindInClone) X(hipGraphNodeGetDependencies) \
    X(hipGraphNodeGetDependentNodes) X(hipGraphNodeGetEnabled) X(hipGraphNodeGetType) \
    X(hipGraphNodeSetEnabled) X(hipGraphNodeSetParams) X(hipGraphReleaseUserObject) \
    X(hipGraphRemoveDependencies) X(hipGraphRetainUserObject) X(hipGraphUpload) \
    X(hipGraphicsMapResources) X(hipGraphicsResourceGetMappedPointer) \
    X(hipGraphicsSubResourceGetMappedArray) X(hipGraphicsUnmapResources) \
    X(hipGraphicsUnregisterResource) X(hipGreenCtxCreate) X(hipHccModuleLaunchKernel) \
    X(hipHostAlloc) X(hipHostFree) X(hipHostGetDevicePointer) X(hipHostGetFlags) X(hipHostMalloc) \
    X(hipHostRegister) X(hipHostUnregister) X(hipImportExternalMemory) X(hipImportExternalSemaphore) \
    X(hipInit) X(hipInitDevice) X(hipIpcCloseMemHandle) X(hipIpcGetEventHandle) \
    X(hipIpcGetMemHandle) X(hipIpcOpenEventHandle) X(hipIpcOpenMemHandle) X(hipKernelGetAttribute) \
    X(hipKernelGetFunction) X(hipKernelGetLibrary) X(hipKernelGetName) X(hipKernelGetParamInfo) \
    X(hipKernelNameRef) X(hipKernelNameRefByPtr) X(hipKernelSetAttribute) \
    X(hipKernelSetAttributeForDevice) X(hipLaunchByPtr) X(hipLaunchCooperativeKernel) \
    X(hipLaunchCooperativeKernelMultiDevice) X(hipLaunchCooperativeKernel_spt) X(hipLaunchHostFunc) \
    X(hipLaunchHostFunc_spt) X(hipLaunchKernel) X(hipLaunchKernelExC) X(hipLaunchKernel_spt) \
    X(hipLibraryEnumerateKernels) X(hipLibraryGetGlobal) X(hipLibraryGetKernel) \
    X(hipLibraryGetKernelCount) X(hipLibraryGetManaged) X(hipLibraryGetModule) X(hipLibraryLoadData) \
    X(hipLibraryLoadFromFile) X(hipLibraryUnload) X(hipLinkAddData) X(hipLinkAddFile) \
    X(hipLinkComplete) X(hipLinkCreate) X(hipLinkDestroy) X(hipMalloc) X(hipMalloc3D) \
    X(hipMalloc3DArray) X(hipMallocArray) X(hipMallocAsync) X(hipMallocFromPoolAsync) \
    X(hipMallocHost) X(hipMallocManaged) X(hipMallocMipmappedArray) X(hipMallocPitch) \
    X(hipMemAddressFree) X(hipMemAddressReserve) X(hipMemAdvise) X(hipMemAdvise_v2) \
    X(hipMemAllocHost) X(hipMemAllocPitch) X(hipMemCreate) X(hipMemDiscardAndPrefetchBatchAsync) \
    X(hipMemDiscardBatchAsync) X(hipMemExportToShareableHandle) X(hipMemGetAccess) \
    X(hipMemGetAddressRange) X(hipMemGetAllocationGranularity) \
    X(hipMemGetAllocationPropertiesFromHandle) X(hipMemGetDefaultMemPool) \
    X(hipMemGetHandleForAddressRange) X(hipMemGetInfo) X(hipMemGetMemPool) \
    X(hipMemImportFromShareableHandle) X(hipMemMap) X(hipMemMapArrayAsync) X(hipMemPoolCreate) \
    X(hipMemPoolDestroy) X(hipMemPoolExportPointer) X(hipMemPoolExportToShareableHandle) \
    X(hipMemPoolGetAccess) X(hipMemPoolGetAttribute) X(hipMemPoolImportFromShareableHandle) \
    X(hipMemPoolImportPointer) X(hipMemPoolSetAccess) X(hipMemPoolSetAttribute) X(hipMemPoolTrimTo) \
    X(hipMemPrefetchAsync) X(hipMemPrefetchAsync_v2) X(hipMemPrefetchBatchAsync) X(hipMemPtrGetInfo) \
    X(hipMemRangeGetAttribute) X(hipMemRangeGetAttributes) X(hipMemRelease) \
    X(hipMemRetainAllocationHandle) X(hipMemSetAccess) X(hipMemSetMemPool) X(hipMemUnmap) \
    X(hipMemcpy) X(hipMemcpy2D) X(hipMemcpy2DArrayToArray) X(hipMemcpy2DArrayToArrayAsync) \
    X(hipMemcpy2DAsync) X(hipMemcpy2DAsync_spt) X(hipMemcpy2DFromArray) X(hipMemcpy2DFromArrayAsync) \
    X(hipMemcpy2DFromArrayAsync_spt) X(hipMemcpy2DFromArray_spt) X(hipMemcpy2DToArray) \
    X(hipMemcpy2DToArrayAsync) X(hipMemcpy2DToArrayAsync_spt) X(hipMemcpy2DToArray_spt) \
    X(hipMemcpy2D_spt) X(hipMemcpy3D) X(hipMemcpy3DAsync) X(hipMemcpy3DAsync_spt) \
    X(hipMemcpy3DBatchAsync) X(hipMemcpy3DPeer) X(hipMemcpy3DPeerAsync) X(hipMemcpy3D_spt) \
    X(hipMemcpyAsync) X(hipMemcpyAsync_spt) X(hipMemcpyAtoA) X(hipMemcpyAtoD) X(hipMemcpyAtoH) \
    X(hipMemcpyAtoHAsync) X(hipMemcpyBatchAsync) X(hipMemcpyDtoA) X(hipMemcpyDtoD) \
    X(hipMemcpyDtoDAsync) X(hipMemcpyDtoH) X(hipMemcpyDtoHAsync) X(hipMemcpyFromArray) \
    X(hipMemcpyFromArrayAsync) X(hipMemcpyFromSymbol) X(hipMemcpyFromSymbolAsync) X(hipMemcpyHtoA) \
    X(hipMemcpyHtoAAsync) X(hipMemcpyHtoD) X(hipMemcpyHtoDAsync) X(hipMemcpyParam2D) \
    X(hipMemcpyParam2DAsync) X(hipMemcpyToArray) X(hipMemcpyToArrayAsync) X(hipMemcpyToSymbol) \
    X(hipMemcpyToSymbolAsync) X(hipMemcpyWithStream) X(hipMemset) X(hipMemset2D) X(hipMemset2DAsync) \
    X(hipMemset2DAsync_spt) X(hipMemset2D_spt) X(hipMemset3D) X(hipMemset3DAsync) \
    X(hipMemset3DAsync_spt) X(hipMemset3D_spt) X(hipMemsetAsync) X(hipMemsetAsync_spt) \
    X(hipMemsetD16) X(hipMemsetD16Async) X(hipMemsetD2D16) X(hipMemsetD2D16Async) X(hipMemsetD2D32) \
    X(hipMemsetD2D32Async) X(hipMemsetD2D8) X(hipMemsetD2D8Async) X(hipMemsetD32) \
    X(hipMemsetD32Async) X(hipMemsetD8) X(hipMemsetD8Async) X(hipMemset_spt) \
    X(hipMipmappedArrayCreate) X(hipMipmappedArrayDestroy) X(hipMipmappedArrayGetLevel) \
    X(hipMipmappedArrayGetMemoryRequirements) X(hipModuleEnumerateFunctions) X(hipModuleGetFunction) \
    X(hipModuleGetFunctionCount) X(hipModuleGetGlobal) X(hipModuleGetTexRef) \
    X(hipModuleLaunchCooperativeKernel) X(hipModuleLaunchCooperativeKernelMultiDevice) \
    X(hipModuleLaunchKernel) X(hipModuleLoad) X(hipModuleLoadData) X(hipModuleLoadDataEx) \
    X(hipModuleLoadFatBinary) X(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor) \
    X(hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags) \
    X(hipModuleOccupancyMaxPotentialBlockSize) X(hipModuleOccupancyMaxPotentialBlockSizeWithFlags) \
    X(hipModuleUnload) X(hipOccupancyAvailableDynamicSMemPerBlock) \
    X(hipOccupancyMaxActiveBlocksPerMultiprocessor) \
    X(hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags) X(hipOccupancyMaxActiveClusters) \
    X(hipOccupancyMaxPotentialBlockSize) X(hipOccupancyMaxPotentialBlockSizeWithFlags) \
    X(hipOccupancyMaxPotentialClusterSize) X(hipPeekAtLastError) X(hipPointerGetAttribute) \
    X(hipPointerGetAttributes) X(hipPointerSetAttribute) X(hipProfilerStart) X(hipProfilerStop) \
    X(hipSetDevice) X(hipSetDeviceFlags) X(hipSetValidDevices) X(hipSetupArgument) \
    X(hipSignalExternalSemaphoresAsync) X(hipStreamAddCallback) X(hipStreamAddCallback_spt) \
    X(hipStreamAttachMemAsync) X(hipStreamBatchMemOp) X(hipStreamBeginCapture) \
    X(hipStreamBeginCaptureToGraph) X(hipStreamBeginCapture_spt) X(hipStreamCopyAttributes) \
    X(hipStreamCreate) X(hipStreamCreateWithFlags) X(hipStreamCreateWithPriority) \
    X(hipStreamDestroy) X(hipStreamEndCapture) X(hipStreamEndCapture_spt) X(hipStreamGetAttribute) \
    X(hipStreamGetCaptureInfo) X(hipStreamGetCaptureInfo_spt) X(hipStreamGetCaptureInfo_v2) \
    X(hipStreamGetCaptureInfo_v2_spt) X(hipStreamGetDevResource) X(hipStreamGetDevice) \
    X(hipStreamGetFlags) X(hipStreamGetFlags_spt) X(hipStreamGetId) X(hipStreamGetPriority) \
    X(hipStreamGetPriority_spt) X(hipStreamIsCapturing) X(hipStreamIsCapturing_spt) \
    X(hipStreamQuery) X(hipStreamQuery_spt) X(hipStreamSetAttribute) X(hipStreamSynchronize) \
    X(hipStreamSynchronize_spt) X(hipStreamUpdateCaptureDependencies) X(hipStreamWaitEvent) \
    X(hipStreamWaitEvent_spt) X(hipStreamWaitValue32) X(hipStreamWaitValue64) \
    X(hipStreamWriteValue32) X(hipStreamWriteValue64) X(hipTexObjectCreate) X(hipTexObjectDestroy) \
    X(hipTexObjectGetResourceDesc) X(hipTexObjectGetResourceViewDesc) X(hipTexObjectGetTextureDesc) \
    X(hipTexRefGetAddress) X(hipTexRefGetAddressMode) X(hipTexRefGetArray) \
    X(hipTexRefGetBorderColor) X(hipTexRefGetFilterMode) X(hipTexRefGetFlags) X(hipTexRefGetFormat) \
    X(hipTexRefGetMaxAnisotropy) X(hipTexRefGetMipMappedArray) X(hipTexRefGetMipmapFilterMode) \
    X(hipTexRefGetMipmapLevelBias) X(hipTexRefGetMipmapLevelClamp) X(hipTexRefSetAddress) \
    X(hipTexRefSetAddress2D) X(hipTexRefSetAddressMode) X(hipTexRefSetArray) \
    X(hipTexRefSetBorderColor) X(hipTexRefSetFilterMode) X(hipTexRefSetFlags) X(hipTexRefSetFormat) \
    X(hipTexRefSetMaxAnisotropy) X(hipTexRefSetMipmapFilterMode) X(hipTexRefSetMipmapLevelBias) \
    X(hipTexRefSetMipmapLevelClamp) X(hipTexRefSetMipmappedArray) \
    X(hipThreadExchangeStreamCaptureMode) X(hipUnbindTexture) X(hipUserObjectCreate) \
    X(hipUserObjectRelease) X(hipUserObjectRetain) X(hipWaitExternalSemaphoresAsync)
#define DECLARE(name) extern "C" __attribute__((weak)) void auroraEntry_##name() __asm__(#name);
AURORA_API(DECLARE)
#undef DECLARE

namespace {
void* entryPoint(const char* name) {
    struct Entry { const char* name; void* address; };
#define LOCAL(name) {#name, reinterpret_cast<void*>(&name)},
#define ENTRY(name) {#name, reinterpret_cast<void*>(&auroraEntry_##name)},
    static const Entry entries[] = {
        // The historical exports have different struct sizes and attribute IDs.
        {"hipGetDeviceProperties", reinterpret_cast<void*>(&auroraHipGetDevicePropertiesV4)},
        {"hipGetDevicePropertiesR0600", reinterpret_cast<void*>(&auroraHipGetDevicePropertiesV4)},
        {"hipDeviceGetAttribute", reinterpret_cast<void*>(&auroraHipDeviceGetAttributeV2)},
        {"hipChooseDeviceR0600", reinterpret_cast<void*>(&hipChooseDevice)},
        AURORA_LOCAL_API(LOCAL)
        AURORA_API(ENTRY)
    };
#undef LOCAL
#undef ENTRY
    for (const auto& entry : entries)
        if (!std::strcmp(entry.name, name)) return entry.address;
    return nullptr;
}

void* entryPoint(const char* name, bool perThread) {
    if (perThread)
        if (void* address = entryPoint((std::string(name) + "_spt").c_str())) return address;
    return entryPoint(name);
}
} // namespace

hipError_t hipGetProcAddress(const char* name, void** out, int version, uint64_t flags,
                             hipDriverProcAddressQueryResult* status) {
    if (!name || !*name || !out || flags > HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM || version < 0)
        return aurora::recordError(hipErrorInvalidValue);
    *out = nullptr;
    if (version > HIP_VERSION) {
        if (status) *status = HIP_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
        return aurora::recordError(hipErrorNotFound);
    }
    *out = entryPoint(name, flags == HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
    if (status) *status = *out ? HIP_GET_PROC_ADDRESS_SUCCESS : HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    return *out ? hipSuccess : aurora::recordError(hipErrorNotFound);
}

hipError_t hipGetProcAddress_spt(const char* name, void** out, int version, uint64_t flags,
                                 hipDriverProcAddressQueryResult* status) {
    return hipGetProcAddress(name, out, version,
                             flags ? flags : HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, status);
}

// The older query predates versions and shares the flag encoding.
hipError_t hipGetDriverEntryPoint(const char* name, void** out, unsigned long long flags,
                                  hipDriverEntryPointQueryResult* status) {
    if (!name || !*name || !out || flags > hipEnablePerThreadDefaultStream)
        return aurora::recordError(hipErrorInvalidValue);
    *out = entryPoint(name, flags == hipEnablePerThreadDefaultStream);
    if (status) *status = *out ? hipDriverEntryPointSuccess : hipDriverEntryPointSymbolNotFound;
    return *out ? hipSuccess : aurora::recordError(hipErrorNotFound);
}
hipError_t hipGetDriverEntryPoint_spt(const char* name, void** out, unsigned long long flags,
                                      hipDriverEntryPointQueryResult* status) {
    return hipGetDriverEntryPoint(name, out, flags ? flags : hipEnablePerThreadDefaultStream, status);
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
