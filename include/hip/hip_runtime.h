#pragma once

#ifndef __HIP_MEMORY_SCOPE_SINGLETHREAD
#define __HIP_MEMORY_SCOPE_SINGLETHREAD 1
#endif
#ifndef __HIP_MEMORY_SCOPE_WAVEFRONT
#define __HIP_MEMORY_SCOPE_WAVEFRONT 2
#endif
#ifndef __HIP_MEMORY_SCOPE_WORKGROUP
#define __HIP_MEMORY_SCOPE_WORKGROUP 3
#endif
#ifndef __HIP_MEMORY_SCOPE_AGENT
#define __HIP_MEMORY_SCOPE_AGENT 4
#endif
#ifndef __HIP_MEMORY_SCOPE_SYSTEM
#define __HIP_MEMORY_SCOPE_SYSTEM 5
#endif

#ifndef HIP_VERSION
#define HIP_VERSION_MAJOR 7
#define HIP_VERSION_MINOR 17
#define HIP_VERSION_PATCH 0
#define HIP_VERSION (HIP_VERSION_MAJOR * 10000000 + HIP_VERSION_MINOR * 100000 + HIP_VERSION_PATCH)
#endif
#if defined(__HIP__) && defined(__clang__) && !defined(__HIP_PLATFORM_AURORA__) && !defined(__host__)
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#endif
#include <hip/hip_vector_types.h>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <utility>
#include <type_traits>

#if defined(__HIP__) && defined(__clang__) && !defined(__HIP_PLATFORM_AURORA__) && !defined(__HIP_DEVICE_COMPILE__)
// Clang parses device bodies in a host-only pass, even for unused templates.
extern __device__ const uint3 threadIdx, blockIdx, blockDim, gridDim;
__device__ unsigned long long wall_clock64();
__device__ unsigned long long clock64();
#endif
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};

enum hipError_t {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorMemoryAllocation = 2,
    hipErrorNotInitialized = 3,
    hipErrorInitializationError = 3,
    hipErrorDeinitialized = 4,
    hipErrorProfilerDisabled = 5,
    hipErrorProfilerNotInitialized = 6,
    hipErrorProfilerAlreadyStarted = 7,
    hipErrorProfilerAlreadyStopped = 8,
    hipErrorInvalidConfiguration = 9,
    hipErrorInvalidPitchValue = 12,
    hipErrorInvalidSymbol = 13,
    hipErrorInvalidDevicePointer = 17,
    hipErrorInvalidMemcpyDirection = 21,
    hipErrorInsufficientDriver = 35,
    hipErrorMissingConfiguration = 52,
    hipErrorPriorLaunchFailure = 53,
    hipErrorInvalidDeviceFunction = 98,
    hipErrorNoDevice = 100,
    hipErrorInvalidDevice = 101,
    hipErrorInvalidImage = 200,
    hipErrorInvalidContext = 201,
    hipErrorContextAlreadyCurrent = 202,
    hipErrorMapFailed = 205,
    hipErrorMapBufferObjectFailed = 205,
    hipErrorUnmapFailed = 206,
    hipErrorArrayIsMapped = 207,
    hipErrorAlreadyMapped = 208,
    hipErrorNoBinaryForGpu = 209,
    hipErrorAlreadyAcquired = 210,
    hipErrorNotMapped = 211,
    hipErrorNotMappedAsArray = 212,
    hipErrorNotMappedAsPointer = 213,
    hipErrorECCNotCorrectable = 214,
    hipErrorUnsupportedLimit = 215,
    hipErrorContextAlreadyInUse = 216,
    hipErrorPeerAccessUnsupported = 217,
    hipErrorInvalidKernelFile = 218,
    hipErrorInvalidGraphicsContext = 219,
    hipErrorInvalidSource = 300,
    hipErrorFileNotFound = 301,
    hipErrorSharedObjectSymbolNotFound = 302,
    hipErrorSharedObjectInitFailed = 303,
    hipErrorOperatingSystem = 304,
    hipErrorInvalidHandle = 400,
    hipErrorInvalidResourceHandle = 400,
    hipErrorIllegalState = 401,
    hipErrorNotFound = 500,
    hipErrorNotReady = 600,
    hipErrorIllegalAddress = 700,
    hipErrorLaunchOutOfResources = 701,
    hipErrorLaunchTimeOut = 702,
    hipErrorPeerAccessAlreadyEnabled = 704,
    hipErrorPeerAccessNotEnabled = 705,
    hipErrorSetOnActiveProcess = 708,
    hipErrorContextIsDestroyed = 709,
    hipErrorAssert = 710,
    hipErrorHostMemoryAlreadyRegistered = 712,
    hipErrorHostMemoryNotRegistered = 713,
    hipErrorLaunchFailure = 719,
    hipErrorCooperativeLaunchTooLarge = 720,
    hipErrorNotPermitted = 800,
    hipErrorNotSupported = 801,
    hipErrorStreamCaptureUnsupported = 900,
    hipErrorStreamCaptureInvalidated = 901,
    hipErrorStreamCaptureMerge = 902,
    hipErrorStreamCaptureUnmatched = 903,
    hipErrorStreamCaptureUnjoined = 904,
    hipErrorStreamCaptureIsolation = 905,
    hipErrorStreamCaptureImplicit = 906,
    hipErrorCapturedEvent = 907,
    hipErrorStreamCaptureWrongThread = 908,
    hipErrorGraphExecUpdateFailure = 910,
    hipErrorInvalidChannelDescriptor = 911,
    hipErrorInvalidTexture = 912,
    hipErrorInvalidResourceType = 914,
    hipErrorInvalidResourceConfiguration = 915,
    hipErrorStreamDetached = 916,
    hipErrorUnknown = 999,
    hipErrorRuntimeMemory = 1052,
    hipErrorRuntimeOther = 1053,
    hipErrorInvalidClusterSize = 1054,
    hipErrorTbd
};
enum hipMemcpyKind {
    hipMemcpyHostToHost,
    hipMemcpyHostToDevice,
    hipMemcpyDeviceToHost,
    hipMemcpyDeviceToDevice,
    hipMemcpyDefault,
    hipMemcpyDeviceToDeviceNoCU = 1024
};
using hipArray_t = struct hipArray*;
struct hipPitchedPtr {
    void* ptr;
    size_t pitch, xsize, ysize;
};
struct hipExtent { size_t width, height, depth; };
struct hipPos { size_t x, y, z; };
struct hipMemcpy3DParms {
    hipArray_t srcArray;
    hipPos srcPos;
    hipPitchedPtr srcPtr;
    hipArray_t dstArray;
    hipPos dstPos;
    hipPitchedPtr dstPtr;
    hipExtent extent;
    hipMemcpyKind kind;
};
inline hipPitchedPtr make_hipPitchedPtr(void* p, size_t pitch, size_t width, size_t height) {
    return {p, pitch, width, height};
}
inline hipExtent make_hipExtent(size_t width, size_t height, size_t depth) {
    return {width, height, depth};
}
inline hipPos make_hipPos(size_t x, size_t y, size_t z) { return {x, y, z}; }

using hipMemPool_t = struct ihipMemPoolHandle_t*;
enum hipMemLocationType {
    hipMemLocationTypeInvalid = 0, hipMemLocationTypeNone = 0,
    hipMemLocationTypeDevice = 1, hipMemLocationTypeHost = 2,
    hipMemLocationTypeHostNuma = 3, hipMemLocationTypeHostNumaCurrent = 4
};
struct hipMemLocation { hipMemLocationType type; int id; };
enum hipMemcpyFlags {
    hipMemcpyFlagDefault = 0, hipMemcpyFlagPreferOverlapWithCompute = 1,
    hipMemcpyFlagExtPreferCE = 0x100, hipMemcpyFlagExtOpSwap = 0x200,
    hipMemcpyFlagExtOpIndirectSrc = 0x400, hipMemcpyFlagExtOpIndirectDst = 0x800
};
enum hipMemcpySrcAccessOrder {
    hipMemcpySrcAccessOrderInvalid = 0, hipMemcpySrcAccessOrderStream = 1,
    hipMemcpySrcAccessOrderDuringApiCall = 2, hipMemcpySrcAccessOrderAny = 3,
    hipMemcpySrcAccessOrderMax = 0x7fffffff
};
struct hipMemcpyAttributes {
    hipMemcpySrcAccessOrder srcAccessOrder;
    hipMemLocation srcLocHint, dstLocHint;
    unsigned flags;
};
enum hipMemcpy3DOperandType {
    hipMemcpyOperandTypePointer = 1, hipMemcpyOperandTypeArray = 2, hipMemcpyOperandTypeMax = 0x7fffffff
};
struct hipOffset3D { size_t x, y, z; };
struct hipMemcpy3DOperand {
    hipMemcpy3DOperandType type;
    union {
        struct { void* ptr; size_t rowLength, layerHeight; hipMemLocation locHint; } ptr;
        struct { hipArray_t array; hipOffset3D offset; } array;
    } op;
};
struct hipMemcpy3DBatchOp {
    hipMemcpy3DOperand src, dst;
    hipExtent extent;
    hipMemcpySrcAccessOrder srcAccessOrder;
    unsigned flags;
};
enum hipMemAllocationType {
    hipMemAllocationTypeInvalid = 0, hipMemAllocationTypePinned = 1,
    hipMemAllocationTypeManaged = 2, hipMemAllocationTypeUncached = 0x40000000,
    hipMemAllocationTypeMax = 0x7fffffff
};
enum hipMemAllocationHandleType {
    hipMemHandleTypeNone = 0, hipMemHandleTypePosixFileDescriptor = 1,
    hipMemHandleTypeWin32 = 2, hipMemHandleTypeWin32Kmt = 4, hipMemHandleTypeFabric = 8
};
struct hipMemPoolProps {
    hipMemAllocationType allocType;
    hipMemAllocationHandleType handleTypes;
    hipMemLocation location;
    void* win32SecurityAttributes;
    size_t maxSize;
    unsigned char reserved[56];
};
enum hipMemAccessFlags {
    hipMemAccessFlagsProtNone = 0, hipMemAccessFlagsProtRead = 1, hipMemAccessFlagsProtReadWrite = 3
};
struct hipMemAccessDesc { hipMemLocation location; hipMemAccessFlags flags; };
enum hipMemPoolAttr {
    hipMemPoolReuseFollowEventDependencies = 1,
    hipMemPoolReuseAllowOpportunistic = 2,
    hipMemPoolReuseAllowInternalDependencies = 3,
    hipMemPoolAttrReleaseThreshold = 4,
    hipMemPoolAttrReservedMemCurrent = 5,
    hipMemPoolAttrReservedMemHigh = 6,
    hipMemPoolAttrUsedMemCurrent = 7,
    hipMemPoolAttrUsedMemHigh = 8
};
using hipStream_t = struct ihipStream_t*;
#define hipStreamLegacy ((hipStream_t)1)
#define hipStreamPerThread ((hipStream_t)2)
using hipGraph_t = struct ihipGraph_t*;
using hipUserObject_t = struct hipUserObject*;
using hipHostFn_t = void (*)(void*);
using hipStreamCallback_t = void (*)(hipStream_t, hipError_t, void*);
enum hipUserObjectFlags { hipUserObjectNoDestructorSync = 1 };
enum hipUserObjectRetainFlags { hipGraphUserObjectMove = 1 };
using hipGraphExec_t = struct ihipGraphExec_t*;
using hipGraphNode_t = struct ihipGraphNode_t*;
enum hipGraphDebugDotFlags {
    hipGraphDebugDotFlagsVerbose = 1 << 0,
    hipGraphDebugDotFlagsKernelNodeParams = 1 << 2,
    hipGraphDebugDotFlagsMemcpyNodeParams = 1 << 3,
    hipGraphDebugDotFlagsMemsetNodeParams = 1 << 4,
    hipGraphDebugDotFlagsHostNodeParams = 1 << 5,
    hipGraphDebugDotFlagsEventNodeParams = 1 << 6,
    hipGraphDebugDotFlagsExtSemasSignalNodeParams = 1 << 7,
    hipGraphDebugDotFlagsExtSemasWaitNodeParams = 1 << 8,
    hipGraphDebugDotFlagsKernelNodeAttributes = 1 << 9,
    hipGraphDebugDotFlagsHandles = 1 << 10
};
enum hipGraphNodeType {
    hipGraphNodeTypeKernel = 0,
    hipGraphNodeTypeMemcpy = 1,
    hipGraphNodeTypeMemset = 2,
    hipGraphNodeTypeHost = 3,
    hipGraphNodeTypeGraph = 4,
    hipGraphNodeTypeEmpty = 5,
    hipGraphNodeTypeWaitEvent = 6,
    hipGraphNodeTypeEventRecord = 7,
    hipGraphNodeTypeMemAlloc = 10,
    hipGraphNodeTypeMemFree = 11,
    hipGraphNodeTypeMemcpyFromSymbol = 12,
    hipGraphNodeTypeMemcpyToSymbol = 13
};
struct hipKernelNodeParams {
    dim3 blockDim;
    void** extra;
    void* func;
    dim3 gridDim;
    void** kernelParams;
    unsigned sharedMemBytes;
};
struct hipMemsetParams {
    void* dst;
    unsigned elementSize;
    size_t height, pitch;
    unsigned value;
    size_t width;
};
enum hipGraphInstantiateFlags {
    hipGraphInstantiateFlagAutoFreeOnLaunch = 1,
    hipGraphInstantiateFlagUpload = 2,
    hipGraphInstantiateFlagDeviceLaunch = 4,
    hipGraphInstantiateFlagUseNodePriority = 8
};
enum hipGraphInstantiateResult {
    hipGraphInstantiateSuccess = 0,
    hipGraphInstantiateError = 1,
    hipGraphInstantiateInvalidStructure = 2,
    hipGraphInstantiateNodeOperationNotSupported = 3,
    hipGraphInstantiateMultipleDevicesNotSupported = 4
};
struct hipGraphInstantiateParams {
    hipGraphNode_t errNode_out;
    unsigned long long flags;
    hipGraphInstantiateResult result_out;
    hipStream_t uploadStream;
};
enum hipGraphExecUpdateResult {
    hipGraphExecUpdateSuccess = 0,
    hipGraphExecUpdateError = 1,
    hipGraphExecUpdateErrorTopologyChanged = 2,
    hipGraphExecUpdateErrorNodeTypeChanged = 3,
    hipGraphExecUpdateErrorFunctionChanged = 4,
    hipGraphExecUpdateErrorParametersChanged = 5,
    hipGraphExecUpdateErrorNotSupported = 6,
    hipGraphExecUpdateErrorUnsupportedFunctionChange = 7
};
enum hipStreamCaptureMode {
    hipStreamCaptureModeGlobal,
    hipStreamCaptureModeThreadLocal,
    hipStreamCaptureModeRelaxed
};
enum hipStreamUpdateCaptureDependenciesFlags {
    hipStreamAddCaptureDependencies = 0, hipStreamSetCaptureDependencies = 1
};
struct hipGraphEdgeData {
    unsigned char from_port, reserved[5], to_port, type;
};
enum hipStreamCaptureStatus {
    hipStreamCaptureStatusNone,
    hipStreamCaptureStatusActive,
    hipStreamCaptureStatusInvalidated
};
struct hipFuncAttributes {
    int binaryVersion, cacheModeCA;
    size_t constSizeBytes, localSizeBytes;
    int maxDynamicSharedSizeBytes, maxThreadsPerBlock, numRegs, preferredShmemCarveout, ptxVersion;
    size_t sharedSizeBytes;
};
using hipLibrary_t = struct ihipLibrary_t*;
using hipKernel_t = struct ihipKernel_t*;
enum hipJitOption {
    hipJitOptionMaxRegisters = 0,
    hipJitOptionThreadsPerBlock,
    hipJitOptionWallTime,
    hipJitOptionInfoLogBuffer,
    hipJitOptionInfoLogBufferSizeBytes,
    hipJitOptionErrorLogBuffer,
    hipJitOptionErrorLogBufferSizeBytes,
    hipJitOptionOptimizationLevel,
    hipJitOptionTargetFromContext,
    hipJitOptionTarget,
    hipJitOptionFallbackStrategy,
    hipJitOptionGenerateDebugInfo,
    hipJitOptionLogVerbose,
    hipJitOptionGenerateLineInfo,
    hipJitOptionCacheMode,
    hipJitOptionSm3xOpt,
    hipJitOptionFastCompile,
    hipJitOptionGlobalSymbolNames,
    hipJitOptionGlobalSymbolAddresses,
    hipJitOptionGlobalSymbolCount,
    hipJitOptionLto,
    hipJitOptionFtz,
    hipJitOptionPrecDiv,
    hipJitOptionPrecSqrt,
    hipJitOptionFma,
    hipJitOptionPositionIndependentCode,
    hipJitOptionMinCTAPerSM,
    hipJitOptionMaxThreadsPerBlock,
    hipJitOptionOverrideDirectiveValues,
    hipJitOptionNumOptions,
    hipJitOptionIRtoISAOptExt = 10000,
    hipJitOptionIRtoISAOptCountExt
};
enum hipJitInputType {
    hipJitInputCubin = 0,
    hipJitInputPtx,
    hipJitInputFatBinary,
    hipJitInputObject,
    hipJitInputLibrary,
    hipJitInputNvvm,
    hipJitNumLegacyInputTypes,
    hipJitInputLLVMBitcode = 100,
    hipJitInputLLVMBundledBitcode = 101,
    hipJitInputLLVMArchivesOfBundledBitcode = 102,
    hipJitInputSpirv = 103,
    hipJitNumInputTypes = 10
};
enum hipLibraryOption { hipLibraryHostUniversalFunctionAndDataTable = 0, hipLibraryBinaryIsPreserved = 1 };
using hipModule_t = struct ihipModule_t*;
using hipFunction_t = struct ihipFunction_t*;
#define HIP_LAUNCH_PARAM_BUFFER_POINTER ((void*)0x01)
#define HIP_LAUNCH_PARAM_BUFFER_SIZE ((void*)0x02)
#define HIP_LAUNCH_PARAM_END ((void*)0x03)
enum hipFunction_attribute {
    HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES,
    HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
    HIP_FUNC_ATTRIBUTE_NUM_REGS,
    HIP_FUNC_ATTRIBUTE_PTX_VERSION,
    HIP_FUNC_ATTRIBUTE_BINARY_VERSION,
    HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA,
    HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
};
using hipDeviceptr_t = void*;
using hipEvent_t = struct ihipEvent_t*;
struct hipMemcpyNodeParams {
    int flags, reserved[3];
    hipMemcpy3DParms copyParams;
};
struct hipChildGraphNodeParams { hipGraph_t graph; };
struct hipEventRecordNodeParams { hipEvent_t event; };
struct hipEventWaitNodeParams { hipEvent_t event; };
struct hipHostNodeParams { hipHostFn_t fn; void* userData; };
struct hipMemAllocNodeParams {
    hipMemPoolProps poolProps;
    const hipMemAccessDesc* accessDescs;
    size_t accessDescCount, bytesize;
    void* dptr;
};
struct hipMemFreeNodeParams { void* dptr; };
struct hipGraphNodeParams {
    hipGraphNodeType type;
    int reserved0[3];
    union {
        long long reserved1[29];
        hipKernelNodeParams kernel;
        hipMemcpyNodeParams memcpy;
        hipMemsetParams memset;
        hipHostNodeParams host;
        hipMemAllocNodeParams alloc;
        hipMemFreeNodeParams free;
        hipChildGraphNodeParams graph;
        hipEventWaitNodeParams eventWait;
        hipEventRecordNodeParams eventRecord;
    };
    long long reserved2;
};
constexpr unsigned hipEventDefault = 0, hipEventBlockingSync = 1, hipEventDisableTiming = 2;
constexpr unsigned hipStreamDefault = 0, hipStreamNonBlocking = 1;
constexpr unsigned hipEventRecordDefault = 0, hipEventRecordExternal = 1;
constexpr unsigned hipEventWaitDefault = 0, hipEventWaitExternal = 1;
constexpr unsigned hipExtAnyOrderLaunch = 1;
enum hipAccessProperty { hipAccessPropertyNormal, hipAccessPropertyStreaming, hipAccessPropertyPersisting };
struct hipAccessPolicyWindow {
    void* base_ptr;
    hipAccessProperty hitProp;
    float hitRatio;
    hipAccessProperty missProp;
    size_t num_bytes;
};
enum hipLaunchAttributeID {
    hipLaunchAttributeAccessPolicyWindow = 1,
    hipLaunchAttributeIgnore = 0,
    hipLaunchAttributeCooperative = 2,
    hipLaunchAttributeClusterDimension = 4,
    hipLaunchAttributePriority = 8
};
union hipLaunchAttributeValue {
    char pad[64];
    hipAccessPolicyWindow accessPolicyWindow;
    int cooperative, priority;
    struct { unsigned x, y, z; } clusterDim;
};
struct hipLaunchAttribute {
    hipLaunchAttributeID id;
    char pad[8 - sizeof(hipLaunchAttributeID)];
    union { hipLaunchAttributeValue val, value; };
};
struct hipLaunchConfig_t {
    dim3 gridDim, blockDim;
    size_t dynamicSmemBytes;
    hipStream_t stream;
    hipLaunchAttribute* attrs;
    unsigned numAttrs;
};
struct HIP_LAUNCH_CONFIG {
    unsigned gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ;
    unsigned sharedMemBytes;
    hipStream_t hStream;
    hipLaunchAttribute* attrs;
    unsigned numAttrs;
};
using hipKernelNodeAttrID = hipLaunchAttributeID;
using hipKernelNodeAttrValue = hipLaunchAttributeValue;
constexpr auto hipKernelNodeAttributeCooperative = hipLaunchAttributeCooperative;
constexpr auto hipKernelNodeAttributePriority = hipLaunchAttributePriority;
constexpr auto hipKernelNodeAttributeAccessPolicyWindow = hipLaunchAttributeAccessPolicyWindow;
using hipStreamAttrID = hipLaunchAttributeID;
using hipStreamAttrValue = hipLaunchAttributeValue;
constexpr auto hipStreamAttributePriority = hipLaunchAttributePriority;
constexpr unsigned hipMemAttachGlobal = 1, hipMemAttachHost = 2, hipMemAttachSingle = 4;
constexpr int hipCpuDeviceId = -1, hipInvalidDeviceId = -2;
enum hipMemoryAdvise {
    hipMemAdviseSetReadMostly = 1, hipMemAdviseUnsetReadMostly = 2,
    hipMemAdviseSetPreferredLocation = 3, hipMemAdviseUnsetPreferredLocation = 4,
    hipMemAdviseSetAccessedBy = 5, hipMemAdviseUnsetAccessedBy = 6,
    hipMemAdviseSetCoarseGrain = 100, hipMemAdviseUnsetCoarseGrain = 101
};
enum hipMemRangeAttribute {
    hipMemRangeAttributeReadMostly = 1, hipMemRangeAttributePreferredLocation = 2,
    hipMemRangeAttributeAccessedBy = 3, hipMemRangeAttributeLastPrefetchLocation = 4,
    hipMemRangeAttributeCoherencyMode = 100
};
enum hipMemRangeCoherencyMode {
    hipMemRangeCoherencyModeFineGrain = 0, hipMemRangeCoherencyModeCoarseGrain = 1,
    hipMemRangeCoherencyModeIndeterminate = 2
};
enum hipMemoryType {
    hipMemoryTypeUnregistered,
    hipMemoryTypeHost,
    hipMemoryTypeDevice,
    hipMemoryTypeManaged,
    hipMemoryTypeArray = 10,
    hipMemoryTypeUnified = 11
};
struct hip_Memcpy2D {
    size_t srcXInBytes, srcY;
    hipMemoryType srcMemoryType;
    const void* srcHost;
    hipDeviceptr_t srcDevice;
    hipArray_t srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    hipMemoryType dstMemoryType;
    void* dstHost;
    hipDeviceptr_t dstDevice;
    hipArray_t dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
};
struct HIP_MEMCPY3D {
    size_t srcXInBytes, srcY, srcZ, srcLOD;
    hipMemoryType srcMemoryType;
    const void* srcHost;
    hipDeviceptr_t srcDevice;
    hipArray_t srcArray;
    size_t srcPitch, srcHeight;
    size_t dstXInBytes, dstY, dstZ, dstLOD;
    hipMemoryType dstMemoryType;
    void* dstHost;
    hipDeviceptr_t dstDevice;
    hipArray_t dstArray;
    size_t dstPitch, dstHeight;
    size_t WidthInBytes, Height, Depth;
};
constexpr unsigned hipHostMallocDefault = 0, hipHostMallocPortable = 1, hipHostMallocMapped = 2,
    hipHostMallocWriteCombined = 4, hipHostMallocUncached = 0x10000000, hipHostMallocNumaUser = 0x20000000,
    hipHostMallocCoherent = 0x40000000, hipHostMallocNonCoherent = 0x80000000;
constexpr unsigned hipHostAllocDefault = 0, hipHostAllocPortable = 1, hipHostAllocMapped = 2,
    hipHostAllocWriteCombined = 4, hipHostAllocUncached = hipHostMallocUncached;
constexpr unsigned hipExtHostRegisterUncached = 0x80000000;
constexpr unsigned hipHostRegisterDefault = 0, hipHostRegisterPortable = 1, hipHostRegisterMapped = 2,
    hipHostRegisterIoMemory = 4, hipHostRegisterReadOnly = 8;
constexpr unsigned hipEventInterprocess = 4, hipEventDisableSystemFence = 0x20000000,
    hipEventReleaseToDevice = 0x40000000, hipEventReleaseToSystem = 0x80000000;
constexpr unsigned hipDeviceScheduleAuto = 0, hipDeviceScheduleSpin = 1, hipDeviceScheduleYield = 2,
    hipDeviceScheduleBlockingSync = 4, hipDeviceScheduleMask = 7, hipDeviceMapHost = 8,
    hipDeviceLmemResizeToMax = 16;
constexpr unsigned hipOccupancyDefault = 0, hipOccupancyDisableCachingOverride = 1;
constexpr unsigned HIP_GET_PROC_ADDRESS_DEFAULT = 0, HIP_GET_PROC_ADDRESS_LEGACY_STREAM = 1,
    HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM = 2;
enum hipLimit_t {
    hipLimitStackSize = 0x0,
    hipLimitPrintfFifoSize = 0x01,
    hipLimitMallocHeapSize = 0x02,
    hipExtLimitScratchMin = 0x1000,
    hipExtLimitScratchMax = 0x1001,
    hipExtLimitScratchCurrent = 0x1002,
    hipLimitRange
};
enum hipFuncCache_t {
    hipFuncCachePreferNone,
    hipFuncCachePreferShared,
    hipFuncCachePreferL1,
    hipFuncCachePreferEqual
};
enum hipSharedMemConfig {
    hipSharedMemBankSizeDefault,
    hipSharedMemBankSizeFourByte,
    hipSharedMemBankSizeEightByte
};
enum hipFuncAttribute {
    hipFuncAttributeMaxDynamicSharedMemorySize = 8,
    hipFuncAttributePreferredSharedMemoryCarveout = 9,
    hipFuncAttributeClusterDimMustBeSet = 10,
    hipFuncAttributeRequiredClusterWidth = 11,
    hipFuncAttributeRequiredClusterHeight = 12,
    hipFuncAttributeRequiredClusterDepth = 13,
    hipFuncAttributeNonPortableClusterSizeAllowed = 14,
    hipFuncAttributeClusterSchedulingPolicyPreference = 15,
    hipFuncAttributeMax
};
enum hipGraphMemAttributeType {
    hipGraphMemAttrUsedMemCurrent = 0,
    hipGraphMemAttrUsedMemHigh,
    hipGraphMemAttrReservedMemCurrent,
    hipGraphMemAttrReservedMemHigh
};
enum hipDriverProcAddressQueryResult {
    HIP_GET_PROC_ADDRESS_SUCCESS = 0,
    HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND = 1,
    HIP_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT = 2
};
enum hipComputeMode {
    hipComputeModeDefault = 0,
    hipComputeModeExclusive = 1,
    hipComputeModeProhibited = 2,
    hipComputeModeExclusiveProcess = 3
};
enum hipPointer_attribute {
    HIP_POINTER_ATTRIBUTE_CONTEXT = 1,
    HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
    HIP_POINTER_ATTRIBUTE_DEVICE_POINTER,
    HIP_POINTER_ATTRIBUTE_HOST_POINTER,
    HIP_POINTER_ATTRIBUTE_P2P_TOKENS,
    HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS,
    HIP_POINTER_ATTRIBUTE_BUFFER_ID,
    HIP_POINTER_ATTRIBUTE_IS_MANAGED,
    HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
    HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE,
    HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
    HIP_POINTER_ATTRIBUTE_RANGE_SIZE,
    HIP_POINTER_ATTRIBUTE_MAPPED,
    HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES,
    HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE,
    HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS,
    HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE
};
struct hipPointerAttribute_t {
    hipMemoryType type;
    int device;
    void* devicePointer;
    void* hostPointer;
    int isManaged;
    unsigned allocationFlags;
};
using hipDevice_t = int;
using hipCtx_t = struct ihipCtx_t*;
enum hipDeviceAttribute_t {
    hipDeviceAttributeCudaCompatibleBegin = 0,
    hipDeviceAttributeEccEnabled = hipDeviceAttributeCudaCompatibleBegin,
    hipDeviceAttributeAccessPolicyMaxWindowSize,
    hipDeviceAttributeAsyncEngineCount,
    hipDeviceAttributeCanMapHostMemory,
    hipDeviceAttributeCanUseHostPointerForRegisteredMem,
    hipDeviceAttributeClockRate,
    hipDeviceAttributeComputeMode,
    hipDeviceAttributeComputePreemptionSupported,
    hipDeviceAttributeConcurrentKernels,
    hipDeviceAttributeConcurrentManagedAccess,
    hipDeviceAttributeCooperativeLaunch,
    hipDeviceAttributeCooperativeMultiDeviceLaunch,
    hipDeviceAttributeDeviceOverlap,
    hipDeviceAttributeDirectManagedMemAccessFromHost,
    hipDeviceAttributeGlobalL1CacheSupported,
    hipDeviceAttributeHostNativeAtomicSupported,
    hipDeviceAttributeIntegrated,
    hipDeviceAttributeIsMultiGpuBoard,
    hipDeviceAttributeKernelExecTimeout,
    hipDeviceAttributeL2CacheSize,
    hipDeviceAttributeLocalL1CacheSupported,
    hipDeviceAttributeLuid,
    hipDeviceAttributeLuidDeviceNodeMask,
    hipDeviceAttributeComputeCapabilityMajor,
    hipDeviceAttributeManagedMemory,
    hipDeviceAttributeMaxBlocksPerMultiProcessor,
    hipDeviceAttributeMaxBlockDimX,
    hipDeviceAttributeMaxBlockDimY,
    hipDeviceAttributeMaxBlockDimZ,
    hipDeviceAttributeMaxGridDimX,
    hipDeviceAttributeMaxGridDimY,
    hipDeviceAttributeMaxGridDimZ,
    hipDeviceAttributeMaxSurface1D,
    hipDeviceAttributeMaxSurface1DLayered,
    hipDeviceAttributeMaxSurface2D,
    hipDeviceAttributeMaxSurface2DLayered,
    hipDeviceAttributeMaxSurface3D,
    hipDeviceAttributeMaxSurfaceCubemap,
    hipDeviceAttributeMaxSurfaceCubemapLayered,
    hipDeviceAttributeMaxTexture1DWidth,
    hipDeviceAttributeMaxTexture1DLayered,
    hipDeviceAttributeMaxTexture1DLinear,
    hipDeviceAttributeMaxTexture1DMipmap,
    hipDeviceAttributeMaxTexture2DWidth,
    hipDeviceAttributeMaxTexture2DHeight,
    hipDeviceAttributeMaxTexture2DGather,
    hipDeviceAttributeMaxTexture2DLayered,
    hipDeviceAttributeMaxTexture2DLinear,
    hipDeviceAttributeMaxTexture2DMipmap,
    hipDeviceAttributeMaxTexture3DWidth,
    hipDeviceAttributeMaxTexture3DHeight,
    hipDeviceAttributeMaxTexture3DDepth,
    hipDeviceAttributeMaxTexture3DAlt,
    hipDeviceAttributeMaxTextureCubemap,
    hipDeviceAttributeMaxTextureCubemapLayered,
    hipDeviceAttributeMaxThreadsDim,
    hipDeviceAttributeMaxThreadsPerBlock,
    hipDeviceAttributeMaxThreadsPerMultiProcessor,
    hipDeviceAttributeMaxPitch,
    hipDeviceAttributeMemoryBusWidth,
    hipDeviceAttributeMemoryClockRate,
    hipDeviceAttributeComputeCapabilityMinor,
    hipDeviceAttributeMultiGpuBoardGroupID,
    hipDeviceAttributeMultiprocessorCount,
    hipDeviceAttributeUnused1,
    hipDeviceAttributePageableMemoryAccess,
    hipDeviceAttributePageableMemoryAccessUsesHostPageTables,
    hipDeviceAttributePciBusId,
    hipDeviceAttributePciDeviceId,
    hipDeviceAttributePciDomainId,
    hipDeviceAttributePciDomainID = hipDeviceAttributePciDomainId,
    hipDeviceAttributePersistingL2CacheMaxSize,
    hipDeviceAttributeMaxRegistersPerBlock,
    hipDeviceAttributeMaxRegistersPerMultiprocessor,
    hipDeviceAttributeReservedSharedMemPerBlock,
    hipDeviceAttributeMaxSharedMemoryPerBlock,
    hipDeviceAttributeSharedMemPerBlockOptin,
    hipDeviceAttributeSharedMemPerMultiprocessor,
    hipDeviceAttributeSingleToDoublePrecisionPerfRatio,
    hipDeviceAttributeStreamPrioritiesSupported,
    hipDeviceAttributeSurfaceAlignment,
    hipDeviceAttributeTccDriver,
    hipDeviceAttributeTextureAlignment,
    hipDeviceAttributeTexturePitchAlignment,
    hipDeviceAttributeTotalConstantMemory,
    hipDeviceAttributeTotalGlobalMem,
    hipDeviceAttributeUnifiedAddressing,
    hipDeviceAttributeUnused2,
    hipDeviceAttributeWarpSize,
    hipDeviceAttributeMemoryPoolsSupported,
    hipDeviceAttributeVirtualMemoryManagementSupported,
    hipDeviceAttributeHostRegisterSupported,
    hipDeviceAttributeMemoryPoolSupportedHandleTypes,
    hipDeviceAttributeHostNumaId,
    hipDeviceAttributeDmaBufSupported,
    hipDeviceAttributeGPUDirectRDMAWithHipVMMSupported,
    hipDeviceAttributeHandleTypeFabricSupported,
    hipDeviceAttributeHostAllocDmaBufSupported,
    hipDeviceAttributeGPUDirectRDMASupported,
    hipDeviceAttributeGPUDirectRDMAFlushWritesOptions,
    hipDeviceAttributeGPUDirectRDMAWritesOrdering,
    hipDeviceAttributeCudaCompatibleEnd = 9999,
    hipDeviceAttributeAmdSpecificBegin = 10000,
    hipDeviceAttributeClockInstructionRate = hipDeviceAttributeAmdSpecificBegin,
    hipDeviceAttributeUnused3,
    hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,
    hipDeviceAttributeUnused4,
    hipDeviceAttributeUnused5,
    hipDeviceAttributeHdpMemFlushCntl,
    hipDeviceAttributeHdpRegFlushCntl,
    hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc,
    hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim,
    hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim,
    hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem,
    hipDeviceAttributeIsLargeBar,
    hipDeviceAttributeAsicRevision,
    hipDeviceAttributeCanUseStreamWaitValue,
    hipDeviceAttributeImageSupport,
    hipDeviceAttributePhysicalMultiProcessorCount,
    hipDeviceAttributeFineGrainSupport,
    hipDeviceAttributeWallClockRate,
    hipDeviceAttributeNumberOfXccs,
    hipDeviceAttributeMaxAvailableVgprsPerThread,
    hipDeviceAttributePciChipId,
    hipDeviceAttributeExpertSchedMode,
    hipDeviceAttributeMaxDynDataPrefetchRegions,
    hipDeviceAttributeAmdSpecificEnd = 19999,
    hipDeviceAttributeVendorSpecificBegin = 20000
};
struct hipUUID_t { char bytes[16]; };
using hipUUID = hipUUID_t;
struct hipDeviceArch_t {
    unsigned hasGlobalInt32Atomics : 1;
    unsigned hasGlobalFloatAtomicExch : 1;
    unsigned hasSharedInt32Atomics : 1;
    unsigned hasSharedFloatAtomicExch : 1;
    unsigned hasFloatAtomicAdd : 1;
    unsigned hasGlobalInt64Atomics : 1;
    unsigned hasSharedInt64Atomics : 1;
    unsigned hasDoubles : 1;
    unsigned hasWarpVote : 1;
    unsigned hasWarpBallot : 1;
    unsigned hasWarpShuffle : 1;
    unsigned hasFunnelShift : 1;
    unsigned hasThreadFenceSystem : 1;
    unsigned hasSyncThreadsExt : 1;
    unsigned hasSurfaceFuncs : 1;
    unsigned has3dGrid : 1;
    unsigned hasDynamicParallelism : 1;
};
struct hipDeviceProp_t {
    int integrated, warpSize;
    size_t totalGlobalMem;
    int canMapHostMemory;
    int hasHalf, hasShuffle, hasVote, hasBallot;
    int managedMemory, unifiedAddressing;
    char name[256];
    int maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3];
    size_t sharedMemPerBlock;
    hipUUID uuid;
    int memoryPoolsSupported;
    // Append new fields after the historical Aurora ABI prefix.
    uint32_t coopMatMask;
    char luid[8];
    unsigned int luidDeviceNodeMask;
    int regsPerBlock;
    size_t memPitch;
    int clockRate;
    size_t totalConstMem;
    int major;
    int minor;
    size_t textureAlignment;
    size_t texturePitchAlignment;
    int deviceOverlap;
    int multiProcessorCount;
    int kernelExecTimeoutEnabled;
    int computeMode;
    int maxTexture1D;
    int maxTexture1DMipmap;
    int maxTexture1DLinear;
    int maxTexture2D[2];
    int maxTexture2DMipmap[2];
    int maxTexture2DLinear[3];
    int maxTexture2DGather[2];
    int maxTexture3D[3];
    int maxTexture3DAlt[3];
    int maxTextureCubemap;
    int maxTexture1DLayered[2];
    int maxTexture2DLayered[3];
    int maxTextureCubemapLayered[2];
    int maxSurface1D;
    int maxSurface2D[2];
    int maxSurface3D[3];
    int maxSurface1DLayered[2];
    int maxSurface2DLayered[3];
    int maxSurfaceCubemap;
    int maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels;
    int ECCEnabled;
    int pciBusID;
    int pciDeviceID;
    int pciDomainID;
    int tccDriver;
    int asyncEngineCount;
    int memoryClockRate;
    int memoryBusWidth;
    int l2CacheSize;
    int persistingL2CacheMaxSize;
    int maxThreadsPerMultiProcessor;
    int streamPrioritiesSupported;
    int globalL1CacheSupported;
    int localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor;
    int isMultiGpuBoard;
    int multiGpuBoardGroupID;
    int hostNativeAtomicSupported;
    int singleToDoublePrecisionPerfRatio;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int computePreemptionSupported;
    int canUseHostPointerForRegisteredMem;
    int cooperativeLaunch;
    int cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables;
    int directManagedMemAccessFromHost;
    int maxBlocksPerMultiProcessor;
    int accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int hostRegisterSupported;
    int sparseHipArraySupported;
    int hostRegisterReadOnlySupported;
    int timelineSemaphoreInteropSupported;
    int gpuDirectRDMASupported;
    unsigned int gpuDirectRDMAFlushWritesOptions;
    int gpuDirectRDMAWritesOrdering;
    unsigned int memoryPoolSupportedHandleTypes;
    int deferredMappingHipArraySupported;
    int ipcEventSupported;
    int clusterLaunch;
    int unifiedFunctionPointers;
    int reserved[63];
    int hipReserved[32];
    char gcnArchName[256];
    size_t maxSharedMemoryPerMultiProcessor;
    int clockInstructionRate;
    hipDeviceArch_t arch;
    unsigned int* hdpMemFlushCntl;
    unsigned int* hdpRegFlushCntl;
    int cooperativeMultiDeviceUnmatchedFunc;
    int cooperativeMultiDeviceUnmatchedGridDim;
    int cooperativeMultiDeviceUnmatchedBlockDim;
    int cooperativeMultiDeviceUnmatchedSharedMem;
    int isLargeBar;
    int asicRevision;
    unsigned pciFunction;
};

extern "C" {
hipError_t hipConfigureCall(dim3 grid, dim3 block, size_t shared = 0, hipStream_t stream = nullptr);
hipError_t hipSetupArgument(const void* arg, size_t size, size_t offset);
hipError_t hipLaunchByPtr(const void* fn);
hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shared = 0, hipStream_t stream = nullptr);
hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, hipStream_t* stream);
hipError_t hipChooseDevice(int* device, const hipDeviceProp_t* props);
hipError_t hipExtGetLastError(void);
hipError_t hipDrvGetErrorName(hipError_t hipError, const char** errorString);
hipError_t hipDrvGetErrorString(hipError_t hipError, const char** errorString);
hipError_t hipDriverGetVersion(int* driverVersion);
hipError_t hipRuntimeGetVersion(int* runtimeVersion);
hipError_t hipGetProcAddress(const char* symbol, void** pfn, int hipVersion, uint64_t flags,
                             hipDriverProcAddressQueryResult* symbolStatus);
hipError_t hipDeviceReset(void);
hipError_t hipGetDeviceFlags(unsigned* flags);
hipError_t hipSetDeviceFlags(unsigned flags);
hipError_t hipDeviceGetLimit(size_t* pValue, enum hipLimit_t limit);
hipError_t hipDeviceSetLimit(enum hipLimit_t limit, size_t value);
hipError_t hipDeviceGetCacheConfig(hipFuncCache_t* cacheConfig);
hipError_t hipDeviceSetCacheConfig(hipFuncCache_t cacheConfig);
hipError_t hipDeviceGetSharedMemConfig(hipSharedMemConfig* pConfig);
hipError_t hipDeviceSetSharedMemConfig(hipSharedMemConfig config);
hipError_t hipDeviceGetPCIBusId(char* pciBusId, int len, int device);
hipError_t hipDeviceGetByPCIBusId(int* device, const char* pciBusId);
hipError_t hipDeviceComputeCapability(int* major, int* minor, hipDevice_t device);
int hipGetStreamDeviceId(hipStream_t stream);
hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                               hipStream_t stream);
hipError_t hipHostRegister(void* hostPtr, size_t sizeBytes, unsigned flags);
hipError_t hipHostUnregister(void* hostPtr);
hipError_t hipMallocHost(void** ptr, size_t size);
hipError_t hipFreeHost(void* ptr);
hipError_t hipHostAlloc(void** ptr, size_t size, unsigned flags);
hipError_t hipDeviceCanAccessPeer(int* canAccessPeer, int deviceId, int peerDeviceId);
hipError_t hipDeviceEnablePeerAccess(int peerDeviceId, unsigned flags);
hipError_t hipDeviceDisablePeerAccess(int peerDeviceId);
hipError_t hipMemcpyPeer(void* dst, int dstDeviceId, const void* src, int srcDeviceId,
                         size_t sizeBytes);
hipError_t hipMemcpyPeerAsync(void* dst, int dstDeviceId, const void* src, int srcDevice,
                              size_t sizeBytes, hipStream_t stream = 0);
hipError_t hipCtxCreate(hipCtx_t* ctx, unsigned flags, hipDevice_t device);
hipError_t hipCtxDestroy(hipCtx_t ctx);
hipError_t hipCtxPushCurrent(hipCtx_t ctx);
hipError_t hipCtxPopCurrent(hipCtx_t* ctx);
hipError_t hipCtxSetCurrent(hipCtx_t ctx);
hipError_t hipCtxGetApiVersion(hipCtx_t ctx, unsigned* apiVersion);
hipError_t hipCtxGetFlags(unsigned* flags);
hipError_t hipCtxGetCacheConfig(hipFuncCache_t* cacheConfig);
hipError_t hipCtxSetCacheConfig(hipFuncCache_t cacheConfig);
hipError_t hipCtxGetSharedMemConfig(hipSharedMemConfig* pConfig);
hipError_t hipCtxSetSharedMemConfig(hipSharedMemConfig config);
hipError_t hipDevicePrimaryCtxRetain(hipCtx_t* pctx, hipDevice_t dev);
hipError_t hipDevicePrimaryCtxRelease(hipDevice_t dev);
hipError_t hipDevicePrimaryCtxGetState(hipDevice_t dev, unsigned* flags, int* active);
hipError_t hipDevicePrimaryCtxReset(hipDevice_t dev);
hipError_t hipDevicePrimaryCtxSetFlags(hipDevice_t dev, unsigned flags);
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* f,
                                                        int blockSize, size_t dynSharedMemPerBlk);
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void* f, int blockSize, size_t dynSharedMemPerBlk,
    unsigned flags = hipOccupancyDefault);
hipError_t hipOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, const void* f,
                                             size_t dynSharedMemPerBlk = 0, int blockSizeLimit = 0);
hipError_t hipOccupancyAvailableDynamicSMemPerBlock(size_t* dynamicSmemSize, const void* f,
                                                    int numBlocks, int blockSize);
hipError_t hipFuncSetAttribute(const void* func, hipFuncAttribute attr, int value);
hipError_t hipFuncSetCacheConfig(const void* func, hipFuncCache_t config);
hipError_t hipFuncSetSharedMemConfig(const void* func, hipSharedMemConfig config);
hipError_t hipLaunchCooperativeKernel(const void* f, dim3 gridDim, dim3 blockDimX,
                                      void** kernelParams, unsigned sharedMemBytes,
                                      hipStream_t stream);
hipError_t hipGraphAddMemAllocNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                   const hipGraphNode_t* pDependencies, size_t numDependencies,
                                   hipMemAllocNodeParams* pNodeParams);
hipError_t hipGraphAddMemFreeNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                  const hipGraphNode_t* pDependencies, size_t numDependencies,
                                  void* dev_ptr);
hipError_t hipGraphMemAllocNodeGetParams(hipGraphNode_t node, hipMemAllocNodeParams* pNodeParams);
hipError_t hipGraphMemFreeNodeGetParams(hipGraphNode_t node, void* dev_ptr);
hipError_t hipDeviceGetGraphMemAttribute(int device, hipGraphMemAttributeType attr, void* value);
hipError_t hipDeviceSetGraphMemAttribute(int device, hipGraphMemAttributeType attr, void* value);
hipError_t hipDeviceGraphMemTrim(int device);
hipError_t hipGraphAddMemcpyNodeToSymbol(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                         const hipGraphNode_t* pDependencies,
                                         size_t numDependencies, const void* symbol,
                                         const void* src, size_t count, size_t offset,
                                         hipMemcpyKind kind);
hipError_t hipGraphAddMemcpyNodeFromSymbol(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                                           const hipGraphNode_t* pDependencies,
                                           size_t numDependencies, void* dst, const void* symbol,
                                           size_t count, size_t offset, hipMemcpyKind kind);
hipError_t hipGraphKernelNodeSetAttribute(hipGraphNode_t hNode, hipKernelNodeAttrID attr,
                                          const hipKernelNodeAttrValue* value);
hipError_t hipGraphKernelNodeGetAttribute(hipGraphNode_t hNode, hipKernelNodeAttrID attr,
                                          hipKernelNodeAttrValue* value);
hipError_t hipGraphKernelNodeCopyAttributes(hipGraphNode_t hSrc, hipGraphNode_t hDst);
hipError_t hipModuleGetGlobal(hipDeviceptr_t* dptr, size_t* bytes, hipModule_t hmod,
                              const char* name);
hipError_t hipModuleLaunchCooperativeKernel(hipFunction_t f, unsigned gridDimX,
                                            unsigned gridDimY, unsigned gridDimZ,
                                            unsigned blockDimX, unsigned blockDimY,
                                            unsigned blockDimZ, unsigned sharedMemBytes,
                                            hipStream_t stream, void** kernelParams);
hipError_t hipModuleOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, hipFunction_t f,
                                                   size_t dynSharedMemPerBlk, int blockSizeLimit);
hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(int* gridSize, int* blockSize,
                                                            hipFunction_t f,
                                                            size_t dynSharedMemPerBlk,
                                                            int blockSizeLimit, unsigned flags);
hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, hipFunction_t f,
                                                              int blockSize,
                                                              size_t dynSharedMemPerBlk);
hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynSharedMemPerBlk, unsigned flags);
hipError_t hipOccupancyMaxPotentialBlockSizeWithFlags(int* grid, int* block, const void* func,
                                                       size_t shared, int limit, unsigned flags);
hipError_t hipExtModuleLaunchKernel(hipFunction_t, uint32_t, uint32_t, uint32_t,
                                    uint32_t, uint32_t, uint32_t, size_t, hipStream_t, void**,
                                    void**, hipEvent_t, hipEvent_t, uint32_t);

hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode);
hipError_t hipStreamBeginCaptureToGraph(hipStream_t stream, hipGraph_t graph,
        const hipGraphNode_t* dependencies, const hipGraphEdgeData* dependencyData,
        size_t count, hipStreamCaptureMode mode);
hipError_t hipStreamGetCaptureInfo_v2(hipStream_t stream, hipStreamCaptureStatus* status,
        unsigned long long* id = nullptr, hipGraph_t* graph = nullptr,
        const hipGraphNode_t** dependencies = nullptr, size_t* count = nullptr);
hipError_t hipStreamUpdateCaptureDependencies(hipStream_t stream, hipGraphNode_t* dependencies,
        size_t count, unsigned flags = hipStreamAddCaptureDependencies);
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* graph);
hipError_t hipStreamGetCaptureInfo(hipStream_t stream, hipStreamCaptureStatus* status,
                                   unsigned long long* id);
hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus* status);
hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                               hipGraphNode_t* errorNode = nullptr, char* log = nullptr,
                               size_t logSize = 0);
hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream);
hipError_t hipLaunchKernel(const void* address, dim3 grid, dim3 block, void** args,
                           size_t shared = 0, hipStream_t stream = nullptr);
hipError_t hipLaunchKernelExC(const hipLaunchConfig_t* config, const void* fn, void** args);
hipError_t hipDrvLaunchKernelEx(const HIP_LAUNCH_CONFIG* config, hipFunction_t fn,
                                void** args, void** extra);
hipError_t hipExtLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args, size_t shared,
                              hipStream_t stream, hipEvent_t start, hipEvent_t stop, int flags);

hipError_t hipGraphExecChildGraphNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                               hipGraph_t child);
hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t node, hipKernelNodeParams* params);
hipError_t hipDrvGraphAddMemsetNode(hipGraphNode_t* node, hipGraph_t graph,
                                     const hipGraphNode_t* deps, size_t count,
                                     const hipMemsetParams* params, hipCtx_t ctx);
hipError_t hipDrvGraphAddMemFreeNode(hipGraphNode_t* node, hipGraph_t graph,
                                      const hipGraphNode_t* deps, size_t count, hipDeviceptr_t ptr);
hipError_t hipDrvGraphAddMemcpyNode(hipGraphNode_t* node, hipGraph_t graph,
                                     const hipGraphNode_t* deps, size_t count,
                                     const HIP_MEMCPY3D* params, hipCtx_t ctx);
hipError_t hipDrvGraphMemcpyNodeGetParams(hipGraphNode_t node, HIP_MEMCPY3D* params);
hipError_t hipDrvGraphMemcpyNodeSetParams(hipGraphNode_t node, const HIP_MEMCPY3D* params);
hipError_t hipDrvGraphExecMemcpyNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                              const HIP_MEMCPY3D* params, hipCtx_t ctx);
hipError_t hipGraphMemcpyNodeGetParams(hipGraphNode_t node, hipMemcpy3DParms* params);
hipError_t hipGraphMemsetNodeGetParams(hipGraphNode_t node, hipMemsetParams* params);
hipError_t hipGraphKernelNodeSetParams(hipGraphNode_t node,
                                        const hipKernelNodeParams* params);
hipError_t hipGraphExecKernelNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                        const hipKernelNodeParams* params);
hipError_t hipGraphMemsetNodeSetParams(hipGraphNode_t node,
                                        const hipMemsetParams* params);
hipError_t hipGraphExecMemsetNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                        const hipMemsetParams* params);
hipError_t hipGraphMemcpyNodeSetParams(hipGraphNode_t node,
                                        const hipMemcpy3DParms* params);
hipError_t hipGraphExecMemcpyNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                        hipMemcpy3DParms* params);
hipError_t hipGraphMemcpyNodeSetParams1D(hipGraphNode_t node,
                                        void* dst, const void* src, size_t bytes, hipMemcpyKind kind);
hipError_t hipGraphExecMemcpyNodeSetParams1D(hipGraphExec_t exec, hipGraphNode_t node,
                                        void* dst, const void* src, size_t bytes, hipMemcpyKind kind);
hipError_t hipGraphAddKernelNode(hipGraphNode_t* node, hipGraph_t graph,
                                 const hipGraphNode_t* deps, size_t count,
                                 const hipKernelNodeParams* params);
hipError_t hipGraphAddNode(hipGraphNode_t* node, hipGraph_t graph,
                           const hipGraphNode_t* dependencies, size_t count, hipGraphNodeParams* params);
hipError_t hipGraphNodeSetParams(hipGraphNode_t node, hipGraphNodeParams* params);
hipError_t hipGraphExecNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node, hipGraphNodeParams* params);
hipError_t hipStreamAddCallback(hipStream_t stream, hipStreamCallback_t callback,
                                 void* userData, unsigned flags);
hipError_t hipLaunchHostFunc(hipStream_t stream, hipHostFn_t fn, void* userData);
hipError_t hipGraphAddHostNode(hipGraphNode_t* node, hipGraph_t graph,
                               const hipGraphNode_t* deps, size_t count, const hipHostNodeParams* params);
hipError_t hipGraphHostNodeGetParams(hipGraphNode_t node, hipHostNodeParams* params);
hipError_t hipGraphHostNodeSetParams(hipGraphNode_t node, const hipHostNodeParams* params);
hipError_t hipGraphExecHostNodeSetParams(hipGraphExec_t exec, hipGraphNode_t node,
                                         const hipHostNodeParams* params);
hipError_t hipUserObjectCreate(hipUserObject_t* out, void* ptr, hipHostFn_t destroy,
                               unsigned initialRefcount, unsigned flags);
hipError_t hipUserObjectRetain(hipUserObject_t object, unsigned count = 1);
hipError_t hipUserObjectRelease(hipUserObject_t object, unsigned count = 1);
hipError_t hipGraphRetainUserObject(hipGraph_t graph, hipUserObject_t object,
                                    unsigned count = 1, unsigned flags = 0);
hipError_t hipGraphReleaseUserObject(hipGraph_t graph, hipUserObject_t object, unsigned count = 1);
hipError_t hipGraphCreate(hipGraph_t* graph, unsigned flags);
hipError_t hipGraphAddEventRecordNode(hipGraphNode_t* out, hipGraph_t graph,
                                      const hipGraphNode_t* deps, size_t count, hipEvent_t event);
hipError_t hipGraphEventRecordNodeGetEvent(hipGraphNode_t node, hipEvent_t* event);
hipError_t hipGraphEventRecordNodeSetEvent(hipGraphNode_t node, hipEvent_t event);
hipError_t hipGraphExecEventRecordNodeSetEvent(hipGraphExec_t exec, hipGraphNode_t node, hipEvent_t event);
hipError_t hipGraphAddEventWaitNode(hipGraphNode_t* out, hipGraph_t graph,
                                      const hipGraphNode_t* deps, size_t count, hipEvent_t event);
hipError_t hipGraphEventWaitNodeGetEvent(hipGraphNode_t node, hipEvent_t* event);
hipError_t hipGraphEventWaitNodeSetEvent(hipGraphNode_t node, hipEvent_t event);
hipError_t hipGraphExecEventWaitNodeSetEvent(hipGraphExec_t exec, hipGraphNode_t node, hipEvent_t event);
hipError_t hipGraphAddEmptyNode(hipGraphNode_t* node, hipGraph_t graph,
                                const hipGraphNode_t* deps, size_t count);
hipError_t hipGraphChildGraphNodeGetGraph(hipGraphNode_t node, hipGraph_t* graph);
hipError_t hipGraphAddChildGraphNode(hipGraphNode_t* node, hipGraph_t graph,
                                     const hipGraphNode_t* deps, size_t count, hipGraph_t child);
hipError_t hipGraphAddMemcpyNode1D(hipGraphNode_t* node, hipGraph_t graph,
                                   const hipGraphNode_t* deps, size_t count, void* dst,
                                   const void* src, size_t bytes, hipMemcpyKind kind);
hipError_t hipGraphAddMemcpyNode(hipGraphNode_t* node, hipGraph_t graph,
                                 const hipGraphNode_t* deps, size_t count,
                                 const hipMemcpy3DParms* params);
hipError_t hipGraphAddMemsetNode(hipGraphNode_t* node, hipGraph_t graph,
                                 const hipGraphNode_t* deps, size_t count,
                                 const hipMemsetParams* params);
hipError_t hipGraphAddDependencies(hipGraph_t graph, const hipGraphNode_t* from,
                                    const hipGraphNode_t* to, size_t count);
hipError_t hipGraphRemoveDependencies(hipGraph_t graph, const hipGraphNode_t* from,
                                    const hipGraphNode_t* to, size_t count);
hipError_t hipGraphDebugDotPrint(hipGraph_t graph, const char* path, unsigned flags);
hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t* nodes, size_t* count);
hipError_t hipGraphGetRootNodes(hipGraph_t graph, hipGraphNode_t* roots, size_t* count);
hipError_t hipGraphGetEdges(hipGraph_t graph, hipGraphNode_t* from, hipGraphNode_t* to,
                            size_t* count);
hipError_t hipGraphNodeGetType(hipGraphNode_t node, hipGraphNodeType* type);
hipError_t hipGraphNodeGetDependencies(hipGraphNode_t node, hipGraphNode_t* nodes, size_t* count);
hipError_t hipGraphNodeGetDependentNodes(hipGraphNode_t node, hipGraphNode_t* nodes, size_t* count);
hipError_t hipGraphClone(hipGraph_t* clone, hipGraph_t original);
hipError_t hipGraphNodeFindInClone(hipGraphNode_t* out, hipGraphNode_t node, hipGraph_t clone);
hipError_t hipGraphNodeSetEnabled(hipGraphExec_t exec, hipGraphNode_t node, unsigned enabled);
hipError_t hipGraphNodeGetEnabled(hipGraphExec_t exec, hipGraphNode_t node, unsigned* enabled);
hipError_t hipGraphExecGetFlags(hipGraphExec_t exec, unsigned long long* flags);
hipError_t hipGraphUpload(hipGraphExec_t exec, hipStream_t stream);
hipError_t hipGraphInstantiateWithParams(hipGraphExec_t* exec, hipGraph_t graph,
                                         hipGraphInstantiateParams* params);
hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* exec, hipGraph_t graph,
                                        unsigned long long flags);
hipError_t hipGraphExecUpdate(hipGraphExec_t exec, hipGraph_t graph, hipGraphNode_t* errorNode,
                              hipGraphExecUpdateResult* result);
hipError_t hipGraphDestroyNode(hipGraphNode_t node);
hipError_t hipGraphDestroy(hipGraph_t graph);
hipError_t hipGraphExecDestroy(hipGraphExec_t exec);
hipError_t hipFuncGetAttributes(hipFuncAttributes* attr, const void* func);
hipError_t hipGetFuncBySymbol(hipFunction_t* function, const void* symbol);
const char* hipKernelNameRef(hipFunction_t function);
const char* hipKernelNameRefByPtr(const void* symbol, hipStream_t stream);
hipError_t hipLibraryLoadData(hipLibrary_t* library, const void* code, hipJitOption*, void**,
                              unsigned, hipLibraryOption*, void**, unsigned);
hipError_t hipLibraryLoadFromFile(hipLibrary_t* library, const char* path, hipJitOption*, void**,
                                  unsigned, hipLibraryOption*, void**, unsigned);
hipError_t hipLibraryUnload(hipLibrary_t library);
hipError_t hipLibraryGetKernel(hipKernel_t* kernel, hipLibrary_t library, const char* name);
hipError_t hipLibraryGetKernelCount(unsigned* count, hipLibrary_t library);
hipError_t hipLibraryEnumerateKernels(hipKernel_t* kernels, unsigned count, hipLibrary_t library);
hipError_t hipLibraryGetModule(hipModule_t* module, hipLibrary_t library);
hipError_t hipKernelGetLibrary(hipLibrary_t* library, hipKernel_t kernel);
hipError_t hipKernelGetFunction(hipFunction_t* function, hipKernel_t kernel);
hipError_t hipKernelGetName(const char** name, hipKernel_t kernel);
hipError_t hipKernelGetParamInfo(hipKernel_t kernel, size_t index, size_t* offset, size_t* size);
hipError_t hipKernelGetAttribute(int* value, hipFunction_attribute attr, hipKernel_t kernel,
                                hipDevice_t device);
hipError_t hipModuleLoadDataEx(hipModule_t* module, const void* image, unsigned count,
                               hipJitOption* options, void** values);
hipError_t hipModuleLoadData(hipModule_t* module, const void* image);
hipError_t hipModuleLoad(hipModule_t* module, const char* path);
hipError_t hipModuleUnload(hipModule_t module);
hipError_t hipModuleGetFunctionCount(unsigned* count, hipModule_t module);
hipError_t hipModuleEnumerateFunctions(hipFunction_t* functions, unsigned count, hipModule_t module);
hipError_t hipFuncGetAttribute(int* value, hipFunction_attribute attr, hipFunction_t function);
hipError_t hipModuleGetFunction(hipFunction_t* func, hipModule_t module, const char* name);
hipError_t hipModuleLaunchKernel(hipFunction_t func, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                 hipStream_t stream, void** args, void** extra);
hipError_t hipInit(unsigned flags);
int auroraHasHalf();
hipError_t hipGetDeviceCount(int* count);
hipError_t hipDeviceGet(hipDevice_t* device, int ordinal);
hipError_t hipCtxGetCurrent(hipCtx_t* ctx);
hipError_t hipCtxGetDevice(hipDevice_t* device);
hipError_t hipCtxSynchronize();
hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t device);
hipError_t hipDeviceGetLuid(char* luid, unsigned* deviceNodeMask, hipDevice_t device);
hipError_t hipDeviceGetName(char* name, int len, hipDevice_t device);
hipError_t hipDeviceTotalMem(size_t* bytes, hipDevice_t device);
#define hipDeviceGetAttribute auroraHipDeviceGetAttributeV2
hipError_t hipDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int device);
hipError_t hipGetDevice(int* device);
hipError_t hipSetDevice(int device);
// Older exported entry points write only their original property prefix.
#define hipGetDeviceProperties auroraHipGetDevicePropertiesV4
hipError_t hipGetDeviceProperties(hipDeviceProp_t* props, int device);
hipError_t hipMalloc(void** ptr, size_t bytes);
hipError_t hipMallocAsync(void** ptr, size_t bytes, hipStream_t stream);
hipError_t hipMallocFromPoolAsync(void** ptr, size_t bytes, hipMemPool_t pool, hipStream_t stream);
hipError_t hipFreeAsync(void* ptr, hipStream_t stream);
hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t* pool, int device);
hipError_t hipDeviceGetMemPool(hipMemPool_t* pool, int device);
hipError_t hipDeviceSetMemPool(int device, hipMemPool_t pool);
hipError_t hipMemPoolCreate(hipMemPool_t* pool, const hipMemPoolProps* props);
hipError_t hipMemPoolDestroy(hipMemPool_t pool);
hipError_t hipMemPoolGetAccess(hipMemAccessFlags* flags, hipMemPool_t pool, hipMemLocation* location);
hipError_t hipMemPoolSetAccess(hipMemPool_t pool, const hipMemAccessDesc* descriptions, size_t count);
hipError_t hipMemPoolTrimTo(hipMemPool_t pool, size_t minimum);
hipError_t hipMemPoolGetAttribute(hipMemPool_t pool, hipMemPoolAttr attr, void* value);
hipError_t hipMemPoolSetAttribute(hipMemPool_t pool, hipMemPoolAttr attr, void* value);
hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned flags = hipHostMallocDefault);
hipError_t hipHostFree(void* ptr);
hipError_t hipHostGetDevicePointer(void** device, void* host, unsigned flags);
hipError_t hipHostGetFlags(unsigned* flags, void* ptr);
hipError_t hipMemGetInfo(size_t* free, size_t* total);
hipError_t hipPointerGetAttribute(void* data, hipPointer_attribute attribute, hipDeviceptr_t ptr);
hipError_t hipDrvPointerGetAttributes(unsigned count, hipPointer_attribute* attributes,
                                       void** data, hipDeviceptr_t ptr);
hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attrs, const void* ptr);
hipError_t hipMemAdvise(const void* ptr, size_t bytes, hipMemoryAdvise advice, int device);
hipError_t hipMemAdvise_v2(const void* ptr, size_t bytes, hipMemoryAdvise advice, hipMemLocation location);
hipError_t hipMemPrefetchAsync(const void* ptr, size_t bytes, int device, hipStream_t stream = nullptr);
hipError_t hipMemPrefetchAsync_v2(const void* ptr, size_t bytes, hipMemLocation location,
                                  unsigned flags, hipStream_t stream = nullptr);
hipError_t hipMemPrefetchBatchAsync(void** ptrs, size_t* sizes, size_t count,
                                    hipMemLocation* locations, size_t* indices, size_t locationCount,
                                    unsigned long long flags, hipStream_t stream);
hipError_t hipMemRangeGetAttribute(void* data, size_t size, hipMemRangeAttribute attr,
                                    const void* ptr, size_t bytes);
hipError_t hipMemRangeGetAttributes(void** data, size_t* sizes, hipMemRangeAttribute* attrs,
                                     size_t count, const void* ptr, size_t bytes);
hipError_t hipMallocManaged(void** ptr, size_t bytes, unsigned flags = hipMemAttachGlobal);
hipError_t hipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height);
hipError_t hipMalloc3D(hipPitchedPtr* dst, hipExtent extent);
hipError_t hipMemcpyParam2D(const hip_Memcpy2D* copy);
hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D* copy, hipStream_t stream = nullptr);
hipError_t hipDrvMemcpy2DUnaligned(const hip_Memcpy2D* copy);
hipError_t hipDrvMemcpy3D(const HIP_MEMCPY3D* copy);
hipError_t hipDrvMemcpy3DAsync(const HIP_MEMCPY3D* copy, hipStream_t stream);
hipError_t hipMemcpy3D(const hipMemcpy3DParms* params);
hipError_t hipMemcpy3DAsync(const hipMemcpy3DParms* params, hipStream_t stream = nullptr);
hipError_t hipMemset3D(hipPitchedPtr dst, int value, hipExtent extent);
hipError_t hipMemset3DAsync(hipPitchedPtr dst, int value, hipExtent extent,
                           hipStream_t stream = nullptr);
hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                       size_t height, hipMemcpyKind kind);
hipError_t hipMemset2D(void* dst, size_t pitch, int value, size_t width, size_t height);
hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                            size_t height, hipMemcpyKind kind, hipStream_t stream = nullptr);
hipError_t hipMemset2DAsync(void* dst, size_t pitch, int value, size_t width, size_t height,
                            hipStream_t stream = nullptr);
hipError_t hipMemGetAddressRange(void** base, size_t* size, void* ptr);
hipError_t hipFree(void* ptr);
hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind);
hipError_t hipMemAllocPitch(hipDeviceptr_t* dst, size_t* pitch, size_t width, size_t height,
                            unsigned elementSizeBytes);
hipError_t hipMemPtrGetInfo(void* ptr, size_t* size);
hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, const void* src, size_t bytes);
hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, const void* src, size_t bytes, hipStream_t stream);
hipError_t hipMemcpyDtoH(void* dst, hipDeviceptr_t src, size_t bytes);
hipError_t hipMemcpyDtoHAsync(void* dst, hipDeviceptr_t src, size_t bytes, hipStream_t stream);
hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src, size_t bytes);
hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src, size_t bytes, hipStream_t stream);
hipError_t hipMemsetD8(hipDeviceptr_t dst, unsigned char value, size_t count);
hipError_t hipMemsetD8Async(hipDeviceptr_t dst, unsigned char value, size_t count, hipStream_t stream = nullptr);
hipError_t hipMemsetD2D8(hipDeviceptr_t dst, size_t pitch, unsigned char value, size_t width, size_t height);
hipError_t hipMemsetD2D8Async(hipDeviceptr_t dst, size_t pitch, unsigned char value, size_t width, size_t height, hipStream_t stream = nullptr);
hipError_t hipMemsetD16(hipDeviceptr_t dst, unsigned short value, size_t count);
hipError_t hipMemsetD16Async(hipDeviceptr_t dst, unsigned short value, size_t count, hipStream_t stream = nullptr);
hipError_t hipMemsetD2D16(hipDeviceptr_t dst, size_t pitch, unsigned short value, size_t width, size_t height);
hipError_t hipMemsetD2D16Async(hipDeviceptr_t dst, size_t pitch, unsigned short value, size_t width, size_t height, hipStream_t stream = nullptr);
hipError_t hipMemsetD32(hipDeviceptr_t dst, int value, size_t count);
hipError_t hipMemsetD32Async(hipDeviceptr_t dst, int value, size_t count, hipStream_t stream = nullptr);
hipError_t hipMemsetD2D32(hipDeviceptr_t dst, size_t pitch, unsigned int value, size_t width, size_t height);
hipError_t hipMemsetD2D32Async(hipDeviceptr_t dst, size_t pitch, unsigned int value, size_t width, size_t height, hipStream_t stream = nullptr);
hipError_t hipMemset(void* dst, int value, size_t bytes);
hipError_t hipDeviceSynchronize();
hipError_t hipEventCreate(hipEvent_t* event);
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned flags);
hipError_t hipEventDestroy(hipEvent_t event);
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream = nullptr);
hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop);
hipError_t hipEventQuery(hipEvent_t event);
hipError_t hipEventSynchronize(hipEvent_t event);
hipError_t hipStreamWaitEvent(hipStream_t stream, hipEvent_t event, unsigned flags);
hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream = nullptr,
                                    unsigned flags = hipEventRecordDefault);
hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest);
hipError_t hipStreamCreateWithPriority(hipStream_t* stream, unsigned flags, int priority);
hipError_t hipStreamGetPriority(hipStream_t stream, int* priority);
hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t* device);
hipError_t hipStreamGetId(hipStream_t stream, unsigned long long* id);
hipError_t hipStreamGetAttribute(hipStream_t stream, hipStreamAttrID attr, hipStreamAttrValue* value);
hipError_t hipStreamSetAttribute(hipStream_t stream, hipStreamAttrID attr, const hipStreamAttrValue* value);
hipError_t hipStreamCopyAttributes(hipStream_t dst, hipStream_t src);
constexpr unsigned hipIpcMemLazyEnablePeerAccess = 1;
#define HIP_IPC_HANDLE_SIZE 64
struct hipIpcMemHandle_t { char reserved[HIP_IPC_HANDLE_SIZE]; };
struct hipIpcEventHandle_t { char reserved[HIP_IPC_HANDLE_SIZE]; };
constexpr unsigned hipDeviceMallocDefault = 0, hipDeviceMallocFinegrained = 1,
                   hipMallocSignalMemory = 2, hipDeviceMallocUncached = 3, hipDeviceMallocContiguous = 4;
constexpr unsigned hipStreamWaitValueGte = 0, hipStreamWaitValueEq = 1,
                   hipStreamWaitValueAnd = 2, hipStreamWaitValueNor = 3;
constexpr unsigned hipStreamWriteValueDefault = 0, hipExtStreamWriteValueIncrement = 0x1000,
                   hipExtStreamWriteValueDecrement = 0x1001;
enum hipStreamBatchMemOpType {
    hipStreamMemOpWaitValue32 = 1, hipStreamMemOpWriteValue32 = 2,
    hipStreamMemOpFlushRemoteWrites = 3, hipStreamMemOpWaitValue64 = 4,
    hipStreamMemOpWriteValue64 = 5, hipStreamMemOpBarrier = 6
};
union hipStreamBatchMemOpParams {
    hipStreamBatchMemOpType operation;
    struct Value {
        hipStreamBatchMemOpType operation;
        hipDeviceptr_t address;
        union { uint32_t value; uint64_t value64; };
        unsigned flags;
        hipDeviceptr_t alias;
    } waitValue, writeValue;
    struct { hipStreamBatchMemOpType operation; unsigned flags; } flushRemoteWrites, memoryBarrier;
    uint64_t pad[6];
};
struct hipBatchMemOpNodeParams {
    hipCtx_t ctx;
    unsigned count;
    hipStreamBatchMemOpParams* paramArray;
    unsigned flags;
};

hipError_t hipIpcGetEventHandle(hipIpcEventHandle_t* handle, hipEvent_t event);
hipError_t hipIpcOpenEventHandle(hipEvent_t* event, hipIpcEventHandle_t handle);
hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* ptr);
hipError_t hipIpcOpenMemHandle(void** ptr, hipIpcMemHandle_t handle, unsigned flags);
hipError_t hipIpcCloseMemHandle(void* ptr);
hipError_t hipExtMallocWithFlags(void** ptr, size_t bytes, unsigned flags);
hipError_t hipExtStreamCreateWithCUMask(hipStream_t* stream, uint32_t size, const uint32_t* mask);
hipError_t hipExtStreamGetCUMask(hipStream_t stream, uint32_t size, uint32_t* mask);
hipError_t hipStreamWriteValue32(hipStream_t stream, void* ptr, uint32_t value, unsigned flags = 0);
hipError_t hipStreamWriteValue64(hipStream_t stream, void* ptr, uint64_t value, unsigned flags = 0);
hipError_t hipStreamWaitValue32(hipStream_t stream, void* ptr, uint32_t value, unsigned flags,
                                uint32_t mask = UINT32_MAX);
hipError_t hipStreamWaitValue64(hipStream_t stream, void* ptr, uint64_t value, unsigned flags,
                                uint64_t mask = UINT64_MAX);
hipError_t hipStreamBatchMemOp(hipStream_t stream, unsigned count, hipStreamBatchMemOpParams* params,
                               unsigned flags);
hipError_t hipGetProcAddress_spt(const char* symbol, void** pfn, int hipVersion, uint64_t flags,
                                 hipDriverProcAddressQueryResult* symbolStatus);
hipError_t hipMemcpy_spt(void* dst, const void* src, size_t bytes, hipMemcpyKind kind);
hipError_t hipStreamCreate(hipStream_t* stream);
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned flags);
hipError_t hipStreamGetFlags(hipStream_t stream, unsigned* flags);
hipError_t hipStreamDestroy(hipStream_t stream);
hipError_t hipStreamSynchronize(hipStream_t stream);
hipError_t hipStreamQuery(hipStream_t stream);
hipError_t hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes, size_t count,
                               hipMemcpyAttributes* attrs, size_t* indices, size_t numAttrs,
                               size_t* failIdx, hipStream_t stream = nullptr);
hipError_t hipMemcpy3DBatchAsync(size_t count, hipMemcpy3DBatchOp* ops, size_t* failIdx,
                                 unsigned long long flags, hipStream_t stream = nullptr);
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                          hipStream_t stream = nullptr);
hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t stream = nullptr);
hipError_t hipGetLastError();
hipError_t hipPeekAtLastError();
const char* hipGetErrorName(hipError_t error);
const char* hipGetErrorString(hipError_t error);
}
template <class T> hipError_t hipMallocAsync(T** ptr, size_t bytes, hipStream_t stream) {
    return hipMallocAsync(reinterpret_cast<void**>(ptr), bytes, stream);
}
template <class T>
hipError_t hipMallocFromPoolAsync(T** ptr, size_t bytes, hipMemPool_t pool, hipStream_t stream) {
    return hipMallocFromPoolAsync(reinterpret_cast<void**>(ptr), bytes, pool, stream);
}
template <class T>
hipError_t hipMallocAsync(T** ptr, size_t bytes, hipMemPool_t pool, hipStream_t stream) {
    return hipMallocFromPoolAsync(reinterpret_cast<void**>(ptr), bytes, pool, stream);
}
template <class T> hipError_t hipMalloc(T** ptr, size_t bytes) {
    return hipMalloc(reinterpret_cast<void**>(ptr), bytes);
}

template <class T>
hipError_t hipMallocManaged(T** ptr, size_t bytes, unsigned flags = hipMemAttachGlobal) {
    return hipMallocManaged(reinterpret_cast<void**>(ptr), bytes, flags);
}
template <class T> hipError_t hipMallocPitch(T** ptr, size_t* pitch, size_t width, size_t height) {
    return hipMallocPitch(reinterpret_cast<void**>(ptr), pitch, width, height);
}

template <class T>
hipError_t hipHostMalloc(T** ptr, size_t bytes, unsigned flags = hipHostMallocDefault) {
    return hipHostMalloc(reinterpret_cast<void**>(ptr), bytes, flags);
}
template <class T> hipError_t hipHostGetDevicePointer(T** device, void* host, unsigned flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void**>(device), host, flags);
}

template <class T> hipError_t hipMallocHost(T** ptr, size_t bytes) {
    return hipMallocHost(reinterpret_cast<void**>(ptr), bytes);
}
template <class T> hipError_t hipHostAlloc(T** ptr, size_t bytes, unsigned flags = 0) {
    return hipHostAlloc(reinterpret_cast<void**>(ptr), bytes, flags);
}

// Resolve overloaded and templated device functions before converting them
// to the untyped ABI. Keep nullptr calls on the C entry points.
template<class F, std::enable_if_t<std::is_function_v<std::remove_pointer_t<F>>, int> = 0>
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, F f, int threads, size_t bytes) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(blocks, reinterpret_cast<const void*>(f), threads, bytes);
}
template<class F, std::enable_if_t<std::is_function_v<std::remove_pointer_t<F>>, int> = 0>
hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* blocks, F f, int threads,
                                                                  size_t bytes, unsigned flags = 0) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        blocks, reinterpret_cast<const void*>(f), threads, bytes, flags);
}
template<class F, std::enable_if_t<std::is_function_v<std::remove_pointer_t<F>>, int> = 0>
hipError_t hipOccupancyMaxPotentialBlockSize(int* grid, int* block, F f, size_t bytes = 0, int limit = 0) {
    return hipOccupancyMaxPotentialBlockSize(grid, block, reinterpret_cast<const void*>(f), bytes, limit);
}
template<class F, std::enable_if_t<std::is_function_v<std::remove_pointer_t<F>>, int> = 0>
hipError_t hipOccupancyMaxPotentialBlockSizeWithFlags(int* grid, int* block, F f, size_t bytes,
                                                      int limit, unsigned flags) {
    return hipOccupancyMaxPotentialBlockSizeWithFlags(
        grid, block, reinterpret_cast<const void*>(f), bytes, limit, flags);
}
template<class R, class... Args>
hipError_t hipFuncGetAttributes(hipFuncAttributes* attrs, R (*fn)(Args...)) {
    return hipFuncGetAttributes(attrs, reinterpret_cast<const void*>(fn));
}
template<class R, class... Args>
hipError_t hipFuncSetAttribute(R (*fn)(Args...), hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(fn), attr, value);
}
template<class R, class... Args>
hipError_t hipFuncSetCacheConfig(R (*fn)(Args...), hipFuncCache_t config) {
    return hipFuncSetCacheConfig(reinterpret_cast<const void*>(fn), config);
}
template<class R, class... Args>
hipError_t hipLaunchCooperativeKernel(R (*fn)(Args...), dim3 grid, dim3 block, void** args,
                                      unsigned shared = 0, hipStream_t stream = nullptr) {
    return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(fn), grid, block, args, shared, stream);
}

// Convert arguments to the declared device parameter types before exposing
// their storage through HIP's untyped launch interface.
template<class... Formal, class... Actual>
hipError_t hipLaunchKernelEx(const hipLaunchConfig_t* config,
        hipError_t (*fn)(dim3, dim3, size_t, hipStream_t, Formal...), Actual&&... values) {
    return [&](Formal... args) {
        void* slots[] = {&args...};
        return hipLaunchKernelExC(config, reinterpret_cast<const void*>(fn), slots);
    }(std::forward<Actual>(values)...);
}

namespace aurora {
hipError_t recordError(hipError_t error);
// Generated wrappers publish their shader layout for HIP's untyped void**
// interface. Constructing this metadata does not create a Vulkan device.
struct KernelInfo {
    const uint32_t* code;
    size_t bytes;
    // p = pointer, b/w/s/q = 1/2/4/8 byte scalar. Empty or "-" means no arguments.
    const char* layout;
    size_t staticBytes;
    bool dynamic, needsHalf;
    uint32_t maxThreads, halfMask, subgroupOps, minWarpSize, vec2Mask, vec4Mask;
    const char* name;
};
struct KernelRegistration {
    const void* address;
    KernelInfo info;
    KernelRegistration* next;
    hipFunction_t handle;
    KernelRegistration(const void* key, KernelInfo metadata);
    ~KernelRegistration();
    KernelRegistration(const KernelRegistration&) = delete;
    KernelRegistration& operator=(const KernelRegistration&) = delete;
};
// Divide the limit instead of multiplying three potentially large dimensions.
inline bool fitsLaunchBounds(dim3 block, uint32_t limit) {
    return block.x && block.y && block.z && block.x <= limit / block.y / block.z;
}
template <class T> uint32_t bits(T value) {
    static_assert(sizeof(T) == 4);
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
}
enum CoopMatrixMask : uint32_t {
    CoopMatFP16_16x16x16_F32 = 1u << 0,
    CoopMatFP32_8x8x8_F32 = 1u << 1,
    CoopMatBF16_16x16x16_F32 = 1u << 2,
    CoopMat2 = 1u << 3, // Tensor addressing for supported KHR shapes.
    CoopMatINT8_16x16x16_I32 = 1u << 4,
};
struct CoopMatrixCaps {
    uint32_t mask;
    uint32_t subgroupSize;
    uint32_t maxInvocations;
};
CoopMatrixCaps coopMatrixCaps();

hipError_t launch(dim3 grid, dim3 block, size_t shared, hipStream_t stream, const uint32_t* code,
                  size_t bytes, const std::vector<const void*>& pointers,
                  std::vector<uint32_t> scalars, size_t staticBytes = 0, bool dynamic = false,
                  bool subviews = false, uint32_t halfMask = 0, bool needsHalf = false,
                  uint32_t subgroupOps = 0, uint32_t minWarpSize = 0,
                  uint32_t vec2Mask = 0, uint32_t vec4Mask = 0,
                  hipEvent_t start = nullptr, hipEvent_t stop = nullptr);
} // namespace aurora
#ifndef HIP_SYMBOL
#define HIP_SYMBOL(X) X
#endif
#ifndef HIP_KERNEL_NAME
#define HIP_KERNEL_NAME(...) __VA_ARGS__
#endif
#if defined(__HIP__) && defined(__clang__) && !defined(__HIP_PLATFORM_AURORA__)
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) \
    kernel<<<grid, block, shared, stream>>>(__VA_ARGS__)
#else
#define hipLaunchKernelGGL(kernel, ...) kernel(__VA_ARGS__)
#endif

#include <hip/hip_vmm_arrays.h>

// Direct inclusion of hip_vmm_arrays.h reaches this point before it has
// defined the channel descriptors used by texture resources.
#ifdef hipArrayDefault
using hipSurfaceObject_t = struct __hip_surface*;
enum hipResourceType {
    hipResourceTypeArray, hipResourceTypeMipmappedArray, hipResourceTypeLinear, hipResourceTypePitch2D
};
enum hipTextureAddressMode {
    hipAddressModeWrap, hipAddressModeClamp, hipAddressModeMirror, hipAddressModeBorder
};
enum hipTextureFilterMode { hipFilterModePoint, hipFilterModeLinear };
enum hipTextureReadMode { hipReadModeElementType, hipReadModeNormalizedFloat };
enum hipResourceViewFormat {
    hipResViewFormatNone,
    hipResViewFormatUnsignedChar1, hipResViewFormatUnsignedChar2, hipResViewFormatUnsignedChar4,
    hipResViewFormatSignedChar1, hipResViewFormatSignedChar2, hipResViewFormatSignedChar4,
    hipResViewFormatUnsignedShort1, hipResViewFormatUnsignedShort2, hipResViewFormatUnsignedShort4,
    hipResViewFormatSignedShort1, hipResViewFormatSignedShort2, hipResViewFormatSignedShort4,
    hipResViewFormatUnsignedInt1, hipResViewFormatUnsignedInt2, hipResViewFormatUnsignedInt4,
    hipResViewFormatSignedInt1, hipResViewFormatSignedInt2, hipResViewFormatSignedInt4,
    hipResViewFormatHalf1, hipResViewFormatHalf2, hipResViewFormatHalf4,
    hipResViewFormatFloat1, hipResViewFormatFloat2, hipResViewFormatFloat4,
    hipResViewFormatUnsignedBlockCompressed1, hipResViewFormatUnsignedBlockCompressed2,
    hipResViewFormatUnsignedBlockCompressed3, hipResViewFormatUnsignedBlockCompressed4,
    hipResViewFormatSignedBlockCompressed4, hipResViewFormatUnsignedBlockCompressed5,
    hipResViewFormatSignedBlockCompressed5, hipResViewFormatUnsignedBlockCompressed6H,
    hipResViewFormatSignedBlockCompressed6H, hipResViewFormatUnsignedBlockCompressed7
};
struct hipResourceDesc {
    hipResourceType resType;
    union {
        struct { hipArray_t array; } array;
        struct { hipMipmappedArray_t mipmap; } mipmap;
        struct { void* devPtr; hipChannelFormatDesc desc; size_t sizeInBytes; } linear;
        struct { void* devPtr; hipChannelFormatDesc desc; size_t width, height, pitchInBytes; } pitch2D;
    } res;
};
struct hipResourceViewDesc {
    hipResourceViewFormat format;
    size_t width, height, depth;
    unsigned firstMipmapLevel, lastMipmapLevel, firstLayer, lastLayer;
};
struct hipTextureDesc {
    hipTextureAddressMode addressMode[3];
    hipTextureFilterMode filterMode;
    hipTextureReadMode readMode;
    int sRGB;
    float borderColor[4];
    int normalizedCoords;
    unsigned maxAnisotropy;
    hipTextureFilterMode mipmapFilterMode;
    float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
};
struct textureReference {
    int normalized;
    hipTextureReadMode readMode;
    hipTextureFilterMode filterMode;
    hipTextureAddressMode addressMode[3];
    hipChannelFormatDesc channelDesc;
    int sRGB;
    unsigned maxAnisotropy;
    hipTextureFilterMode mipmapFilterMode;
    float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
    hipTextureObject_t textureObject;
    int numChannels;
    hipArray_Format format;
};
using hipTexRef = textureReference*;
constexpr int hipTextureType1D = 1, hipTextureType2D = 2, hipTextureType3D = 3,
              hipTextureTypeCubemap = 12, hipTextureType1DLayered = 0xf1,
              hipTextureType2DLayered = 0xf2, hipTextureTypeCubemapLayered = 0xfc;
extern "C" {
hipError_t hipCreateTextureObject(hipTextureObject_t* object, const hipResourceDesc* resource,
                                  const hipTextureDesc* texture, const hipResourceViewDesc* view = nullptr);
hipError_t hipDestroyTextureObject(hipTextureObject_t object);
hipError_t hipGetTextureObjectResourceDesc(hipResourceDesc* out, hipTextureObject_t object);
hipError_t hipGetTextureObjectTextureDesc(hipTextureDesc* out, hipTextureObject_t object);
hipError_t hipGetTextureObjectResourceViewDesc(hipResourceViewDesc* out, hipTextureObject_t object);
hipError_t hipCreateSurfaceObject(hipSurfaceObject_t* object, const hipResourceDesc* resource);
hipError_t hipDestroySurfaceObject(hipSurfaceObject_t object);
hipError_t hipGetSurfaceObjectResourceDesc(hipResourceDesc* out, hipSurfaceObject_t object);
}
#endif

#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
#define hipGetProcAddress hipGetProcAddress_spt
#endif
