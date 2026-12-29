#pragma once

// Source aliases for the Aurora HIP subset. Preserve the typed allocation
// overloads and default arguments of the underlying C++ declarations.
#include <hip/hip_runtime.h>

using cudaError_t = hipError_t;
using cudaMemcpyKind = hipMemcpyKind;
using cudaUUID_t = hipUUID;
using cudaDeviceProp = hipDeviceProp_t;
using cudaDeviceAttr = hipDeviceAttribute_t;
#define cudaDeviceGetAttribute hipDeviceGetAttribute
inline constexpr auto cudaDevAttrMaxThreadsPerBlock = hipDeviceAttributeMaxThreadsPerBlock;
inline constexpr auto cudaDevAttrMaxBlockDimX = hipDeviceAttributeMaxBlockDimX;
inline constexpr auto cudaDevAttrMaxBlockDimY = hipDeviceAttributeMaxBlockDimY;
inline constexpr auto cudaDevAttrMaxBlockDimZ = hipDeviceAttributeMaxBlockDimZ;
inline constexpr auto cudaDevAttrMaxGridDimX = hipDeviceAttributeMaxGridDimX;
inline constexpr auto cudaDevAttrMaxGridDimY = hipDeviceAttributeMaxGridDimY;
inline constexpr auto cudaDevAttrMaxGridDimZ = hipDeviceAttributeMaxGridDimZ;
inline constexpr auto cudaDevAttrMaxSharedMemoryPerBlock =
    hipDeviceAttributeMaxSharedMemoryPerBlock;
inline constexpr auto cudaDevAttrMaxSharedMemoryPerMultiprocessor =
    hipDeviceAttributeMaxSharedMemoryPerMultiprocessor;
inline constexpr auto cudaDevAttrMaxSharedMemoryPerBlockOptin =
    hipDeviceAttributeSharedMemPerBlockOptin;
inline constexpr auto cudaDevAttrWarpSize = hipDeviceAttributeWarpSize;
inline constexpr auto cudaDevAttrMultiProcessorCount = hipDeviceAttributeMultiprocessorCount;
inline constexpr auto cudaDevAttrMaxThreadsPerMultiProcessor =
    hipDeviceAttributeMaxThreadsPerMultiProcessor;
inline constexpr auto cudaDevAttrMaxBlocksPerMultiProcessor =
    hipDeviceAttributeMaxBlocksPerMultiProcessor;
inline constexpr auto cudaDevAttrComputeCapabilityMajor =
    hipDeviceAttributeComputeCapabilityMajor;
inline constexpr auto cudaDevAttrComputeCapabilityMinor =
    hipDeviceAttributeComputeCapabilityMinor;
inline constexpr auto cudaDevAttrL2CacheSize = hipDeviceAttributeL2CacheSize;
inline constexpr auto cudaDevAttrClockRate = hipDeviceAttributeClockRate;
inline constexpr auto cudaDevAttrMemoryClockRate = hipDeviceAttributeMemoryClockRate;
inline constexpr auto cudaDevAttrMemoryBusWidth = hipDeviceAttributeMemoryBusWidth;
inline constexpr auto cudaDevAttrHostRegisterSupported = hipDeviceAttributeHostRegisterSupported;
inline constexpr auto cudaDevAttrCooperativeLaunch = hipDeviceAttributeCooperativeLaunch;
inline constexpr auto cudaDevAttrIntegrated = hipDeviceAttributeIntegrated;
inline constexpr auto cudaDevAttrCanMapHostMemory = hipDeviceAttributeCanMapHostMemory;
inline constexpr auto cudaDevAttrManagedMemory = hipDeviceAttributeManagedMemory;
inline constexpr auto cudaDevAttrUnifiedAddressing = hipDeviceAttributeUnifiedAddressing;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;

inline constexpr auto cudaSuccess = hipSuccess;
inline constexpr auto cudaErrorInvalidValue = hipErrorInvalidValue;
inline constexpr auto cudaErrorMemoryAllocation = hipErrorOutOfMemory;
inline constexpr auto cudaErrorInitializationError = hipErrorInitializationError;
inline constexpr auto cudaErrorInvalidConfiguration = hipErrorInvalidConfiguration;
inline constexpr auto cudaErrorInvalidDevicePointer = hipErrorInvalidDevicePointer;
inline constexpr auto cudaErrorInvalidMemcpyDirection = hipErrorInvalidMemcpyDirection;
inline constexpr auto cudaErrorNoDevice = hipErrorNoDevice;
inline constexpr auto cudaErrorInvalidDevice = hipErrorInvalidDevice;
inline constexpr auto cudaErrorInvalidResourceHandle = hipErrorInvalidResourceHandle;
inline constexpr auto cudaErrorNotReady = hipErrorNotReady;
inline constexpr auto cudaErrorLaunchFailure = hipErrorLaunchFailure;
inline constexpr auto cudaErrorLaunchOutOfResources = hipErrorLaunchOutOfResources;
inline constexpr auto cudaErrorInvalidDeviceFunction = hipErrorInvalidDeviceFunction;
inline constexpr auto cudaErrorUnsupportedLimit = hipErrorUnsupportedLimit;
inline constexpr auto cudaErrorHostMemoryAlreadyRegistered = hipErrorHostMemoryAlreadyRegistered;
inline constexpr auto cudaErrorHostMemoryNotRegistered = hipErrorHostMemoryNotRegistered;
inline constexpr auto cudaErrorNotSupported = hipErrorNotSupported;
inline constexpr auto cudaErrorUnknown = hipErrorUnknown;

inline constexpr auto cudaMemcpyHostToHost = hipMemcpyHostToHost;
inline constexpr auto cudaMemcpyHostToDevice = hipMemcpyHostToDevice;
inline constexpr auto cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost;
inline constexpr auto cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
inline constexpr auto cudaMemcpyDefault = hipMemcpyDefault;
inline constexpr auto cudaMemAttachGlobal = hipMemAttachGlobal;
inline constexpr auto cudaEventDefault = hipEventDefault;
inline constexpr auto cudaEventBlockingSync = hipEventBlockingSync;
inline constexpr auto cudaEventDisableTiming = hipEventDisableTiming;

#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
using cudaMemPool_t = hipMemPool_t;
using cudaMemLocationType = hipMemLocationType;
using cudaMemLocation = hipMemLocation;
using cudaMemAllocationType = hipMemAllocationType;
using cudaMemAllocationHandleType = hipMemAllocationHandleType;
using cudaMemPoolProps = hipMemPoolProps;
using cudaMemAccessFlags = hipMemAccessFlags;
using cudaMemAccessDesc = hipMemAccessDesc;
inline constexpr auto cudaMemLocationTypeDevice = hipMemLocationTypeDevice;
inline constexpr auto cudaMemAllocationTypePinned = hipMemAllocationTypePinned;
inline constexpr auto cudaMemHandleTypeNone = hipMemHandleTypeNone;
inline constexpr auto cudaMemHandleTypePosixFileDescriptor = hipMemHandleTypePosixFileDescriptor;
inline constexpr auto cudaMemAccessFlagsProtNone = hipMemAccessFlagsProtNone;
inline constexpr auto cudaMemAccessFlagsProtRead = hipMemAccessFlagsProtRead;
inline constexpr auto cudaMemAccessFlagsProtReadWrite = hipMemAccessFlagsProtReadWrite;
#define cudaMemPoolCreate hipMemPoolCreate
#define cudaMemPoolDestroy hipMemPoolDestroy
#define cudaMemPoolGetAccess hipMemPoolGetAccess
#define cudaMemPoolSetAccess hipMemPoolSetAccess
using cudaMemPoolAttr = hipMemPoolAttr;
inline constexpr auto cudaDevAttrMemoryPoolsSupported = hipDeviceAttributeMemoryPoolsSupported;
inline constexpr auto cudaMemPoolAttrReleaseThreshold = hipMemPoolAttrReleaseThreshold;
inline constexpr auto cudaMemPoolAttrReservedMemCurrent = hipMemPoolAttrReservedMemCurrent;
inline constexpr auto cudaMemPoolAttrReservedMemHigh = hipMemPoolAttrReservedMemHigh;
inline constexpr auto cudaMemPoolAttrUsedMemCurrent = hipMemPoolAttrUsedMemCurrent;
inline constexpr auto cudaMemPoolAttrUsedMemHigh = hipMemPoolAttrUsedMemHigh;
#define cudaMallocAsync hipMallocAsync
#define cudaFreeAsync hipFreeAsync
#define cudaMallocFromPoolAsync hipMallocFromPoolAsync
#define cudaDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define cudaDeviceGetMemPool hipDeviceGetMemPool
#define cudaDeviceSetMemPool hipDeviceSetMemPool
#define cudaMemPoolGetAttribute hipMemPoolGetAttribute
#define cudaMemPoolSetAttribute hipMemPoolSetAttribute
#define cudaMemPoolTrimTo hipMemPoolTrimTo
#define cudaMalloc hipMalloc
using cudaMemoryAdvise = hipMemoryAdvise;
using cudaMemRangeAttribute = hipMemRangeAttribute;
inline constexpr auto cudaMemLocationTypeHost = hipMemLocationTypeHost;
inline constexpr auto cudaCpuDeviceId = hipCpuDeviceId;
inline constexpr auto cudaInvalidDeviceId = hipInvalidDeviceId;
inline constexpr auto cudaMemAttachHost = hipMemAttachHost;
inline constexpr auto cudaMemAttachSingle = hipMemAttachSingle;
inline constexpr auto cudaMemAdviseSetReadMostly = hipMemAdviseSetReadMostly;
inline constexpr auto cudaMemAdviseUnsetReadMostly = hipMemAdviseUnsetReadMostly;
inline constexpr auto cudaMemAdviseSetPreferredLocation = hipMemAdviseSetPreferredLocation;
inline constexpr auto cudaMemAdviseUnsetPreferredLocation = hipMemAdviseUnsetPreferredLocation;
inline constexpr auto cudaMemAdviseSetAccessedBy = hipMemAdviseSetAccessedBy;
inline constexpr auto cudaMemAdviseUnsetAccessedBy = hipMemAdviseUnsetAccessedBy;
inline constexpr auto cudaMemRangeAttributeReadMostly = hipMemRangeAttributeReadMostly;
inline constexpr auto cudaMemRangeAttributePreferredLocation = hipMemRangeAttributePreferredLocation;
inline constexpr auto cudaMemRangeAttributeAccessedBy = hipMemRangeAttributeAccessedBy;
inline constexpr auto cudaMemRangeAttributeLastPrefetchLocation = hipMemRangeAttributeLastPrefetchLocation;
#define cudaMemAdvise hipMemAdvise
#define cudaMemPrefetchAsync hipMemPrefetchAsync
#define cudaMemRangeGetAttribute hipMemRangeGetAttribute
#define cudaMemRangeGetAttributes hipMemRangeGetAttributes
#define cudaMallocManaged hipMallocManaged
#define cudaMallocPitch hipMallocPitch
#define cudaFree hipFree
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemset hipMemset
#define cudaMemset2D hipMemset2D
#define cudaMemset2DAsync hipMemset2DAsync
#define cudaMemsetAsync hipMemsetAsync
#define cudaDeviceSynchronize hipDeviceSynchronize
inline constexpr auto cudaStreamDefault = hipStreamDefault;
inline constexpr auto cudaStreamNonBlocking = hipStreamNonBlocking;
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamGetFlags hipStreamGetFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventSynchronize hipEventSynchronize
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorName hipGetErrorName
#define cudaGetErrorString hipGetErrorString

inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags = 0) {
    return hipStreamWaitEvent(stream, event, flags);
}

using cudaPointerAttributes = hipPointerAttribute_t;
using cudaMemoryType = hipMemoryType;
inline constexpr auto cudaMemoryTypeUnregistered = hipMemoryTypeUnregistered;
inline constexpr auto cudaMemoryTypeHost = hipMemoryTypeHost;
inline constexpr auto cudaMemoryTypeDevice = hipMemoryTypeDevice;
inline constexpr auto cudaMemoryTypeManaged = hipMemoryTypeManaged;
inline constexpr auto cudaHostAllocDefault = hipHostMallocDefault;
inline constexpr auto cudaHostAllocPortable = hipHostMallocPortable;
inline constexpr auto cudaHostAllocMapped = hipHostMallocMapped;
inline constexpr auto cudaHostAllocWriteCombined = hipHostMallocWriteCombined;
inline constexpr auto cudaHostRegisterDefault = hipHostRegisterDefault;
inline constexpr auto cudaHostRegisterPortable = hipHostRegisterPortable;
inline constexpr auto cudaHostRegisterMapped = hipHostRegisterMapped;
inline constexpr auto cudaHostRegisterIoMemory = hipHostRegisterIoMemory;
inline constexpr auto cudaHostRegisterReadOnly = hipHostRegisterReadOnly;
#define cudaMallocHost hipHostMalloc
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostGetFlags hipHostGetFlags
#define cudaPointerGetAttributes hipPointerGetAttributes

using cudaLimit = hipLimit_t;
inline constexpr auto cudaLimitStackSize = hipLimitStackSize;
inline constexpr auto cudaLimitPrintfFifoSize = hipLimitPrintfFifoSize;
inline constexpr auto cudaLimitMallocHeapSize = hipLimitMallocHeapSize;
#define cudaDeviceSetLimit hipDeviceSetLimit
#define cudaDeviceGetLimit hipDeviceGetLimit

inline constexpr auto cudaDeviceScheduleAuto = hipDeviceScheduleAuto;
inline constexpr auto cudaDeviceScheduleSpin = hipDeviceScheduleSpin;
inline constexpr auto cudaDeviceScheduleYield = hipDeviceScheduleYield;
inline constexpr auto cudaDeviceScheduleBlockingSync = hipDeviceScheduleBlockingSync;
inline constexpr auto cudaDeviceScheduleMask = hipDeviceScheduleMask;
inline constexpr auto cudaDeviceMapHost = hipDeviceMapHost;
inline constexpr auto cudaDeviceLmemResizeToMax = hipDeviceLmemResizeToMax;
#define cudaDeviceReset hipDeviceReset
#define cudaGetDeviceFlags hipGetDeviceFlags
#define cudaSetDeviceFlags hipSetDeviceFlags

using cudaFuncAttribute = hipFuncAttribute;
using cudaFuncAttributes = hipFuncAttributes;
inline constexpr auto cudaFuncAttributeMaxDynamicSharedMemorySize =
    hipFuncAttributeMaxDynamicSharedMemorySize;
inline constexpr auto cudaFuncAttributePreferredSharedMemoryCarveout =
    hipFuncAttributePreferredSharedMemoryCarveout;
inline constexpr auto cudaFuncAttributeClusterDimMustBeSet = hipFuncAttributeClusterDimMustBeSet;
inline constexpr auto cudaFuncAttributeRequiredClusterWidth = hipFuncAttributeRequiredClusterWidth;
inline constexpr auto cudaFuncAttributeRequiredClusterHeight = hipFuncAttributeRequiredClusterHeight;
inline constexpr auto cudaFuncAttributeRequiredClusterDepth = hipFuncAttributeRequiredClusterDepth;
inline constexpr auto cudaFuncAttributeNonPortableClusterSizeAllowed =
    hipFuncAttributeNonPortableClusterSizeAllowed;
inline constexpr auto cudaFuncAttributeClusterSchedulingPolicyPreference =
    hipFuncAttributeClusterSchedulingPolicyPreference;
inline constexpr auto cudaFuncAttributeMax = hipFuncAttributeMax;

enum cudaSharedCarveout {
    cudaSharedmemCarveoutDefault = -1,
    cudaSharedmemCarveoutMaxShared = 100,
    cudaSharedmemCarveoutMaxL1 = 0
};
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaFuncGetAttributes hipFuncGetAttributes

using cudaFuncCache = hipFuncCache_t;
inline constexpr auto cudaFuncCachePreferNone = hipFuncCachePreferNone;
inline constexpr auto cudaFuncCachePreferShared = hipFuncCachePreferShared;
inline constexpr auto cudaFuncCachePreferL1 = hipFuncCachePreferL1;
inline constexpr auto cudaFuncCachePreferEqual = hipFuncCachePreferEqual;
#define cudaFuncSetCacheConfig hipFuncSetCacheConfig
#define cudaDeviceGetCacheConfig hipDeviceGetCacheConfig
#define cudaDeviceSetCacheConfig hipDeviceSetCacheConfig

using cudaSharedMemConfig = hipSharedMemConfig;
inline constexpr auto cudaSharedMemBankSizeDefault = hipSharedMemBankSizeDefault;
inline constexpr auto cudaSharedMemBankSizeFourByte = hipSharedMemBankSizeFourByte;
inline constexpr auto cudaSharedMemBankSizeEightByte = hipSharedMemBankSizeEightByte;
#define cudaFuncSetSharedMemConfig hipFuncSetSharedMemConfig
#define cudaDeviceGetSharedMemConfig hipDeviceGetSharedMemConfig
#define cudaDeviceSetSharedMemConfig hipDeviceSetSharedMemConfig

inline constexpr auto cudaOccupancyDefault = hipOccupancyDefault;
inline constexpr auto cudaOccupancyDisableCachingOverride = hipOccupancyDisableCachingOverride;
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags \
    hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
#define cudaOccupancyMaxPotentialBlockSize hipOccupancyMaxPotentialBlockSize
#define cudaOccupancyMaxPotentialBlockSizeWithFlags hipOccupancyMaxPotentialBlockSizeWithFlags
#define cudaOccupancyAvailableDynamicSMemPerBlock hipOccupancyAvailableDynamicSMemPerBlock
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel

#define cudaMemcpyToSymbol hipMemcpyToSymbol
#define cudaMemcpyToSymbolAsync hipMemcpyToSymbolAsync
#define cudaMemcpyFromSymbol hipMemcpyFromSymbol
#define cudaMemcpyFromSymbolAsync hipMemcpyFromSymbolAsync
#define cudaGetSymbolAddress hipGetSymbolAddress
#define cudaGetSymbolSize hipGetSymbolSize

using cudaUserObject_t = hipUserObject_t;
using cudaHostFn_t = hipHostFn_t;
using cudaStreamCallback_t = hipStreamCallback_t;
#define cudaStreamAddCallback hipStreamAddCallback
using cudaHostNodeParams = hipHostNodeParams;
inline constexpr auto cudaGraphNodeTypeHost = hipGraphNodeTypeHost;
inline constexpr auto cudaGraphDebugDotFlagsHostNodeParams = hipGraphDebugDotFlagsHostNodeParams;
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaGraphAddHostNode hipGraphAddHostNode
#define cudaGraphHostNodeGetParams hipGraphHostNodeGetParams
#define cudaGraphHostNodeSetParams hipGraphHostNodeSetParams
#define cudaGraphExecHostNodeSetParams hipGraphExecHostNodeSetParams
inline constexpr auto cudaUserObjectNoDestructorSync = hipUserObjectNoDestructorSync;
inline constexpr auto cudaGraphUserObjectMove = hipGraphUserObjectMove;
#define cudaUserObjectCreate hipUserObjectCreate
#define cudaUserObjectRetain hipUserObjectRetain
#define cudaUserObjectRelease hipUserObjectRelease
#define cudaGraphRetainUserObject hipGraphRetainUserObject
#define cudaGraphReleaseUserObject hipGraphReleaseUserObject
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaStreamCaptureMode = hipStreamCaptureMode;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
inline constexpr auto cudaStreamCaptureModeGlobal = hipStreamCaptureModeGlobal;
inline constexpr auto cudaStreamCaptureStatusNone = hipStreamCaptureStatusNone;
inline constexpr auto cudaStreamCaptureStatusActive = hipStreamCaptureStatusActive;
inline constexpr auto cudaStreamCaptureStatusInvalidated = hipStreamCaptureStatusInvalidated;
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamGetCaptureInfo_v2 hipStreamGetCaptureInfo_v2
#define cudaStreamUpdateCaptureDependencies hipStreamUpdateCaptureDependencies
inline constexpr auto cudaStreamAddCaptureDependencies = hipStreamAddCaptureDependencies;
inline constexpr auto cudaStreamSetCaptureDependencies = hipStreamSetCaptureDependencies;
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
using cudaGraphDebugDotFlags = hipGraphDebugDotFlags;
inline constexpr auto cudaErrorOperatingSystem = hipErrorOperatingSystem;
inline constexpr auto cudaGraphDebugDotFlagsVerbose = hipGraphDebugDotFlagsVerbose;
inline constexpr auto cudaGraphDebugDotFlagsKernelNodeParams = hipGraphDebugDotFlagsKernelNodeParams;
inline constexpr auto cudaGraphDebugDotFlagsMemcpyNodeParams = hipGraphDebugDotFlagsMemcpyNodeParams;
inline constexpr auto cudaGraphDebugDotFlagsMemsetNodeParams = hipGraphDebugDotFlagsMemsetNodeParams;
inline constexpr auto cudaGraphDebugDotFlagsEventNodeParams = hipGraphDebugDotFlagsEventNodeParams;
inline constexpr auto cudaGraphDebugDotFlagsHandles = hipGraphDebugDotFlagsHandles;
#define cudaGraphDebugDotPrint hipGraphDebugDotPrint
#define cudaGraphCreate hipGraphCreate
#define cudaGraphAddChildGraphNode hipGraphAddChildGraphNode
#define cudaGraphChildGraphNodeGetGraph hipGraphChildGraphNodeGetGraph
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph,
                                        unsigned long long flags = 0) {
    return flags ? hipErrorNotSupported : hipGraphInstantiate(exec, graph);
}
