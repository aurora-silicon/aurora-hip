#pragma once

#include <hip/hip_vector_types.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <utility>

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};

enum hipError_t {
    hipSuccess = 0,
    hipErrorInvalidValue = 1,
    hipErrorOutOfMemory = 2,
    hipErrorInitializationError = 3,
    hipErrorInvalidConfiguration = 9,
    hipErrorInvalidDevicePointer = 17,
    hipErrorInvalidDeviceFunction = 98,
    hipErrorInvalidMemcpyDirection = 21,
    hipErrorNoDevice = 100,
    hipErrorInvalidDevice = 101,
    hipErrorOperatingSystem = 304,
    hipErrorInvalidResourceHandle = 400,
    hipErrorIllegalState = 401,
    hipErrorNotFound = 500,
    hipErrorNotReady = 600,
    hipErrorLaunchFailure = 719,
    hipErrorNotPermitted = 800,
    hipErrorNotSupported = 801,
    hipErrorStreamCaptureUnsupported = 900,
    hipErrorStreamCaptureInvalidated = 901,
    hipErrorGraphExecUpdateFailure = 910,
    hipErrorUnknown = 999
};
enum hipMemcpyKind {
    hipMemcpyHostToHost,
    hipMemcpyHostToDevice,
    hipMemcpyDeviceToHost,
    hipMemcpyDeviceToDevice,
    hipMemcpyDefault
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
    hipGraphNodeTypeEventRecord = 7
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
enum hipJitOption { hipJitOptionMaxRegisters = 0, hipJitOptionOptimizationLevel = 7 };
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
struct hipGraphNodeParams {
    hipGraphNodeType type;
    int reserved0[3];
    union {
        long long reserved1[29];
        hipKernelNodeParams kernel;
        hipMemcpyNodeParams memcpy;
        hipMemsetParams memset;
        hipHostNodeParams host;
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
enum hipLaunchAttributeID {
    hipLaunchAttributeIgnore = 0,
    hipLaunchAttributeCooperative = 2,
    hipLaunchAttributeClusterDimension = 4,
    hipLaunchAttributePriority = 8
};
union hipLaunchAttributeValue {
    char pad[64];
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
constexpr unsigned hipHostMallocDefault = 0, hipHostMallocMapped = 2;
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
    hipDeviceAttributeCanMapHostMemory = 3,
    hipDeviceAttributeIntegrated = 16,
    hipDeviceAttributeManagedMemory = 24,
    hipDeviceAttributeMaxBlockDimX = 26,
    hipDeviceAttributeMaxBlockDimY,
    hipDeviceAttributeMaxBlockDimZ,
    hipDeviceAttributeMaxGridDimX,
    hipDeviceAttributeMaxGridDimY,
    hipDeviceAttributeMaxGridDimZ,
    hipDeviceAttributeMaxThreadsPerBlock = 56,
    hipDeviceAttributeMaxSharedMemoryPerBlock = 74,
    hipDeviceAttributeUnifiedAddressing = 85,
    hipDeviceAttributeWarpSize = 87,
    hipDeviceAttributeMemoryPoolsSupported = 88
};
struct hipUUID_t { char bytes[16]; };
using hipUUID = hipUUID_t;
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
};

extern "C" {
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
#define hipGetDeviceProperties auroraHipGetDevicePropertiesV3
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
#define hipLaunchKernelGGL(kernel, ...) kernel(__VA_ARGS__)
