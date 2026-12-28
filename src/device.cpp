// Keep the public per-attribute queries consistent with the property snapshot.
#include "internal.hpp"
#include <algorithm>
#include <cstring>

hipError_t hipDeviceGet(hipDevice_t* device, int ordinal) {
    if (!device)
        return aurora::recordError(hipErrorInvalidValue);
    if (auto e = hipSetDevice(ordinal))
        return e;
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
    if (auto rc = hipSetDevice(device)) return rc;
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
    case hipDeviceAttributeMaxBlockDimX:
    case hipDeviceAttributeMaxBlockDimY:
    case hipDeviceAttributeMaxBlockDimZ:
        *value = p.maxThreadsDim[attr - hipDeviceAttributeMaxBlockDimX];
        break;
    case hipDeviceAttributeMaxGridDimX:
    case hipDeviceAttributeMaxGridDimY:
    case hipDeviceAttributeMaxGridDimZ:
        *value = p.maxGridSize[attr - hipDeviceAttributeMaxGridDimX];
        break;
    case hipDeviceAttributeCanMapHostMemory:
        *value = p.canMapHostMemory;
        break;
    case hipDeviceAttributeIntegrated:
        *value = p.integrated;
        break;
    case hipDeviceAttributeManagedMemory:
        *value = p.managedMemory;
        break;
    case hipDeviceAttributeMaxThreadsPerBlock:
        *value = p.maxThreadsPerBlock;
        break;
    case hipDeviceAttributeMaxSharedMemoryPerBlock:
        *value = int(p.sharedMemPerBlock);
        break;
    case hipDeviceAttributeUnifiedAddressing:
        *value = p.unifiedAddressing;
        break;
    case hipDeviceAttributeMemoryPoolsSupported:
        *value = 1;
        break;
    case hipDeviceAttributeWarpSize:
        *value = p.warpSize;
        break;
    default:
        return aurora::recordError(hipErrorNotSupported);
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
