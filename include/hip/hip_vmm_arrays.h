#pragma once

// The pool and pitched-copy APIs own the shared allocation, location,
// access and extent types. This header can also be included directly.
#include <hip/hip_runtime.h>

using hipMemGenericAllocationHandle_t = struct ihipMemGenericAllocationHandle*;
enum hipMemAllocationGranularity_flags {
    hipMemAllocationGranularityMinimum = 0,
    hipMemAllocationGranularityRecommended = 1
};
struct hipMemAllocationProp {
    hipMemAllocationType type;
    union {
        hipMemAllocationHandleType requestedHandleType;
        hipMemAllocationHandleType requestedHandleTypes;
    };
    hipMemLocation location;
    void* win32HandleMetaData;
    struct {
        unsigned char compressionType, gpuDirectRDMACapable;
        unsigned short usage;
    } allocFlags;
};

enum hipMemRangeHandleType {
    hipMemRangeHandleTypeDmaBufFd = 1,
    hipMemRangeHandleTypeMax = 0x7fffffff
};

using hipTextureObject_t = struct __hip_texture*;
enum hipChannelFormatKind {
    hipChannelFormatKindSigned = 0,
    hipChannelFormatKindUnsigned = 1,
    hipChannelFormatKindFloat = 2,
    hipChannelFormatKindNone = 3
};
struct hipChannelFormatDesc {
    int x, y, z, w;
    hipChannelFormatKind f;
};

#define hipArrayDefault 0x00
#define hipArrayLayered 0x01
#define hipArraySurfaceLoadStore 0x02
#define hipArrayCubemap 0x04
#define hipArrayTextureGather 0x08

using hipArray_const_t = const hipArray*;
enum hipArray_Format {
    HIP_AD_FORMAT_UNSIGNED_INT8 = 1,
    HIP_AD_FORMAT_UNSIGNED_INT16 = 2,
    HIP_AD_FORMAT_UNSIGNED_INT32 = 3,
    HIP_AD_FORMAT_SIGNED_INT8 = 8,
    HIP_AD_FORMAT_SIGNED_INT16 = 9,
    HIP_AD_FORMAT_SIGNED_INT32 = 10,
    HIP_AD_FORMAT_HALF = 0x10,
    HIP_AD_FORMAT_FLOAT = 0x20
};
struct HIP_ARRAY_DESCRIPTOR {
    size_t Width, Height;
    hipArray_Format Format;
    unsigned NumChannels;
};
struct HIP_ARRAY3D_DESCRIPTOR {
    size_t Width, Height, Depth;
    hipArray_Format Format;
    unsigned NumChannels, Flags;
};
struct hipMipmappedArray {
    void* data;
    hipChannelFormatDesc desc;
    unsigned type, width, height, depth, min_mipmap_level, max_mipmap_level, flags;
    hipArray_Format format;
    unsigned num_channels;
};
using hipMipmappedArray_t = hipMipmappedArray*;
using hipmipmappedArray = hipMipmappedArray_t;
using hipMipmappedArray_const_t = const hipMipmappedArray*;

struct hipArrayMemoryRequirements {
    size_t alignment, size;
};
struct hipMemcpy3DPeerParms {
    hipArray_t srcArray;
    hipPos srcPos;
    hipPitchedPtr srcPtr;
    int srcDevice;
    hipArray_t dstArray;
    hipPos dstPos;
    hipPitchedPtr dstPtr;
    int dstDevice;
    hipExtent extent;
};

extern "C" {
hipError_t hipMemExportToShareableHandle(void* out, hipMemGenericAllocationHandle_t handle,
                                         hipMemAllocationHandleType type, unsigned long long flags);
hipError_t hipMemImportFromShareableHandle(hipMemGenericAllocationHandle_t* handle, void* osHandle,
                                           hipMemAllocationHandleType type);
hipError_t hipMemGetHandleForAddressRange(void* out, hipDeviceptr_t ptr, size_t size,
                                          hipMemRangeHandleType type, unsigned long long flags);
hipError_t hipMemGetAllocationGranularity(size_t* granularity, const hipMemAllocationProp* prop,
                                          hipMemAllocationGranularity_flags option);
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle, size_t size,
                        const hipMemAllocationProp* prop, unsigned long long flags);
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle);
hipError_t hipMemAddressReserve(void** ptr, size_t size, size_t alignment, void* addr,
                                unsigned long long flags);
hipError_t hipMemAddressFree(void* ptr, size_t size);
hipError_t hipMemMap(void* ptr, size_t size, size_t offset, hipMemGenericAllocationHandle_t handle,
                     unsigned long long flags);
hipError_t hipMemUnmap(void* ptr, size_t size);
hipError_t hipMemSetAccess(void* ptr, size_t size, const hipMemAccessDesc* desc, size_t count);
hipError_t hipMemGetAccess(unsigned long long* flags, const hipMemLocation* location, void* ptr);
hipError_t hipMemGetAllocationPropertiesFromHandle(hipMemAllocationProp* prop,
                                                   hipMemGenericAllocationHandle_t handle);
hipError_t hipMemRetainAllocationHandle(hipMemGenericAllocationHandle_t* handle, void* addr);

hipChannelFormatDesc hipCreateChannelDesc(int x, int y, int z, int w, hipChannelFormatKind f);
hipError_t hipGetChannelDesc(hipChannelFormatDesc* desc, hipArray_const_t array);
hipError_t hipMallocArray(hipArray_t* array, const hipChannelFormatDesc* desc, size_t width,
                          size_t height = 0, unsigned flags = hipArrayDefault);
hipError_t hipMalloc3DArray(hipArray_t* array, const hipChannelFormatDesc* desc, hipExtent extent,
                            unsigned flags);
hipError_t hipArrayCreate(hipArray_t* array, const HIP_ARRAY_DESCRIPTOR* desc);
hipError_t hipArray3DCreate(hipArray_t* array, const HIP_ARRAY3D_DESCRIPTOR* desc);
hipError_t hipFreeArray(hipArray_t array);
hipError_t hipArrayDestroy(hipArray_t array);
hipError_t hipArrayGetInfo(hipChannelFormatDesc* desc, hipExtent* extent, unsigned* flags,
                           hipArray_t array);
hipError_t hipArrayGetDescriptor(HIP_ARRAY_DESCRIPTOR* desc, hipArray_t array);
hipError_t hipArray3DGetDescriptor(HIP_ARRAY3D_DESCRIPTOR* desc, hipArray_t array);
hipError_t hipMemcpyAtoH(void* dst, hipArray_t src, size_t offset, size_t bytes);
hipError_t hipMemcpyHtoA(hipArray_t dst, size_t offset, const void* src, size_t bytes);
hipError_t hipMemcpyAtoHAsync(void* dst, hipArray_t src, size_t offset, size_t bytes,
                              hipStream_t stream = nullptr);
hipError_t hipMemcpyHtoAAsync(hipArray_t dst, size_t offset, const void* src, size_t bytes,
                              hipStream_t stream = nullptr);
hipError_t hipMemcpyAtoD(hipDeviceptr_t dst, hipArray_t src, size_t offset, size_t bytes);
hipError_t hipMemcpyDtoA(hipArray_t dst, size_t offset, hipDeviceptr_t src, size_t bytes);
hipError_t hipMemcpyAtoA(hipArray_t dst, size_t dx, hipArray_t src, size_t sx, size_t bytes);
hipError_t hipMemcpy3DPeer(hipMemcpy3DPeerParms* params);
hipError_t hipMemcpy3DPeerAsync(hipMemcpy3DPeerParms* params, hipStream_t stream = nullptr);
hipError_t hipMemcpyToArray(hipArray_t dst, size_t x, size_t y, const void* src, size_t count,
                            hipMemcpyKind kind);
hipError_t hipMemcpyFromArray(void* dst, hipArray_const_t src, size_t x, size_t y, size_t count,
                              hipMemcpyKind kind);
hipError_t hipMemcpyToArrayAsync(hipArray_t dst, size_t x, size_t y, const void* src, size_t count,
                                 hipMemcpyKind kind, hipStream_t stream = nullptr);
hipError_t hipMemcpyFromArrayAsync(void* dst, hipArray_const_t src, size_t x, size_t y,
                                   size_t count, hipMemcpyKind kind, hipStream_t stream = nullptr);
hipError_t hipMemcpy2DToArray(hipArray_t dst, size_t x, size_t y, const void* src, size_t spitch,
                              size_t width, size_t height, hipMemcpyKind kind);
hipError_t hipMemcpy2DFromArray(void* dst, size_t dpitch, hipArray_const_t src, size_t x, size_t y,
                                size_t width, size_t height, hipMemcpyKind kind);
hipError_t hipMemcpy2DToArrayAsync(hipArray_t dst, size_t x, size_t y, const void* src,
                                   size_t spitch, size_t width, size_t height, hipMemcpyKind kind,
                                   hipStream_t stream = nullptr);
hipError_t hipMemcpy2DFromArrayAsync(void* dst, size_t dpitch, hipArray_const_t src, size_t x,
                                     size_t y, size_t width, size_t height, hipMemcpyKind kind,
                                     hipStream_t stream = nullptr);
hipError_t hipMemcpy2DArrayToArray(hipArray_t dst, size_t dx, size_t dy, hipArray_const_t src,
                                   size_t sx, size_t sy, size_t width, size_t height,
                                   hipMemcpyKind kind);
hipError_t hipMemcpy2DArrayToArrayAsync(hipArray_t dst, size_t dx, size_t dy, hipArray_const_t src,
                                        size_t sx, size_t sy, size_t width, size_t height,
                                        hipMemcpyKind kind, hipStream_t stream = nullptr);
hipError_t hipMipmappedArrayCreate(hipMipmappedArray_t* out, HIP_ARRAY3D_DESCRIPTOR* desc,
                                   unsigned levels);
hipError_t hipMipmappedArrayDestroy(hipMipmappedArray_t mip);
hipError_t hipMipmappedArrayGetLevel(hipArray_t* out, hipMipmappedArray_t mip, unsigned level);
hipError_t hipMipmappedArrayGetMemoryRequirements(hipArrayMemoryRequirements* requirements,
                                                  hipMipmappedArray_t mip, hipDevice_t device);
hipError_t hipMallocMipmappedArray(hipMipmappedArray_t* array, const hipChannelFormatDesc* desc,
                                   hipExtent extent, unsigned levels, unsigned flags = 0);
hipError_t hipFreeMipmappedArray(hipMipmappedArray_t array);
hipError_t hipGetMipmappedArrayLevel(hipArray_t* array, hipMipmappedArray_const_t mip,
                                     unsigned level);
}

namespace aurora {
hipError_t synchronizeVmm();
hipError_t freeVmm(void* ptr);
hipError_t unregisterVmm(void* ptr);
hipError_t resolveDriverArrayCopy(hipMemcpy3DParms& params);
hipError_t resolveArrayCopy(hipMemcpy3DParms& params);
hipError_t resolveVmm(const void*& ptr, size_t bytes, bool write);
inline hipError_t resolveVmm(void*& ptr, size_t bytes, bool write) {
    const void* resolved = ptr;
    auto rc = resolveVmm(resolved, bytes, write);
    ptr = const_cast<void*>(resolved);
    return rc;
}
template <class P>
inline hipError_t resolveVmmRows(P& ptr, size_t pitch, size_t width, size_t height, bool write) {
    if (!height || !width)
        return hipSuccess;
    if (width > pitch || height - 1 > (SIZE_MAX - width) / pitch)
        return hipErrorInvalidValue;
    return resolveVmm(ptr, (height - 1) * pitch + width, write);
}
} // namespace aurora

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;

template <class T> inline hipChannelFormatDesc hipCreateChannelDesc() {
    return {0, 0, 0, 0, hipChannelFormatKindNone};
}
#define AURORA_CHANNEL_DESC(T, bits, n, kind)                                                      \
    template <> inline hipChannelFormatDesc hipCreateChannelDesc<T>() {                            \
        return {bits, n >= 2 ? bits : 0, n >= 3 ? bits : 0, n >= 4 ? bits : 0,                     \
                hipChannelFormatKind##kind};                                                       \
    }
#define AURORA_CHANNEL_FAMILY(name, T, bits, kind)                                                 \
    AURORA_CHANNEL_DESC(T, bits, 1, kind)                                                          \
    AURORA_CHANNEL_DESC(name##1, bits, 1, kind)                                                    \
    AURORA_CHANNEL_DESC(name##2, bits, 2, kind)                                                    \
    AURORA_CHANNEL_DESC(name##3, bits, 3, kind)                                                    \
    AURORA_CHANNEL_DESC(name##4, bits, 4, kind)
AURORA_CHANNEL_DESC(char, 8, 1, Signed)
AURORA_CHANNEL_FAMILY(char, signed char, 8, Signed)
AURORA_CHANNEL_FAMILY(uchar, unsigned char, 8, Unsigned)
AURORA_CHANNEL_FAMILY(short, short, 16, Signed)
AURORA_CHANNEL_FAMILY(ushort, unsigned short, 16, Unsigned)
AURORA_CHANNEL_FAMILY(int, int, 32, Signed)
AURORA_CHANNEL_FAMILY(uint, unsigned int, 32, Unsigned)
AURORA_CHANNEL_FAMILY(float, float, 32, Float)
#ifndef __LP64__
AURORA_CHANNEL_FAMILY(long, long, 32, Signed)
AURORA_CHANNEL_FAMILY(ulong, unsigned long, 32, Unsigned)
#endif
#undef AURORA_CHANNEL_FAMILY
#undef AURORA_CHANNEL_DESC
inline hipChannelFormatDesc hipCreateChannelDescHalf() {
    return {16, 0, 0, 0, hipChannelFormatKindFloat};
}
inline hipChannelFormatDesc hipCreateChannelDescHalf1() { return hipCreateChannelDescHalf(); }
inline hipChannelFormatDesc hipCreateChannelDescHalf2() {
    return {16, 16, 0, 0, hipChannelFormatKindFloat};
}
inline hipChannelFormatDesc hipCreateChannelDescHalf4() {
    return {16, 16, 16, 16, hipChannelFormatKindFloat};
}

// Texture and surface types need the declarations above.
#include <hip/texture_types.h>
