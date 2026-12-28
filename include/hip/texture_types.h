// SPDX-License-Identifier: MIT
#pragma once

// Arrays, pitched pointers and channel descriptors come first in every
// inclusion order. hip_vmm_arrays.h includes this header at its end.
#include <climits>
#include <hip/hip_vmm_arrays.h>

using hipSurfaceObject_t = struct __hip_surface*;

#define hipTextureType1D 0x01
#define hipTextureType2D 0x02
#define hipTextureType3D 0x03
#define hipTextureTypeCubemap 0x0C
#define hipTextureType1DLayered 0xF1
#define hipTextureType2DLayered 0xF2
#define hipTextureTypeCubemapLayered 0xFC

// Flags of the driver texture reference and texture object calls.
#define HIP_TRSA_OVERRIDE_FORMAT 0x01
#define HIP_TRSF_READ_AS_INTEGER 0x01
#define HIP_TRSF_NORMALIZED_COORDINATES 0x02
#define HIP_TRSF_SRGB 0x10

enum hipResourceType {
    hipResourceTypeArray = 0,
    hipResourceTypeMipmappedArray = 1,
    hipResourceTypeLinear = 2,
    hipResourceTypePitch2D = 3
};
enum hipTextureAddressMode {
    hipAddressModeWrap = 0,
    hipAddressModeClamp = 1,
    hipAddressModeMirror = 2,
    hipAddressModeBorder = 3
};
enum hipTextureFilterMode { hipFilterModePoint = 0, hipFilterModeLinear = 1 };
enum hipTextureReadMode { hipReadModeElementType = 0, hipReadModeNormalizedFloat = 1 };
enum hipSurfaceBoundaryMode {
    hipBoundaryModeZero = 0,
    hipBoundaryModeTrap = 1,
    hipBoundaryModeClamp = 2
};

// The driver enumerations are distinct types with the same values.
enum HIPresourcetype {
    HIP_RESOURCE_TYPE_ARRAY = 0,
    HIP_RESOURCE_TYPE_MIPMAPPED_ARRAY = 1,
    HIP_RESOURCE_TYPE_LINEAR = 2,
    HIP_RESOURCE_TYPE_PITCH2D = 3
};
using hipResourcetype = HIPresourcetype;
enum HIPaddress_mode {
    HIP_TR_ADDRESS_MODE_WRAP = 0,
    HIP_TR_ADDRESS_MODE_CLAMP = 1,
    HIP_TR_ADDRESS_MODE_MIRROR = 2,
    HIP_TR_ADDRESS_MODE_BORDER = 3
};
enum HIPfilter_mode { HIP_TR_FILTER_MODE_POINT = 0, HIP_TR_FILTER_MODE_LINEAR = 1 };

// Both view enumerations list the same formats in the same order. Generate
// them together so a cast between the two interfaces stays valid.
#define AURORA_VIEW_FORMATS(F)                                                                     \
    F(None, NONE)                                                                                  \
    F(UnsignedChar1, UINT_1X8)                                                                     \
    F(UnsignedChar2, UINT_2X8)                                                                     \
    F(UnsignedChar4, UINT_4X8)                                                                     \
    F(SignedChar1, SINT_1X8)                                                                       \
    F(SignedChar2, SINT_2X8)                                                                       \
    F(SignedChar4, SINT_4X8)                                                                       \
    F(UnsignedShort1, UINT_1X16)                                                                   \
    F(UnsignedShort2, UINT_2X16)                                                                   \
    F(UnsignedShort4, UINT_4X16)                                                                   \
    F(SignedShort1, SINT_1X16)                                                                     \
    F(SignedShort2, SINT_2X16)                                                                     \
    F(SignedShort4, SINT_4X16)                                                                     \
    F(UnsignedInt1, UINT_1X32)                                                                     \
    F(UnsignedInt2, UINT_2X32)                                                                     \
    F(UnsignedInt4, UINT_4X32)                                                                     \
    F(SignedInt1, SINT_1X32)                                                                       \
    F(SignedInt2, SINT_2X32)                                                                       \
    F(SignedInt4, SINT_4X32)                                                                       \
    F(Half1, FLOAT_1X16)                                                                           \
    F(Half2, FLOAT_2X16)                                                                           \
    F(Half4, FLOAT_4X16)                                                                           \
    F(Float1, FLOAT_1X32)                                                                          \
    F(Float2, FLOAT_2X32)                                                                          \
    F(Float4, FLOAT_4X32)                                                                          \
    F(UnsignedBlockCompressed1, UNSIGNED_BC1)                                                      \
    F(UnsignedBlockCompressed2, UNSIGNED_BC2)                                                      \
    F(UnsignedBlockCompressed3, UNSIGNED_BC3)                                                      \
    F(UnsignedBlockCompressed4, UNSIGNED_BC4)                                                      \
    F(SignedBlockCompressed4, SIGNED_BC4)                                                          \
    F(UnsignedBlockCompressed5, UNSIGNED_BC5)                                                      \
    F(SignedBlockCompressed5, SIGNED_BC5)                                                          \
    F(UnsignedBlockCompressed6H, UNSIGNED_BC6H)                                                    \
    F(SignedBlockCompressed6H, SIGNED_BC6H)                                                        \
    F(UnsignedBlockCompressed7, UNSIGNED_BC7)
#define AURORA_VIEW_FORMAT(runtime, driver) hipResViewFormat##runtime,
enum hipResourceViewFormat { AURORA_VIEW_FORMATS(AURORA_VIEW_FORMAT) };
#undef AURORA_VIEW_FORMAT
#define AURORA_VIEW_FORMAT(runtime, driver) HIP_RES_VIEW_FORMAT_##driver,
enum HIPresourceViewFormat { AURORA_VIEW_FORMATS(AURORA_VIEW_FORMAT) };
#undef AURORA_VIEW_FORMAT
#undef AURORA_VIEW_FORMATS

struct hipResourceDesc {
    hipResourceType resType;
    union {
        struct {
            hipArray_t array;
        } array;
        struct {
            hipMipmappedArray_t mipmap;
        } mipmap;
        struct {
            void* devPtr;
            hipChannelFormatDesc desc;
            size_t sizeInBytes;
        } linear;
        struct {
            void* devPtr;
            hipChannelFormatDesc desc;
            size_t width, height, pitchInBytes;
        } pitch2D;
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

struct HIP_RESOURCE_DESC {
    HIPresourcetype resType;
    union {
        struct {
            hipArray_t hArray;
        } array;
        struct {
            hipMipmappedArray_t hMipmappedArray;
        } mipmap;
        struct {
            hipDeviceptr_t devPtr;
            hipArray_Format format;
            unsigned numChannels;
            size_t sizeInBytes;
        } linear;
        struct {
            hipDeviceptr_t devPtr;
            hipArray_Format format;
            unsigned numChannels;
            size_t width, height, pitchInBytes;
        } pitch2D;
        struct {
            int reserved[32];
        } reserved;
    } res;
    unsigned flags;
};
struct HIP_TEXTURE_DESC {
    HIPaddress_mode addressMode[3];
    HIPfilter_mode filterMode;
    unsigned flags, maxAnisotropy;
    HIPfilter_mode mipmapFilterMode;
    float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
    float borderColor[4];
    int reserved[12];
};
struct HIP_RESOURCE_VIEW_DESC {
    HIPresourceViewFormat format;
    size_t width, height, depth;
    unsigned firstMipmapLevel, lastMipmapLevel, firstLayer, lastLayer;
    unsigned reserved[16];
};

// Device code compiled against ROCm's headers reads textureObject from this
// structure, so its offset is part of the kernel interface.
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
static_assert(offsetof(textureReference, textureObject) == 72, "textureReference layout changed");
using hipTexRef = textureReference*;
struct surfaceReference {
    hipSurfaceObject_t surfaceObject;
};

template <class T, int dim = hipTextureType1D, hipTextureReadMode mode = hipReadModeElementType>
struct texture : textureReference {
    explicit texture(int norm, hipTextureFilterMode filter = hipFilterModePoint,
                     hipTextureAddressMode address = hipAddressModeClamp)
        : texture(norm, filter, address, hipCreateChannelDesc<T>()) {}
    texture() : texture(0) {}
    texture(int norm, hipTextureFilterMode filter, hipTextureAddressMode address,
            hipChannelFormatDesc desc)
        : textureReference{} {
        normalized = norm;
        readMode = mode;
        filterMode = filter;
        addressMode[0] = addressMode[1] = addressMode[2] = address;
        channelDesc = desc;
    }
};
template <class T, int dim = 1> struct surface : surfaceReference {
    surface() : surfaceReference{} {}
};

extern "C" {
hipError_t hipCreateTextureObject(hipTextureObject_t* object, const hipResourceDesc* resource,
                                  const hipTextureDesc* texture,
                                  const hipResourceViewDesc* view = nullptr);
hipError_t hipDestroyTextureObject(hipTextureObject_t object);
hipError_t hipGetTextureObjectResourceDesc(hipResourceDesc* out, hipTextureObject_t object);
hipError_t hipGetTextureObjectTextureDesc(hipTextureDesc* out, hipTextureObject_t object);
hipError_t hipGetTextureObjectResourceViewDesc(hipResourceViewDesc* out, hipTextureObject_t object);
hipError_t hipTexObjectCreate(hipTextureObject_t* object, const HIP_RESOURCE_DESC* resource,
                              const HIP_TEXTURE_DESC* texture, const HIP_RESOURCE_VIEW_DESC* view);
hipError_t hipTexObjectDestroy(hipTextureObject_t object);
hipError_t hipTexObjectGetResourceDesc(HIP_RESOURCE_DESC* out, hipTextureObject_t object);
hipError_t hipTexObjectGetTextureDesc(HIP_TEXTURE_DESC* out, hipTextureObject_t object);
hipError_t hipTexObjectGetResourceViewDesc(HIP_RESOURCE_VIEW_DESC* out, hipTextureObject_t object);
hipError_t hipDeviceGetTexture1DLinearMaxWidth(size_t* width, const hipChannelFormatDesc* desc,
                                               int device);

hipError_t hipCreateSurfaceObject(hipSurfaceObject_t* object, const hipResourceDesc* resource);
hipError_t hipDestroySurfaceObject(hipSurfaceObject_t object);
hipError_t hipGetSurfaceObjectResourceDesc(hipResourceDesc* out, hipSurfaceObject_t object);

// Binding a reference creates a texture object and stores it in the host
// variable. Rebinding or unbinding destroys the previous object.
hipError_t hipBindTexture(size_t* offset, const textureReference* tex, const void* ptr,
                          const hipChannelFormatDesc* desc, size_t size = UINT_MAX);
hipError_t hipBindTexture2D(size_t* offset, const textureReference* tex, const void* ptr,
                            const hipChannelFormatDesc* desc, size_t width, size_t height,
                            size_t pitch);
hipError_t hipBindTextureToArray(const textureReference* tex, hipArray_const_t array,
                                 const hipChannelFormatDesc* desc);
hipError_t hipBindTextureToMipmappedArray(const textureReference* tex,
                                          hipMipmappedArray_const_t mipmap,
                                          const hipChannelFormatDesc* desc);
hipError_t hipUnbindTexture(const textureReference* tex);
hipError_t hipGetTextureAlignmentOffset(size_t* offset, const textureReference* tex);
hipError_t hipGetTextureReference(const textureReference** tex, const void* symbol);

hipError_t hipModuleGetTexRef(textureReference** tex, hipModule_t module, const char* name);
hipError_t hipTexRefSetAddress(size_t* offset, textureReference* tex, hipDeviceptr_t ptr,
                               size_t bytes);
hipError_t hipTexRefSetAddress2D(textureReference* tex, const HIP_ARRAY_DESCRIPTOR* desc,
                                 hipDeviceptr_t ptr, size_t pitch);
hipError_t hipTexRefSetArray(textureReference* tex, hipArray_const_t array, unsigned flags);
hipError_t hipTexRefSetMipmappedArray(textureReference* tex, hipMipmappedArray* mipmap,
                                      unsigned flags);
hipError_t hipTexRefSetFormat(textureReference* tex, hipArray_Format format, int channels);
hipError_t hipTexRefSetFlags(textureReference* tex, unsigned flags);
hipError_t hipTexRefSetFilterMode(textureReference* tex, hipTextureFilterMode mode);
hipError_t hipTexRefSetAddressMode(textureReference* tex, int dim, hipTextureAddressMode mode);
hipError_t hipTexRefSetBorderColor(textureReference* tex, float* color);
hipError_t hipTexRefSetMaxAnisotropy(textureReference* tex, unsigned value);
hipError_t hipTexRefSetMipmapFilterMode(textureReference* tex, hipTextureFilterMode mode);
hipError_t hipTexRefSetMipmapLevelBias(textureReference* tex, float bias);
hipError_t hipTexRefSetMipmapLevelClamp(textureReference* tex, float low, float high);
hipError_t hipTexRefGetAddress(hipDeviceptr_t* ptr, const textureReference* tex);
hipError_t hipTexRefGetArray(hipArray_t* array, const textureReference* tex);
// The mixed capitalization is HIP's own spelling.
hipError_t hipTexRefGetMipMappedArray(hipMipmappedArray_t* mipmap, const textureReference* tex);
hipError_t hipTexRefGetFormat(hipArray_Format* format, int* channels, const textureReference* tex);
hipError_t hipTexRefGetFlags(unsigned* flags, const textureReference* tex);
hipError_t hipTexRefGetFilterMode(hipTextureFilterMode* mode, const textureReference* tex);
hipError_t hipTexRefGetAddressMode(hipTextureAddressMode* mode, const textureReference* tex,
                                   int dim);
hipError_t hipTexRefGetBorderColor(float* color, const textureReference* tex);
hipError_t hipTexRefGetMaxAnisotropy(int* value, const textureReference* tex);
hipError_t hipTexRefGetMipmapFilterMode(hipTextureFilterMode* mode, const textureReference* tex);
hipError_t hipTexRefGetMipmapLevelBias(float* bias, const textureReference* tex);
hipError_t hipTexRefGetMipmapLevelClamp(float* low, float* high, const textureReference* tex);
}
inline hipError_t hipTexRefGetMipmappedArray(hipMipmappedArray_t* mipmap,
                                             const textureReference* tex) {
    return hipTexRefGetMipMappedArray(mipmap, tex);
}

template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTexture(size_t* offset, const texture<T, dim, mode>& tex, const void* ptr,
                                 const hipChannelFormatDesc& desc, size_t size = UINT_MAX) {
    return hipBindTexture(offset, &tex, ptr, &desc, size);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTexture(size_t* offset, const texture<T, dim, mode>& tex, const void* ptr,
                                 size_t size = UINT_MAX) {
    return hipBindTexture(offset, &tex, ptr, &tex.channelDesc, size);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTexture2D(size_t* offset, const texture<T, dim, mode>& tex,
                                   const void* ptr, const hipChannelFormatDesc& desc, size_t width,
                                   size_t height, size_t pitch) {
    return hipBindTexture2D(offset, &tex, ptr, &desc, width, height, pitch);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTexture2D(size_t* offset, const texture<T, dim, mode>& tex,
                                   const void* ptr, size_t width, size_t height, size_t pitch) {
    return hipBindTexture2D(offset, &tex, ptr, &tex.channelDesc, width, height, pitch);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTextureToArray(const texture<T, dim, mode>& tex, hipArray_const_t array,
                                        const hipChannelFormatDesc& desc) {
    return hipBindTextureToArray(&tex, array, &desc);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTextureToArray(const texture<T, dim, mode>& tex, hipArray_const_t array) {
    hipChannelFormatDesc desc{};
    auto rc = hipGetChannelDesc(&desc, array);
    return rc ? rc : hipBindTextureToArray(&tex, array, &desc);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTextureToMipmappedArray(const texture<T, dim, mode>& tex,
                                                 hipMipmappedArray_const_t mipmap,
                                                 const hipChannelFormatDesc& desc) {
    return hipBindTextureToMipmappedArray(&tex, mipmap, &desc);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipBindTextureToMipmappedArray(const texture<T, dim, mode>& tex,
                                                 hipMipmappedArray_const_t mipmap) {
    hipArray_t level{};
    hipChannelFormatDesc desc{};
    if (auto rc = hipGetMipmappedArrayLevel(&level, mipmap, 0))
        return rc;
    if (auto rc = hipGetChannelDesc(&desc, level))
        return rc;
    return hipBindTextureToMipmappedArray(&tex, mipmap, &desc);
}
template <class T, int dim, hipTextureReadMode mode>
inline hipError_t hipUnbindTexture(const texture<T, dim, mode>& tex) {
    return hipUnbindTexture(&tex);
}

namespace aurora {
// Kernels bind one buffer per handle, but linear and pitched textures read
// the caller's memory. The launch copies that memory next to the descriptor,
// which gives HIP's visibility: writes appear in the next kernel launch.
struct TextureCopy {
    const void* source;
    void* texels;
    size_t sourcePitch, pitch, width, height;
};
// Safe under the runtime lock. Returns false for any other pointer.
bool textureCopy(const void* handle, TextureCopy& copy);
// The image a texture reference is bound to, or null. Also safe under the
// runtime lock. Launches use it for kernels that sample a reference.
const void* boundTexture(const void* reference);
// Defined with the module registry. A reference lives as long as its module.
hipError_t moduleTexture(textureReference** out, hipModule_t module, const char* name);
// Forget all objects after a device reset, without freeing their storage.
void resetImages();
bool hasImages();
} // namespace aurora
