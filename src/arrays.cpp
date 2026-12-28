#include "handles.hpp"
#include "internal.hpp"
#include <algorithm>
#include <hip/hip_vmm_arrays.h>
#include <map>
#include <memory>
#include <mutex>

namespace {
using aurora::recordError;

struct Format {
    hipArray_Format driver;
    hipChannelFormatKind kind;
    int bits;
};
constexpr Format formats[] = {{HIP_AD_FORMAT_UNSIGNED_INT8, hipChannelFormatKindUnsigned, 8},
                              {HIP_AD_FORMAT_UNSIGNED_INT16, hipChannelFormatKindUnsigned, 16},
                              {HIP_AD_FORMAT_UNSIGNED_INT32, hipChannelFormatKindUnsigned, 32},
                              {HIP_AD_FORMAT_SIGNED_INT8, hipChannelFormatKindSigned, 8},
                              {HIP_AD_FORMAT_SIGNED_INT16, hipChannelFormatKindSigned, 16},
                              {HIP_AD_FORMAT_SIGNED_INT32, hipChannelFormatKindSigned, 32},
                              {HIP_AD_FORMAT_HALF, hipChannelFormatKindFloat, 16},
                              {HIP_AD_FORMAT_FLOAT, hipChannelFormatKindFloat, 32}};

struct Array {
    hipChannelFormatDesc desc;
    hipExtent extent;
    unsigned flags, channels;
    hipArray_Format format;
    bool level;
    char* data;
    size_t element() const { return channels * (desc.x / 8); }
    size_t pitch() const { return extent.width * element(); }
    size_t rows() const { return extent.height ? extent.height : 1; }
    size_t slices() const { return extent.depth ? extent.depth : 1; }
    size_t bytes() const { return pitch() * rows() * slices(); }
};
struct Mipmap {
    hipMipmappedArray info;
    std::vector<hipArray_t> levels;
};
std::mutex mutex;
std::map<hipArray_const_t, Array> arrays;
std::map<hipMipmappedArray_const_t, std::unique_ptr<Mipmap>> mipmaps;

// A queue wait may hold the registry mutex while a host callback runs.
// As in the runtime, reject recursive API calls before trying to lock.
std::unique_lock<std::mutex> lockArrays() {
    if (aurora::inHostCallback)
        return {};
    return std::unique_lock(mutex);
}

hipError_t checkLimits(hipExtent e, unsigned flags) {
    hipDeviceProp_t p{};
    if (auto rc = hipGetDeviceProperties(&p, 0))
        return rc;
    const bool surface = flags & hipArraySurfaceLoadStore;
    auto exceeds = [](size_t value, int limit) { return limit > 0 && value > size_t(limit); };
    bool tooLarge;
    if (flags & hipArrayCubemap) {
        tooLarge = exceeds(e.width, surface ? p.maxSurfaceCubemap : p.maxTextureCubemap);
    } else if (flags & hipArrayLayered) {
        if (e.height) {
            auto* limit = surface ? p.maxSurface2DLayered : p.maxTexture2DLayered;
            tooLarge = exceeds(e.width, limit[0]) || exceeds(e.height, limit[1]) ||
                       exceeds(e.depth, limit[2]);
        } else {
            auto* limit = surface ? p.maxSurface1DLayered : p.maxTexture1DLayered;
            tooLarge = exceeds(e.width, limit[0]) || exceeds(e.depth, limit[1]);
        }
    } else if (e.depth) {
        auto* limit = surface ? p.maxSurface3D : p.maxTexture3D;
        tooLarge =
            exceeds(e.width, limit[0]) || exceeds(e.height, limit[1]) || exceeds(e.depth, limit[2]);
    } else if (e.height) {
        auto* limit = surface ? p.maxSurface2D : p.maxTexture2D;
        tooLarge = exceeds(e.width, limit[0]) || exceeds(e.height, limit[1]);
    } else {
        tooLarge = exceeds(e.width, surface ? p.maxSurface1D : p.maxTexture1D);
    }
    return tooLarge ? recordError(hipErrorInvalidValue) : hipSuccess;
}

bool describe(Array& a, const hipChannelFormatDesc& d, hipExtent e, unsigned flags) {
    if (!e.width || e.width > INT32_MAX || e.height > INT32_MAX || e.depth > INT32_MAX ||
        (flags &
         ~(hipArrayLayered | hipArraySurfaceLoadStore | hipArrayCubemap | hipArrayTextureGather)))
        return false;
    bool layered = flags & hipArrayLayered;
    if ((layered && !e.depth) || (!layered && e.depth && !e.height))
        return false;
    if ((flags & hipArrayCubemap) &&
        (e.width != e.height || !e.depth || (layered ? e.depth % 6 != 0 : e.depth != 6)))
        return false;
    if ((flags & hipArrayTextureGather) && (e.depth || flags != hipArrayTextureGather))
        return false;

    if ((d.y && d.y != d.x) || (d.z && (!d.y || d.z != d.x)) || (d.w && d.w != d.x) ||
        bool(d.z) != bool(d.w))
        return false;
    for (const auto& f : formats) {
        if (f.bits != d.x || f.kind != d.f)
            continue;
        a = {d, e, flags, d.w ? 4u : d.y ? 2u : 1u, f.driver, false, nullptr};
        return e.width <= SIZE_MAX / a.element() && a.rows() <= SIZE_MAX / a.pitch() &&
               a.slices() <= SIZE_MAX / (a.pitch() * a.rows());
    }
    return false;
}

hipError_t fromDriver(hipArray_t* out, hipExtent e, hipArray_Format format, unsigned n,
                      unsigned flags) {
    if (n != 1 && n != 2 && n != 4)
        return recordError(hipErrorInvalidValue);
    for (const auto& f : formats) {
        if (f.driver != format)
            continue;
        hipChannelFormatDesc d{f.bits, n >= 2 ? f.bits : 0, n == 4 ? f.bits : 0,
                               n == 4 ? f.bits : 0, f.kind};
        return hipMalloc3DArray(out, &d, e, flags);
    }
    return recordError(hipErrorInvalidValue);
}

bool fits(size_t offset, size_t size, size_t limit) {
    return offset <= limit && size <= limit - offset;
}

// Linear copies may cross row boundaries. Rectangular copies must fit
// independently in every row. Both APIs express horizontal offsets in bytes.
struct Endpoint {
    bool isArray;
    hipArray_const_t array;
    size_t x, y;
    void* ptr;
    size_t pitch;
    hipError_t bind(size_t width, size_t height, bool linear) {
        if (!isArray) {
            if (!ptr)
                return hipErrorInvalidValue;
            if (pitch < width)
                return hipErrorInvalidPitchValue;
            auto limit = UINTPTR_MAX - uintptr_t(ptr);
            if (width > limit || height - 1 > (limit - width) / pitch)
                return hipErrorInvalidValue;
            return hipSuccess;
        }
        auto it = arrays.find(array);
        if (it == arrays.end())
            return hipErrorInvalidHandle;
        auto& a = it->second;
        if (x >= a.pitch() || y >= a.rows())
            return hipErrorInvalidValue;
        size_t offset = y * a.pitch() + x;
        if (linear ? !fits(offset, width, a.bytes())
                   : (!fits(x, width, a.pitch()) || !fits(y, height, a.rows())))
            return hipErrorInvalidValue;
        ptr = a.data + offset;
        pitch = linear ? width : a.pitch();
        return hipSuccess;
    }
};

hipError_t copy(Endpoint dst, Endpoint src, size_t width, size_t height, hipMemcpyKind kind,
                bool linear, bool async, hipStream_t stream) {
    if (!width || !height)
        return hipSuccess;
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    if (auto rc = dst.bind(width, height, linear))
        return recordError(rc);
    if (auto rc = src.bind(width, height, linear))
        return recordError(rc);
    if (async)
        return hipMemcpy2DAsync(dst.ptr, dst.pitch, src.ptr, src.pitch, width, height, kind,
                                stream);
    return hipMemcpy2D(dst.ptr, dst.pitch, src.ptr, src.pitch, width, height, kind);
}
Endpoint region(hipArray_const_t a, size_t x, size_t y) { return {true, a, x, y, nullptr, 0}; }
Endpoint buffer(const void* p, size_t pitch) {
    return {false, nullptr, 0, 0, const_cast<void*>(p), pitch};
}
} // namespace

hipChannelFormatDesc hipCreateChannelDesc(int x, int y, int z, int w, hipChannelFormatKind f) {
    return {x, y, z, w, f};
}

hipError_t hipMalloc3DArray(hipArray_t* out, const hipChannelFormatDesc* desc, hipExtent e,
                            unsigned flags) {
    Array a{};
    if (!out || !desc || !describe(a, *desc, e, flags))
        return recordError(hipErrorInvalidValue);
    if (auto rc = checkLimits(e, flags))
        return rc;
    try {
        auto id = aurora::newHandle<hipArray_t>();
        auto lock = lockArrays();
        if (!lock)
            return recordError(hipErrorNotPermitted);
        auto it = arrays.emplace(id, a).first;
        if (auto rc = hipMalloc(&it->second.data, a.bytes())) {
            arrays.erase(it);
            return rc;
        }
        *out = id;
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
}

hipError_t hipMallocArray(hipArray_t* out, const hipChannelFormatDesc* desc, size_t width,
                          size_t height, unsigned flags) {
    return hipMalloc3DArray(out, desc, {width, height, 0}, flags);
}
hipError_t hipArrayCreate(hipArray_t* out, const HIP_ARRAY_DESCRIPTOR* d) {
    if (!d)
        return recordError(hipErrorInvalidValue);
    return fromDriver(out, {d->Width, d->Height, 0}, d->Format, d->NumChannels, 0);
}
hipError_t hipArray3DCreate(hipArray_t* out, const HIP_ARRAY3D_DESCRIPTOR* d) {
    if (!d)
        return recordError(hipErrorInvalidValue);
    return fromDriver(out, {d->Width, d->Height, d->Depth}, d->Format, d->NumChannels, d->Flags);
}
hipError_t hipFreeArray(hipArray_t array) {
    if (!array)
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    auto it = arrays.find(array);
    if (it == arrays.end())
        return recordError(hipErrorContextIsDestroyed);
    if (it->second.level)
        return recordError(hipErrorInvalidValue);
    if (auto rc = hipFree(it->second.data))
        return rc;
    arrays.erase(it);
    return hipSuccess;
}
hipError_t hipArrayDestroy(hipArray_t array) { return hipFreeArray(array); }

hipError_t hipArrayGetInfo(hipChannelFormatDesc* desc, hipExtent* extent, unsigned* flags,
                           hipArray_t array) {
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    auto it = arrays.find(array);
    if (it == arrays.end())
        return recordError(hipErrorInvalidHandle);
    if (desc)
        *desc = it->second.desc;
    if (extent)
        *extent = it->second.extent;
    if (flags)
        *flags = it->second.flags;
    return hipSuccess;
}
hipError_t hipGetChannelDesc(hipChannelFormatDesc* desc, hipArray_const_t array) {
    if (!desc)
        return recordError(hipErrorInvalidValue);
    return hipArrayGetInfo(desc, nullptr, nullptr, const_cast<hipArray_t>(array));
}
hipError_t hipArray3DGetDescriptor(HIP_ARRAY3D_DESCRIPTOR* desc, hipArray_t array) {
    if (!desc)
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    auto it = arrays.find(array);
    if (it == arrays.end())
        return recordError(hipErrorInvalidHandle);
    const auto& a = it->second;
    *desc = {a.extent.width, a.extent.height, a.extent.depth, a.format, a.channels, a.flags};
    return hipSuccess;
}
hipError_t hipArrayGetDescriptor(HIP_ARRAY_DESCRIPTOR* desc, hipArray_t array) {
    if (!desc)
        return recordError(hipErrorInvalidValue);
    HIP_ARRAY3D_DESCRIPTOR d{};
    if (auto rc = hipArray3DGetDescriptor(&d, array))
        return rc;
    if (d.Depth)
        return recordError(hipErrorInvalidValue);
    *desc = {d.Width, d.Height, d.Format, d.NumChannels};
    return hipSuccess;
}

hipError_t hipMemcpyToArray(hipArray_t dst, size_t x, size_t y, const void* src, size_t n,
                            hipMemcpyKind kind) {
    return copy(region(dst, x, y), buffer(src, n), n, 1, kind, true, false, nullptr);
}
hipError_t hipMemcpyFromArray(void* dst, hipArray_const_t src, size_t x, size_t y, size_t n,
                              hipMemcpyKind kind) {
    return copy(buffer(dst, n), region(src, x, y), n, 1, kind, true, false, nullptr);
}
hipError_t hipMemcpyToArrayAsync(hipArray_t dst, size_t x, size_t y, const void* src, size_t n,
                                 hipMemcpyKind kind, hipStream_t stream) {
    return copy(region(dst, x, y), buffer(src, n), n, 1, kind, true, true, stream);
}
hipError_t hipMemcpyFromArrayAsync(void* dst, hipArray_const_t src, size_t x, size_t y, size_t n,
                                   hipMemcpyKind kind, hipStream_t stream) {
    return copy(buffer(dst, n), region(src, x, y), n, 1, kind, true, true, stream);
}
hipError_t hipMemcpy2DToArray(hipArray_t dst, size_t x, size_t y, const void* src, size_t spitch,
                              size_t width, size_t height, hipMemcpyKind kind) {
    return copy(region(dst, x, y), buffer(src, spitch), width, height, kind, false, false, nullptr);
}
hipError_t hipMemcpy2DFromArray(void* dst, size_t dpitch, hipArray_const_t src, size_t x, size_t y,
                                size_t width, size_t height, hipMemcpyKind kind) {
    return copy(buffer(dst, dpitch), region(src, x, y), width, height, kind, false, false, nullptr);
}
hipError_t hipMemcpy2DToArrayAsync(hipArray_t dst, size_t x, size_t y, const void* src,
                                   size_t spitch, size_t width, size_t height, hipMemcpyKind kind,
                                   hipStream_t stream) {
    return copy(region(dst, x, y), buffer(src, spitch), width, height, kind, false, true, stream);
}
hipError_t hipMemcpy2DFromArrayAsync(void* dst, size_t dpitch, hipArray_const_t src, size_t x,
                                     size_t y, size_t width, size_t height, hipMemcpyKind kind,
                                     hipStream_t stream) {
    return copy(buffer(dst, dpitch), region(src, x, y), width, height, kind, false, true, stream);
}
hipError_t hipMemcpy2DArrayToArray(hipArray_t dst, size_t dx, size_t dy, hipArray_const_t src,
                                   size_t sx, size_t sy, size_t width, size_t height,
                                   hipMemcpyKind kind) {
    return copy(region(dst, dx, dy), region(src, sx, sy), width, height, kind, false, false,
                nullptr);
}

// Convert array coordinates and width from elements to bytes exactly once.
// The runtime's volume path then validates pitched endpoints and submits the
// entire region through the same stream and capture path as pointer copies.
hipError_t aurora::resolveArrayCopy(hipMemcpy3DParms& p) {
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    size_t element = 0;
    auto bind = [&](hipArray_t& array, hipPitchedPtr& ptr, hipPos& pos) {
        if (!array)
            return hipSuccess;
        if (ptr.ptr)
            return hipErrorInvalidValue;
        auto it = arrays.find(array);
        if (it == arrays.end())
            return hipErrorInvalidHandle;
        const auto& a = it->second;
        if ((element && element != a.element()) || !fits(pos.x, p.extent.width, a.extent.width) ||
            !fits(pos.y, p.extent.height, a.rows()) || !fits(pos.z, p.extent.depth, a.slices()))
            return hipErrorInvalidValue;
        element = a.element();
        ptr = make_hipPitchedPtr(a.data, a.pitch(), a.pitch(), a.rows());
        pos.x *= element;
        array = nullptr;
        return hipSuccess;
    };
    if (auto rc = bind(p.srcArray, p.srcPtr, p.srcPos))
        return rc;
    if (auto rc = bind(p.dstArray, p.dstPtr, p.dstPos))
        return rc;
    if (element)
        p.extent.width *= element;
    return hipSuccess;
}

hipError_t hipMallocMipmappedArray(hipMipmappedArray_t* out, const hipChannelFormatDesc* desc,
                                   hipExtent e, unsigned levels, unsigned flags) {
    Array a{};
    if (!out || !desc || !levels || !describe(a, *desc, e, flags))
        return recordError(hipErrorInvalidValue);
    if (auto rc = checkLimits(e, flags))
        return rc;
    const bool fixedDepth = flags & (hipArrayLayered | hipArrayCubemap);
    auto largest = std::max(e.width, e.height);
    if (!fixedDepth)
        largest = std::max(largest, e.depth);
    if (levels > 32 || !(largest >> (levels - 1)))
        return recordError(hipErrorInvalidValue);

    // Levels are borrowed views of a single allocation. Prepare all registry
    // entries before allocation, so a failure cannot strand a partial chain.
    try {
        auto mip = std::make_unique<Mipmap>();
        auto* id = &mip->info;
        *id = {nullptr, *desc,      0,     unsigned(e.width), unsigned(e.height), unsigned(e.depth),
               0,       levels - 1, flags, a.format,          a.channels};
        decltype(arrays) views;
        size_t total = 0;
        a.level = true;
        auto halve = [](size_t n) { return n > 1 ? n / 2 : n; };
        for (unsigned i = 0; i < levels; ++i) {
            if (a.bytes() > SIZE_MAX - total)
                return recordError(hipErrorInvalidValue);
            total += a.bytes();
            auto handle = aurora::newHandle<hipArray_t>();
            views.emplace(handle, a);
            mip->levels.push_back(handle);
            a.extent.width = halve(a.extent.width);
            a.extent.height = halve(a.extent.height);
            if (!fixedDepth)
                a.extent.depth = halve(a.extent.depth);
        }
        auto lock = lockArrays();
        if (!lock)
            return recordError(hipErrorNotPermitted);
        auto it = mipmaps.emplace(id, std::move(mip)).first;
        if (auto rc = hipMalloc(&id->data, total)) {
            mipmaps.erase(it);
            return rc;
        }
        auto* data = static_cast<char*>(id->data);
        for (auto level : it->second->levels) {
            auto& view = views.at(level);
            view.data = data;
            data += view.bytes();
        }
        arrays.merge(views);
        *out = id;
        return hipSuccess;
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
}

hipError_t hipFreeMipmappedArray(hipMipmappedArray_t mip) {
    if (!mip)
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    auto it = mipmaps.find(mip);
    if (it == mipmaps.end())
        return recordError(hipErrorInvalidHandle);
    auto& levels = it->second->levels;
    if (auto rc = hipFree(arrays.at(levels.front()).data))
        return rc;
    for (auto level : levels)
        arrays.erase(level);
    mipmaps.erase(it);
    return hipSuccess;
}
hipError_t hipGetMipmappedArrayLevel(hipArray_t* out, hipMipmappedArray_const_t mip,
                                     unsigned level) {
    if (!out)
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    auto it = mipmaps.find(mip);
    if (it == mipmaps.end())
        return recordError(hipErrorInvalidHandle);
    if (level >= it->second->levels.size())
        return recordError(hipErrorInvalidValue);
    *out = it->second->levels[level];
    return hipSuccess;
}
