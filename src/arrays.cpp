#include "handles.hpp"
#include "internal.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <hip/hip_image_functions.h>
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

// A kernel reaches an image through one buffer binding that starts at its
// handle, so descriptors live in front of the texels in the same allocation.
// Images keep the storage alive after the array handle itself is freed.
struct Storage {
    static constexpr unsigned slots = 32;
    static constexpr size_t header = slots * aurora::image::slotBytes;
    char* base{};
    bool used[slots]{}, dirty[slots]{};
    unsigned next{}, live{};
    bool orphan{};

    // Prefer slots that no kernel can have seen yet. Reusing one has to wait
    // for the launches that might still read the previous descriptor.
    hipError_t acquire(unsigned& slot) {
        for (bool reuse : {false, true})
            for (unsigned i = 0; i < slots; ++i) {
                const unsigned at = (next + i) % slots;
                if (used[at] || dirty[at] != reuse)
                    continue;
                if (reuse) {
                    if (auto rc = hipDeviceSynchronize())
                        return rc;
                    for (unsigned n = 0; n < slots; ++n)
                        dirty[n] = used[n];
                }
                used[at] = dirty[at] = true;
                next = at + 1;
                ++live;
                slot = at;
                return hipSuccess;
            }
        return hipErrorOutOfMemory;
    }
};

struct Array {
    hipChannelFormatDesc desc;
    hipExtent extent;
    unsigned flags, channels;
    hipArray_Format format;
    bool level;
    char* data;
    std::shared_ptr<Storage> storage;
    size_t element() const { return channels * (desc.x / 8); }
    size_t pitch() const { return extent.width * element(); }
    size_t rows() const { return extent.height ? extent.height : 1; }
    size_t slices() const { return extent.depth ? extent.depth : 1; }
    size_t bytes() const { return pitch() * rows() * slices(); }
};
struct Mipmap {
    hipMipmappedArray info;
    size_t bytes;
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

hipError_t allocate(std::shared_ptr<Storage>& storage, size_t bytes) {
    if (bytes > SIZE_MAX - Storage::header)
        return recordError(hipErrorOutOfMemory);
    storage = std::make_shared<Storage>();
    return hipMalloc(&storage->base, Storage::header + bytes);
}
hipError_t discard(Storage& storage) {
    if (storage.live) {
        // Freeing an array waits for the device, even if images defer it.
        if (auto rc = hipDeviceSynchronize())
            return rc;
        storage.orphan = true;
        return hipSuccess;
    }
    return hipFree(storage.base);
}

hipError_t checkLimits(hipExtent e, unsigned flags) {
    hipDeviceProp_t p{};
    if (auto rc = hipGetDeviceProperties(&p, 0))
        return rc;
    const bool surface = flags & hipArraySurfaceLoadStore;
    auto exceeds = [](size_t value, int limit) { return limit > 0 && value > size_t(limit); };
    bool tooLarge;
    if (flags & hipArrayCubemap) {
        if (flags & hipArrayLayered) {
            auto* limit = surface ? p.maxSurfaceCubemapLayered : p.maxTextureCubemapLayered;
            tooLarge = exceeds(e.width, limit[0]) || exceeds(e.depth, limit[1]);
        } else {
            tooLarge = exceeds(e.width, surface ? p.maxSurfaceCubemap : p.maxTextureCubemap);
        }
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
        auto* limit = flags & hipArrayTextureGather ? p.maxTexture2DGather
                      : surface                     ? p.maxSurface2D
                                                    : p.maxTexture2D;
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
    if ((flags & hipArrayTextureGather) && (!e.height || e.depth || flags != hipArrayTextureGather))
        return false;

    if ((d.y && d.y != d.x) || (d.z && (!d.y || d.z != d.x)) || (d.w && d.w != d.x) ||
        bool(d.z) != bool(d.w))
        return false;
    for (const auto& f : formats) {
        if (f.bits != d.x || f.kind != d.f)
            continue;
        a = {d, e, flags, d.w ? 4u : d.y ? 2u : 1u, f.driver, false, nullptr, nullptr};
        return e.width <= SIZE_MAX / a.element() && a.rows() <= SIZE_MAX / a.pitch() &&
               a.slices() <= SIZE_MAX / (a.pitch() * a.rows());
    }
    return false;
}

hipError_t driverChannel(hipChannelFormatDesc& d, hipArray_Format format, unsigned n) {
    if (n != 1 && n != 2 && n != 4)
        return recordError(hipErrorInvalidValue);
    for (const auto& f : formats) {
        if (f.driver != format)
            continue;
        d = {f.bits, n >= 2 ? f.bits : 0, n == 4 ? f.bits : 0, n == 4 ? f.bits : 0, f.kind};
        return hipSuccess;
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
        if (auto rc = allocate(it->second.storage, a.bytes())) {
            arrays.erase(it);
            return rc;
        }
        it->second.data = it->second.storage->base + Storage::header;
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
    hipChannelFormatDesc channel{};
    if (auto rc = driverChannel(channel, d->Format, d->NumChannels))
        return rc;
    return hipMallocArray(out, &channel, d->Width, d->Height);
}
hipError_t hipArray3DCreate(hipArray_t* out, const HIP_ARRAY3D_DESCRIPTOR* d) {
    if (!d)
        return recordError(hipErrorInvalidValue);
    hipChannelFormatDesc channel{};
    if (auto rc = driverChannel(channel, d->Format, d->NumChannels))
        return rc;
    return hipMalloc3DArray(out, &channel, {d->Width, d->Height, d->Depth}, d->Flags);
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
    if (auto rc = discard(*it->second.storage))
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

hipError_t hipMemcpy2DArrayToArrayAsync(hipArray_t dst, size_t dx, size_t dy, hipArray_const_t src,
                                        size_t sx, size_t sy, size_t width, size_t height,
                                        hipMemcpyKind kind, hipStream_t stream) {
    return copy(region(dst, dx, dy), region(src, sx, sy), width, height, kind, false, true, stream);
}

namespace {
// Driver Ato* and *toA offsets address bytes within the first row.
hipError_t driverCopy(Endpoint dst, Endpoint src, size_t bytes, hipMemcpyKind kind,
                      bool async = false, hipStream_t stream = nullptr) {
    if ((dst.isArray && !dst.array) || (src.isArray && !src.array))
        return recordError(hipErrorInvalidValue);
    auto rc = copy(dst, src, bytes, 1, kind, false, async, stream);
    if (rc == hipErrorInvalidMemcpyDirection || rc == hipErrorInvalidHandle)
        return recordError(hipErrorInvalidValue);
    return rc;
}

hipError_t peerCopy(const hipMemcpy3DPeerParms* p, bool async, hipStream_t stream) {
    if (!p)
        return recordError(hipErrorInvalidValue);
    if (p->srcDevice || p->dstDevice)
        return recordError(hipErrorInvalidDevice);
    hipMemcpy3DParms copy{p->srcArray, p->srcPos, p->srcPtr, p->dstArray,
                          p->dstPos,   p->dstPtr, p->extent, hipMemcpyDeviceToDevice};
    return async ? hipMemcpy3DAsync(&copy, stream) : hipMemcpy3D(&copy);
}
} // namespace

hipError_t hipMemcpy3DPeer(hipMemcpy3DPeerParms* p) { return peerCopy(p, false, nullptr); }
hipError_t hipMemcpy3DPeerAsync(hipMemcpy3DPeerParms* p, hipStream_t stream) {
    return peerCopy(p, true, stream);
}
hipError_t hipMemcpyAtoH(void* dst, hipArray_t src, size_t offset, size_t bytes) {
    return driverCopy(buffer(dst, bytes), region(src, offset, 0), bytes, hipMemcpyDeviceToHost);
}
hipError_t hipMemcpyHtoA(hipArray_t dst, size_t offset, const void* src, size_t bytes) {
    return driverCopy(region(dst, offset, 0), buffer(src, bytes), bytes, hipMemcpyHostToDevice);
}
hipError_t hipMemcpyAtoHAsync(void* dst, hipArray_t src, size_t offset, size_t bytes,
                              hipStream_t stream) {
    return driverCopy(buffer(dst, bytes), region(src, offset, 0), bytes, hipMemcpyDeviceToHost,
                      true, stream);
}
hipError_t hipMemcpyHtoAAsync(hipArray_t dst, size_t offset, const void* src, size_t bytes,
                              hipStream_t stream) {
    return driverCopy(region(dst, offset, 0), buffer(src, bytes), bytes, hipMemcpyHostToDevice,
                      true, stream);
}
hipError_t hipMemcpyAtoD(hipDeviceptr_t dst, hipArray_t src, size_t offset, size_t bytes) {
    return driverCopy(buffer(dst, bytes), region(src, offset, 0), bytes, hipMemcpyDeviceToDevice);
}
hipError_t hipMemcpyDtoA(hipArray_t dst, size_t offset, hipDeviceptr_t src, size_t bytes) {
    return driverCopy(region(dst, offset, 0), buffer(src, bytes), bytes, hipMemcpyDeviceToDevice);
}
hipError_t hipMemcpyAtoA(hipArray_t dst, size_t dx, hipArray_t src, size_t sx, size_t bytes) {
    return driverCopy(region(dst, dx, 0), region(src, sx, 0), bytes, hipMemcpyDeviceToDevice);
}

// Convert array coordinates and width from elements to bytes exactly once.
// The runtime's volume path then validates pitched endpoints and submits the
// entire region through the same stream and capture path as pointer copies.
static hipError_t resolveArrays(hipMemcpy3DParms& p, bool byteCoordinates) {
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
        if (byteCoordinates && (pos.x % a.element() || p.extent.width % a.element()))
            return hipErrorInvalidValue;
        if ((element && element != a.element()) ||
            !fits(pos.x, p.extent.width, byteCoordinates ? a.pitch() : a.extent.width) ||
            !fits(pos.y, p.extent.height, a.rows()) || !fits(pos.z, p.extent.depth, a.slices()))
            return hipErrorInvalidValue;
        element = a.element();
        ptr = make_hipPitchedPtr(a.data, a.pitch(), a.pitch(), a.rows());
        if (!byteCoordinates)
            pos.x *= element;
        array = nullptr;
        return hipSuccess;
    };
    if (auto rc = bind(p.srcArray, p.srcPtr, p.srcPos))
        return rc;
    if (auto rc = bind(p.dstArray, p.dstPtr, p.dstPos))
        return rc;
    if (element && !byteCoordinates) {
        // A pitched view paired with an array can specify its logical width
        // in elements. Its pitch and horizontal position are still in bytes.
        for (auto* ptr : {&p.srcPtr, &p.dstPtr})
            if (ptr->xsize == p.extent.width && ptr->xsize <= ptr->pitch / element)
                ptr->xsize *= element;
        p.extent.width *= element;
    }
    return hipSuccess;
}

hipError_t aurora::resolveArrayCopy(hipMemcpy3DParms& p) { return resolveArrays(p, false); }
hipError_t aurora::resolveDriverArrayCopy(hipMemcpy3DParms& p) { return resolveArrays(p, true); }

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
        mip->bytes = total;
        auto it = mipmaps.emplace(id, std::move(mip)).first;
        std::shared_ptr<Storage> storage;
        if (auto rc = allocate(storage, total)) {
            mipmaps.erase(it);
            return rc;
        }
        auto* data = storage->base + Storage::header;
        id->data = data;
        for (auto level : it->second->levels) {
            auto& view = views.at(level);
            view.data = data;
            view.storage = storage;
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
        return recordError(hipErrorContextIsDestroyed);
    auto& levels = it->second->levels;
    if (auto rc = discard(*arrays.at(levels.front()).storage))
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

hipError_t hipMipmappedArrayCreate(hipMipmappedArray_t* out, HIP_ARRAY3D_DESCRIPTOR* d,
                                   unsigned levels) {
    if (!d)
        return recordError(hipErrorInvalidValue);
    hipChannelFormatDesc channel{};
    if (auto rc = driverChannel(channel, d->Format, d->NumChannels))
        return rc;
    return hipMallocMipmappedArray(out, &channel, {d->Width, d->Height, d->Depth}, levels,
                                   d->Flags);
}
hipError_t hipMipmappedArrayDestroy(hipMipmappedArray_t mip) { return hipFreeMipmappedArray(mip); }
hipError_t hipMipmappedArrayGetLevel(hipArray_t* out, hipMipmappedArray_t mip, unsigned level) {
    return hipGetMipmappedArrayLevel(out, mip, level);
}
hipError_t hipMipmappedArrayGetMemoryRequirements(hipArrayMemoryRequirements* out,
                                                  hipMipmappedArray_t mip, hipDevice_t device) {
    if (!out)
        return recordError(hipErrorInvalidValue);
    if (device)
        return recordError(hipErrorInvalidDevice);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    auto it = mipmaps.find(mip);
    if (it == mipmaps.end())
        return recordError(hipErrorInvalidHandle);
    *out = {arrays.at(it->second->levels.front()).element(), it->second->bytes};
    return hipSuccess;
}

// Texture and surface objects. The layout of a descriptor and the samplers
// that read it are in hip_image_functions.h.
namespace {
namespace image = aurora::image;

struct Image {
    bool surface;
    hipResourceDesc resource;
    hipTextureDesc texture;
    hipResourceViewDesc view;
    std::shared_ptr<Storage> storage; // of an array
    unsigned slot;
    aurora::TextureCopy copy; // of a linear or pitched texture
};
// The launch path looks up handles while it holds the runtime lock, so no
// thread may call into the runtime while it holds this one.
std::mutex imageMutex;
// Modules unbind their references during static destruction, so the
// registries are never destroyed.
auto& images = *new std::map<uintptr_t, Image>;
// Current image of each bound texture reference.
auto& references = *new std::map<const void*, const void*>;
std::atomic<size_t> copies{};

// Range left in the allocation of a device pointer, zero if it is unknown.
size_t available(const void* ptr) {
    aurora::resolveVmm(ptr, 1, false);
    void* base = nullptr;
    size_t size = 0;
    if (!ptr || hipMemGetAddressRange(&base, &size, const_cast<void*>(ptr)))
        return 0;
    return size - size_t(static_cast<const char*>(ptr) - static_cast<char*>(base));
}

bool decodeView(hipResourceViewFormat format, hipChannelFormatDesc& out) {
    if (format == hipResViewFormatNone)
        return true;
    if (format < hipResViewFormatUnsignedChar1 || format > hipResViewFormatFloat4)
        return false;
    constexpr struct {
        int bits;
        hipChannelFormatKind kind;
    } families[] = {{8, hipChannelFormatKindUnsigned},  {8, hipChannelFormatKindSigned},
                    {16, hipChannelFormatKindUnsigned}, {16, hipChannelFormatKindSigned},
                    {32, hipChannelFormatKindUnsigned}, {32, hipChannelFormatKindSigned},
                    {16, hipChannelFormatKindFloat},    {32, hipChannelFormatKindFloat}};
    const unsigned index = format - hipResViewFormatUnsignedChar1, channels = index % 3;
    const auto [bits, kind] = families[index / 3];
    out = {bits, channels ? bits : 0, channels > 1 ? bits : 0, channels > 1 ? bits : 0, kind};
    return true;
}

using Words = uint32_t[image::Words];
uint32_t floatBits(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    return bits;
}

// Shape is the first level of the image. Its format can differ from that of
// the array when a view or a texture reference reinterprets the texels.
void describeImage(Words& w, const Array& shape, const hipTextureDesc& t) {
    const auto& d = shape.desc;
    const bool integer = d.f != hipChannelFormatKindFloat;
    const bool norm = integer && d.x < 32 && t.readMode == hipReadModeNormalizedFloat;
    w[image::Width] = uint32_t(shape.extent.width);
    w[image::Height] = uint32_t(shape.rows());
    w[image::Depth] = uint32_t(shape.slices());
    w[image::RowPitch] = uint32_t(shape.pitch());
    w[image::SlicePitch] = uint32_t(shape.pitch() * shape.rows());
    w[image::Element] = uint32_t(shape.element());
    w[image::Bits] = uint32_t(d.x);
    w[image::Channels] = shape.channels;
    w[image::Levels] = 1;
    const bool isSigned = d.f == hipChannelFormatKindSigned;
    w[image::Decode] = !integer ? image::Float
                       : norm   ? (isSigned ? image::SignedNorm : image::UnsignedNorm)
                                : (isSigned ? image::Signed : image::Unsigned);
    // Filtering applies to float results only. Integers are always point
    // sampled, because the samplers move them as raw bits.
    const bool filtered = !integer || norm;
    if (t.normalizedCoords)
        w[image::Flags] |= image::Normalized;
    if (filtered && t.filterMode == hipFilterModeLinear)
        w[image::Flags] |= image::Linear;
    if (filtered && t.mipmapFilterMode == hipFilterModeLinear)
        w[image::Flags] |= image::LinearLevels;
    if (t.sRGB && norm && d.x == 8 && !isSigned)
        w[image::Flags] |= image::Srgb;
    for (int i = 0; i < 3; ++i)
        w[image::Address + i] = t.addressMode[i];
    for (int i = 0; i < 4; ++i) {
        const float c = t.borderColor[i];
        w[image::Border + i] = filtered ? floatBits(c)
                               : isSigned
                                   ? uint32_t(int32_t(std::clamp(c, -0x1p31f, 0x1.fffffep30f)))
                                   : uint32_t(std::clamp(c, 0.f, 0x1.fffffep31f));
    }
    // HSA's channel types run in this order, 8 before 16 and 32 bits.
    const uint32_t size = d.x == 8 ? 0 : d.x == 16 ? 1 : 2;
    w[image::DataType] = !integer ? 13 + size
                         : norm   ? (isSigned ? 0 : 2) + size
                                  : (isSigned ? 8 : 11) + size;
    w[image::Order] = shape.channels == 4 ? 8 : shape.channels == 2 ? 3 : 1;
    w[image::Bias] = floatBits(t.mipmapLevelBias);
    w[image::MinLevel] = floatBits(t.minMipmapLevelClamp);
    w[image::MaxLevel] = floatBits(t.maxMipmapLevelClamp);
}

// Reinterpreting texels is only possible at the same size.
bool applyFormat(Array& a, const hipChannelFormatDesc& d) {
    Array other{};
    if (!describe(other, d, {1, 0, 0}, 0) || other.element() != a.element())
        return false;
    a.desc = d;
    a.channels = other.channels;
    a.format = other.format;
    return true;
}

hipError_t arrayImage(Image& img, Words& w, const hipChannelFormatDesc* format) {
    const auto& res = img.resource.res;
    std::vector<hipArray_t> single;
    const std::vector<hipArray_t>* levels = &single;
    if (img.resource.resType == hipResourceTypeArray) {
        single.push_back(res.array.array);
    } else {
        auto it = mipmaps.find(res.mipmap.mipmap);
        if (it == mipmaps.end())
            return hipErrorInvalidHandle;
        if (!img.texture.normalizedCoords)
            return hipErrorInvalidValue;
        levels = &it->second->levels;
    }
    const auto& view = img.view;
    const size_t first = std::min<size_t>(view.firstMipmapLevel, levels->size() - 1);
    size_t last = levels->size() - 1;
    if (view.lastMipmapLevel)
        last = std::min<size_t>(view.lastMipmapLevel, last);
    if (last < first)
        return hipErrorInvalidValue;
    auto it = arrays.find((*levels)[first]);
    if (it == arrays.end())
        return hipErrorInvalidHandle;
    Array shape = it->second;
    auto desc = format ? *format : shape.desc;
    if (!decodeView(view.format, desc) || !applyFormat(shape, desc))
        return hipErrorInvalidValue;
    describeImage(w, shape, img.texture);
    // A view can shrink the image or select layers, but never extend it.
    // Mipmapped views keep their size, from which smaller levels follow.
    auto narrow = [&](unsigned word, size_t n) {
        if (n && n < w[word])
            w[word] = uint32_t(n);
    };
    size_t skip = 0;
    if (levels->size() == 1) {
        narrow(image::Width, view.width);
        narrow(image::Height, view.height);
    }
    if (shape.flags & (hipArrayLayered | hipArrayCubemap)) {
        if (view.firstLayer >= w[image::Depth] ||
            (view.lastLayer && view.lastLayer < view.firstLayer))
            return hipErrorInvalidValue;
        skip = size_t(view.firstLayer) * w[image::SlicePitch];
        w[image::Depth] -= view.firstLayer;
        if (view.lastLayer)
            narrow(image::Depth, view.lastLayer - view.firstLayer + 1);
    } else if (levels->size() == 1) {
        narrow(image::Depth, view.depth);
    }
    const auto& end = arrays.at(levels->back());
    if (size_t(end.data + end.bytes() - shape.storage->base) > UINT32_MAX)
        return hipErrorNotSupported;
    if (auto rc = shape.storage->acquire(img.slot))
        return rc;
    img.storage = shape.storage;
    const char* slot = img.storage->base + size_t(img.slot) * image::slotBytes;
    w[image::Texels] = uint32_t(shape.data + skip - slot);
    w[image::Levels] = uint32_t(last - first + 1);
    for (size_t i = first; i <= last; ++i) {
        const auto& level = arrays.at((*levels)[i]);
        w[image::LevelOffset + (i - first)] =
            uint32_t(level.data + size_t(view.firstLayer) * level.pitch() * level.rows() - slot);
    }
    return hipSuccess;
}

// Linear and pitched textures sample a copy of the caller's memory, which
// each launch refreshes. See TextureCopy in texture_types.h.
hipError_t memoryImage(Image& img, Words& w, char*& base, bool aligned) {
    const bool linear = img.resource.resType == hipResourceTypeLinear;
    const auto& l = img.resource.res.linear;
    const auto& p = img.resource.res.pitch2D;
    const void* ptr = linear ? l.devPtr : p.devPtr;
    Array shape{};
    if (!ptr || !describe(shape, linear ? l.desc : p.desc, {1, 0, 0}, 0))
        return hipErrorInvalidValue;
    const size_t left = available(ptr), element = shape.element();
    if (!left)
        return hipErrorInvalidValue;
    if (aligned) {
        hipDeviceProp_t props{};
        if (auto rc = hipGetDeviceProperties(&props, 0))
            return rc;
        if (props.textureAlignment && uintptr_t(ptr) % props.textureAlignment)
            return hipErrorInvalidValue;
    }
    size_t width, height = 0, pitch = 0;
    if (linear) {
        if (l.sizeInBytes % element || l.sizeInBytes > left)
            return hipErrorInvalidValue;
        width = l.sizeInBytes / element;
    } else {
        width = p.width;
        height = p.height;
        pitch = p.pitchInBytes;
        if (width > INT32_MAX || height > INT32_MAX || pitch > INT32_MAX || pitch % element ||
            (pitch && pitch < width * element))
            return hipErrorInvalidValue;
        if (!height)
            width = 0;
    }
    if (width > INT32_MAX)
        return hipErrorInvalidValue;
    // An empty texture reads a single zero texel.
    const bool empty = !width;
    shape.extent = {empty ? 1 : width, empty ? 0 : height, 0};
    if (shape.rows() > (UINT32_MAX - image::slotBytes) / shape.pitch())
        return hipErrorNotSupported;
    if (auto rc = hipMalloc(&base, image::slotBytes + shape.bytes()))
        return rc;
    char* texels = base + image::slotBytes;
    const size_t rows = shape.rows(), stride = pitch ? pitch : shape.pitch();
    // The launch copies only what the caller's allocation holds.
    if (empty || shape.pitch() > left || (left - shape.pitch()) / stride < rows - 1)
        std::memset(aurora::hostMapping(texels), 0, shape.bytes());
    if (!empty)
        img.copy = {ptr, texels, stride, shape.pitch(), shape.pitch(), rows};
    describeImage(w, shape, img.texture);
    w[image::Texels] = w[image::LevelOffset] = image::slotBytes;
    return hipSuccess;
}

// Call with the array registry locked.
hipError_t createImage(uintptr_t& out, Image img, bool aligned = true,
                       const hipChannelFormatDesc* format = nullptr) {
    Words words{};
    char* base = nullptr;
    const bool memory = img.resource.resType == hipResourceTypeLinear ||
                        img.resource.resType == hipResourceTypePitch2D;
    if (auto rc = memory ? memoryImage(img, words, base, aligned) : arrayImage(img, words, format))
        return rc;
    char* slot = memory ? base : img.storage->base + size_t(img.slot) * image::slotBytes;
    std::memcpy(aurora::hostMapping(slot), words, sizeof(words));
    std::lock_guard guard(imageMutex);
    out = uintptr_t(slot);
    if (img.copy.source)
        ++copies;
    images.insert_or_assign(out, std::move(img));
    return hipSuccess;
}
hipError_t destroyImage(uintptr_t handle, bool surface) {
    std::map<uintptr_t, Image>::node_type node;
    {
        std::lock_guard guard(imageMutex);
        auto it = images.find(handle);
        if (it == images.end() || it->second.surface != surface)
            return hipErrorInvalidValue;
        if (it->second.copy.source)
            --copies;
        node = images.extract(it);
    }
    auto& img = node.mapped();
    if (!img.storage)
        return hipFree(reinterpret_cast<void*>(handle));
    auto& s = *img.storage;
    s.used[img.slot] = false;
    return --s.live || !s.orphan ? hipSuccess : hipFree(s.base);
}

template <class F> hipError_t withImage(uintptr_t handle, bool surface, F f) {
    if (aurora::inHostCallback)
        return recordError(hipErrorNotPermitted);
    std::lock_guard guard(imageMutex);
    auto it = images.find(handle);
    if (it == images.end() || it->second.surface != surface)
        return recordError(hipErrorInvalidValue);
    f(it->second);
    return hipSuccess;
}
template <class T> hipError_t createObject(T* out, Image img) {
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    uintptr_t handle = 0;
    try {
        if (auto rc = createImage(handle, std::move(img)))
            return recordError(rc);
    } catch (const std::bad_alloc&) {
        return recordError(hipErrorOutOfMemory);
    }
    *out = reinterpret_cast<T>(handle);
    return hipSuccess;
}
template <class T> hipError_t destroyObject(T object, bool surface) {
    if (!object)
        return hipSuccess;
    auto lock = lockArrays();
    return recordError(lock ? destroyImage(uintptr_t(object), surface) : hipErrorNotPermitted);
}
} // namespace

bool aurora::textureCopy(const void* handle, TextureCopy& copy) {
    if (!copies.load(std::memory_order_acquire))
        return false;
    std::lock_guard guard(imageMutex);
    auto it = images.find(uintptr_t(handle));
    if (it == images.end() || !it->second.copy.source)
        return false;
    copy = it->second.copy;
    return true;
}
const void* aurora::boundTexture(const void* reference) {
    std::lock_guard guard(imageMutex);
    auto it = references.find(reference);
    return it == references.end() ? nullptr : it->second;
}
void aurora::resetImages() {
    std::lock_guard guard(imageMutex);
    references.clear();
    images.clear();
    copies = 0;
}
bool aurora::hasImages() {
    std::lock_guard guard(imageMutex);
    return !images.empty();
}

hipError_t hipCreateTextureObject(hipTextureObject_t* out, const hipResourceDesc* resource,
                                  const hipTextureDesc* texture, const hipResourceViewDesc* view) {
    if (!out || !resource || !texture || unsigned(resource->resType) > hipResourceTypePitch2D ||
        unsigned(texture->readMode) > hipReadModeNormalizedFloat ||
        unsigned(texture->filterMode) > hipFilterModeLinear)
        return recordError(hipErrorInvalidValue);
    const auto type = resource->resType;
    if ((type == hipResourceTypeArray && !resource->res.array.array) ||
        (type == hipResourceTypeMipmappedArray && !resource->res.mipmap.mipmap))
        return recordError(hipErrorInvalidValue);
    // Only arrays can be viewed with another format or extent.
    if (view && (type == hipResourceTypeLinear || type == hipResourceTypePitch2D))
        return recordError(hipErrorInvalidValue);
    return createObject(
        out, {false, *resource, *texture, view ? *view : hipResourceViewDesc{}, nullptr, 0, {}});
}
hipError_t hipDestroyTextureObject(hipTextureObject_t object) {
    return destroyObject(object, false);
}
hipError_t hipGetTextureObjectResourceDesc(hipResourceDesc* out, hipTextureObject_t object) {
    if (!out)
        return recordError(hipErrorInvalidValue);
    return withImage(uintptr_t(object), false, [&](Image& i) { *out = i.resource; });
}
hipError_t hipGetTextureObjectTextureDesc(hipTextureDesc* out, hipTextureObject_t object) {
    if (!out)
        return recordError(hipErrorInvalidValue);
    return withImage(uintptr_t(object), false, [&](Image& i) { *out = i.texture; });
}
hipError_t hipGetTextureObjectResourceViewDesc(hipResourceViewDesc* out,
                                               hipTextureObject_t object) {
    if (!out)
        return recordError(hipErrorInvalidValue);
    return withImage(uintptr_t(object), false, [&](Image& i) { *out = i.view; });
}
hipError_t hipDeviceGetTexture1DLinearMaxWidth(size_t* width, const hipChannelFormatDesc* desc,
                                               int device) {
    Array a{};
    if (!width || !desc || !describe(a, *desc, {1, 0, 0}, 0))
        return recordError(hipErrorInvalidValue);
    hipDeviceProp_t props{};
    if (auto rc = hipGetDeviceProperties(&props, device))
        return rc;
    *width = size_t(props.maxTexture1DLinear);
    return hipSuccess;
}

hipError_t hipCreateSurfaceObject(hipSurfaceObject_t* out, const hipResourceDesc* resource) {
    if (!out || !resource || resource->resType != hipResourceTypeArray ||
        !resource->res.array.array)
        return recordError(hipErrorInvalidValue);
    return createObject(out, {true, *resource, {}, {}, nullptr, 0, {}});
}
hipError_t hipDestroySurfaceObject(hipSurfaceObject_t object) {
    return destroyObject(object, true);
}
hipError_t hipGetSurfaceObjectResourceDesc(hipResourceDesc* out, hipSurfaceObject_t object) {
    if (!out)
        return recordError(hipErrorInvalidValue);
    return withImage(uintptr_t(object), true, [&](Image& i) { *out = i.resource; });
}

// The driver interface describes the same objects with formats and flags.
namespace {
void applyFlags(unsigned flags, hipTextureReadMode& mode, int& normalized, int& sRGB) {
    mode = flags & HIP_TRSF_READ_AS_INTEGER ? hipReadModeElementType : hipReadModeNormalizedFloat;
    normalized = bool(flags & HIP_TRSF_NORMALIZED_COORDINATES);
    sRGB = bool(flags & HIP_TRSF_SRGB);
}
unsigned queryFlags(hipTextureReadMode mode, int normalized, int sRGB) {
    return (mode == hipReadModeElementType ? HIP_TRSF_READ_AS_INTEGER : 0) |
           (normalized ? HIP_TRSF_NORMALIZED_COORDINATES : 0) | (sRGB ? HIP_TRSF_SRGB : 0);
}
// Unlike driverChannel, leave the error to the caller.
bool channelOf(hipChannelFormatDesc& d, hipArray_Format format, unsigned n) {
    for (const auto& f : formats)
        if (f.driver == format && (n == 1 || n == 2 || n == 4)) {
            d = {f.bits, n >= 2 ? f.bits : 0, n == 4 ? f.bits : 0, n == 4 ? f.bits : 0, f.kind};
            return true;
        }
    return false;
}
void formatOf(const hipChannelFormatDesc& d, hipArray_Format& format, unsigned& channels) {
    Array a{};
    if (describe(a, d, {1, 0, 0}, 0)) {
        format = a.format;
        channels = a.channels;
    }
}
} // namespace

hipError_t hipTexObjectCreate(hipTextureObject_t* out, const HIP_RESOURCE_DESC* resource,
                              const HIP_TEXTURE_DESC* texture, const HIP_RESOURCE_VIEW_DESC* view) {
    if (!out || !resource || !texture)
        return recordError(hipErrorInvalidValue);
    hipResourceDesc r{};
    r.resType = hipResourceType(resource->resType);
    auto invalid = hipErrorInvalidValue;
    switch (resource->resType) {
    case HIP_RESOURCE_TYPE_ARRAY:
        r.res.array.array = resource->res.array.hArray;
        break;
    case HIP_RESOURCE_TYPE_MIPMAPPED_ARRAY:
        r.res.mipmap.mipmap = resource->res.mipmap.hMipmappedArray;
        break;
    case HIP_RESOURCE_TYPE_LINEAR: {
        const auto& l = resource->res.linear;
        invalid = hipErrorInvalidChannelDescriptor;
        r.res.linear.devPtr = reinterpret_cast<void*>(l.devPtr);
        r.res.linear.sizeInBytes = l.sizeInBytes;
        if (!channelOf(r.res.linear.desc, l.format, l.numChannels))
            return recordError(invalid);
        break;
    }
    case HIP_RESOURCE_TYPE_PITCH2D: {
        const auto& p = resource->res.pitch2D;
        r.res.pitch2D.devPtr = reinterpret_cast<void*>(p.devPtr);
        r.res.pitch2D.width = p.width;
        r.res.pitch2D.height = p.height;
        r.res.pitch2D.pitchInBytes = p.pitchInBytes;
        if (!channelOf(r.res.pitch2D.desc, p.format, p.numChannels))
            return recordError(invalid);
        break;
    }
    default:
        return recordError(invalid);
    }
    hipTextureDesc t{};
    for (int i = 0; i < 3; ++i)
        t.addressMode[i] = hipTextureAddressMode(texture->addressMode[i]);
    t.filterMode = hipTextureFilterMode(texture->filterMode);
    applyFlags(texture->flags, t.readMode, t.normalizedCoords, t.sRGB);
    std::copy_n(texture->borderColor, 4, t.borderColor);
    t.maxAnisotropy = texture->maxAnisotropy;
    t.mipmapFilterMode = hipTextureFilterMode(texture->mipmapFilterMode);
    t.mipmapLevelBias = texture->mipmapLevelBias;
    t.minMipmapLevelClamp = texture->minMipmapLevelClamp;
    t.maxMipmapLevelClamp = texture->maxMipmapLevelClamp;
    hipResourceViewDesc v{};
    if (view)
        v = {hipResourceViewFormat(view->format),
             view->width,
             view->height,
             view->depth,
             view->firstMipmapLevel,
             view->lastMipmapLevel,
             view->firstLayer,
             view->lastLayer};
    auto rc = hipCreateTextureObject(out, &r, &t, view ? &v : nullptr);
    return rc == hipErrorInvalidValue ? recordError(invalid) : rc;
}
hipError_t hipTexObjectDestroy(hipTextureObject_t object) {
    return hipDestroyTextureObject(object);
}
hipError_t hipTexObjectGetResourceDesc(HIP_RESOURCE_DESC* out, hipTextureObject_t object) {
    hipResourceDesc r{};
    if (auto rc = hipGetTextureObjectResourceDesc(out ? &r : nullptr, object))
        return rc;
    *out = {};
    out->resType = HIPresourcetype(r.resType);
    switch (r.resType) {
    case hipResourceTypeArray:
        out->res.array.hArray = r.res.array.array;
        break;
    case hipResourceTypeMipmappedArray:
        out->res.mipmap.hMipmappedArray = r.res.mipmap.mipmap;
        break;
    case hipResourceTypeLinear: {
        auto& l = out->res.linear;
        l.devPtr = reinterpret_cast<hipDeviceptr_t>(r.res.linear.devPtr);
        l.sizeInBytes = r.res.linear.sizeInBytes;
        formatOf(r.res.linear.desc, l.format, l.numChannels);
        break;
    }
    case hipResourceTypePitch2D: {
        auto& p = out->res.pitch2D;
        p.devPtr = reinterpret_cast<hipDeviceptr_t>(r.res.pitch2D.devPtr);
        p.width = r.res.pitch2D.width;
        p.height = r.res.pitch2D.height;
        p.pitchInBytes = r.res.pitch2D.pitchInBytes;
        formatOf(r.res.pitch2D.desc, p.format, p.numChannels);
        break;
    }
    }
    return hipSuccess;
}
hipError_t hipTexObjectGetTextureDesc(HIP_TEXTURE_DESC* out, hipTextureObject_t object) {
    hipTextureDesc t{};
    if (auto rc = hipGetTextureObjectTextureDesc(out ? &t : nullptr, object))
        return rc;
    *out = {};
    for (int i = 0; i < 3; ++i)
        out->addressMode[i] = HIPaddress_mode(t.addressMode[i]);
    out->filterMode = HIPfilter_mode(t.filterMode);
    out->flags = queryFlags(t.readMode, t.normalizedCoords, t.sRGB);
    std::copy_n(t.borderColor, 4, out->borderColor);
    out->maxAnisotropy = t.maxAnisotropy;
    out->mipmapFilterMode = HIPfilter_mode(t.mipmapFilterMode);
    out->mipmapLevelBias = t.mipmapLevelBias;
    out->minMipmapLevelClamp = t.minMipmapLevelClamp;
    out->maxMipmapLevelClamp = t.maxMipmapLevelClamp;
    return hipSuccess;
}
hipError_t hipTexObjectGetResourceViewDesc(HIP_RESOURCE_VIEW_DESC* out, hipTextureObject_t object) {
    hipResourceViewDesc v{};
    if (auto rc = hipGetTextureObjectResourceViewDesc(out ? &v : nullptr, object))
        return rc;
    *out = {HIPresourceViewFormat(v.format),
            v.width,
            v.height,
            v.depth,
            v.firstMipmapLevel,
            v.lastMipmapLevel,
            v.firstLayer,
            v.lastLayer,
            {}};
    return hipSuccess;
}

// Texture references. The object a reference is bound to is stored in the
// host variable, where the launch of a kernel that samples it finds it.
namespace {
struct Binding {
    hipTextureObject_t object{};
    hipResourceDesc resource{};
    float border[4]{};
};
// Guarded by the array registry's mutex. A reference on the stack or in an
// unloaded module can leave an entry behind. Its object then disagrees with
// a new reference at the same address, which is how it is recognized.
auto& bindings = *new std::map<const textureReference*, Binding>;

const Binding* bound(const textureReference* tex) {
    auto it = bindings.find(tex);
    return it != bindings.end() && it->second.object && it->second.object == tex->textureObject
               ? &it->second
               : nullptr;
}
void unbind(textureReference* tex) {
    auto it = bindings.find(tex);
    if (it != bindings.end() && it->second.object) {
        destroyImage(uintptr_t(it->second.object), false);
        it->second.object = nullptr;
    }
    tex->textureObject = nullptr;
    std::lock_guard guard(imageMutex);
    references.erase(tex);
}
hipError_t bind(const textureReference* ref, const hipResourceDesc& resource,
                const hipChannelFormatDesc* format = nullptr) try {
    // The runtime interface takes references by pointer to const, but they
    // are ordinary host variables that binding is documented to update.
    auto* tex = const_cast<textureReference*>(ref);
    auto& slot = bindings[tex];
    hipTextureDesc t{};
    std::copy_n(tex->addressMode, 3, t.addressMode);
    t.filterMode = tex->filterMode;
    t.readMode = tex->readMode;
    t.sRGB = tex->sRGB;
    std::copy_n(slot.border, 4, t.borderColor);
    t.normalizedCoords = tex->normalized;
    t.maxAnisotropy = tex->maxAnisotropy;
    t.mipmapFilterMode = tex->mipmapFilterMode;
    t.mipmapLevelBias = tex->mipmapLevelBias;
    t.minMipmapLevelClamp = tex->minMipmapLevelClamp;
    t.maxMipmapLevelClamp = tex->maxMipmapLevelClamp;
    uintptr_t handle = 0;
    if (auto rc = createImage(handle, {false, resource, t, {}, nullptr, 0, {}}, false, format))
        return recordError(rc);
    unbind(tex);
    slot.resource = resource;
    slot.object = tex->textureObject = reinterpret_cast<hipTextureObject_t>(handle);
    std::lock_guard guard(imageMutex);
    references[tex] = tex->textureObject;
    return hipSuccess;
} catch (const std::bad_alloc&) {
    return recordError(hipErrorOutOfMemory);
}
bool validChannel(const hipChannelFormatDesc& d) {
    Array a{};
    return describe(a, d, {1, 0, 0}, 0);
}

// Driver setters change the state of a reference after it was bound.
template <class F> hipError_t setState(textureReference* tex, F change) {
    if (!tex)
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    change();
    if (auto* current = bound(tex)) {
        const auto resource = current->resource;
        const bool array = resource.resType == hipResourceTypeArray ||
                           resource.resType == hipResourceTypeMipmappedArray;
        const auto desc = tex->channelDesc;
        return bind(tex, resource, array ? &desc : nullptr);
    }
    return hipSuccess;
}
template <class T, class F> hipError_t getState(T* out, const textureReference* tex, F read) {
    if (!out || !tex)
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    return recordError(read());
}
template <class T, class F>
hipError_t boundResource(T* out, const textureReference* tex, F select) {
    return getState(out, tex, [&] {
        auto* b = bound(tex);
        return b && select(b->resource) ? hipSuccess : hipErrorInvalidValue;
    });
}
void setFormat(textureReference* tex, const hipChannelFormatDesc& d) {
    unsigned channels = 0;
    tex->channelDesc = d;
    formatOf(d, tex->format, channels);
    tex->numChannels = int(channels);
}
} // namespace

hipError_t hipBindTexture(size_t* offset, const textureReference* tex, const void* ptr,
                          const hipChannelFormatDesc* desc, size_t size) {
    if (!tex)
        return recordError(hipErrorInvalidSymbol);
    if (!ptr)
        return recordError(hipErrorNotFound);
    if (!desc)
        return recordError(hipErrorInvalidValue);
    if (!validChannel(*desc))
        return recordError(hipErrorInvalidChannelDescriptor);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    // The default size means the rest of the allocation.
    const size_t element = size_t(desc->x + desc->y + desc->z + desc->w) / 8;
    hipResourceDesc r{};
    r.resType = hipResourceTypeLinear;
    r.res.linear.devPtr = const_cast<void*>(ptr);
    r.res.linear.desc = *desc;
    r.res.linear.sizeInBytes = std::min(size, available(ptr)) / element * element;
    if (auto rc = bind(tex, r))
        return rc;
    // Launches copy from the exact address, so no alignment slack remains.
    if (offset)
        *offset = 0;
    return hipSuccess;
}
hipError_t hipBindTexture2D(size_t* offset, const textureReference* tex, const void* ptr,
                            const hipChannelFormatDesc* desc, size_t width, size_t height,
                            size_t pitch) {
    if (!tex)
        return recordError(hipErrorUnknown);
    if (!ptr)
        return recordError(hipErrorNotFound);
    if (!desc || !pitch)
        return recordError(hipErrorInvalidValue);
    if (!validChannel(*desc))
        return recordError(hipErrorInvalidChannelDescriptor);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    hipResourceDesc r{};
    r.resType = hipResourceTypePitch2D;
    r.res.pitch2D = {const_cast<void*>(ptr), *desc, width, height, pitch};
    if (auto rc = bind(tex, r))
        return rc;
    if (offset)
        *offset = 0;
    return hipSuccess;
}
hipError_t hipBindTextureToArray(const textureReference* tex, hipArray_const_t array,
                                 const hipChannelFormatDesc* desc) {
    if (!tex || !array || !desc || !validChannel(*desc))
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    hipResourceDesc r{};
    r.resType = hipResourceTypeArray;
    r.res.array.array = const_cast<hipArray_t>(array);
    return bind(tex, r, desc);
}
hipError_t hipBindTextureToMipmappedArray(const textureReference* tex,
                                          hipMipmappedArray_const_t mipmap,
                                          const hipChannelFormatDesc* desc) {
    if (!tex || !mipmap || !desc || !validChannel(*desc))
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    hipResourceDesc r{};
    r.resType = hipResourceTypeMipmappedArray;
    r.res.mipmap.mipmap = const_cast<hipMipmappedArray_t>(mipmap);
    return bind(tex, r, desc);
}
hipError_t hipUnbindTexture(const textureReference* tex) {
    if (!tex)
        return recordError(hipErrorInvalidValue);
    auto lock = lockArrays();
    if (!lock)
        return recordError(hipErrorNotPermitted);
    unbind(const_cast<textureReference*>(tex));
    return hipSuccess;
}
hipError_t hipGetTextureAlignmentOffset(size_t* offset, const textureReference* tex) {
    if (!offset)
        return recordError(hipErrorInvalidValue);
    if (!tex)
        return recordError(hipErrorInvalidTexture);
    return getState(offset, tex, [&] {
        if (!bound(tex))
            return hipErrorInvalidTexture;
        *offset = 0;
        return hipSuccess;
    });
}
hipError_t hipGetTextureReference(const textureReference** tex, const void* symbol) {
    if (!tex)
        return recordError(hipErrorInvalidValue);
    *tex = static_cast<const textureReference*>(symbol);
    return hipSuccess;
}

hipError_t hipModuleGetTexRef(textureReference** tex, hipModule_t module, const char* name) {
    if (!tex || !name || !*name)
        return recordError(hipErrorInvalidValue);
    return recordError(aurora::moduleTexture(tex, module, name));
}
hipError_t hipTexRefSetAddress(size_t* offset, textureReference* tex, hipDeviceptr_t ptr,
                               size_t bytes) {
    if (!tex)
        return recordError(hipErrorInvalidValue);
    if (!ptr)
        return hipUnbindTexture(tex);
    return hipBindTexture(offset, tex, reinterpret_cast<const void*>(ptr), &tex->channelDesc,
                          bytes);
}
hipError_t hipTexRefSetAddress2D(textureReference* tex, const HIP_ARRAY_DESCRIPTOR* desc,
                                 hipDeviceptr_t ptr, size_t pitch) {
    hipChannelFormatDesc channel{};
    if (!tex || !desc || !channelOf(channel, desc->Format, desc->NumChannels))
        return recordError(hipErrorInvalidValue);
    if (!ptr)
        return hipUnbindTexture(tex);
    setFormat(tex, channel);
    return hipBindTexture2D(nullptr, tex, reinterpret_cast<const void*>(ptr), &channel, desc->Width,
                            desc->Height, pitch);
}
hipError_t hipTexRefSetArray(textureReference* tex, hipArray_const_t array, unsigned) {
    if (!tex || !array)
        return recordError(hipErrorInvalidValue);
    hipChannelFormatDesc channel{};
    if (auto rc = hipGetChannelDesc(&channel, array))
        return rc;
    setFormat(tex, channel);
    return hipBindTextureToArray(tex, array, &channel);
}
hipError_t hipTexRefSetMipmappedArray(textureReference* tex, hipMipmappedArray* mipmap, unsigned) {
    if (!tex || !mipmap)
        return recordError(hipErrorInvalidValue);
    hipArray_t level{};
    hipChannelFormatDesc channel{};
    if (auto rc = hipGetMipmappedArrayLevel(&level, mipmap, 0))
        return rc;
    if (auto rc = hipGetChannelDesc(&channel, level))
        return rc;
    setFormat(tex, channel);
    return hipBindTextureToMipmappedArray(tex, mipmap, &channel);
}
hipError_t hipTexRefSetFormat(textureReference* tex, hipArray_Format format, int channels) {
    if (!tex)
        return recordError(hipErrorInvalidValue);
    // The format of memory applies when its address is set. An array keeps
    // the format it was created with.
    tex->format = format;
    tex->numChannels = channels;
    channelOf(tex->channelDesc, format, unsigned(channels));
    return hipSuccess;
}
hipError_t hipTexRefSetFlags(textureReference* tex, unsigned flags) {
    return setState(tex, [&] { applyFlags(flags, tex->readMode, tex->normalized, tex->sRGB); });
}
hipError_t hipTexRefSetFilterMode(textureReference* tex, hipTextureFilterMode mode) {
    return setState(tex, [&] { tex->filterMode = mode; });
}
hipError_t hipTexRefSetAddressMode(textureReference* tex, int dim, hipTextureAddressMode mode) {
    if (dim < 0 || dim > 2)
        return recordError(hipErrorInvalidValue);
    return setState(tex, [&] { tex->addressMode[dim] = mode; });
}
hipError_t hipTexRefSetBorderColor(textureReference* tex, float* color) {
    if (!color)
        return recordError(hipErrorInvalidValue);
    return setState(tex, [&] { std::copy_n(color, 4, bindings[tex].border); });
}
hipError_t hipTexRefSetMaxAnisotropy(textureReference* tex, unsigned value) {
    return setState(tex, [&] { tex->maxAnisotropy = value; });
}
hipError_t hipTexRefSetMipmapFilterMode(textureReference* tex, hipTextureFilterMode mode) {
    return setState(tex, [&] { tex->mipmapFilterMode = mode; });
}
hipError_t hipTexRefSetMipmapLevelBias(textureReference* tex, float bias) {
    return setState(tex, [&] { tex->mipmapLevelBias = bias; });
}
hipError_t hipTexRefSetMipmapLevelClamp(textureReference* tex, float low, float high) {
    return setState(tex, [&] {
        tex->minMipmapLevelClamp = low;
        tex->maxMipmapLevelClamp = high;
    });
}

hipError_t hipTexRefGetAddress(hipDeviceptr_t* ptr, const textureReference* tex) {
    return boundResource(ptr, tex, [&](const hipResourceDesc& r) {
        if (r.resType != hipResourceTypeLinear && r.resType != hipResourceTypePitch2D)
            return false;
        *ptr = reinterpret_cast<hipDeviceptr_t>(
            r.resType == hipResourceTypeLinear ? r.res.linear.devPtr : r.res.pitch2D.devPtr);
        return true;
    });
}
hipError_t hipTexRefGetArray(hipArray_t* array, const textureReference* tex) {
    return boundResource(array, tex, [&](const hipResourceDesc& r) {
        if (r.resType != hipResourceTypeArray)
            return false;
        *array = r.res.array.array;
        return true;
    });
}
hipError_t hipTexRefGetMipMappedArray(hipMipmappedArray_t* mipmap, const textureReference* tex) {
    return boundResource(mipmap, tex, [&](const hipResourceDesc& r) {
        if (r.resType != hipResourceTypeMipmappedArray)
            return false;
        *mipmap = r.res.mipmap.mipmap;
        return true;
    });
}
hipError_t hipTexRefGetFormat(hipArray_Format* format, int* channels, const textureReference* tex) {
    if (!format || !channels || !tex)
        return recordError(hipErrorInvalidValue);
    *format = tex->format;
    *channels = tex->numChannels;
    return hipSuccess;
}
hipError_t hipTexRefGetFlags(unsigned* flags, const textureReference* tex) {
    return getState(flags, tex, [&] {
        *flags = queryFlags(tex->readMode, tex->normalized, tex->sRGB);
        return hipSuccess;
    });
}
hipError_t hipTexRefGetFilterMode(hipTextureFilterMode* mode, const textureReference* tex) {
    return getState(mode, tex, [&] {
        *mode = tex->filterMode;
        return hipSuccess;
    });
}
hipError_t hipTexRefGetAddressMode(hipTextureAddressMode* mode, const textureReference* tex,
                                   int dim) {
    if (dim < 0 || dim > 2)
        return recordError(hipErrorInvalidValue);
    return getState(mode, tex, [&] {
        *mode = tex->addressMode[dim];
        return hipSuccess;
    });
}
hipError_t hipTexRefGetBorderColor(float* color, const textureReference* tex) {
    return getState(color, tex, [&] {
        auto it = bindings.find(tex);
        if (it == bindings.end())
            std::fill_n(color, 4, 0.f);
        else
            std::copy_n(it->second.border, 4, color);
        return hipSuccess;
    });
}
hipError_t hipTexRefGetMaxAnisotropy(int* value, const textureReference* tex) {
    return getState(value, tex, [&] {
        *value = int(tex->maxAnisotropy);
        return hipSuccess;
    });
}
// ROCm reports the mipmap state but still fails these three queries, and its
// conformance tests require exactly that.
hipError_t hipTexRefGetMipmapFilterMode(hipTextureFilterMode* mode, const textureReference* tex) {
    return getState(mode, tex, [&] {
        *mode = tex->mipmapFilterMode;
        return hipErrorInvalidValue;
    });
}
hipError_t hipTexRefGetMipmapLevelBias(float* bias, const textureReference* tex) {
    return getState(bias, tex, [&] {
        *bias = tex->mipmapLevelBias;
        return hipErrorInvalidValue;
    });
}
hipError_t hipTexRefGetMipmapLevelClamp(float* low, float* high, const textureReference* tex) {
    if (!high)
        return recordError(hipErrorInvalidValue);
    return getState(low, tex, [&] {
        *low = tex->minMipmapLevelClamp;
        *high = tex->maxMipmapLevelClamp;
        return hipErrorInvalidValue;
    });
}
