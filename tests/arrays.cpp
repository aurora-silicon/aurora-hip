#include <cstdio>
#include <cstring>
#include <hip/hip_image_functions.h>
#include <hip/hip_vmm_arrays.h>
#include <hip/surface_types.h>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int descriptors() {
    auto d = hipCreateChannelDesc<uchar4>();
    CHECK(d.x == 8 && d.y == 8 && d.z == 8 && d.w == 8 && d.f == hipChannelFormatKindUnsigned);
    d = hipCreateChannelDesc<short2>();
    CHECK(d.x == 16 && d.y == 16 && !d.z && !d.w && d.f == hipChannelFormatKindSigned);
    CHECK(hipCreateChannelDesc<char>().f == hipChannelFormatKindSigned);
    CHECK(hipCreateChannelDesc<unsigned>().f == hipChannelFormatKindUnsigned);
    CHECK(hipCreateChannelDesc<float4>().w == 32);
    CHECK(hipCreateChannelDescHalf2().y == 16);
    CHECK(hipCreateChannelDesc<double4>().f == hipChannelFormatKindNone);
    hipArray_t a{};
    for (auto invalid : {hipCreateChannelDesc(0, 0, 0, 0, hipChannelFormatKindSigned),
                         hipCreateChannelDesc(8, 0, 0, 0, hipChannelFormatKindFloat),
                         hipCreateChannelDesc(8, 16, 0, 0, hipChannelFormatKindUnsigned),
                         hipCreateChannelDesc(32, 32, 32, 0, hipChannelFormatKindSigned),
                         hipCreateChannelDesc(16, 0, 16, 16, hipChannelFormatKindSigned),
                         hipCreateChannelDesc(32, 0, 0, 0, hipChannelFormatKindNone)})
        CHECK(hipMallocArray(&a, &invalid, 8) == hipErrorInvalidValue);
    CHECK(hipMallocArray(nullptr, &d, 8) == hipErrorInvalidValue);
    CHECK(hipMallocArray(&a, nullptr, 8) == hipErrorInvalidValue);
    CHECK(hipMallocArray(&a, &d, 0) == hipErrorInvalidValue);
    CHECK(hipMallocArray(&a, &d, SIZE_MAX) == hipErrorInvalidValue);
    hipDeviceProp_t props{};
    CHECK(!hipGetDeviceProperties(&props, 0));
    if (props.maxTexture2D[0])
        CHECK(hipMallocArray(&a, &d, size_t(props.maxTexture2D[0]) + 1, 2) == hipErrorInvalidValue);
    CHECK(hipMallocArray(&a, &d, 4, 0, hipArrayLayered) == hipErrorInvalidValue);
    CHECK(hipMalloc3DArray(&a, &d, {8, 0, 2}, 0) == hipErrorInvalidValue);
    CHECK(hipMalloc3DArray(&a, &d, {8, 4, 6}, hipArrayCubemap) == hipErrorInvalidValue);
    CHECK(hipMalloc3DArray(&a, &d, {8, 8, 5}, hipArrayCubemap) == hipErrorInvalidValue);
    CHECK(hipMalloc3DArray(&a, &d, {8, 8, 8}, 0xdeadbeef) == hipErrorInvalidValue);
    CHECK(hipFreeArray(nullptr) == hipErrorInvalidValue);
    HIP_ARRAY_DESCRIPTOR desc{9, 0, HIP_AD_FORMAT_HALF, 2}, queried{};
    CHECK(!hipArrayCreate(&a, &desc));
    CHECK(!hipGetChannelDesc(&d, a) && d.x == 16 && d.y == 16 && d.f == hipChannelFormatKindFloat);
    CHECK(!hipArrayGetDescriptor(&queried, a));
    CHECK(queried.Width == 9 && !queried.Height && queried.NumChannels == 2 &&
          queried.Format == desc.Format);
    CHECK(hipArrayGetDescriptor(nullptr, a) == hipErrorInvalidValue);
    hipStream_t stream{};
    CHECK(!hipStreamCreate(&stream));
    unsigned x = 0xabcdef01, y = 0;
    CHECK(!hipMemcpyToArrayAsync(a, 32, 0, &x, 4, hipMemcpyHostToDevice, stream));
    CHECK(!hipMemcpyFromArrayAsync(&y, a, 32, 0, 4, hipMemcpyDeviceToHost, stream));
    CHECK(!hipStreamSynchronize(stream) && x == y);
    CHECK(!hipStreamDestroy(stream));
    CHECK(hipMemcpyToArray(a, 33, 0, &x, 4, hipMemcpyHostToDevice) == hipErrorInvalidValue);
    CHECK(!hipArrayDestroy(a));
    CHECK(hipFreeArray(a) == hipErrorContextIsDestroyed);
    CHECK(hipArrayGetDescriptor(&queried, a) == hipErrorInvalidHandle);
    desc.NumChannels = 3;
    CHECK(hipArrayCreate(&a, &desc) == hipErrorInvalidValue);
    return 0;
}

static int rectangles(hipStream_t stream) {
    auto desc = hipCreateChannelDesc<int>();
    hipArray_t a{}, b{};
    CHECK(!hipMallocArray(&a, &desc, 7, 5));
    CHECK(!hipMallocArray(&b, &desc, 7, 5, hipArraySurfaceLoadStore));
    std::vector<int> src(35), out(35, -1), zeros(35);
    for (int i = 0; i < 35; ++i)
        src[i] = i + 1;
    CHECK(!hipMemcpyToArray(b, 0, 0, zeros.data(), 140, hipMemcpyHostToDevice));
    CHECK(!hipMemcpy2DToArray(a, 8, 1, src.data() + 1, 28, 12, 3, hipMemcpyHostToDevice));
    CHECK(!hipMemcpy2DArrayToArray(b, 4, 2, a, 8, 1, 12, 3, hipMemcpyDeviceToDevice));
    CHECK(!hipMemcpyFromArray(out.data(), b, 0, 0, 140, hipMemcpyDeviceToHost));
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 7; ++x)
            CHECK(out[y * 7 + x] == ((y >= 2 && x >= 1 && x < 4) ? src[(y - 2) * 7 + x] : 0));

    int* dev{};
    size_t pitch{};
    CHECK(!hipMallocPitch(&dev, &pitch, 28, 5));
    CHECK(!hipMemset2DAsync(dev, pitch, 0x03, 28, 5, stream));
    CHECK(!hipMemcpy2DToArrayAsync(a, 4, 0, dev, pitch, 16, 4, hipMemcpyDeviceToDevice, stream));
    CHECK(!hipMemset2DAsync(dev, pitch, 0, 28, 5, stream));
    CHECK(!hipMemcpy2DFromArrayAsync(dev + 2, pitch, a, 4, 0, 16, 4, hipMemcpyDeviceToDevice,
                                     stream));
    CHECK(!hipMemcpy2DAsync(out.data(), 28, dev, pitch, 28, 5, hipMemcpyDeviceToHost, stream));
    CHECK(!hipStreamSynchronize(stream));
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 7; ++x)
            CHECK(out[y * 7 + x] == (y < 4 && x >= 2 && x < 6 ? 0x03030303 : 0));
    CHECK(!hipFree(dev));
    CHECK(!hipMemcpy2DFromArray(out.data(), 28, b, 4, 2, 12, 3, hipMemcpyDefault));
    CHECK(out[0] == src[1] && out[16] == src[17]);
    CHECK(!hipMemcpy2DToArray(a, 0, 0, src.data(), 28, 0, 3, hipMemcpyHostToDevice));
    CHECK(hipMemcpy2DToArray(nullptr, 0, 0, src.data(), 28, 12, 3, hipMemcpyHostToDevice) ==
          hipErrorInvalidHandle);
    CHECK(hipMemcpy2DToArray(a, 0, 0, nullptr, 28, 12, 3, hipMemcpyHostToDevice) ==
          hipErrorInvalidValue);
    CHECK(hipMemcpy2DFromArray(out.data(), 8, a, 0, 0, 12, 3, hipMemcpyDeviceToHost) ==
          hipErrorInvalidPitchValue);
    CHECK(hipMemcpy2DFromArray(out.data(), 28, a, SIZE_MAX, 0, 12, 3, hipMemcpyDeviceToHost) ==
          hipErrorInvalidValue);
    CHECK(hipMemcpy2DToArray(a, 20, 0, src.data(), 28, 12, 3, hipMemcpyHostToDevice) ==
          hipErrorInvalidValue);
    CHECK(hipMemcpy2DArrayToArray(a, 0, 3, b, 0, 0, 4, 3, hipMemcpyDefault) ==
          hipErrorInvalidValue);
    CHECK(hipMemcpy2DArrayToArray(a, 0, 0, b, 0, 0, 4, 3, hipMemcpyHostToDevice) ==
          hipErrorInvalidMemcpyDirection);
    CHECK(!hipFreeArray(a));
    CHECK(!hipFreeArray(b));
    return 0;
}

static int volumes(hipStream_t stream) {
    HIP_ARRAY3D_DESCRIPTOR d{8, 6, 4, HIP_AD_FORMAT_SIGNED_INT32, 1, hipArraySurfaceLoadStore},
        info{};
    hipArray_t a{}, b{};
    CHECK(!hipArray3DCreate(&a, &d));
    CHECK(!hipArray3DGetDescriptor(&info, a));
    CHECK(info.Width == 8 && info.Height == 6 && info.Depth == 4 && info.Flags == d.Flags &&
          info.Format == d.Format && info.NumChannels == 1);
    auto desc = hipCreateChannelDesc<int>();
    CHECK(!hipMalloc3DArray(&b, &desc, {8, 6, 4}, 0));
    constexpr size_t row = 11, rows = 7, plane = row * rows;
    std::vector<int> src(plane * 4), dst(plane * 4, -1);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = int(i + 1);
    hipMemcpy3DParms p{};
    p.srcPtr = make_hipPitchedPtr(src.data(), 4 * row, 4 * row, rows);
    p.srcPos = {12, 2, 1};
    p.dstArray = a;
    p.dstPos = {2, 1, 2};
    p.extent = {4, 3, 2};
    p.kind = hipMemcpyHostToDevice;
    auto resolved = p;
    CHECK(!aurora::resolveArrayCopy(resolved));
    CHECK(!resolved.dstArray && resolved.dstPtr.pitch == 32 && resolved.dstPos.x == 8 &&
          resolved.srcPos.x == 12 && resolved.extent.width == 16);
    CHECK(!hipMemcpy3D(&p));
    p.dstPos.z = 3;
    CHECK(hipMemcpy3D(&p) == hipErrorInvalidValue);
    p.dstPos = {SIZE_MAX, 0, 0};
    CHECK(hipMemcpy3D(&p) == hipErrorInvalidValue);
    p.dstPos = {2, 1, 2};
    p.dstPtr = p.srcPtr;
    CHECK(hipMemcpy3D(&p) == hipErrorInvalidValue);
    p.dstPtr = {};
    p.srcPtr = {};
    p.srcArray = a;
    p.srcPos = {2, 1, 2};
    p.dstArray = b;
    p.dstPos = {1, 2, 1};
    p.kind = hipMemcpyDeviceToDevice;
    CHECK(!hipMemcpy3DAsync(&p, stream));
    hipPitchedPtr dev{};
    CHECK(!hipMalloc3D(&dev, {row * 4, rows, 4}));
    p.srcArray = b;
    p.srcPos = p.dstPos;
    p.dstArray = nullptr;
    p.dstPos = {4, 1, 0};
    p.dstPtr = dev;
    CHECK(!hipMemcpy3DAsync(&p, stream));
    p.srcPtr = dev;
    p.srcArray = nullptr;
    p.srcPos = p.dstPos;
    p.dstPtr = make_hipPitchedPtr(dst.data(), row * 4, row * 4, rows);
    p.dstPos = {8, 3, 1};
    p.extent.width *= 4;
    p.kind = hipMemcpyDeviceToHost;
    CHECK(!hipMemcpy3DAsync(&p, stream));
    CHECK(!hipStreamSynchronize(stream));
    for (size_t z = 0; z < 4; ++z)
        for (size_t y = 0; y < rows; ++y)
            for (size_t x = 0; x < row; ++x) {
                bool inside = z >= 1 && z < 3 && y >= 3 && y < 6 && x >= 2 && x < 6;
                auto i = z * plane + y * row + x;
                CHECK(dst[i] == (inside ? src[i - row + 1] : -1));
            }
    CHECK(!hipFree(dev.ptr));
    CHECK(!hipFreeArray(a));
    CHECK(!hipFreeArray(b));
    return 0;
}

static int driverCopies(hipStream_t stream) {
    auto desc = hipCreateChannelDesc<int>();
    hipArray_t a{}, b{};
    CHECK(!hipMallocArray(&a, &desc, 8, 2));
    CHECK(!hipMallocArray(&b, &desc, 8, 2));
    int input[] = {11, 22, 33, 44}, output[4]{};
    void* device{};
    CHECK(!hipMalloc(&device, sizeof(input)));
    CHECK(!hipMemcpyHtoA(a, 4, input, sizeof(input)));
    CHECK(!hipMemcpyAtoD(device, a, 4, sizeof(input)));
    CHECK(!hipMemcpyDtoA(b, 8, device, sizeof(input)));
    CHECK(!hipMemcpyAtoA(a, 12, b, 8, sizeof(input)));
    CHECK(!hipMemcpyAtoHAsync(output, a, 12, sizeof(input), stream));
    CHECK(!hipStreamSynchronize(stream));
    CHECK(!std::memcmp(input, output, sizeof(input)));
    CHECK(hipMemcpyHtoA(a, 20, input, sizeof(input)) == hipErrorInvalidValue);
    CHECK(hipMemcpyDtoA(nullptr, 0, device, 4) == hipErrorInvalidValue);
    CHECK(hipMemcpyAtoH(output, a, SIZE_MAX, 1) == hipErrorInvalidValue);
    CHECK(!hipMemcpyHtoAAsync(a, 0, input, sizeof(input), stream));
    CHECK(!hipMemcpy2DArrayToArrayAsync(b, 4, 1, a, 0, 0, sizeof(input), 1, hipMemcpyDeviceToDevice,
                                        stream));
    CHECK(!hipStreamSynchronize(stream));
    hip_Memcpy2D copy{};
    copy.srcMemoryType = hipMemoryTypeArray;
    copy.srcArray = b;
    copy.srcXInBytes = 8;
    copy.srcY = 1;
    copy.dstMemoryType = hipMemoryTypeHost;
    copy.dstHost = output;
    copy.dstPitch = sizeof(output);
    copy.WidthInBytes = 8;
    copy.Height = 1;
    CHECK(!hipMemcpyParam2D(&copy));
    CHECK(output[0] == 22 && output[1] == 33);
    copy.srcXInBytes = 7;
    CHECK(hipMemcpyParam2D(&copy) == hipErrorInvalidValue);
    hipMemcpy3DPeerParms peer{};
    peer.srcArray = b;
    peer.srcPos = {1, 1, 0};
    peer.dstArray = a;
    peer.extent = {4, 1, 1};
    CHECK(!hipMemcpy3DPeerAsync(&peer, stream));
    CHECK(!hipStreamSynchronize(stream));
    CHECK(!hipMemcpyAtoH(output, a, 0, sizeof(output)));
    CHECK(!std::memcmp(input, output, sizeof(input)));
    peer.dstDevice = 1;
    CHECK(hipMemcpy3DPeer(&peer) == hipErrorInvalidDevice);
    CHECK(!hipFree(device));
    CHECK(!hipFreeArray(a));
    CHECK(!hipFreeArray(b));
    return 0;
}

static int mipmaps() {
    auto desc = hipCreateChannelDesc<float>();
    hipMipmappedArray_t mip{};
    hipArray_t level{};
    HIP_ARRAY3D_DESCRIPTOR driver{8, 4, 0, HIP_AD_FORMAT_FLOAT, 2, 0};
    CHECK(!hipMipmappedArrayCreate(&mip, &driver, 2));
    hipArrayMemoryRequirements requirements{};
    CHECK(!hipMipmappedArrayGetMemoryRequirements(&requirements, mip, 0));
    CHECK(requirements.size == (8 * 4 + 4 * 2) * 8 && requirements.alignment == 8);
    CHECK(!hipMipmappedArrayGetLevel(&level, mip, 1));
    HIP_ARRAY3D_DESCRIPTOR queried{};
    CHECK(!hipArray3DGetDescriptor(&queried, level));
    CHECK(queried.Width == 4 && queried.Height == 2 && queried.NumChannels == 2);
    CHECK(!hipMipmappedArrayDestroy(mip));
    CHECK(hipMipmappedArrayDestroy(mip) == hipErrorContextIsDestroyed);
    CHECK(hipMallocMipmappedArray(&mip, &desc, {8, 0, 0}, 1, hipArrayTextureGather) ==
          hipErrorInvalidValue);
    CHECK(hipMallocMipmappedArray(&mip, &desc, {9, 4, 3}, 0) == hipErrorInvalidValue);
    CHECK(hipMallocMipmappedArray(&mip, &desc, {9, 4, 3}, 5) == hipErrorInvalidValue);
    CHECK(!hipMallocMipmappedArray(&mip, &desc, {9, 4, 3}, 4, hipArrayLayered));
    CHECK(hipGetMipmappedArrayLevel(&level, mip, 4) == hipErrorInvalidValue);
    CHECK(hipGetMipmappedArrayLevel(&level, nullptr, 0) == hipErrorInvalidHandle);
    for (unsigned i = 0; i < 4; ++i) {
        CHECK(!hipGetMipmappedArrayLevel(&level, mip, i));
        hipExtent e{};
        unsigned flags{};
        CHECK(!hipArrayGetInfo(nullptr, &e, &flags, level));
        CHECK(e.width == (9u >> i) && e.height == (i < 2 ? (4u >> i) : 1u) && e.depth == 3 &&
              flags == hipArrayLayered);
        CHECK(!hipMemcpyToArray(level, 0, 0, &i, 4, hipMemcpyHostToDevice));
    }
    for (unsigned i = 0; i < 4; ++i) {
        unsigned value = 42;
        CHECK(!hipGetMipmappedArrayLevel(&level, mip, i));
        CHECK(!hipMemcpyFromArray(&value, level, 0, 0, 4, hipMemcpyDeviceToHost));
        CHECK(value == i);
    }
    CHECK(hipFreeArray(level) == hipErrorInvalidValue);
    CHECK(!hipFreeMipmappedArray(mip));
    CHECK(hipArrayGetInfo(&desc, nullptr, nullptr, level) == hipErrorInvalidHandle);
    CHECK(hipFreeMipmappedArray(nullptr) == hipErrorInvalidValue);
    CHECK(!hipMallocMipmappedArray(&mip, &desc, {8, 8, 6}, 4, hipArrayCubemap));
    CHECK(!hipGetMipmappedArrayLevel(&level, mip, 3));
    hipExtent e{};
    CHECK(!hipArrayGetInfo(nullptr, &e, nullptr, level));
    CHECK(e.width == 1 && e.height == 1 && e.depth == 6);
    CHECK(!hipFreeMipmappedArray(mip));
    return 0;
}

// Read a descriptor as a kernel does, from the handle and its own texels.
static unsigned word(const void* handle, unsigned at) {
    unsigned value = 0;
    const auto* src = static_cast<const unsigned*>(handle) + at;
    if (hipMemcpy(&value, src, sizeof(value), hipMemcpyDeviceToHost) != hipSuccess)
        return UINT32_MAX;
    return value;
}

static int textureObjects() {
    namespace image = aurora::image;
    auto desc = hipCreateChannelDesc<uchar4>();
    hipArray_t array{};
    CHECK(!hipMallocArray(&array, &desc, 8, 4));
    std::vector<unsigned> texels(32);
    for (unsigned i = 0; i < 32; ++i)
        texels[i] = i * 0x01020304u;
    CHECK(!hipMemcpy2DToArray(array, 0, 0, texels.data(), 32, 32, 4, hipMemcpyHostToDevice));
    hipResourceDesc res{};
    res.resType = hipResourceTypeArray;
    res.res.array.array = array;
    hipTextureDesc tex{};
    tex.readMode = hipReadModeNormalizedFloat;
    tex.filterMode = hipFilterModeLinear;
    tex.normalizedCoords = tex.sRGB = 1;
    tex.borderColor[3] = 1;
    hipTextureObject_t object{};
    CHECK(!hipCreateTextureObject(&object, &res, &tex, nullptr));
    CHECK(uintptr_t(object) % image::slotBytes == 0);
    CHECK(word(object, image::Width) == 8 && word(object, image::Height) == 4 &&
          word(object, image::Depth) == 1 && word(object, image::Element) == 4 &&
          word(object, image::Levels) == 1 && word(object, image::Decode) == image::UnsignedNorm);
    CHECK(word(object, image::Flags) == (image::Normalized | image::Linear | image::Srgb));
    CHECK(word(object, image::Border + 3) == 0x3f800000u);
    CHECK(!hipDeviceSynchronize());
    std::vector<unsigned> readback(32);
    CHECK(!hipMemcpy(readback.data(),
                     reinterpret_cast<const char*>(object) + word(object, image::Texels), 128,
                     hipMemcpyDeviceToHost));
    CHECK(!std::memcmp(readback.data(), texels.data(), 128));
    hipResourceDesc gotRes{};
    hipTextureDesc gotTex{};
    CHECK(!hipGetTextureObjectResourceDesc(&gotRes, object) && gotRes.res.array.array == array);
    CHECK(!hipGetTextureObjectTextureDesc(&gotTex, object) && gotTex.sRGB == 1);
    CHECK(hipGetTextureObjectTextureDesc(nullptr, object) == hipErrorInvalidValue);
    CHECK(hipGetTextureObjectResourceDesc(&gotRes, nullptr) == hipErrorInvalidValue);
    // The two kinds of objects do not share handles.
    CHECK(hipDestroySurfaceObject(reinterpret_cast<hipSurfaceObject_t>(object)) ==
          hipErrorInvalidValue);

    // A view narrows the image and must match the size of its texels.
    hipResourceViewDesc view{};
    view.format = hipResViewFormatFloat1;
    view.width = 6;
    hipTextureObject_t viewed{};
    CHECK(!hipCreateTextureObject(&viewed, &res, &tex, &view));
    CHECK(viewed != object && word(viewed, image::Width) == 6 &&
          word(viewed, image::RowPitch) == 32 && word(viewed, image::Decode) == image::Float);
    CHECK(!hipDestroyTextureObject(viewed));
    CHECK(hipGetTextureObjectResourceViewDesc(&view, viewed) == hipErrorInvalidValue);
    view.format = hipResViewFormatFloat4;
    CHECK(hipCreateTextureObject(&viewed, &res, &tex, &view) == hipErrorInvalidValue);

    // Every slot can be reused, and running out of them is an error.
    std::vector<hipTextureObject_t> many;
    for (hipTextureObject_t next{}; !hipCreateTextureObject(&next, &res, &tex, nullptr);)
        many.push_back(next);
    CHECK(many.size() == 31 && hipGetLastError() == hipErrorOutOfMemory);
    for (auto next : many)
        CHECK(!hipDestroyTextureObject(next));
    for (int i = 0; i < 100; ++i) {
        CHECK(!hipCreateTextureObject(&viewed, &res, &tex, nullptr));
        CHECK(viewed != object && !hipDestroyTextureObject(viewed));
    }
    // Objects keep the storage of a freed array until they are destroyed.
    CHECK(!hipFreeArray(array));
    CHECK(hipCreateTextureObject(&viewed, &res, &tex, nullptr) == hipErrorInvalidHandle);
    CHECK(word(object, image::Width) == 8);
    CHECK(!hipDestroyTextureObject(object) && !hipDestroyTextureObject(nullptr));
    CHECK(hipDestroyTextureObject(object) == hipErrorInvalidValue);
    return 0;
}

static int memoryTextures() {
    namespace image = aurora::image;
    float* data{};
    CHECK(!hipMalloc(&data, 1024));
    hipResourceDesc res{};
    hipTextureDesc tex{};
    hipTextureObject_t object{};
    aurora::TextureCopy copy{};
    res.resType = hipResourceTypeLinear;
    res.res.linear = {data, hipCreateChannelDesc<float>(), 1000};
    CHECK(!hipCreateTextureObject(&object, &res, &tex, nullptr));
    CHECK(word(object, image::Width) == 250);
    CHECK(aurora::textureCopy(object, copy) && copy.source == data && copy.width == 1000 &&
          copy.height == 1);
    CHECK(copy.texels == reinterpret_cast<char*>(object) + word(object, image::Texels));
    CHECK(!aurora::textureCopy(data, copy));
    CHECK(!hipDestroyTextureObject(object) && !aurora::textureCopy(object, copy));
    hipResourceViewDesc view{};
    CHECK(hipCreateTextureObject(&object, &res, &tex, &view) == hipErrorInvalidValue);
    for (size_t bytes : {size_t(1028), size_t(6), SIZE_MAX}) {
        res.res.linear.sizeInBytes = bytes;
        CHECK(hipCreateTextureObject(&object, &res, &tex, nullptr) == hipErrorInvalidValue);
    }
    res.res.linear.sizeInBytes = 0;
    CHECK(!hipCreateTextureObject(&object, &res, &tex, nullptr));
    CHECK(!aurora::textureCopy(object, copy) && !hipDestroyTextureObject(object));
    res.res.linear.devPtr = nullptr;
    CHECK(hipCreateTextureObject(&object, &res, &tex, nullptr) == hipErrorInvalidValue);

    res = {};
    res.resType = hipResourceTypePitch2D;
    res.res.pitch2D = {data, hipCreateChannelDesc<float>(), 10, 8, 128};
    CHECK(!hipCreateTextureObject(&object, &res, &tex, nullptr));
    CHECK(aurora::textureCopy(object, copy) && copy.sourcePitch == 128 && copy.pitch == 40 &&
          copy.width == 40 && copy.height == 8);
    CHECK(!hipDestroyTextureObject(object));
    for (size_t pitch : {size_t(1), size_t(36), size_t(129), SIZE_MAX}) {
        res.res.pitch2D.pitchInBytes = pitch;
        CHECK(hipCreateTextureObject(&object, &res, &tex, nullptr) == hipErrorInvalidValue);
    }

    // The driver interface reports its own errors and converts back.
    HIP_RESOURCE_DESC driver{}, queried{};
    HIP_TEXTURE_DESC state{}, queriedState{};
    state.flags = HIP_TRSF_READ_AS_INTEGER | HIP_TRSF_NORMALIZED_COORDINATES;
    driver.resType = HIP_RESOURCE_TYPE_LINEAR;
    driver.res.linear.format = HIP_AD_FORMAT_HALF;
    driver.res.linear.numChannels = 2;
    driver.res.linear.sizeInBytes = 512;
    CHECK(hipTexObjectCreate(&object, &driver, &state, nullptr) ==
          hipErrorInvalidChannelDescriptor);
    driver.res.linear.devPtr = reinterpret_cast<hipDeviceptr_t>(data);
    CHECK(!hipTexObjectCreate(&object, &driver, &state, nullptr));
    CHECK(!hipTexObjectGetResourceDesc(&queried, object));
    CHECK(queried.res.linear.format == HIP_AD_FORMAT_HALF && queried.res.linear.numChannels == 2 &&
          queried.res.linear.sizeInBytes == 512);
    CHECK(!hipTexObjectGetTextureDesc(&queriedState, object) && queriedState.flags == state.flags);
    CHECK(hipTexObjectGetResourceDesc(nullptr, object) == hipErrorInvalidValue);
    CHECK(!hipTexObjectDestroy(object));
    CHECK(!hipFree(data));
    return 0;
}

static int surfaces() {
    namespace image = aurora::image;
    auto desc = hipCreateChannelDesc<short2>();
    hipMipmappedArray_t mip{};
    hipArray_t level{};
    CHECK(!hipMallocMipmappedArray(&mip, &desc, {8, 8, 0}, 3, hipArraySurfaceLoadStore));
    CHECK(!hipGetMipmappedArrayLevel(&level, mip, 1));
    hipResourceDesc res{}, queried{};
    res.resType = hipResourceTypeArray;
    res.res.array.array = level;
    hipSurfaceObject_t surface{};
    CHECK(!hipCreateSurfaceObject(&surface, &res));
    CHECK(word(surface, image::Width) == 4 && word(surface, image::Decode) == image::Signed);
    CHECK(!hipGetSurfaceObjectResourceDesc(&queried, surface) && queried.res.array.array == level);
    CHECK(!hipDestroySurfaceObject(surface) && !hipDestroySurfaceObject(nullptr));
    CHECK(hipDestroySurfaceObject(surface) == hipErrorInvalidValue);
    res.resType = hipResourceTypeLinear;
    CHECK(hipCreateSurfaceObject(&surface, &res) == hipErrorInvalidValue);

    // Mipmapped textures address each level and need normalized coordinates.
    res = {};
    res.resType = hipResourceTypeMipmappedArray;
    res.res.mipmap.mipmap = mip;
    hipTextureDesc tex{};
    hipTextureObject_t object{};
    CHECK(hipCreateTextureObject(&object, &res, &tex, nullptr) == hipErrorInvalidValue);
    tex.normalizedCoords = 1;
    CHECK(!hipCreateTextureObject(&object, &res, &tex, nullptr));
    CHECK(word(object, image::Levels) == 3);
    CHECK(word(object, image::LevelOffset + 1) - word(object, image::LevelOffset) == 256 &&
          word(object, image::LevelOffset + 2) - word(object, image::LevelOffset + 1) == 64);
    CHECK(!hipFreeMipmappedArray(mip) && !hipDestroyTextureObject(object));
    return 0;
}

static int textureReferences() {
    texture<float, 2> tex;
    const textureReference* ref{};
    CHECK(!hipGetTextureReference(&ref, &tex) && ref == &tex);
    CHECK(tex.channelDesc.x == 32 && tex.readMode == hipReadModeElementType);
    size_t offset = 1;
    hipDeviceptr_t address{};
    CHECK(hipGetTextureAlignmentOffset(&offset, &tex) == hipErrorInvalidTexture);
    CHECK(hipTexRefGetAddress(&address, &tex) == hipErrorInvalidValue);
    float* data{};
    CHECK(!hipMalloc(&data, 256));
    CHECK(hipBindTexture(&offset, nullptr, data, &tex.channelDesc, 256) == hipErrorInvalidSymbol);
    CHECK(hipBindTexture(&offset, tex, nullptr, 256) == hipErrorNotFound);
    CHECK(hipBindTexture(&offset, tex, data, hipCreateChannelDesc<double>(), 256) ==
          hipErrorInvalidChannelDescriptor);
    CHECK(!tex.textureObject && !aurora::boundTexture(&tex));
    CHECK(!hipBindTexture(&offset, tex, data) && !offset); // The default size is the rest.
    CHECK(tex.textureObject && aurora::boundTexture(&tex) == tex.textureObject);
    CHECK(word(tex.textureObject, aurora::image::Width) == 64);
    CHECK(!hipTexRefGetAddress(&address, &tex) &&
          address == reinterpret_cast<hipDeviceptr_t>(data));

    // Setters apply to an existing binding.
    CHECK(!hipTexRefSetFilterMode(&tex, hipFilterModeLinear));
    CHECK(word(tex.textureObject, aurora::image::Flags) == aurora::image::Linear);
    float border[4] = {1, 2, 3, 4}, color[4]{};
    CHECK(!hipTexRefSetBorderColor(&tex, border) && !hipTexRefGetBorderColor(color, &tex));
    CHECK(!std::memcmp(border, color, sizeof(border)));
    CHECK(word(tex.textureObject, aurora::image::Border + 1) == 0x40000000u);
    unsigned flags{};
    CHECK(!hipTexRefSetFlags(&tex, HIP_TRSF_NORMALIZED_COORDINATES));
    CHECK(!hipTexRefGetFlags(&flags, &tex) && flags == HIP_TRSF_NORMALIZED_COORDINATES);
    CHECK(hipTexRefSetAddressMode(&tex, 3, hipAddressModeWrap) == hipErrorInvalidValue);

    hipArray_t array{}, bound{};
    HIP_ARRAY_DESCRIPTOR desc{8, 4, HIP_AD_FORMAT_UNSIGNED_INT16, 2};
    CHECK(!hipArrayCreate(&array, &desc));
    CHECK(hipTexRefGetArray(&bound, &tex) == hipErrorInvalidValue);
    CHECK(!hipTexRefSetArray(&tex, array, HIP_TRSA_OVERRIDE_FORMAT));
    CHECK(!hipTexRefGetArray(&bound, &tex) && bound == array);
    hipArray_Format format{};
    int channels{};
    CHECK(!hipTexRefGetFormat(&format, &channels, &tex));
    CHECK(format == HIP_AD_FORMAT_UNSIGNED_INT16 && channels == 2);
    CHECK(!hipFreeArray(array) && !hipUnbindTexture(tex));
    CHECK(!tex.textureObject && !aurora::boundTexture(&tex));
    CHECK(hipUnbindTexture(nullptr) == hipErrorInvalidValue);
    CHECK(!hipFree(data) && !aurora::hasImages());
    textureReference* found{};
    CHECK(hipModuleGetTexRef(&found, nullptr, "") == hipErrorInvalidValue);
    CHECK(hipModuleGetTexRef(&found, nullptr, "tex") == hipErrorInvalidResourceHandle);
    size_t width{};
    CHECK(!hipDeviceGetTexture1DLinearMaxWidth(&width, &tex.channelDesc, 0) && width);
    CHECK(hipDeviceGetTexture1DLinearMaxWidth(nullptr, &tex.channelDesc, 0) ==
          hipErrorInvalidValue);
    return 0;
}


int main() {
    hipDeviceProp_t device{};
    CHECK(!hipGetDeviceProperties(&device, 0));
    std::printf("Arrays on %s\n", device.name);
    hipStream_t stream{};
    CHECK(!hipStreamCreate(&stream));
    CHECK(!descriptors());
    CHECK(!rectangles(stream));
    CHECK(!volumes(stream));
    CHECK(!driverCopies(stream));
    CHECK(!mipmaps());
    CHECK(!textureObjects());
    CHECK(!memoryTextures());
    CHECK(!surfaces());
    CHECK(!textureReferences());
    CHECK(!hipStreamDestroy(stream));
    return 0;
}
