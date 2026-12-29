// SPDX-License-Identifier: MIT
// FP8 storage, native cooperative matrices and bounded fallback paths.
#define AURORA_FP8_INTERNAL
#include "fp8_shaders.hpp"
#include "internal.hpp"
#include <algorithm>
#include <aurora/fp8.h>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <vector>
#include <vulkan/vulkan.h>

using namespace aurora::fp8;
namespace {
using I = int64_t;
using D = hipDataType;
using S = hipStream_t;
using E = hipError_t;
thread_local uint64_t submissions = 0;
constexpr E kInvalid = hipErrorInvalidValue;
constexpr size_t kCap = size_t(32) << 20;

// Aurora exposes the active UUID, but keeps its Vulkan handles private. Open
// a temporary instance on the same loader and match by UUID, never ordinal.
struct Probe {
    void* loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    VkInstance instance{};
    PFN_vkDestroyInstance destroy{};
    ~Probe() {
        if (instance && destroy)
            destroy(instance, nullptr);
        if (loader)
            dlclose(loader);
    }
};

// Older SDKs only have the NV aliases for these EXT component types.
constexpr int kE4M3 = 1000491002;
constexpr int kE5M2 = 1000491003;

const char* typeName(VkComponentTypeKHR t) {
    constexpr const char* names[] = {"F16", "F32", "F64", "I8",  "I16", "I32",
                                     "I64", "U8",  "U16", "U32", "U64"};
    if (unsigned(t) < sizeof(names) / sizeof(*names))
        return names[t];
    switch (int(t)) {
    case VK_COMPONENT_TYPE_BFLOAT16_KHR:
        return "BF16";
    case kE4M3:
        return "E4M3";
    case kE5M2:
        return "E5M2";
    default:
        return "unknown";
    }
}

E inventory(AuroraFp8Caps& caps, bool printModes) {
    int device;
    hipUUID uuid{};
    if (auto e = hipGetDevice(&device))
        return e;
    if (auto e = hipDeviceGetUuid(&uuid, device))
        return e;
    Probe probe;
    if (!probe.loader)
        return hipErrorInitializationError;
    auto get =
        reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(probe.loader, "vkGetInstanceProcAddr"));
    if (!get)
        return hipErrorInitializationError;
    auto create = reinterpret_cast<PFN_vkCreateInstance>(get(nullptr, "vkCreateInstance"));
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "Aurora HIP";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    if (!create || create(&ci, nullptr, &probe.instance) != VK_SUCCESS)
        return hipErrorInitializationError;
#define PROC(name) reinterpret_cast<PFN_##name>(get(probe.instance, #name))
    probe.destroy = PROC(vkDestroyInstance);
    auto enumerate = PROC(vkEnumeratePhysicalDevices);
    auto properties = PROC(vkGetPhysicalDeviceProperties2);
    auto extensions = PROC(vkEnumerateDeviceExtensionProperties);
    auto matrices = PROC(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
#undef PROC
    if (!probe.destroy || !enumerate || !properties || !extensions)
        return hipErrorInitializationError;
    uint32_t n = 0;
    if (enumerate(probe.instance, &n, nullptr) != VK_SUCCESS)
        return hipErrorInitializationError;
    std::vector<VkPhysicalDevice> devices(n);
    if (enumerate(probe.instance, &n, devices.data()) != VK_SUCCESS)
        return hipErrorInitializationError;
    VkPhysicalDevice gpu{};
    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &id;
        properties(devices[i], &props);
        if (!std::memcmp(id.deviceUUID, uuid.bytes, VK_UUID_SIZE)) {
            gpu = devices[i];
            if (printModes)
                std::printf("Vulkan device: %s\n", props.properties.deviceName);
            break;
        }
    }
    if (!gpu)
        return hipErrorNoDevice;
    if (extensions(gpu, nullptr, &n, nullptr) != VK_SUCCESS)
        return hipErrorInitializationError;
    std::vector<VkExtensionProperties> exts(n);
    if (extensions(gpu, nullptr, &n, exts.data()) != VK_SUCCESS)
        return hipErrorInitializationError;
    bool coop = false;
    for (uint32_t i = 0; i < n; ++i) {
        caps.hasExtShaderFloat8 |= !std::strcmp(exts[i].extensionName, "VK_EXT_shader_float8");
        coop |= !std::strcmp(exts[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    n = 0;
    if (coop && (!matrices || matrices(gpu, &n, nullptr) != VK_SUCCESS))
        return hipErrorInitializationError;
    std::vector<VkCooperativeMatrixPropertiesKHR> modes(n);
    for (auto& m : modes)
        m.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    if (n && matrices(gpu, &n, modes.data()) != VK_SUCCESS)
        return hipErrorInitializationError;
    if (printModes)
        std::printf("VK_KHR_cooperative_matrix=%d modes=%u\n", int(coop), n);
    for (uint32_t i = 0; i < n; ++i) {
        const auto& m = modes[i];
        bool e4 = m.AType == kE4M3 || m.BType == kE4M3;
        bool e5 = m.AType == kE5M2 || m.BType == kE5M2;
        caps.hasCoopMatFp8E4M3 |= e4;
        caps.hasCoopMatFp8E5M2 |= e5;
        caps.coopMatFp8Count += e4 || e5;
        if (printModes)
            std::printf("  [%u] M=%u N=%u K=%u A=%s(%d) B=%s(%d) C=%s(%d) result=%s(%d) "
                        "scope=%d saturating=%u\n",
                        i, m.MSize, m.NSize, m.KSize, typeName(m.AType), m.AType, typeName(m.BType),
                        m.BType, typeName(m.CType), m.CType, typeName(m.ResultType), m.ResultType,
                        m.scope, m.saturatingAccumulation);
    }
    return hipSuccess;
}

size_t elemBytes(D d) {
    switch (d) {
    case HIP_R_32F:
        return 4;
    case HIP_R_16F:
    case HIP_R_16BF:
        return 2;
    default:
        return 0;
    }
}
E mapBlasStatus(hipblasStatus_t st) {
    switch (st) {
    case HIPBLAS_STATUS_SUCCESS:
        return hipSuccess;
    case HIPBLAS_STATUS_NOT_INITIALIZED:
    case HIPBLAS_STATUS_HANDLE_IS_NULLPTR:
        return hipErrorInvalidHandle;
    case HIPBLAS_STATUS_ALLOC_FAILED:
        return hipErrorOutOfMemory;
    case HIPBLAS_STATUS_INVALID_VALUE:
    case HIPBLAS_STATUS_INVALID_ENUM:
        return hipErrorInvalidValue;
    case HIPBLAS_STATUS_NOT_SUPPORTED:
        return hipErrorNotSupported;
    default:
        return hipErrorUnknown;
    }
}
template <class... A> E launch(Kernel k, D d, I blocks, S stream, A... args) {
    if (blocks <= 0)
        return hipSuccess;
    void* params[] = {&args...};
    return hipLaunchKernel(kernel(k, d), dim3(unsigned(std::min<I>(65535, blocks))), dim3(kBlock),
                           params, 0, stream);
}
// Chooses a strip height (in rows of W) that fits in scratchBytes, preferring
// multiples of 64 so every strip hits direct cooperative-matrix GEMM tiles.
I chooseStripRows(I outFeatures, I inFeatures, size_t eb, size_t scratchBytes) {
    const size_t rowBytes = size_t(inFeatures) * eb;
    if (rowBytes == 0)
        return 0;
    const I maxRows = I(scratchBytes / rowBytes);
    if (maxRows <= 0)
        return 0;
    if (maxRows >= outFeatures)
        return outFeatures;
    if (maxRows >= 64) {
        I maxTile = (maxRows / 64) * 64;
        if (outFeatures % 64 == 0) {
            I strips = (outFeatures + maxTile - 1) / maxTile;
            I balanced = (((outFeatures / 64) + strips - 1) / strips) * 64;
            if (balanced >= 64 && balanced <= maxTile)
                return balanced;
        }
        return maxTile;
    }
    if (maxRows >= 16)
        return (maxRows / 16) * 16;
    return maxRows;
}

// RAII guard for hipblas handle stream & pointer mode without triggering
// stream synchronization when the handle is already configured on `stream`.
struct BlasGuard {
    hipblasHandle_t blas = nullptr;
    hipStream_t prevStream = nullptr;
    hipblasPointerMode_t prevMode = HIPBLAS_POINTER_MODE_HOST;
    bool changedStream = false;
    bool changedMode = false;
    bool capturing = false;

    E bind(hipblasHandle_t h, S stream) {
        blas = h;
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        if (auto e = hipStreamIsCapturing(stream, &status))
            return e;
        capturing = (status != hipStreamCaptureStatusNone);

        if (auto st = hipblasGetStream(blas, &prevStream); st != HIPBLAS_STATUS_SUCCESS)
            return mapBlasStatus(st);
        if (prevStream != stream) {
            if (auto st = hipblasSetStream(blas, stream); st != HIPBLAS_STATUS_SUCCESS)
                return mapBlasStatus(st);
            changedStream = true;
        }
        if (auto st = hipblasGetPointerMode(blas, &prevMode); st != HIPBLAS_STATUS_SUCCESS)
            return mapBlasStatus(st);
        if (prevMode != HIPBLAS_POINTER_MODE_HOST) {
            if (auto st = hipblasSetPointerMode(blas, HIPBLAS_POINTER_MODE_HOST);
                st != HIPBLAS_STATUS_SUCCESS)
                return mapBlasStatus(st);
            changedMode = true;
        }
        return hipSuccess;
    }

    ~BlasGuard() {
        if (!blas)
            return;
        if (changedMode)
            hipblasSetPointerMode(blas, prevMode);
        if (changedStream && !capturing)
            hipblasSetStream(blas, prevStream);
    }
};

bool fits(I rows, I cols, size_t bytes) {
    return bytes && rows >= 0 && cols >= 0 && (!cols || rows <= INT64_MAX / I(bytes) / cols);
}

I groupCount(I cols, int blockSize) { return blockSize ? (cols + 127) >> 7 : 1; }

bool validShape(D dtype, I rows, I cols, int blockSize) {
    return (blockSize == 0 || blockSize == 128) && fits(rows, cols, elemBytes(dtype)) &&
           (!rows || !cols || fits(rows, groupCount(cols, blockSize), sizeof(float)));
}

// Aurora has one device queue. Keep eager submissions sharing the slab
// together even across host threads. A device reset retires its allocation.
struct EagerCache {
    std::mutex submit;
    void* ptr = nullptr;
    unsigned id = 0;
    E acquire(void*& out) {
        unsigned current = 0;
        if (!ptr || hipPointerGetAttribute(&current, HIP_POINTER_ATTRIBUTE_BUFFER_ID, ptr) ||
            current != id) {
            if (auto e = hipMalloc(&ptr, kCap))
                return e;
            if (auto e = hipPointerGetAttribute(&id, HIP_POINTER_ATTRIBUTE_BUFFER_ID, ptr))
                return e;
        }
        out = ptr;
        return hipSuccess;
    }
};

// Give each capture its own slab so a replay cannot clobber an eager
// operation between its dequantize and GEMM submissions. As in hipSOLVER,
// Aurora permits device allocation during capture. The graph (including its
// executables) owns the allocation. Only reuse it within that same capture.
E captureScratch(S stream, void*& out) {
    hipStreamCaptureStatus status{};
    hipGraph_t graph{};
    unsigned long long id{};
    if (auto e = hipStreamGetCaptureInfo_v2(stream, &status, &id, &graph))
        return e;
    if (status != hipStreamCaptureStatusActive)
        return hipErrorStreamCaptureInvalidated;
    struct Last {
        unsigned long long id;
        S stream;
        void* ptr;
    };
    static thread_local Last last{};
    if (last.id != id || last.stream != stream) {
        void* ptr = nullptr;
        if (auto e = hipMalloc(&ptr, kCap))
            return e;
        hipUserObject_t owner{};
        auto destroy = [](void* p) { hipFree(p); };
        if (auto e = hipUserObjectCreate(&owner, ptr, destroy, 1, hipUserObjectNoDestructorSync)) {
            hipFree(ptr);
            return e;
        }
        E result = hipGraphRetainUserObject(graph, owner);
        hipUserObjectRelease(owner);
        if (result)
            return result;
        last = {id, stream, ptr};
    }
    out = last.ptr;
    return hipSuccess;
}

bool validGemm(int af, int bf, D dtype, int ta, int tb, I m, I n, I k) {
    return unsigned(af) < 2 && unsigned(bf) < 2 && unsigned(ta) < 2 && unsigned(tb) < 2 && m > 0 &&
           n > 0 && k > 0 && m <= INT_MAX && n <= INT_MAX && k <= INT_MAX &&
           fits(m, n, elemBytes(dtype)) && fits(m, k, 1) && fits(n, k, 1);
}

bool nativeMode(int af, int bf) {
    auto caps = aurora::coopMatrixCaps();
    // Also honor changes after initialization for interleaved comparisons.
    return (caps.mask & aurora::coopMatFp8[af][bf]) && caps.subgroupSize == 32 &&
           caps.maxInvocations >= 128 && !std::getenv("AURORA_HIP_DISABLE_FP8_COOPMAT");
}

// The BDA push block matches Params in fp8_shaders.py. The separate ldc
// allows a backward strip to write directly into the final output.
E native(const void* a, const float* sa, const void* b, const float* sb, const void* bias, void* c,
         int af, int bf, D dtype, int ta, int tb, I m, I n, I k, I ldc, int bs, float alpha,
         float beta, S stream) {
    if ((ta && tb) || ((m | n | k) & 15) || ((uintptr_t(a) | uintptr_t(b) | uintptr_t(c)) & 15) ||
        ((uintptr_t(sa) | uintptr_t(sb) | uintptr_t(bias)) & 3) || !nativeMode(af, bf))
        return hipErrorNotSupported;
    const int tile = (m % 64 || n % 64) ? 0 : m % 128 ? 1 : 2;
    const I gx = m / (tile == 2 ? 128 : tile == 1 ? 64 : 16);
    const I gy = n / (tile ? 64 : 16);
    if (gx > 65535 || gy > 65535)
        return hipErrorNotSupported;
    const int mode = (sa && (bs >= 0 || bias)) ? 2 : dtype == HIP_R_32F ? 0 : 1;
    const auto& shader = shaders[mode][ta * 2 + tb][tile][af][bf];
    using aurora::deviceAddress;
    const void* tracked[] = {a, b, c, sa, sb, bias};
    struct Params {
        uint64_t a, b, c, sa, sb, bias;
        uint32_t m, n, k, ldc, ldb, kind;
        float alpha, beta;
        int32_t bs;
        uint32_t padding;
    } params{deviceAddress(a),
             deviceAddress(b),
             deviceAddress(c),
             deviceAddress(sa),
             deviceAddress(sb),
             deviceAddress(bias),
             unsigned(m),
             unsigned(n),
             unsigned(k),
             unsigned(ldc),
             unsigned(tb ? k : n),
             dtype == HIP_R_32F   ? 0u
             : dtype == HIP_R_16F ? 1u
                                  : 2u,
             alpha,
             beta,
             bs,
             0};
    static_assert(sizeof(params) == 88);
    auto result =
        aurora::launchBda(dim3(gx, gy), dim3(shader.threads), 0, stream, shader.data, shader.size,
                          &params, sizeof(params), tracked, 6, shader.shared, false, false, false,
                          false, false, VK_SUBGROUP_FEATURE_BASIC_BIT, 32);
    if (result == hipSuccess)
        ++submissions;
    return result;
}

// Split only independent dimensions, never K. Each strip receives one
// FP32 accumulation and one final output rounding. Reserve room for both
// operands when backward must regroup W scales along its other axis.
E nativeLinear(bool backward, const void* input, const uint8_t* w, const float* scales,
               const void* bias, void* output, D dtype, I tokens, I rows, I cols, void* scratch,
               size_t bytes, S stream) {
    const I k = backward ? rows : cols, n = backward ? cols : rows;
    const I groups = groupCount(k, 128), pitch = k + 4 * groups;
    const I capacity = I(std::min(kCap, bytes)) / pitch;
    I batch = std::min(tokens, (backward ? capacity / 2 : capacity) / 16 * 16);
    if (batch < tokens && batch >= 128)
        batch = batch / 128 * 128;
    const I strip = backward ? std::min(n, (capacity - batch) / 128 * 128) : n;
    if (!batch || !strip || ((uintptr_t(scratch) | uintptr_t(w) | uintptr_t(output)) & 15) ||
        ((uintptr_t(scales) | uintptr_t(bias)) & 3) || n > 16 * 65535)
        return hipErrorNotSupported;
    auto* a = static_cast<uint8_t*>(scratch);
    auto* sa = reinterpret_cast<float*>(a + batch * k);
    auto* b = a + batch * pitch;
    const size_t eb = elemBytes(dtype);
    for (I t = 0; t < tokens; t += batch) {
        I m = std::min(batch, tokens - t);
        auto* x = static_cast<const uint8_t*>(input) + t * k * eb;
        if (auto e = auroraFp8QuantizeE4M3(x, a, sa, dtype, m, k, 128, stream))
            return e;
        for (I j = 0; j < n; j += strip) {
            I width = std::min(strip, n - j);
            auto* y = static_cast<uint8_t*>(output) + (t * n + j) * eb;
            const uint8_t* weight = w;
            const float* ws = scales;
            if (backward) {
                auto* sb = reinterpret_cast<float*>(b + width * k);
                if (auto e = launch(Reblock, dtype, groups * (width / 32), stream, w + j,
                                    scales + j / 128, b, sb, k, n, width))
                    return e;
                weight = b;
                ws = sb;
            }
            if (auto e = native(a, sa, weight, ws, bias, y, 0, 0, dtype, 0, !backward, m, width, k,
                                n, 128, 1, 0, stream))
                return e;
        }
    }
    return hipSuccess;
}

E linear(bool backward, hipblasHandle_t blas, const void* input, const uint8_t* w,
         const float* scales, const void* bias, void* output, D dtype, I tokens, I rows, I cols,
         int blockSize, void* scratch, size_t bytes, S stream) {
    const size_t eb = elemBytes(dtype);
    if (!blas || !validShape(dtype, rows, cols, blockSize) || !fits(tokens, cols, eb) ||
        !fits(tokens, rows, eb))
        return kInvalid;
    I width = backward ? cols : rows;
    if (!tokens || !width)
        return hipSuccess;
    if (!output)
        return kInvalid;
    auto addBias = [&] {
        return bias ? launch(AddBias, dtype, tokens, stream, output, bias, tokens, rows)
                    : hipSuccess;
    };
    if (!rows || !cols) {
        if (auto e = hipMemsetAsync(output, 0, size_t(tokens * width) * eb, stream))
            return e;
        return addBias();
    }
    if (!input || !w || !scales)
        return kInvalid;

    const I groups = groupCount(cols, blockSize);
    if (tokens <= 8) {
        if (backward)
            return launch(GemvBackward, dtype, (cols + kBlock - 1) / kBlock, stream, input, w,
                          scales, output, tokens, rows, cols, groups);
        constexpr I waves = kBlock / 32;
        return launch(GemvForward, dtype, (rows + waves - 1) / waves, stream, input, w, scales,
                      bias, output, tokens, rows, cols, groups);
    }
    if (tokens > INT_MAX || rows > INT_MAX || cols > INT_MAX)
        return kInvalid;
    const I strip = chooseStripRows(rows, cols, eb, scratch ? std::min(kCap, bytes) : kCap);
    if (!strip || (uintptr_t(scratch) % eb))
        return kInvalid;
    std::unique_lock<std::mutex> lock;
    BlasGuard guard;
    if (auto e = guard.bind(blas, stream))
        return e;
    if (!scratch) {
        bytes = kCap;
        if (guard.capturing) {
            if (auto e = captureScratch(stream, scratch))
                return e;
        } else {
            static EagerCache cache;
            lock = std::unique_lock<std::mutex>(cache.submit);
            if (auto e = cache.acquire(scratch))
                return e;
        }
    }

    // Mesa Borealis currently widens FP8 cooperative-matrix operands to FP16 in
    // agx_nir_lower_cmat.c, making the tiled-dequant path (50-55 TFLOP/s) 3-13x
    // faster than blockwise FP8 CoopMat linear today. Keep nativeLinear opt-in
    // via AURORA_HIP_FP8_COOPMAT_LINEAR=1 while auroraFp8GemmNative and
    // auroraFp8BlockGemm continue using native FP8 CoopMat directly.
    if (std::getenv("AURORA_HIP_FP8_COOPMAT_LINEAR") && blockSize == 128 &&
        !(tokens % 16 || rows % 16 || cols % 128) && nativeMode(0, 0)) {
        auto e = nativeLinear(backward, input, w, scales, bias, output, dtype, tokens, rows, cols,
                              scratch, bytes, stream);
        if (e != hipErrorNotSupported)
            return e;
    }
    const float alpha = 1.0f;
    for (I first = 0; first < rows; first += strip) {
        I n = std::min(strip, rows - first);
        if (auto e = auroraFp8DequantizeE4M3(w + first * cols, scales + first * groups, scratch,
                                             dtype, n, cols, blockSize, stream))
            return e;
        // Column-major views: forward writes disjoint output strips. Backward
        // partitions the reduction dimension and sums successive partials.
        const float beta = backward && first ? 1.0f : 0.0f;
        const auto* x = static_cast<const uint8_t*>(input) + (backward ? first * eb : 0);
        auto* y = static_cast<uint8_t*>(output) + (backward ? 0 : first * eb);
        auto st =
            hipblasGemmEx(blas, backward ? HIPBLAS_OP_N : HIPBLAS_OP_T, HIPBLAS_OP_N,
                          int(backward ? cols : n), int(tokens), int(backward ? n : cols), &alpha,
                          scratch, dtype, int(cols), x, dtype, int(backward ? rows : cols), &beta,
                          y, dtype, int(width), HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        if (st != HIPBLAS_STATUS_SUCCESS)
            return mapBlasStatus(st);
    }
    return addBias();
}
} // namespace

uint64_t aurora::fp8::nativeSubmissions() { return submissions; }

E aurora::fp8::queryCaps(AuroraFp8Caps* out, bool printModes) {
    if (!out)
        return kInvalid;
    *out = {};
    try {
        return inventory(*out, printModes);
    } catch (const std::bad_alloc&) {
        return hipErrorOutOfMemory;
    }
}

extern "C" {
E auroraFp8QueryCaps(AuroraFp8Caps* out) { return queryCaps(out, false); }

size_t auroraFp8RecommendedScratchBytes(I rows, I cols, D dtype) {
    const size_t eb = elemBytes(dtype);
    if (!fits(rows, cols, eb) || size_t(cols) > kCap / eb)
        return 0;
    return std::min(kCap, size_t(rows * cols) * eb);
}

static E quant(Kernel op, const void* src, uint8_t* dst, float* scales, D dtype, I rows, I cols,
               int blockSize, S stream) {
    if (!validShape(dtype, rows, cols, blockSize))
        return kInvalid;
    if (!rows || !cols)
        return hipSuccess;
    if (!src || !dst || !scales)
        return kInvalid;
    I groups = groupCount(cols, blockSize);
    constexpr I waves = kBlock / 32;
    return launch(op, dtype, (rows * groups + waves - 1) / waves, stream, src, dst, scales, rows,
                  cols, groups, blockSize);
}

static E dequant(Kernel op, const uint8_t* src, const float* scales, void* dst, D dtype, I rows,
                 I cols, int blockSize, S stream) {
    if (!validShape(dtype, rows, cols, blockSize))
        return kInvalid;
    if (!rows || !cols)
        return hipSuccess;
    if (!src || !dst || !scales)
        return kInvalid;
    int vectorized = ((uintptr_t(src) | uintptr_t(dst) | uintptr_t(cols)) & 15u) == 0;
    I count = rows * cols;
    I work = vectorized ? count >> 4 : count;
    return launch(op, dtype, (work + kBlock - 1) / kBlock, stream, src, scales, dst, count, cols,
                  groupCount(cols, blockSize), blockSize, vectorized);
}

E auroraFp8QuantizeE4M3(const void* src, uint8_t* dst, float* scales, D dtype, I rows, I cols,
                        int blockSize, S stream) {
    return quant(Quantize, src, dst, scales, dtype, rows, cols, blockSize, stream);
}

E auroraFp8DequantizeE4M3(const uint8_t* src, const float* scales, void* dst, D dtype, I rows,
                          I cols, int blockSize, S stream) {
    return dequant(Dequantize, src, scales, dst, dtype, rows, cols, blockSize, stream);
}

E auroraFp8QuantizeE5M2(const void* src, uint8_t* dst, float* scales, D dtype, I rows, I cols,
                        int blockSize, S stream) {
    return quant(Quantize5, src, dst, scales, dtype, rows, cols, blockSize, stream);
}

E auroraFp8DequantizeE5M2(const uint8_t* src, const float* scales, void* dst, D dtype, I rows,
                          I cols, int blockSize, S stream) {
    return dequant(Dequantize5, src, scales, dst, dtype, rows, cols, blockSize, stream);
}

E auroraFp8GemmNative(const void* a, const void* b, void* c, int af, int bf, D dtype, int ta,
                      int tb, I m, I n, I k, float alpha, float beta, S stream) {
    if (!a || !b || !c || !validGemm(af, bf, dtype, ta, tb, m, n, k))
        return kInvalid;
    return native(a, nullptr, b, nullptr, nullptr, c, af, bf, dtype, ta, tb, m, n, k, n, 0, alpha,
                  beta, stream);
}

E auroraFp8BlockGemm(const void* a, const float* sa, const void* b, const float* sb,
                     const void* bias, void* c, int af, int bf, D dtype, int ta, int tb, I m, I n,
                     I k, int bs, S stream) {
    if (!a || !b || !c || !sa || !sb || !validGemm(af, bf, dtype, ta, tb, m, n, k) ||
        (bs != -1 && bs != 0 && bs != 128))
        return kInvalid;
    auto e = native(a, sa, b, sb, bias, c, af, bf, dtype, ta, tb, m, n, k, n, bs, 1, 0, stream);
    if (e != hipErrorNotSupported)
        return e;
    return launch(BlockGemm, dtype, ((m + 15) / 16) * ((n + 15) / 16), stream, a, sa, b, sb, bias,
                  c, af, bf, ta, tb, m, n, k, bs);
}

E auroraFp8LinearForward(hipblasHandle_t blas, const void* x, const uint8_t* w, const float* scales,
                         const void* bias, void* y, D dtype, I tokens, I rows, I cols,
                         int blockSize, void* scratch, size_t bytes, S stream) {
    return linear(false, blas, x, w, scales, bias, y, dtype, tokens, rows, cols, blockSize, scratch,
                  bytes, stream);
}

E auroraFp8LinearBackwardInput(hipblasHandle_t blas, const void* dy, const uint8_t* w,
                               const float* scales, void* dx, D dtype, I tokens, I rows, I cols,
                               int blockSize, void* scratch, size_t bytes, S stream) {
    return linear(true, blas, dy, w, scales, nullptr, dx, dtype, tokens, rows, cols, blockSize,
                  scratch, bytes, stream);
}
} // extern "C"
