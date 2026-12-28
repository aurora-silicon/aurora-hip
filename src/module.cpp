// Module images are NUL-terminated Aurora compiler output. Like native GPU
// binaries, they must come from a trusted compiler. Metadata is validated here
// for format errors, not for arbitrary SPIR-V execution safety.
#include "handles.hpp"
#include <hip/hip_ext.h>
#include "internal.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>

struct ihipFunction_t {
    hipFunction_t handle{};
    hipLibrary_t owner{};
    hipKernel_t kernel{};
    const char* name{};
    std::string layout;
    uint32_t staticBytes{}, halfMask{}, subgroupOps{}, minWarpSize{}, vec2Mask{}, vec4Mask{};
    int maxThreads{};
    bool needsHalf{};
    bool dynamic{}, subviews{};
    std::vector<uint32_t> words;
};
struct ihipModule_t {
    hipLibrary_t owner{};
    bool invalidImage{};
    std::map<std::string, ihipFunction_t> functions;
};

namespace {
std::mutex mutex;
std::map<hipModule_t, std::unique_ptr<ihipModule_t>> modules;
std::map<hipLibrary_t, hipModule_t> libraries;
std::map<hipKernel_t, const ihipFunction_t*> kernels;
// Module-owned objects stay at stable addresses until unload under mutex.
std::map<hipFunction_t, const ihipFunction_t*> functions;

bool parse(std::istream& in, ihipModule_t& module) {
    std::string line;
    constexpr std::string_view prefix = "AURORA_HIP_";
    if (!std::getline(in, line) || in.eof() || line.size() != prefix.size() + 1 ||
        line.compare(0, prefix.size(), prefix) != 0 || line.back() < '1' || line.back() > '7')
        return false;
    const unsigned version = line.back() - '0';
    while (std::getline(in, line)) {
        // hiprtcGetCodeSize includes the terminating NUL. Accept a file
        // containing that complete image as well as the compiler's text.
        if (in.eof() && !line.empty() && line.back() == '\0') {
            line.pop_back();
            if (line.empty())
                break;
        }
        if (line.find('\0') != std::string::npos)
            return false;
        std::istringstream fields(line);
        std::string name, layout, hex, extra;
        int maxThreads = 0;
        uint32_t staticBytes = 0;
        bool dynamic = false, needsHalf = false;
        uint32_t halfMask = 0, subgroupOps = 0, minWarpSize = 0, vec2Mask = 0, vec4Mask = 0;
        if (!(fields >> name >> layout) || (version >= 2 && !(fields >> staticBytes >> dynamic)) ||
            (version >= 4 && !(fields >> halfMask >> needsHalf)) ||
            (version >= 5 && !(fields >> subgroupOps >> minWarpSize)) ||
            (version >= 6 && !(fields >> vec2Mask >> vec4Mask)) ||
            (version >= 7 && (!(fields >> maxThreads) || maxThreads < 0)) || !(fields >> hex) ||
            fields >> extra || hex.size() % 8 || hex.size() < 40)
            return false;
        if (layout == "-")
            layout.clear();
        else if (layout.find_first_not_of("psbwhq") != std::string::npos)
            return false;
        auto [it, inserted] = module.functions.try_emplace(name);
        if (!inserted)
            return false;
        auto& fn = it->second;
        const auto n = std::count(layout.begin(), layout.end(), 'p');
        if ((halfMask && !needsHalf) || (halfMask & (vec2Mask | vec4Mask)) ||
            (vec2Mask & vec4Mask) || (n < 32 && ((halfMask | vec2Mask | vec4Mask) >> n)))
            return false;
        fn.maxThreads = maxThreads;
        fn.halfMask = halfMask;
        fn.vec2Mask = vec2Mask;
        fn.vec4Mask = vec4Mask;
        fn.needsHalf = needsHalf;
        fn.layout = std::move(layout);
        fn.staticBytes = staticBytes;
        fn.dynamic = dynamic;
        fn.subviews = version >= 3;
        fn.subgroupOps = subgroupOps;
        fn.minWarpSize = minWarpSize;
        fn.words.resize(hex.size() / 8);
        auto p = hex.data();
        for (auto& word : fn.words) {
            auto decoded = std::from_chars(p, p + 8, word, 16);
            if (decoded.ec != std::errc{} || decoded.ptr != p + 8)
                return false;
            p += 8;
        }
        if (fn.words[0] != 0x07230203)
            return false;
    }
    return in.eof() && !in.bad();
}
hipError_t load(hipModule_t* module, std::istream& input, hipLibrary_t* library = nullptr,
                bool lazy = false) {
    auto image = std::make_unique<ihipModule_t>();
    if (!parse(input, *image)) {
        if (!lazy) return library ? hipErrorInvalidValue : hipErrorInvalidImage;
        // HIP defers an invalid in-memory library image to first use. Do
        // not publish any functions from a partially parsed image.
        image->functions.clear();
        image->invalidImage = true;
    }
    const auto handle = aurora::newHandle<hipModule_t>();
    // Allocate the index before publication. Merging prepared map nodes
    // cannot leave partially registered functions on allocation failure.
    decltype(functions) index;
    decltype(kernels) entries;
    decltype(libraries) owners;
    if (library) {
        image->owner = aurora::newHandle<hipLibrary_t>();
        owners.emplace(image->owner, handle);
    }
    for (auto& item : image->functions) {
        auto& fn = item.second;
        fn.handle = aurora::newHandle<hipFunction_t>();
        fn.name = item.first.c_str();
        if (library) {
            fn.owner = image->owner;
            fn.kernel = aurora::newHandle<hipKernel_t>();
            entries.emplace(fn.kernel, &fn);
        }
        index.emplace(fn.handle, &fn);
    }
    std::lock_guard guard(mutex);
    modules.emplace(handle, std::move(image));
    functions.merge(index);
    if (library) {
        *library = owners.begin()->first;
        libraries.merge(owners);
        kernels.merge(entries);
    } else {
        *module = handle;
    }
    return hipSuccess;
}
template <class F> hipError_t api(F fn) {
    try {
        return aurora::recordError(fn());
    } catch (const std::bad_alloc&) {
        return aurora::recordError(hipErrorOutOfMemory);
    }
}
} // namespace

namespace aurora {
// Parse into a common symbol table so duplicate kernels and malformed images
// fail exactly as they would during load. Preserve single objects byte-for-byte.
bool linkBundles(const std::vector<std::string>& inputs, std::string& output) {
    if (inputs.empty()) return false;
    ihipModule_t module;
    for (const auto& input : inputs) {
        std::istringstream stream(input);
        auto before = module.functions.size();
        if (!parse(stream, module) || module.functions.size() == before) return false;
    }
    if (inputs.size() == 1) {
        output = inputs.front();
        return true;
    }
    // Version 7 adds the launch bound. Older unbounded kernels carry zero.
    std::ostringstream result;
    result << "AURORA_HIP_7\n" << std::setfill('0');
    for (const auto& [name, fn] : module.functions) {
        if (!fn.subviews) return false; // Pre-v3 pointer ABI cannot be upgraded.
        result << std::dec << name << ' ' << (fn.layout.empty() ? "-" : fn.layout) << ' '
               << fn.staticBytes << ' ' << fn.dynamic << ' ' << fn.halfMask << ' '
               << fn.needsHalf << ' ' << fn.subgroupOps << ' ' << fn.minWarpSize << ' '
               << fn.vec2Mask << ' ' << fn.vec4Mask << ' ' << fn.maxThreads << ' ' << std::hex;
        for (auto word : fn.words) result << std::setw(8) << word;
        result << '\n';
    }
    if (!result) return false;
    output = result.str();
    return true;
}
} // namespace aurora

hipError_t hipModuleLoadData(hipModule_t* module, const void* image) {
    return api([&] {
        if (!module || !image)
            return hipErrorInvalidValue;
        std::istringstream input(static_cast<const char*>(image));
        return load(module, input);
    });
}
hipError_t hipModuleLoad(hipModule_t* module, const char* path) {
    return api([&] {
        if (!module || !path || !*path)
            return hipErrorInvalidValue;
        std::ifstream input(path);
        if (!input)
            return hipErrorFileNotFound;
        return load(module, input);
    });
}
hipError_t hipModuleUnload(hipModule_t module) {
    if (!module) return aurora::recordError(hipErrorInvalidResourceHandle);
    std::lock_guard guard(mutex);
    auto it = modules.find(module);
    if (it == modules.end())
        return aurora::recordError(hipErrorNotFound);
    if (it->second->owner) return aurora::recordError(hipErrorNotPermitted);
    for (const auto& item : it->second->functions)
        functions.erase(item.second.handle);
    modules.erase(it);
    return hipSuccess;
}
hipError_t hipModuleGetFunctionCount(unsigned* count, hipModule_t module) {
    if (!count)
        return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = modules.find(module);
    if (it == modules.end())
        return aurora::recordError(hipErrorInvalidResourceHandle);
    *count = static_cast<unsigned>(it->second->functions.size());
    return hipSuccess;
}

// Both entry point APIs return the stable handles installed by load().
// Keep the module locked until the last handle has been copied.
template<class T>
static void enumerate(const ihipModule_t& module, T* out, unsigned count, T ihipFunction_t::*field) {
    for (const auto& entry : module.functions) {
        if (!count) break;
        *out++ = entry.second.*field;
        --count;
    }
}

hipError_t hipModuleEnumerateFunctions(hipFunction_t* out, unsigned count, hipModule_t module) {
    if (!out && count) return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = modules.find(module);
    if (it == modules.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    enumerate(*it->second, out, count, &ihipFunction_t::handle);
    return hipSuccess;
}

namespace {
hipError_t attributes(hipFunction_t function, hipFuncAttributes& info) {
    if (!function) return hipErrorInvalidResourceHandle;
    std::lock_guard guard(mutex);
    auto it = functions.find(function);
    if (it == functions.end()) return aurora::symbolAttributes(&info, function);
    const auto& fn = *it->second;
    return aurora::fillAttributes(&info, fn.maxThreads, fn.staticBytes, fn.dynamic);
}

// Vulkan exposes workgroup limits, not register allocation per kernel.
// Estimate residency from the published thread, block and shared-memory
// budgets and charge a full subgroup for a partially occupied final wave.
struct Occupancy {
    hipDeviceProp_t device{};
    hipFuncAttributes fn{};
    size_t shared{};

    hipError_t query(hipFunction_t function, size_t dynamic) {
        if (auto rc = attributes(function, fn)) return rc;
        if (auto rc = hipGetDeviceProperties(&device, 0)) return rc;
        if (dynamic > device.sharedMemPerBlock ||
            fn.sharedSizeBytes > device.sharedMemPerBlock - dynamic)
            return hipErrorInvalidValue;
        shared = fn.sharedSizeBytes + dynamic;
        return hipSuccess;
    }

    int active(int threads) const {
        if (threads > fn.maxThreadsPerBlock) return 0;
        int warp = std::max(1, device.warpSize);
        int rounded = ((threads + warp - 1) / warp) * warp;
        int blocks = device.maxThreadsPerMultiProcessor / rounded;
        if (device.maxBlocksPerMultiProcessor > 0)
            blocks = std::min(blocks, device.maxBlocksPerMultiProcessor);
        if (shared) blocks = std::min<size_t>(blocks, device.sharedMemPerMultiprocessor / shared);
        return blocks;
    }
};
} // namespace

hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* blocks, hipFunction_t function, int threads, size_t dynamic, unsigned flags) {
    return api([&] {
        if (!blocks || threads <= 0 || (flags & ~hipOccupancyDisableCachingOverride))
            return hipErrorInvalidValue;
        Occupancy occ;
        if (auto rc = occ.query(function, dynamic)) return rc;
        *blocks = occ.active(threads);
        return hipSuccess;
    });
}

hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
    int* blocks, hipFunction_t function, int threads, size_t dynamic) {
    return hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        blocks, function, threads, dynamic, hipOccupancyDefault);
}

hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(
    int* grid, int* block, hipFunction_t function, size_t dynamic, int limit, unsigned flags) {
    return api([&] {
        if (!grid || !block || limit < 0 || (flags & ~hipOccupancyDisableCachingOverride))
            return hipErrorInvalidValue;
        Occupancy occ;
        if (auto rc = occ.query(function, dynamic)) return rc;
        int maximum = occ.fn.maxThreadsPerBlock;
        if (limit) maximum = std::min(limit, maximum);
        int best = 0, threads = 0, resident = 0;
        int warp = std::max(1, occ.device.warpSize);
        for (int n = maximum; n > 0; n = ((n - 1) / warp) * warp) {
            int blocks = occ.active(n);
            if (blocks * n > best) {
                best = blocks * n;
                threads = n;
                resident = blocks;
            }
        }
        if (!best) return hipErrorInvalidConfiguration;
        *grid = resident * occ.device.multiProcessorCount;
        *block = threads;
        return hipSuccess;
    });
}

hipError_t hipModuleOccupancyMaxPotentialBlockSize(
    int* grid, int* block, hipFunction_t function, size_t dynamic, int limit) {
    return hipModuleOccupancyMaxPotentialBlockSizeWithFlags(
        grid, block, function, dynamic, limit, hipOccupancyDefault);
}

hipError_t hipFuncGetAttribute(int* value, hipFunction_attribute attr, hipFunction_t function) {
    return api([&] {
        if (!value) return hipErrorInvalidValue;
        hipFuncAttributes info{};
        if (auto rc = attributes(function, info)) return rc;
        switch (attr) {
        case HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
            *value = info.maxThreadsPerBlock;
            break;
        case HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
            *value = info.sharedSizeBytes;
            break;
        case HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
            *value = info.maxDynamicSharedSizeBytes;
            break;
        case HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
        case HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA:
        case HIP_FUNC_ATTRIBUTE_NUM_REGS:
            // Vulkan does not expose register allocation or a cache mode.
            // Match the zero defaults returned by hipFuncGetAttributes.
            *value = 0;
            break;
        case HIP_FUNC_ATTRIBUTE_BINARY_VERSION:
        case HIP_FUNC_ATTRIBUTE_PTX_VERSION: {
            // As in the HIP device API, expose the execution target's
            // compute capability in both version fields.
            int major{}, minor{};
            if (auto rc = hipDeviceComputeCapability(&major, &minor, 0)) return rc;
            *value = major * 10 + minor;
            break;
        }
        case HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
        case HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
            return hipErrorNotSupported;
        default:
            return hipErrorInvalidValue;
        }
        return hipSuccess;
    });
}

hipError_t hipModuleGetFunction(hipFunction_t* fn, hipModule_t module, const char* name) {
    return api([&] {
        if (!fn || !name || !*name)
            return hipErrorInvalidValue;
        std::lock_guard guard(mutex);
        auto owner = modules.find(module);
        if (owner == modules.end())
            return hipErrorInvalidResourceHandle;
        const auto& byName = owner->second->functions;
        auto it = byName.find(name);
        if (it == byName.end())
            return hipErrorNotFound;
        *fn = it->second.handle;
        return hipSuccess;
    });
}
hipError_t hipModuleGetGlobal(hipDeviceptr_t* address, size_t* bytes, hipModule_t module,
                              const char* name) {
    if ((!address && !bytes) || !name || !*name) return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    if (!modules.count(module)) return aurora::recordError(hipErrorInvalidResourceHandle);
    // Current bundles describe kernels only. Host registrations and kernel
    // handles are not device storage and must never escape as device pointers.
    return aurora::recordError(hipErrorNotFound);
}

namespace {
// Shader scalars occupy whole words. The host API instead uses the
// argument's natural size and alignment, including in packed launches.
size_t parameterSize(char kind) {
    switch (kind) {
    case 'p': return sizeof(void*);
    case 'b': return 1;
    case 'w':
    case 'h': return 2;
    case 's': return 4;
    case 'q': return 8;
    default: return 0;
    }
}
size_t parameterOffset(size_t offset, char kind) {
    const size_t alignment = parameterSize(kind);
    return (offset + alignment - 1) & ~(alignment - 1);
}
} // namespace

hipError_t aurora::decodeArguments(const char* layout, void** args, void** extra,
                                   std::vector<const void*>& pointers, std::vector<uint32_t>& scalars) {
    if (std::strcmp(layout, "-") == 0) ++layout;
    if ((args && extra) || (!args && !extra && *layout)) return hipErrorInvalidValue;
    const unsigned char* buffer = nullptr;
    size_t size = 0, offset = 0;
    if (extra) {
        // Read two distinct key/value pairs, in either order. A short
        // list terminates at the first unexpected key.
        bool haveSize = false;
        for (unsigned i : {0u, 2u}) {
            if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER && !buffer && extra[i + 1])
                buffer = static_cast<const unsigned char*>(extra[i + 1]);
            else if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE && !haveSize && extra[i + 1]) {
                std::memcpy(&size, extra[i + 1], sizeof(size));
                haveSize = true;
            } else
                return hipErrorInvalidValue;
        }
        if (extra[4] != HIP_LAUNCH_PARAM_END)
            return hipErrorInvalidValue;
    }
    for (size_t i = 0; layout[i]; ++i) {
        const size_t bytes = parameterSize(layout[i]);
        if (!bytes) return hipErrorInvalidValue;
        const void* address;
        if (buffer) {
            offset = parameterOffset(offset, layout[i]);
            if (offset > size || bytes > size - offset)
                return hipErrorInvalidValue;
            address = buffer + offset;
            offset += bytes;
        } else {
            address = args[i];
            if (!address)
                return hipErrorInvalidValue;
        }
        if (layout[i] == 'p') {
            const void* ptr;
            std::memcpy(&ptr, address, sizeof(ptr));
            pointers.push_back(ptr);
        } else {
            const auto first = scalars.size();
            scalars.resize(first + (bytes + 3) / 4, 0);
            std::memcpy(scalars.data() + first, address, bytes);
        }
    }
    return hipSuccess;
}

static hipError_t moduleLaunch(hipFunction_t handle, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                 hipStream_t stream, void** args, void** extra,
                                 hipEvent_t start, hipEvent_t stop) {
    return api([&] {
        if (!handle) return hipErrorInvalidResourceHandle;
        if (!gx || !gy || !gz || !bx || !by || !bz || (args && extra))
            return hipErrorInvalidValue;
        std::unique_lock guard(mutex);
        auto it = functions.find(handle);
        if (it == functions.end()) {
            guard.unlock();
            return aurora::launchSymbol(handle, {gx, gy, gz}, {bx, by, bz}, shared, stream, args, extra, start, stop);
        }
        const auto* fn = it->second;
        if (fn->maxThreads && !aurora::fitsLaunchBounds({bx, by, bz}, fn->maxThreads))
            return hipErrorInvalidConfiguration;
        std::vector<const void*> pointers;
        std::vector<uint32_t> scalars;
        if (auto rc = aurora::decodeArguments(fn->layout.c_str(), args, extra, pointers, scalars))
            return rc;
        return aurora::launch({gx, gy, gz}, {bx, by, bz}, shared, stream, fn->words.data(),
                              fn->words.size() * sizeof(uint32_t), pointers, std::move(scalars),
                              fn->staticBytes, fn->dynamic, fn->subviews, fn->halfMask,
                              fn->needsHalf, fn->subgroupOps, fn->minWarpSize, fn->vec2Mask,
                              fn->vec4Mask, start, stop);
    });
}

const char* hipKernelNameRef(hipFunction_t handle) {
    std::lock_guard guard(mutex);
    auto it = functions.find(handle);
    return it != functions.end() ? it->second->name : aurora::symbolName(handle);
}

namespace aurora {
// Both loaders consume already compiled kernels. Tuning hints are harmless,
// but a relocation would require device-global metadata absent from the image.
hipError_t validateJitOptions(unsigned count, hipJitOption* options, void** values) {
    if (count && (!options || !values)) return hipErrorInvalidValue;
    for (unsigned i = 0; i < count; ++i) {
        auto opt = options[i];
        if (opt >= hipJitOptionNumOptions && opt != hipJitOptionIRtoISAOptExt &&
            opt != hipJitOptionIRtoISAOptCountExt)
            return hipErrorInvalidValue;
        if (opt == hipJitOptionOptimizationLevel && reinterpret_cast<uintptr_t>(values[i]) > 4)
            return hipErrorInvalidValue;
        if ((opt == hipJitOptionInfoLogBuffer || opt == hipJitOptionErrorLogBuffer ||
             opt == hipJitOptionWallTime || opt == hipJitOptionIRtoISAOptExt) && !values[i])
            return hipErrorInvalidValue;
        if (opt == hipJitOptionGlobalSymbolNames || opt == hipJitOptionGlobalSymbolAddresses ||
            opt == hipJitOptionGlobalSymbolCount)
            return hipErrorNotSupported;
    }
    return hipSuccess;
}
} // namespace aurora

hipError_t hipModuleLoadDataEx(hipModule_t* module, const void* image, unsigned count,
                               hipJitOption* options, void** values) {
    if (!module || !image) return aurora::recordError(hipErrorInvalidValue);
    if (auto rc = aurora::validateJitOptions(count, options, values)) return aurora::recordError(rc);
    return hipModuleLoadData(module, image);
}

// A library owns one module. Each kernel has a separate public handle,
// allowing the same code to serve both the library and module interfaces.
hipError_t hipLibraryLoadData(hipLibrary_t* library, const void* code, hipJitOption*, void**,
                              unsigned jitCount, hipLibraryOption*, void**, unsigned options) {
    return api([&] {
        if (!library || !code) return hipErrorInvalidValue;
        if (jitCount || options) return hipErrorNotSupported;
        std::istringstream input(static_cast<const char*>(code));
        return load(nullptr, input, library, true);
    });
}

hipError_t hipLibraryLoadFromFile(hipLibrary_t* library, const char* path, hipJitOption*, void**,
                                  unsigned jitCount, hipLibraryOption*, void**, unsigned options) {
    return api([&] {
        if (!library || !path) return hipErrorInvalidValue;
        if (jitCount || options) return hipErrorNotSupported;
        std::ifstream input(path);
        if (!input) return hipErrorNotFound;
        return load(nullptr, input, library);
    });
}

hipError_t hipLibraryUnload(hipLibrary_t library) {
    std::lock_guard guard(mutex);
    auto it = libraries.find(library);
    if (it == libraries.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    auto module = modules.find(it->second);
    for (const auto& item : module->second->functions) {
        functions.erase(item.second.handle);
        kernels.erase(item.second.kernel);
    }
    modules.erase(module);
    libraries.erase(it);
    return hipSuccess;
}

hipError_t hipLibraryGetModule(hipModule_t* out, hipLibrary_t library) {
    if (!out) return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = libraries.find(library);
    if (it == libraries.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    if (modules.at(it->second)->invalidImage) return aurora::recordError(hipErrorInvalidImage);
    *out = it->second;
    return hipSuccess;
}

hipError_t hipLibraryGetKernelCount(unsigned* count, hipLibrary_t library) {
    hipModule_t module{};
    if (!count) return aurora::recordError(hipErrorInvalidValue);
    if (auto rc = hipLibraryGetModule(&module, library)) return rc;
    return hipModuleGetFunctionCount(count, module);
}

hipError_t hipLibraryGetKernel(hipKernel_t* out, hipLibrary_t library, const char* name) {
    return api([&] {
        if (!out || !name) return hipErrorInvalidValue;
        std::lock_guard guard(mutex);
        auto it = libraries.find(library);
        if (it == libraries.end()) return hipErrorInvalidResourceHandle;
        const auto& image = *modules.at(it->second);
        if (image.invalidImage) return hipErrorInvalidImage;
        const auto& table = image.functions;
        auto k = table.find(name);
        if (k == table.end()) return hipErrorNotFound;
        *out = k->second.kernel;
        return hipSuccess;
    });
}

hipError_t hipLibraryEnumerateKernels(hipKernel_t* out, unsigned count, hipLibrary_t library) {
    if (!out && count) return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = libraries.find(library);
    if (it == libraries.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    const auto& image = *modules.at(it->second);
    if (image.invalidImage) return aurora::recordError(hipErrorInvalidImage);
    enumerate(image, out, count, &ihipFunction_t::kernel);
    return hipSuccess;
}

namespace {
template<class T>
hipError_t kernelField(T* out, hipKernel_t kernel, T ihipFunction_t::*field) {
    if (!out) return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = kernels.find(kernel);
    if (it == kernels.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    *out = it->second->*field;
    return hipSuccess;
}
} // namespace

hipFunction_t aurora::libraryFunction(hipKernel_t kernel) {
    std::lock_guard guard(mutex);
    auto it = kernels.find(kernel);
    return it == kernels.end() ? nullptr : it->second->handle;
}

hipError_t hipKernelGetLibrary(hipLibrary_t* out, hipKernel_t kernel) {
    return kernelField(out, kernel, &ihipFunction_t::owner);
}
hipError_t hipKernelGetFunction(hipFunction_t* out, hipKernel_t kernel) {
    return kernelField(out, kernel, &ihipFunction_t::handle);
}
hipError_t hipKernelGetName(const char** out, hipKernel_t kernel) {
    return kernelField(out, kernel, &ihipFunction_t::name);
}
hipError_t hipKernelGetAttribute(int* value, hipFunction_attribute attr, hipKernel_t kernel,
                                hipDevice_t device) {
    if (device) return aurora::recordError(hipErrorInvalidDevice);
    hipFunction_t fn{};
    if (auto rc = hipKernelGetFunction(&fn, kernel)) return rc;
    if (value && attr == HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
        // The library API queries device capacity remaining after the
        // kernel's static reservation, even with no extern shared arrays.
        int used{};
        if (auto rc = hipFuncGetAttribute(&used, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn))
            return rc;
        int available{};
        if (auto rc = hipDeviceGetAttribute(&available, hipDeviceAttributeMaxSharedMemoryPerBlock,
                                            device)) return rc;
        *value = std::max(0, available - used);
        return hipSuccess;
    }
    return hipFuncGetAttribute(value, attr, fn);
}
hipError_t hipKernelGetParamInfo(hipKernel_t kernel, size_t index, size_t* offset, size_t* size) {
    if (!offset) return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = kernels.find(kernel);
    if (it == kernels.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    const auto& layout = it->second->layout;
    if (index >= layout.size()) return aurora::recordError(hipErrorInvalidValue);
    size_t position = 0;
    for (size_t i = 0; i < index; ++i) {
        position = parameterOffset(position, layout[i]) + parameterSize(layout[i]);
    }
    *offset = parameterOffset(position, layout[index]);
    if (size) *size = parameterSize(layout[index]);
    return hipSuccess;
}

hipError_t hipModuleLaunchKernel(hipFunction_t handle, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                 hipStream_t stream, void** args, void** extra) {
    // Grid and block dimensions outside the HIP device limits are bad
    // arguments. A tighter per-kernel launch bound is a configuration error.
    if (!handle) return aurora::recordError(hipErrorInvalidResourceHandle);
    hipDeviceProp_t props{};
    if (auto rc = hipGetDeviceProperties(&props, 0)) return rc;
    if (gx > unsigned(props.maxGridSize[0]) || gy > unsigned(props.maxGridSize[1]) ||
        gz > unsigned(props.maxGridSize[2]) || bx > unsigned(props.maxThreadsDim[0]) ||
        by > unsigned(props.maxThreadsDim[1]) || bz > unsigned(props.maxThreadsDim[2]) ||
        !aurora::fitsLaunchBounds({bx, by, bz}, props.maxThreadsPerBlock) ||
        shared > props.sharedMemPerBlock)
        return aurora::recordError(hipErrorInvalidValue);
    return moduleLaunch(handle, gx, gy, gz, bx, by, bz, shared, stream, args, extra, nullptr, nullptr);
}

hipError_t hipModuleLaunchCooperativeKernel(hipFunction_t fn, unsigned gx, unsigned gy,
                                            unsigned gz, unsigned bx, unsigned by, unsigned bz,
                                            unsigned shared, hipStream_t stream, void** args) {
    return api([&] {
        Occupancy occ;
        if (auto rc = occ.query(fn, shared)) return rc;
        const auto& p = occ.device;
        if (!gx || !gy || !gz || gx > unsigned(p.maxGridSize[0]) ||
            gy > unsigned(p.maxGridSize[1]) || gz > unsigned(p.maxGridSize[2]) ||
            bx > unsigned(p.maxThreadsDim[0]) || by > unsigned(p.maxThreadsDim[1]) ||
            bz > unsigned(p.maxThreadsDim[2]) ||
            !aurora::fitsLaunchBounds({bx, by, bz}, occ.fn.maxThreadsPerBlock))
            return hipErrorInvalidValue;
        auto capacity = uint64_t(occ.active(bx * by * bz)) * p.multiProcessorCount;
        if (gx > capacity / gy / gz) return hipErrorCooperativeLaunchTooLarge;
        // Aurora shaders support workgroup barriers only. For those kernels
        // a cooperative launch uses the same dispatch and argument ABI.
        return hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared, stream, args, nullptr);
    });
}

hipError_t hipExtModuleLaunchKernel(hipFunction_t fn, uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz, size_t shared,
                                     hipStream_t stream, void** args, void** extra,
                                     hipEvent_t start, hipEvent_t stop, uint32_t flags) {
    if (flags & ~hipExtAnyOrderLaunch) return aurora::recordError(hipErrorInvalidValue);
    if (!fn) return aurora::recordError(hipErrorInvalidResourceHandle);
    if (!gx || !gy || !gz || shared > UINT32_MAX) return aurora::recordError(hipErrorInvalidValue);
    if (!bx || !by || !bz)
        return aurora::recordError(hipErrorInvalidConfiguration);
    // Global work sizes are threads. Rounding up would run extra threads
    // in kernels that are allowed to omit a boundary check. Distinguish
    // unsupported partial groups from invalid local dimensions.
    if (gx % bx || gy % by || gz % bz) {
        hipDeviceProp_t p{};
        if (auto rc = hipGetDeviceProperties(&p, 0)) return rc;
        if (bx > unsigned(p.maxThreadsDim[0]) || by > unsigned(p.maxThreadsDim[1]) ||
            bz > unsigned(p.maxThreadsDim[2]) ||
            !aurora::fitsLaunchBounds({bx, by, bz}, p.maxThreadsPerBlock))
            return aurora::recordError(hipErrorInvalidConfiguration);
        return aurora::recordError(hipErrorNotSupported);
    }
    return moduleLaunch(fn, gx / bx, gy / by, gz / bz, bx, by, bz, unsigned(shared), stream,
                        args, extra, start, stop);
}

hipError_t hipExtLaunchKernel(const void* address, dim3 grid, dim3 block, void** args,
                              size_t shared, hipStream_t stream, hipEvent_t start,
                              hipEvent_t stop, int flags) {
    if (flags & ~hipExtAnyOrderLaunch) return aurora::recordError(hipErrorInvalidValue);
    if (shared > UINT32_MAX) return aurora::recordError(hipErrorInvalidConfiguration);
    hipFunction_t fn = aurora::libraryFunction(reinterpret_cast<hipKernel_t>(const_cast<void*>(address)));
    if (!fn) {
        if (auto rc = hipGetFuncBySymbol(&fn, address)) return rc;
    }
    return moduleLaunch(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, unsigned(shared),
                        stream, args, nullptr, start, stop);
}

namespace {
template<class Config>
hipError_t validateConfig(const Config* c) {
    if (!c || (c->numAttrs && !c->attrs)) return hipErrorInvalidValue;
    for (unsigned i = 0; i < c->numAttrs; ++i) {
        const auto& attr = c->attrs[i];
        switch (attr.id) {
        case hipLaunchAttributeIgnore:
        case hipLaunchAttributePriority:  // All priorities clamp to the sole Vulkan queue.
            break;
        case hipLaunchAttributeCooperative:
            if (attr.val.cooperative) return hipErrorNotSupported;
            break;
        case hipLaunchAttributeClusterDimension:
            if (attr.val.clusterDim.x != 1 || attr.val.clusterDim.y != 1 || attr.val.clusterDim.z != 1)
                return hipErrorNotSupported;
            break;
        default:
            return hipErrorNotSupported;
        }
    }
    return hipSuccess;
}
} // namespace

hipError_t hipLaunchKernelExC(const hipLaunchConfig_t* c, const void* fn, void** args) {
    if (auto rc = validateConfig(c)) return aurora::recordError(rc);
    return hipLaunchKernel(fn, c->gridDim, c->blockDim, args, c->dynamicSmemBytes, c->stream);
}
hipError_t hipDrvLaunchKernelEx(const HIP_LAUNCH_CONFIG* c, hipFunction_t fn, void** args, void** extra) {
    if (auto rc = validateConfig(c)) return aurora::recordError(rc);
    return hipModuleLaunchKernel(fn, c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX,
                                 c->blockDimY, c->blockDimZ, c->sharedMemBytes, c->hStream, args, extra);
}
