// Module images are NUL-terminated Aurora compiler output. Like native GPU
// binaries, they must come from a trusted compiler. Metadata is validated here
// for format errors, not for arbitrary SPIR-V execution safety.
#include "handles.hpp"
#include <hip/hip_ext.h>
#include "internal.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>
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
    int dynamicLimit{-1}; // Set by hipKernelSetAttribute.
    std::vector<uint32_t> words;
    bool bda{}, indirect{}, needsDouble{}, needsAtomics64{};
    uint32_t argBytes{};
    std::vector<aurora::KernelArgSpec> specs;
    std::vector<aurora::KernelPtrPatch> patches;
    std::vector<uint32_t> symbolOffsets;
    // Device globals bound after the explicit pointers, in binding order.
    std::vector<std::string> globals;
    std::vector<const void*> globalAddresses;
};
// Each loaded module has its own copy of a global, freed with the module.
struct ModuleGlobal {
    enum Kind : unsigned { Device, Managed, Texture };
    size_t bytes{};
    unsigned kind{};
    std::string init; // Hexadecimal, or empty for zeros.
    void* address{};
    textureReference texture{}; // Host state, bound through hipTexRef* calls.
    ModuleGlobal() = default;
    ModuleGlobal(const ModuleGlobal&) = delete;
    ModuleGlobal& operator=(const ModuleGlobal&) = delete;
    ~ModuleGlobal() {
        if (kind == Texture) hipUnbindTexture(&texture);
        else if (address) hipFree(address);
    }
};
struct ihipModule_t {
    hipLibrary_t owner{};
    bool invalidImage{};
    std::map<std::string, ModuleGlobal> globals;
    std::map<std::string, ihipFunction_t> functions;
};

namespace {
std::mutex mutex;
// The runtime is gone when static destructors run, so modules that are still
// loaded at exit must not release their globals.
using Modules = std::map<hipModule_t, std::unique_ptr<ihipModule_t>>;
Modules& modules = *new Modules;
std::map<hipLibrary_t, hipModule_t> libraries;
std::map<hipKernel_t, ihipFunction_t*> kernels;
// Module-owned objects stay at stable addresses until unload under mutex.
std::map<hipFunction_t, const ihipFunction_t*> functions;

// A global precedes the kernels that bind it: "global NAME BYTES KIND INIT".
bool parseGlobal(std::istringstream& fields, ihipModule_t& module) {
    std::string name, init, extra;
    size_t bytes;
    unsigned kind;
    if (!(fields >> name >> bytes >> kind >> init) || fields >> extra || !bytes || kind > ModuleGlobal::Texture ||
        (kind == ModuleGlobal::Texture && bytes != sizeof(textureReference))) return false;
    if (init == "-") init.clear();
    else if (init.size() % 2 || init.size() / 2 != bytes ||
             init.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
    auto [it, inserted] = module.globals.try_emplace(name);
    if (!inserted) return false;
    it->second.bytes = bytes;
    it->second.kind = kind;
    it->second.init = std::move(init);
    return true;
}
// v9 keeps the v8 fields, then describes the packed argument block before
// the shader words. Legacy functions in a mixed bundle have empty lists.
bool number(std::string_view token, uint32_t& result) {
    auto end = token.data() + token.size();
    auto parsed = std::from_chars(token.data(), end, result);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}
template<class F> bool parseList(std::string_view text, F append) {
    if (text == "-") return true;
    for (;;) {
        auto comma = text.find(',');
        if (!append(text.substr(0, comma))) return false;
        if (comma == text.npos) return true;
        text.remove_prefix(comma + 1);
    }
}
bool parseBda(std::istream& fields, ihipFunction_t& fn) {
    std::string specs, patches, symbols;
    if (!(fields >> fn.bda >> fn.indirect >> fn.argBytes >> fn.needsDouble >> fn.needsAtomics64
                 >> specs >> patches >> symbols)) return false;
    if (!fn.bda)
        return !fn.indirect && !fn.argBytes && !fn.needsDouble && !fn.needsAtomics64 &&
               specs == "-" && patches == "-" && symbols == "-";
    if (!fn.layout.empty() || (fn.indirect && !fn.argBytes) || fn.argBytes > UINT32_MAX - 15)
        return false;
    uint32_t end = 0;
    if (!parseList(specs, [&](std::string_view token) {
        auto first = token.find(':'), last = token.rfind(':');
        uint32_t offset, size, kind;
        if (first == last || !number(token.substr(0, first), offset) ||
            !number(token.substr(first + 1, last - first - 1), size) ||
            !number(token.substr(last + 1), kind) || kind > 1 || (kind && size != 8) ||
            !size || offset < end || offset > fn.argBytes || size > fn.argBytes - offset)
            return false;
        fn.specs.push_back({offset, size, uint8_t(kind)});
        end = offset + size;
        return true;
    })) return false;
    // The compiler walks pointer fields in argument order. Each patch must
    // fit entirely in a by-value argument without overlapping another patch.
    size_t index = 0;
    if (!parseList(patches, [&](std::string_view token) {
        uint32_t offset;
        if (!number(token, offset) || (!fn.patches.empty() && offset < fn.patches.back().offset + 8))
            return false;
        while (index < fn.specs.size() && fn.specs[index].offset + fn.specs[index].size <= offset)
            ++index;
        if (index == fn.specs.size()) return false;
        const auto& spec = fn.specs[index];
        if (spec.kind || offset < spec.offset || spec.offset + spec.size - offset < 8) return false;
        fn.patches.push_back({offset});
        return true;
    })) return false;
    return parseList(symbols, [&](std::string_view token) {
        uint32_t offset;
        if (!number(token, offset) || offset < end || offset > fn.argBytes || fn.argBytes - offset < 8)
            return false;
        fn.symbolOffsets.push_back(offset);
        end = offset + 8;
        return true;
    }) && fn.symbolOffsets.size() == fn.globals.size();
}
bool parse(std::istream& in, ihipModule_t& module) {
    std::string line;
    constexpr std::string_view prefix = "AURORA_HIP_";
    if (!std::getline(in, line) || in.eof() || line.size() != prefix.size() + 1 ||
        line.compare(0, prefix.size(), prefix) != 0 || line.back() < '1' || line.back() > '9')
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
        if (version >= 8 && line.compare(0, 7, "global ") == 0 &&
            std::count(line.begin(), line.end(), ' ') == 4) {
            fields.ignore(7);
            if (!parseGlobal(fields, module)) return false;
            continue;
        }
        std::string name, layout, globals, hex, extra;
        int maxThreads = 0;
        uint32_t staticBytes = 0;
        bool dynamic = false, needsHalf = false;
        uint32_t halfMask = 0, subgroupOps = 0, minWarpSize = 0, vec2Mask = 0, vec4Mask = 0;
        if (!(fields >> name >> layout) || (version >= 2 && !(fields >> staticBytes >> dynamic)) ||
            (version >= 4 && !(fields >> halfMask >> needsHalf)) ||
            (version >= 5 && !(fields >> subgroupOps >> minWarpSize)) ||
            (version >= 6 && !(fields >> vec2Mask >> vec4Mask)) ||
            (version >= 7 && (!(fields >> maxThreads) || maxThreads < 0)) ||
            (version >= 8 && !(fields >> globals)))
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
        if (version >= 8 && globals != "-") {
            std::istringstream list(globals);
            for (std::string global; std::getline(list, global, ',');) {
                if (!module.globals.count(global)) return false;
                fn.globals.push_back(std::move(global));
            }
            if (fn.globals.empty()) return false;
        }
        if ((version >= 9 && !parseBda(fields, fn)) || !(fields >> hex) ||
            fields >> extra || hex.size() % 8 || hex.size() < 40) return false;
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
// Allocate before taking the module mutex. The runtime lock comes after it.
hipError_t allocateGlobals(ihipModule_t& module) {
    for (auto& [name, global] : module.globals) {
        const bool texture = global.kind == ModuleGlobal::Texture;
        auto rc = texture ? hipSuccess :
                  global.kind == ModuleGlobal::Managed
                      ? hipMallocManaged(&global.address, global.bytes, hipMemAttachGlobal)
                      : hipMalloc(&global.address, global.bytes);
        if (rc) return rc;
        std::vector<unsigned char> data(global.bytes);
        for (size_t i = 0; i < global.init.size(); i += 2)
            std::from_chars(global.init.data() + i, global.init.data() + i + 2, data[i / 2], 16);
        if (texture) {
            std::memcpy(global.address = &global.texture, data.data(), global.bytes);
            global.texture.textureObject = nullptr;
        } else if ((rc = hipMemcpy(global.address, data.data(), global.bytes, hipMemcpyHostToDevice))) return rc;
        global.init = {};
    }
    for (auto& [name, fn] : module.functions)
        for (const auto& global : fn.globals)
            fn.globalAddresses.push_back(module.globals.at(global).address);
    return hipSuccess;
}
hipError_t load(hipModule_t* module, std::istream& input, hipLibrary_t* library = nullptr,
                bool lazy = false) {
    auto image = std::make_unique<ihipModule_t>();
    if (!parse(input, *image)) {
        if (!lazy) return library ? hipErrorInvalidValue : hipErrorInvalidImage;
        // HIP defers an invalid in-memory library image to first use. Do
        // not publish any functions from a partially parsed image.
        image->functions.clear();
        image->globals.clear();
        image->invalidImage = true;
    }
    if (auto rc = allocateGlobals(*image)) return rc;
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
        auto before = module.functions.size() + module.globals.size();
        if (!parse(stream, module) || module.functions.size() + module.globals.size() == before)
            return false;
    }
    if (inputs.size() == 1) {
        output = inputs.front();
        return true;
    }
    // Version 7 adds the launch bound and version 8 adds device globals.
    // Older unbounded kernels carry zero.
    const bool v9 = std::any_of(module.functions.begin(), module.functions.end(),
                                [](const auto& item) { return item.second.bda; });
    const bool globals = v9 || !module.globals.empty();
    std::ostringstream result;
    result << (v9 ? "AURORA_HIP_9\n" : globals ? "AURORA_HIP_8\n" : "AURORA_HIP_7\n") << std::setfill('0');
    for (const auto& [name, global] : module.globals)
        result << "global " << name << ' ' << global.bytes << ' ' << global.kind << ' '
               << (global.init.empty() ? "-" : global.init) << '\n';
    for (const auto& [name, fn] : module.functions) {
        if (!fn.subviews) return false; // Pre-v3 pointer ABI cannot be upgraded.
        result << std::dec << name << ' ' << (fn.layout.empty() ? "-" : fn.layout) << ' '
               << fn.staticBytes << ' ' << fn.dynamic << ' ' << fn.halfMask << ' '
               << fn.needsHalf << ' ' << fn.subgroupOps << ' ' << fn.minWarpSize << ' '
               << fn.vec2Mask << ' ' << fn.vec4Mask << ' ' << fn.maxThreads << ' ';
        if (globals) {
            const char* separator = "";
            for (const auto& global : fn.globals) {
                result << separator << global;
                separator = ",";
            }
            result << (fn.globals.empty() ? "- " : " ");
        }
        if (v9) {
            result << fn.bda << ' ' << fn.indirect << ' ' << fn.argBytes << ' '
                   << fn.needsDouble << ' ' << fn.needsAtomics64 << ' ';
            auto list = [&](const auto& values, auto emit) {
                if (values.empty()) result << '-';
                for (size_t i = 0; i < values.size(); ++i) {
                    if (i) result << ',';
                    emit(values[i]);
                }
                result << ' ';
            };
            list(fn.specs, [&](auto s) { result << s.offset << ':' << s.size << ':' << unsigned(s.kind); });
            list(fn.patches, [&](auto p) { result << p.offset; });
            list(fn.symbolOffsets, [&](auto offset) { result << offset; });
        }
        result << std::hex;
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
// Aurora images are portable, so there is no per-device container to select from.
hipError_t hipModuleLoadFatBinary(hipModule_t* module, const void* image) {
    return hipModuleLoadData(module, image);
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
    Modules::node_type image; // Free its globals after unlocking.
    std::lock_guard guard(mutex);
    auto it = modules.find(module);
    if (it == modules.end())
        return aurora::recordError(hipErrorNotFound);
    if (it->second->owner) return aurora::recordError(hipErrorNotPermitted);
    for (const auto& item : it->second->functions)
        functions.erase(item.second.handle);
    image = modules.extract(it);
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
    bool fits{true};

    hipError_t query(hipFunction_t function, size_t dynamic) {
        if (auto rc = attributes(function, fn)) return rc;
        if (auto rc = hipGetDeviceProperties(&device, 0)) return rc;
        if (dynamic > device.sharedMemPerBlock ||
            fn.sharedSizeBytes > device.sharedMemPerBlock - dynamic) {
            fits = false;
            return hipSuccess;
        }
        shared = fn.sharedSizeBytes + dynamic;
        return hipSuccess;
    }

    int active(int threads) const {
        if (!fits || threads > fn.maxThreadsPerBlock) return 0;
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
    auto it = modules.find(module);
    if (it == modules.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    // Host registrations and kernel handles are not device storage and must
    // never escape as device pointers.
    auto global = it->second->globals.find(name);
    if (global == it->second->globals.end() || global->second.kind == ModuleGlobal::Texture)
        return aurora::recordError(hipErrorNotFound);
    if (address) *address = global->second.address;
    if (bytes) *bytes = global->second.bytes;
    return hipSuccess;
}
hipError_t aurora::moduleTexture(textureReference** out, hipModule_t module, const char* name) {
    std::lock_guard guard(mutex);
    auto it = modules.find(module);
    if (it == modules.end()) return hipErrorInvalidResourceHandle;
    auto global = it->second->globals.find(name);
    if (global == it->second->globals.end() || global->second.kind != ModuleGlobal::Texture)
        return hipErrorNotFound;
    *out = &global->second.texture;
    return hipSuccess;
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

hipError_t aurora::packedArguments(void** extra, const unsigned char*& buffer, size_t& size) {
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
    return hipSuccess;
}

hipError_t aurora::decodeArguments(const char* layout, void** args, void** extra,
                                   std::vector<const void*>& pointers, std::vector<uint32_t>& scalars) {
    if (std::strcmp(layout, "-") == 0) ++layout;
    if ((args && extra) || (!args && !extra && *layout)) return hipErrorInvalidValue;
    const unsigned char* buffer = nullptr;
    size_t size = 0, offset = 0;
    if (auto rc = packedArguments(extra, buffer, size)) return rc;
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

namespace {
// Clears any armed thread-local ScopedBdaAccessHint on early error or non-BDA
// exit paths; disarmed only right before delegating to a launch path that will
// consume or clear it.
struct BdaHintClearGuard {
    bool active = true;
    void disarm() { active = false; }
    ~BdaHintClearGuard() {
        if (active) aurora::clearBdaAccessHint();
    }
};
} // namespace

static hipError_t moduleLaunch(hipFunction_t handle, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                 hipStream_t stream, void** args, void** extra,
                                 hipEvent_t start, hipEvent_t stop) {
    return api([&] {
        BdaHintClearGuard clearHint;
        if (!handle) return hipErrorInvalidResourceHandle;
        if (!gx || !gy || !gz || !bx || !by || !bz || (args && extra))
            return hipErrorInvalidValue;
        std::unique_lock guard(mutex);
        auto it = functions.find(handle);
        if (it == functions.end()) {
            guard.unlock();
            clearHint.disarm();
            return aurora::launchSymbol(handle, {gx, gy, gz}, {bx, by, bz}, shared, stream, args, extra, start, stop);
        }
        const auto* fn = it->second;
        if (fn->maxThreads && !aurora::fitsLaunchBounds({bx, by, bz}, fn->maxThreads))
            return hipErrorInvalidConfiguration;
        if (fn->bda) {
            aurora::KernelInfo k{fn->words.data(), fn->words.size() * sizeof(uint32_t), "-",
                                 fn->staticBytes, fn->dynamic, fn->needsHalf, uint32_t(fn->maxThreads),
                                 0, fn->subgroupOps, fn->minWarpSize, 0, 0, fn->name};
            k.symbols = fn->globalAddresses.data();
            k.symbolCount = fn->globalAddresses.size();
            k.bda = true;
            k.indirectArgs = fn->indirect;
            k.argBytes = fn->argBytes;
            k.argSpecs = fn->specs.data();
            k.argSpecCount = fn->specs.size();
            k.ptrPatches = fn->patches.data();
            k.ptrPatchCount = fn->patches.size();
            k.symbolOffsets = fn->symbolOffsets.data();
            k.needsDouble = fn->needsDouble;
            k.needsAtomics64 = fn->needsAtomics64;
            clearHint.disarm();
            return aurora::launchModuleBda(k, {gx, gy, gz}, {bx, by, bz}, shared, stream,
                                           args, extra, start, stop);
        }
        aurora::clearBdaAccessHint();
        clearHint.disarm();
        std::vector<const void*> pointers;
        std::vector<uint32_t> scalars;
        if (auto rc = aurora::decodeArguments(fn->layout.c_str(), args, extra, pointers, scalars))
            return rc;
        for (auto address : fn->globalAddresses) {
            auto image = aurora::boundTexture(address);
            pointers.push_back(image ? image : address);
        }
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
    Modules::node_type image; // Free its globals after unlocking.
    std::lock_guard guard(mutex);
    auto it = libraries.find(library);
    if (it == libraries.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    auto module = modules.find(it->second);
    for (const auto& item : module->second->functions) {
        functions.erase(item.second.handle);
        kernels.erase(item.second.kernel);
    }
    image = modules.extract(module);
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
    if (it != kernels.end()) return it->second->handle;
    // HIP's launch functions also accept a function handle as the address.
    auto fn = reinterpret_cast<hipFunction_t>(kernel);
    return functions.count(fn) ? fn : nullptr;
}

hipError_t hipKernelGetLibrary(hipLibrary_t* out, hipKernel_t kernel) {
    return kernelField(out, kernel, &ihipFunction_t::owner);
}
hipError_t hipKernelGetFunction(hipFunction_t* out, hipKernel_t kernel) {
    if (!kernel) return aurora::recordError(hipErrorInvalidValue);
    return kernelField(out, kernel, &ihipFunction_t::handle);
}
hipError_t hipKernelGetName(const char** out, hipKernel_t kernel) {
    return kernelField(out, kernel, &ihipFunction_t::name);
}
hipError_t hipKernelGetAttribute(int* value, hipFunction_attribute attr, hipKernel_t kernel,
                                hipDevice_t device) {
    if (device) return aurora::recordError(hipErrorInvalidDevice);
    hipFunction_t fn{};
    if (auto rc = kernelField(&fn, kernel, &ihipFunction_t::handle)) return rc;
    if (value && attr == HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
        // The library API queries device capacity remaining after the
        // kernel's static reservation, even with no extern shared arrays.
        int used{};
        if (auto rc = hipFuncGetAttribute(&used, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn))
            return rc;
        int available{};
        if (auto rc = hipDeviceGetAttribute(&available, hipDeviceAttributeMaxSharedMemoryPerBlock,
                                            device)) return rc;
        int limit{};
        if (auto rc = kernelField(&limit, kernel, &ihipFunction_t::dynamicLimit)) return rc;
        *value = limit >= 0 ? limit : std::max(0, available - used);
        return hipSuccess;
    }
    return hipFuncGetAttribute(value, attr, fn);
}
// Shared memory is sized at launch, so the only writable attribute is a value
// the application can read back.
hipError_t hipKernelSetAttribute(hipFunction_attribute attr, int value, hipKernel_t kernel,
                                 hipDevice_t device) {
    if (device) return aurora::recordError(hipErrorInvalidDevice);
    if (!kernel || attr != HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES || value < 0)
        return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = kernels.find(kernel);
    if (it == kernels.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    it->second->dynamicLimit = value;
    return hipSuccess;
}
hipError_t hipKernelGetParamInfo(hipKernel_t kernel, size_t index, size_t* offset, size_t* size) {
    if (!offset) return aurora::recordError(hipErrorInvalidValue);
    std::lock_guard guard(mutex);
    auto it = kernels.find(kernel);
    if (it == kernels.end()) return aurora::recordError(hipErrorInvalidResourceHandle);
    if (it->second->bda) {
        if (index >= it->second->specs.size()) return aurora::recordError(hipErrorInvalidValue);
        auto spec = it->second->specs[index];
        *offset = spec.offset;
        if (size) *size = spec.size;
        return hipSuccess;
    }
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
    BdaHintClearGuard clearHint;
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
    clearHint.disarm();
    return moduleLaunch(handle, gx, gy, gz, bx, by, bz, shared, stream, args, extra, nullptr, nullptr);
}

static hipError_t cooperativeLaunch(hipFunction_t fn, unsigned gx, unsigned gy, unsigned gz,
                                    unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                    hipStream_t stream, void** args, void** extra) {
    return api([&] {
        BdaHintClearGuard clearHint;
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
        clearHint.disarm();
        return hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
    });
}
hipError_t hipModuleLaunchCooperativeKernel(hipFunction_t fn, unsigned gx, unsigned gy,
                                            unsigned gz, unsigned bx, unsigned by, unsigned bz,
                                            unsigned shared, hipStream_t stream, void** args) {
    return cooperativeLaunch(fn, gx, gy, gz, bx, by, bz, shared, stream, args, nullptr);
}

// The runtime owns one device. A list naming more would repeat it, which HIP
// reports as an invalid device.
hipError_t hipModuleLaunchCooperativeKernelMultiDevice(hipFunctionLaunchParams* launches,
                                                       unsigned devices, unsigned flags) {
    BdaHintClearGuard clearHint;
    if (!launches || !devices || flags > 3) return aurora::recordError(hipErrorInvalidValue);
    if (devices != 1) return aurora::recordError(hipErrorInvalidDevice);
    const auto& p = *launches;
    clearHint.disarm();
    return cooperativeLaunch(p.function, p.gridDimX, p.gridDimY, p.gridDimZ, p.blockDimX,
                             p.blockDimY, p.blockDimZ, p.sharedMemBytes, p.hStream,
                             p.kernelParams, nullptr);
}

hipError_t hipExtModuleLaunchKernel(hipFunction_t fn, uint32_t gx, uint32_t gy, uint32_t gz,
                                     uint32_t bx, uint32_t by, uint32_t bz, size_t shared,
                                     hipStream_t stream, void** args, void** extra,
                                     hipEvent_t start, hipEvent_t stop, uint32_t flags) {
    BdaHintClearGuard clearHint;
    if (flags & ~hipExtAnyOrderLaunch) return aurora::recordError(hipErrorInvalidValue);
    if (!fn) return aurora::recordError(hipErrorInvalidResourceHandle);
    if (!gx || !gy || !gz || shared > UINT32_MAX) return aurora::recordError(hipErrorInvalidValue);
    if (!bx || !by || !bz)
        return aurora::recordError(hipErrorInvalidConfiguration);
    // Global work sizes are threads. A dimension no larger than its block
    // holds one group of exactly the global size, so launch that. Vulkan has
    // no other partial workgroups: every kernel behaves as if built for a
    // uniform workgroup size, where HIP rejects a remainder. Rounding up would
    // run extra threads in kernels that may omit a boundary check.
    if (shared || gx % bx || gy % by || gz % bz) {
        hipDeviceProp_t p{};
        if (auto rc = hipGetDeviceProperties(&p, 0)) return rc;
        if (shared > size_t(p.sharedMemPerBlock)) return aurora::recordError(hipErrorInvalidValue);
        // The requested block must be valid even when the group is smaller.
        if (bx > unsigned(p.maxThreadsDim[0]) || by > unsigned(p.maxThreadsDim[1]) ||
            bz > unsigned(p.maxThreadsDim[2]) ||
            !aurora::fitsLaunchBounds({bx, by, bz}, p.maxThreadsPerBlock))
            return aurora::recordError(hipErrorInvalidConfiguration);
        bx = std::min(bx, gx), by = std::min(by, gy), bz = std::min(bz, gz);
        if (gx % bx || gy % by || gz % bz) return aurora::recordError(hipErrorInvalidValue);
    }
    clearHint.disarm();
    return moduleLaunch(fn, gx / bx, gy / by, gz / bz, bx, by, bz, unsigned(shared), stream,
                        args, extra, start, stop);
}

// The deprecated name takes no flags.
extern "C" hipError_t hipHccModuleLaunchKernel(hipFunction_t fn, uint32_t gx, uint32_t gy, uint32_t gz,
                                               uint32_t bx, uint32_t by, uint32_t bz, size_t shared,
                                               hipStream_t stream, void** args, void** extra,
                                               hipEvent_t start, hipEvent_t stop) {
    return hipExtModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra, start, stop, 0);
}

hipError_t hipExtLaunchKernel(const void* address, dim3 grid, dim3 block, void** args,
                              size_t shared, hipStream_t stream, hipEvent_t start,
                              hipEvent_t stop, int flags) {
    BdaHintClearGuard clearHint;
    if (flags & ~hipExtAnyOrderLaunch) return aurora::recordError(hipErrorInvalidValue);
    if (shared > UINT32_MAX) return aurora::recordError(hipErrorInvalidConfiguration);
    hipFunction_t fn = aurora::libraryFunction(reinterpret_cast<hipKernel_t>(const_cast<void*>(address)));
    if (!fn) {
        if (auto rc = hipGetFuncBySymbol(&fn, address)) return rc;
    }
    clearHint.disarm();
    return moduleLaunch(fn, grid.x, grid.y, grid.z, block.x, block.y, block.z, unsigned(shared),
                        stream, args, nullptr, start, stop);
}

namespace {
template<class Config>
hipError_t validateConfig(const Config* c, bool& cooperative) {
    cooperative = false;
    if (!c || (c->numAttrs && !c->attrs)) return hipErrorInvalidValue;
    for (unsigned i = 0; i < c->numAttrs; ++i) {
        const auto& attr = c->attrs[i];
        switch (attr.id) {
        case hipLaunchAttributeIgnore:
        case hipLaunchAttributePriority:  // All priorities clamp to the sole Vulkan queue.
            break;
        case hipLaunchAttributeCooperative:
            cooperative = attr.val.cooperative;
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
    BdaHintClearGuard clearHint;
    bool cooperative;
    if (auto rc = validateConfig(c, cooperative)) return aurora::recordError(rc);
    if (cooperative) {
        if (c->dynamicSmemBytes > UINT32_MAX) return aurora::recordError(hipErrorInvalidConfiguration);
        clearHint.disarm();
        return hipLaunchCooperativeKernel(fn, c->gridDim, c->blockDim, args,
                                          unsigned(c->dynamicSmemBytes), c->stream);
    }
    clearHint.disarm();
    return hipLaunchKernel(fn, c->gridDim, c->blockDim, args, c->dynamicSmemBytes, c->stream);
}
hipError_t hipDrvLaunchKernelEx(const HIP_LAUNCH_CONFIG* c, hipFunction_t fn, void** args, void** extra) {
    BdaHintClearGuard clearHint;
    bool cooperative;
    if (auto rc = validateConfig(c, cooperative)) return aurora::recordError(rc);
    if (!fn) return aurora::recordError(hipErrorInvalidResourceHandle);
    if (!c->blockDimX || !c->blockDimY || !c->blockDimZ)
        return aurora::recordError(hipErrorInvalidConfiguration);
    auto launch = cooperative ? cooperativeLaunch : hipModuleLaunchKernel;
    clearHint.disarm();
    return launch(fn, c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX, c->blockDimY,
                  c->blockDimZ, c->sharedMemBytes, c->hStream, args, extra);
}
