// Module images are NUL-terminated Aurora compiler output. Like native GPU
// binaries, they must come from a trusted compiler. Metadata is validated here
// for format errors, not for arbitrary SPIR-V execution safety.
#include "handles.hpp"
#include "internal.hpp"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>

struct ihipFunction_t {
    hipFunction_t handle{};
    std::string layout;
    uint32_t staticBytes{}, halfMask{}, subgroupOps{}, minWarpSize{}, vec2Mask{}, vec4Mask{};
    int maxThreads{};
    bool needsHalf{};
    bool dynamic{}, subviews{};
    std::vector<uint32_t> words;
};
struct ihipModule_t {
    std::map<std::string, ihipFunction_t> functions;
};

namespace {
std::mutex mutex;
std::map<hipModule_t, std::unique_ptr<ihipModule_t>> modules;
// Module-owned objects stay at stable addresses until unload under mutex.
std::map<hipFunction_t, const ihipFunction_t*> functions;

bool parse(std::istream& in, ihipModule_t& module) {
    std::string line;
    constexpr std::string_view prefix = "AURORA_HIP_";
    if (!std::getline(in, line) || line.size() != prefix.size() + 1 ||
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
            fields >> extra || layout.find_first_not_of("ps") != std::string::npos ||
            layout.find('p') == std::string::npos || hex.size() % 8 || hex.size() < 40)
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
    return in.eof() && !module.functions.empty();
}
hipError_t load(hipModule_t* module, std::istream& input) {
    auto image = std::make_unique<ihipModule_t>();
    if (!parse(input, *image))
        return hipErrorInvalidValue;
    const auto handle = aurora::newHandle<hipModule_t>();
    // Allocate the index before publication. Merging prepared map nodes
    // cannot leave partially registered functions on allocation failure.
    decltype(functions) index;
    for (auto& item : image->functions) {
        auto& fn = item.second;
        fn.handle = aurora::newHandle<hipFunction_t>();
        index.emplace(fn.handle, &fn);
    }
    std::lock_guard guard(mutex);
    modules.emplace(handle, std::move(image));
    functions.merge(index);
    *module = handle;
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
        if (!module || !path)
            return hipErrorInvalidValue;
        std::ifstream input(path);
        if (!input)
            return hipErrorNotFound;
        return load(module, input);
    });
}
hipError_t hipModuleUnload(hipModule_t module) {
    std::lock_guard guard(mutex);
    auto it = modules.find(module);
    if (it == modules.end())
        return aurora::recordError(hipErrorInvalidResourceHandle);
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

hipError_t hipFuncGetAttribute(int* value, hipFunction_attribute attr, hipFunction_t function) {
    return api([&] {
        if (!value)
            return hipErrorInvalidValue;
        std::lock_guard guard(mutex);
        auto it = functions.find(function);
        if (it == functions.end())
            return hipErrorInvalidResourceHandle;
        const auto& fn = *it->second;
        hipDeviceProp_t props{};
        if (auto e = hipGetDeviceProperties(&props, 0))
            return e;
        switch (attr) {
        case HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
            *value = fn.maxThreads ? std::min(fn.maxThreads, props.maxThreadsPerBlock)
                                   : props.maxThreadsPerBlock;
            break;
        case HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
            *value = fn.staticBytes;
            break;
        case HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
            *value = fn.dynamic && props.sharedMemPerBlock > fn.staticBytes
                         ? int(props.sharedMemPerBlock - fn.staticBytes)
                         : 0;
            break;
        case HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
            *value = 0;
            break;
        default:
            return hipErrorNotSupported;
        }
        return hipSuccess;
    });
}

hipError_t hipModuleGetFunction(hipFunction_t* fn, hipModule_t module, const char* name) {
    return api([&] {
        if (!fn || !name)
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
hipError_t hipModuleLaunchKernel(hipFunction_t handle, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                 hipStream_t stream, void** args, void** extra) {
    return api([&] {
        if (bool(args) == bool(extra))
            return hipErrorInvalidValue;
        std::lock_guard guard(mutex);
        auto it = functions.find(handle);
        if (it == functions.end())
            return hipErrorInvalidResourceHandle;
        const auto* fn = it->second;
        if (fn->maxThreads && !aurora::fitsLaunchBounds({bx, by, bz}, fn->maxThreads))
            return hipErrorInvalidConfiguration;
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
        std::vector<const void*> pointers;
        std::vector<uint32_t> scalars;
        for (size_t i = 0; i < fn->layout.size(); ++i) {
            const bool pointer = fn->layout[i] == 'p';
            const void* address;
            if (buffer) {
                const size_t alignment = pointer ? alignof(void*) : alignof(uint32_t);
                const size_t bytes = pointer ? sizeof(void*) : sizeof(uint32_t);
                offset = (offset + alignment - 1) & ~(alignment - 1);
                if (offset > size || bytes > size - offset)
                    return hipErrorInvalidValue;
                address = buffer + offset;
                offset += bytes;
            } else {
                address = args[i];
                if (!address)
                    return hipErrorInvalidValue;
            }
            if (pointer) {
                const void* ptr;
                std::memcpy(&ptr, address, sizeof(ptr));
                pointers.push_back(ptr);
            } else {
                uint32_t bits;
                std::memcpy(&bits, address, sizeof(bits));
                scalars.push_back(bits);
            }
        }
        return aurora::launch({gx, gy, gz}, {bx, by, bz}, shared, stream, fn->words.data(),
                              fn->words.size() * sizeof(uint32_t), pointers, std::move(scalars),
                              fn->staticBytes, fn->dynamic, fn->subviews, fn->halfMask,
                              fn->needsHalf, fn->subgroupOps, fn->minWarpSize, fn->vec2Mask,
                              fn->vec4Mask);
    });
}
