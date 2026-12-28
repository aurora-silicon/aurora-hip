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

struct ihipFunction_t {
    hipFunction_t handle{};
    std::string layout;
    uint32_t staticBytes{}, halfMask{};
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
    if (!std::getline(in, line) || (line != "AURORA_HIP_1" && line != "AURORA_HIP_2" &&
                                    line != "AURORA_HIP_3" && line != "AURORA_HIP_4"))
        return false;
    const bool hasSharedInfo = line != "AURORA_HIP_1";
    const bool typed = line == "AURORA_HIP_4";
    const bool subviews = typed || line == "AURORA_HIP_3";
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
        uint32_t staticBytes = 0;
        bool dynamic = false, needsHalf = false;
        uint32_t halfMask = 0;
        if (!(fields >> name >> layout) || (hasSharedInfo && !(fields >> staticBytes >> dynamic)) ||
            (typed && !(fields >> halfMask >> needsHalf)) || !(fields >> hex) || fields >> extra ||
            layout.find_first_not_of("ps") != std::string::npos ||
            layout.find('p') == std::string::npos || hex.size() % 8 || hex.size() < 40)
            return false;
        auto [it, inserted] = module.functions.try_emplace(name);
        if (!inserted)
            return false;
        auto& fn = it->second;
        const auto n = std::count(layout.begin(), layout.end(), 'p');
        if ((halfMask && !needsHalf) || (n < 32 && (halfMask >> n)))
            return false;
        fn.halfMask = halfMask;
        fn.needsHalf = needsHalf;
        fn.layout = std::move(layout);
        fn.staticBytes = staticBytes;
        fn.dynamic = dynamic;
        fn.subviews = subviews;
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
        if (extra)
            return hipErrorNotSupported;
        if (!args)
            return hipErrorInvalidValue;
        std::lock_guard guard(mutex);
        auto it = functions.find(handle);
        if (it == functions.end())
            return hipErrorInvalidResourceHandle;
        const auto* fn = it->second;
        std::vector<const void*> pointers;
        std::vector<uint32_t> scalars;
        for (size_t i = 0; i < fn->layout.size(); ++i) {
            if (!args[i])
                return hipErrorInvalidValue;
            if (fn->layout[i] == 'p') {
                const void* ptr;
                std::memcpy(&ptr, args[i], sizeof(ptr));
                pointers.push_back(ptr);
            } else {
                uint32_t bits;
                std::memcpy(&bits, args[i], sizeof(bits));
                scalars.push_back(bits);
            }
        }
        return aurora::launch({gx, gy, gz}, {bx, by, bz}, shared, stream, fn->words.data(),
                              fn->words.size() * sizeof(uint32_t), pointers, std::move(scalars),
                              fn->staticBytes, fn->dynamic, fn->subviews, fn->halfMask,
                              fn->needsHalf);
    });
}
