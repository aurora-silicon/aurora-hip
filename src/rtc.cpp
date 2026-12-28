// HIPRTC delegates to the same source translator as hipcc. Anonymous files
// avoid pipe deadlock when large shader bundles and diagnostics arrive together.
#include "handles.hpp"
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <hip/hiprtc.h>
#include <map>
#include <memory>
#include <mutex>
#include <spawn.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

struct _hiprtcProgram {
    std::string source, name, code, log;
    bool relocatable{};
    struct Name { std::string expression, lowered; };
    std::vector<Name> names;
    std::vector<std::pair<std::string, std::string>> headers;
};

namespace {
using File = std::unique_ptr<FILE, int (*)(FILE*)>;
bool readFile(FILE* file, std::string& result) {
    std::rewind(file);
    char buffer[4096];
    while (auto n = std::fread(buffer, 1, sizeof(buffer), file))
        result.append(buffer, n);
    return !std::ferror(file);
}
hiprtcResult run(_hiprtcProgram& program, std::vector<std::string>& args,
                 const std::string& source, std::string& result) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const char* tool = argv.front();
    File input(std::tmpfile(), std::fclose), output(std::tmpfile(), std::fclose),
        errors(std::tmpfile(), std::fclose);
    if (!input || !output || !errors)
        return HIPRTC_ERROR_INTERNAL_ERROR;
    if (std::fwrite(source.data(), 1, source.size(), input.get()) != source.size())
        return HIPRTC_ERROR_INTERNAL_ERROR;
    std::rewind(input.get());
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions))
        return HIPRTC_ERROR_INTERNAL_ERROR;
    pid_t pid;
    int error = posix_spawn_file_actions_adddup2(&actions, fileno(input.get()), 0);
    if (!error)
        error = posix_spawn_file_actions_adddup2(&actions, fileno(output.get()), 1);
    if (!error)
        error = posix_spawn_file_actions_adddup2(&actions, fileno(errors.get()), 2);
    if (!error)
        error = posix_spawnp(&pid, tool, &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (error) {
        program.log = std::string(tool) + ": " + std::strerror(error);
        return HIPRTC_ERROR_INTERNAL_ERROR;
    }
    int status;
    while (waitpid(pid, &status, 0) == -1)
        if (errno != EINTR)
            return HIPRTC_ERROR_INTERNAL_ERROR;
    if (!readFile(errors.get(), program.log))
        return HIPRTC_ERROR_INTERNAL_ERROR;
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        program.log = program.name + ": " + program.log;
        return WIFEXITED(status) && WEXITSTATUS(status) == 1
                   ? HIPRTC_ERROR_COMPILATION : HIPRTC_ERROR_INTERNAL_ERROR;
    }
    return readFile(output.get(), result) ? HIPRTC_SUCCESS : HIPRTC_ERROR_INTERNAL_ERROR;
}

std::string compiler() {
    if (const char* tool = std::getenv("AURORA_HIPRTC_COMPILER"); tool && *tool)
        return tool;
    namespace fs = std::filesystem;
    std::vector<fs::path> roots;
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&compiler), &info) && info.dli_fname)
        roots.push_back(fs::absolute(info.dli_fname).parent_path());
    std::error_code ec;
    auto exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) roots.push_back(exe.parent_path());
    roots.push_back(fs::absolute(__FILE__).parent_path());
    for (const auto& root : roots) {
        for (auto dir : {".", "../bin", "../tools", "tools"}) {
            auto path = root / dir / "hiprtc-compile";
            if (fs::is_regular_file(path, ec) && !access(path.c_str(), X_OK))
                return path.string();
        }
    }
    return "hiprtc-compile";
}

hiprtcResult compile(_hiprtcProgram& program, const std::vector<std::string>& options) {
    // Both front ends need the original source and virtual includes. Let
    // the helper own a single private include tree for both attempts.
    std::vector<std::string> args{compiler(), "--headers=" + std::to_string(program.headers.size())};
    for (const auto& name : program.names) args.push_back("--name=" + name.expression);
    args.insert(args.end(), options.begin(), options.end());
    std::string input;
    for (const auto& [name, contents] : program.headers) {
        input.append(name).push_back('\0');
        input.append(contents).push_back('\0');
    }
    input += program.source;
    std::string bundle;
    if (auto rc = run(program, args, input, bundle)) return rc;
    // The helper returns one resolved symbol per registration before the
    // normal bundle. Never expose this private prefix to module consumers.
    size_t start = 0;
    for (auto& name : program.names) {
        auto end = bundle.find('\n', start);
        if (end == std::string::npos || end == start)
            return HIPRTC_ERROR_INTERNAL_ERROR;
        name.lowered = bundle.substr(start, end - start);
        start = end + 1;
    }
    bundle.erase(0, start);
    // An unresolved device call is legal in a relocatable compilation.
    // Native LLVM bitcode has no executable image until an external link.
    program.relocatable = bundle.compare(0, 4, "BC\xc0\xde") == 0;
    if (!program.relocatable && bundle.find("AURORA_HIP_6\n") != 0 &&
        bundle.find("AURORA_HIP_7\n") != 0 && bundle.find("AURORA_HIP_8\n") != 0 &&
        bundle.find("AURORA_HIP_9\n") != 0)
        return HIPRTC_ERROR_INTERNAL_ERROR;
    program.code.swap(bundle);
    return HIPRTC_SUCCESS;
}
// Keep spaces between identifier tokens (e.g. unsigned int), but permit
// alternate spellings of punctuation and the optional global address prefix.
std::string normalize(std::string_view expression) {
    std::string result;
    bool space = false;
    auto word = [](unsigned char c) { return std::isalnum(c) || c == '_'; };
    for (unsigned char c : expression) {
        if (std::isspace(c)) {
            space = true;
            continue;
        }
        if (space && !result.empty() && word(result.back()) && word(c)) result += ' ';
        space = false;
        result += c;
    }
    if (!result.empty() && result.front() == '&') result.erase(0, 1);
    if (result.compare(0, 2, "::") == 0) result.erase(0, 2);
    // HIPRTC clients often explicitly cast integral template arguments.
    for (size_t pos = 0; (pos = result.find("(int)", pos)) != std::string::npos;) {
        if (pos && (result[pos - 1] == '<' || result[pos - 1] == ',') &&
            std::isdigit(static_cast<unsigned char>(result[pos + 5])))
            result.erase(pos, 5);
        else
            pos += 5;
    }
    return result;
}

bool ignored(std::string_view arg) {
    for (auto flag : {"-fPIC", "-munsafe-fp-atomics",
                      "-mno-unsafe-fp-atomics", "-mno-wavefrontsize64", "-mno-cumode",
                      "-mamdgpu-ieee", "-mno-amdgpu-ieee", "-fslp-vectorize", "-fno-slp-vectorize",
                      "-mcumode", "-mwavefrontsize64", "--fmad=false", "--fmad=true"})
        if (arg == flag) return true;
    for (std::string_view prefix : {"--offload-arch=", "--gpu-architecture=", "--hip-device-lib-path="})
        if (arg.size() > prefix.size() && arg.substr(0, prefix.size()) == prefix) return true;
    return false;
}
bool compilerFlag(std::string_view arg) {
    if (arg == "-fgpu-rdc" || arg == "-fno-gpu-rdc") return true;
    if (arg == "-w" || arg == "-Rpass=inline" || arg == "-ffp-contract=off" ||
        arg == "-ffp-contract=on" || arg == "-ffp-contract=fast" ||
        arg == "-ffp-contract=fast-honor-pragmas")
        return true;
    if (arg.substr(0, 2) == "-W") return arg.find(',') == std::string_view::npos;
    if (arg.substr(0, 2) != "-f") return false;
    arg.remove_prefix(2);
    if (arg.substr(0, 3) == "no-") arg.remove_prefix(3);
    for (auto flag : {"fast-math", "gpu-flush-denormals-to-zero",
                      "hip-fp32-correctly-rounded-divide-sqrt", "honor-infinities", "honor-nans",
                      "finite-math-only", "associative-math", "signed-zeros", "trapping-math"})
        if (arg == flag) return true;
    return false;
}
} // namespace

hiprtcResult hiprtcVersion(int* major, int* minor) {
    if (!major || !minor) return HIPRTC_ERROR_INVALID_INPUT;
    // hiprtcVersion reports the RTC interface version independently of HIP.
    *major = 9;
    *minor = 0;
    return HIPRTC_SUCCESS;
}

hiprtcResult hiprtcCreateProgram(hiprtcProgram* prog, const char* src, const char* name, int n,
                                 const char* const* headers, const char* const* names) try {
    if (!prog || !src || n < 0 || (n && (!headers || !names)))
        return HIPRTC_ERROR_INVALID_INPUT;
    auto program = std::make_unique<_hiprtcProgram>();
    program->name = name ? name : "kernel.hip";
    for (int i = 0; i < n; ++i) {
        if (!headers[i] || !names[i] || !*names[i])
            return HIPRTC_ERROR_INVALID_INPUT;
        std::string path(names[i]);
        if (path.front() == '/' || path.back() == '/' || path.find("//") != std::string::npos ||
            ("/" + path + "/").find("/../") != std::string::npos ||
            ("/" + path + "/").find("/./") != std::string::npos)
            return HIPRTC_ERROR_INVALID_INPUT;
        for (int j = 0; j < i; ++j)
            if (path == names[j])
                return HIPRTC_ERROR_INVALID_INPUT;
        program->headers.emplace_back(std::move(path), headers[i]);
    }
    program->source.append(src);
    *prog = program.release();
    return HIPRTC_SUCCESS;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcAddNameExpression(hiprtcProgram prog, const char* expression) try {
    if (!prog) return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!expression || !*expression) return HIPRTC_ERROR_INVALID_INPUT;
    if (!prog->code.empty()) return HIPRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION;
    auto key = normalize(expression);
    if (key.empty()) return HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
    for (const auto& name : prog->names)
        if (name.expression == key) return HIPRTC_SUCCESS;
    prog->names.push_back({std::move(key), {}});
    return HIPRTC_SUCCESS;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcGetLoweredName(hiprtcProgram prog, const char* expression, const char** lowered) try {
    if (!prog) return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!expression || !lowered) return HIPRTC_ERROR_INVALID_INPUT;
    if (prog->code.empty()) return HIPRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
    auto key = normalize(expression);
    for (const auto& name : prog->names) {
        if (name.expression == key) {
            *lowered = name.lowered.c_str();
            return HIPRTC_SUCCESS;
        }
    }
    return HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcCompileProgram(hiprtcProgram prog, int n, const char* const* options) try {
    if (!prog)
        return HIPRTC_ERROR_INVALID_PROGRAM;
    prog->code.clear();
    prog->log.clear();
    if (n < 0 || (n && !options))
        return HIPRTC_ERROR_INVALID_INPUT;
    std::vector<std::string> args;
    for (int i = 0; i < n; ++i) {
        if (!options[i]) return HIPRTC_ERROR_INVALID_OPTION;
        std::string arg(options[i]);
        if (arg.empty() || ignored(arg)) continue;
        if (arg.compare(0, 6, "--std=") == 0) arg.erase(0, 1);
        auto prefix = arg.substr(0, 2);
        if (prefix == "-I" || prefix == "-D" || prefix == "-U") {
            if (arg.size() == 2 && i + 1 < n && options[i + 1]) arg += options[++i];
            auto start = arg.find_first_not_of(" \t", 2);
            if (start == std::string::npos) return HIPRTC_ERROR_INVALID_OPTION;
            arg.erase(2, start - 2);
            // Resolve client paths before entering the private header directory.
            if (prefix == "-I") arg = "-I" + std::filesystem::absolute(arg.substr(2)).string();
        } else if (arg.compare(0, 8, "-include") == 0) {
            if (arg.size() == 8 && i + 1 < n && options[i + 1]) arg += options[++i];
            if (arg.size() == 8) return HIPRTC_ERROR_INVALID_OPTION;
        } else if (arg == "-mllvm") {
            // The value is a separate argument, which can itself look like an option.
            if (i + 1 == n || !options[i + 1] || !*options[i + 1]) return HIPRTC_ERROR_INVALID_OPTION;
            args.push_back(std::move(arg));
            arg = options[++i];
        } else if (arg.compare(0, 28, "--gpu-max-threads-per-block=") == 0) {
            if (arg.size() == 28 || arg.find_first_not_of("0123456789", 28) != std::string::npos)
                return HIPRTC_ERROR_INVALID_OPTION;
        } else if (prefix == "-O") {
            if (arg != "-O" && arg != "-Ofast" &&
                (arg.size() != 3 || !std::strchr("0123sgz", arg[2])))
                return HIPRTC_ERROR_INVALID_OPTION;
        } else if (arg.compare(0, 8, "-std=c++") && arg.compare(0, 10, "-std=gnu++") &&
                   !compilerFlag(arg)) {
            return HIPRTC_ERROR_INVALID_OPTION;
        }
        args.push_back(std::move(arg));
    }
    return compile(*prog, args);
} catch (const std::filesystem::filesystem_error& e) {
    prog->log = e.what();
    return HIPRTC_ERROR_INTERNAL_ERROR;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcDestroyProgram(hiprtcProgram* prog) {
    if (!prog) return HIPRTC_ERROR_INVALID_INPUT;
    if (!*prog)
        return HIPRTC_ERROR_INVALID_PROGRAM;
    delete *prog;
    *prog = nullptr;
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram prog, size_t* size) {
    if (!prog)
        return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!size)
        return HIPRTC_ERROR_INVALID_INPUT;
    // A warning-free compilation has no log, including no terminator.
    *size = prog->log.empty() ? 0 : prog->log.size() + 1;
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetProgramLog(hiprtcProgram prog, char* log) {
    if (!prog)
        return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!log)
        return HIPRTC_ERROR_INVALID_INPUT;
    if (!prog->log.empty()) std::memcpy(log, prog->log.c_str(), prog->log.size() + 1);
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetCodeSize(hiprtcProgram prog, size_t* size) {
    if (!size) return HIPRTC_ERROR_INVALID_INPUT;
    if (!prog || prog->code.empty() || prog->relocatable) return HIPRTC_ERROR_INVALID_PROGRAM;
    *size = prog->code.size() + 1;
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetCode(hiprtcProgram prog, char* code) {
    if (!code) return HIPRTC_ERROR_INVALID_INPUT;
    if (!prog || prog->code.empty() || prog->relocatable) return HIPRTC_ERROR_INVALID_PROGRAM;
    std::memcpy(code, prog->code.c_str(), prog->code.size() + 1);
    return HIPRTC_SUCCESS;
}
const char* hiprtcGetErrorString(hiprtcResult status) {
#define CASE(x)                                                                                    \
    case x:                                                                                        \
        return #x
    switch (status) {
        CASE(HIPRTC_SUCCESS);
        CASE(HIPRTC_ERROR_OUT_OF_MEMORY);
        CASE(HIPRTC_ERROR_PROGRAM_CREATION_FAILURE);
        CASE(HIPRTC_ERROR_INVALID_INPUT);
        CASE(HIPRTC_ERROR_INVALID_PROGRAM);
        CASE(HIPRTC_ERROR_INVALID_OPTION);
        CASE(HIPRTC_ERROR_COMPILATION);
        CASE(HIPRTC_ERROR_BUILTIN_OPERATION_FAILURE);
        CASE(HIPRTC_ERROR_LINKING);
        CASE(HIPRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION);
        CASE(HIPRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION);
        CASE(HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID);
        CASE(HIPRTC_ERROR_INTERNAL_ERROR);
    default:
        return nullptr;
    }
#undef CASE
}

// Self-contained SPIR-V bundles are linkable as-is. Native relocatable
// bitcode is binary and has no trailing NUL.
hiprtcResult hiprtcGetBitcodeSize(hiprtcProgram prog, size_t* size) {
    if (!size) return HIPRTC_ERROR_INVALID_INPUT; // Before reading a possibly invalid program.
    if (!prog || !prog->relocatable || prog->code.empty()) return hiprtcGetCodeSize(prog, size);
    *size = prog->code.size();
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetBitcode(hiprtcProgram prog, char* code) {
    if (!code) return HIPRTC_ERROR_INVALID_INPUT;
    if (!prog || !prog->relocatable || prog->code.empty()) return hiprtcGetCode(prog, code);
    std::memcpy(code, prog->code.data(), prog->code.size());
    return HIPRTC_SUCCESS;
}

namespace aurora {
hipError_t recordError(hipError_t error);
hipError_t validateJitOptions(unsigned count, hipJitOption* options, void** values);
bool linkBundles(const std::vector<std::string>& inputs, std::string& output);
}

namespace {
struct Link {
    std::vector<std::string> inputs;
    std::string output;
};
std::mutex linkMutex;
std::map<hiprtcLinkState, Link> links;

hiprtcResult linkOptions(unsigned count, hiprtcJIT_option* options, void** values) {
    if (count && (!options || !values)) return HIPRTC_ERROR_INVALID_INPUT;
    return aurora::validateJitOptions(count, options, values) ? HIPRTC_ERROR_INVALID_OPTION
                                                               : HIPRTC_SUCCESS;
}

hiprtcResult validateInput(hiprtcLinkState state, hiprtcJITInputType type, unsigned count,
                           hiprtcJIT_option* options, void** values) {
    if (type != hipJitInputLLVMBitcode && type != hipJitInputLLVMBundledBitcode &&
        type != hipJitInputObject && type != hipJitInputSpirv)
        return HIPRTC_ERROR_INVALID_INPUT;
    std::lock_guard guard(linkMutex);
    auto it = links.find(state);
    if (it == links.end() || !it->second.output.empty()) return HIPRTC_ERROR_INVALID_INPUT;
    return linkOptions(count, options, values);
}

hiprtcResult addInput(hiprtcLinkState state, std::string input) {
    if (!input.empty() && input.back() == '\0') input.pop_back();
    if (input.empty() || input.find('\0') != std::string::npos)
        return HIPRTC_ERROR_INVALID_INPUT;
    // File I/O and copying the caller's bytes take place outside the lock.
    std::lock_guard guard(linkMutex);
    auto it = links.find(state);
    if (it == links.end() || !it->second.output.empty()) return HIPRTC_ERROR_INVALID_INPUT;
    it->second.inputs.push_back(std::move(input));
    return HIPRTC_SUCCESS;
}
} // namespace

hiprtcResult hiprtcLinkCreate(unsigned count, hiprtcJIT_option* options, void** values,
                              hiprtcLinkState* state) try {
    if (!state) return HIPRTC_ERROR_INVALID_INPUT;
    if (auto rc = linkOptions(count, options, values)) return rc;
    auto handle = aurora::newHandle<hiprtcLinkState>();
    std::lock_guard guard(linkMutex);
    links.try_emplace(handle);
    *state = handle;
    return HIPRTC_SUCCESS;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcLinkAddData(hiprtcLinkState state, hiprtcJITInputType type, void* image,
                               size_t size, const char*, unsigned count,
                               hiprtcJIT_option* options, void** values) try {
    if (!image || !size || size > std::string().max_size()) return HIPRTC_ERROR_INVALID_INPUT;
    if (auto rc = validateInput(state, type, count, options, values)) return rc;
    return addInput(state, std::string(static_cast<const char*>(image), size));
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcLinkAddFile(hiprtcLinkState state, hiprtcJITInputType type, const char* path,
                               unsigned count, hiprtcJIT_option* options, void** values) try {
    if (!path || !*path) return HIPRTC_ERROR_INVALID_INPUT;
    if (auto rc = validateInput(state, type, count, options, values)) return rc;
    File file(std::fopen(path, "rb"), std::fclose);
    std::string input;
    if (!file || !readFile(file.get(), input)) return HIPRTC_ERROR_PROGRAM_CREATION_FAILURE;
    return addInput(state, std::move(input));
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcLinkComplete(hiprtcLinkState state, void** image, size_t* size) try {
    if (!image) return HIPRTC_ERROR_INVALID_INPUT;
    std::lock_guard guard(linkMutex);
    auto it = links.find(state);
    if (it == links.end()) return HIPRTC_ERROR_INVALID_INPUT;
    auto& link = it->second;
    if (link.output.empty()) {
        std::string output;
        if (!aurora::linkBundles(link.inputs, output)) return HIPRTC_ERROR_LINKING;
        link.output.swap(output);
        link.inputs.clear();
    }
    *image = link.output.data();
    if (size) *size = link.output.size() + 1;
    return HIPRTC_SUCCESS;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcLinkDestroy(hiprtcLinkState state) {
    std::lock_guard guard(linkMutex);
    return links.erase(state) ? HIPRTC_SUCCESS : HIPRTC_ERROR_INVALID_INPUT;
}

// The driver linker accepts the same images as HIPRTC but reports HIP errors.
namespace {
hipError_t linkError(hiprtcResult rc) {
    switch (rc) {
    case HIPRTC_SUCCESS: return hipSuccess;
    case HIPRTC_ERROR_OUT_OF_MEMORY: return aurora::recordError(hipErrorOutOfMemory);
    case HIPRTC_ERROR_LINKING: return aurora::recordError(hipErrorInvalidImage);
    case HIPRTC_ERROR_PROGRAM_CREATION_FAILURE: return aurora::recordError(hipErrorInvalidConfiguration);
    default: return aurora::recordError(hipErrorInvalidValue);
    }
}
hiprtcLinkState linkHandle(hipLinkState_t state) { return reinterpret_cast<hiprtcLinkState>(state); }
bool validLink(hipLinkState_t state) {
    std::lock_guard guard(linkMutex);
    return links.count(linkHandle(state));
}
} // namespace

hipError_t hipLinkCreate(unsigned count, hipJitOption* options, void** values, hipLinkState_t* state) {
    if (!state || (count && (!options || !values))) return aurora::recordError(hipErrorInvalidValue);
    // Register, target and cache options select CUDA code generation. Reject
    // them before reading any value, since their arrays may be shorter.
    for (unsigned i = 0; i < count; ++i) {
        switch (options[i]) {
        case hipJitOptionWallTime:
        case hipJitOptionInfoLogBuffer:
        case hipJitOptionInfoLogBufferSizeBytes:
        case hipJitOptionErrorLogBuffer:
        case hipJitOptionErrorLogBufferSizeBytes:
        case hipJitOptionOptimizationLevel:
        case hipJitOptionGenerateDebugInfo:
        case hipJitOptionLogVerbose:
        case hipJitOptionIRtoISAOptExt:
        case hipJitOptionIRtoISAOptCountExt: break;
        default: return aurora::recordError(hipErrorInvalidValue);
        }
    }
    hiprtcLinkState handle{};
    if (auto rc = linkError(hiprtcLinkCreate(count, options, values, &handle))) return rc;
    *state = reinterpret_cast<hipLinkState_t>(handle);
    return hipSuccess;
}
hipError_t hipLinkAddData(hipLinkState_t state, hipJitInputType type, void* image, size_t size,
                          const char* name, unsigned count, hipJitOption* options, void** values) {
    if (!validLink(state)) return aurora::recordError(hipErrorInvalidHandle);
    return linkError(hiprtcLinkAddData(linkHandle(state), type, image, size, name, count, options, values));
}
hipError_t hipLinkAddFile(hipLinkState_t state, hipJitInputType type, const char* path,
                          unsigned count, hipJitOption* options, void** values) {
    if (!validLink(state)) return aurora::recordError(hipErrorInvalidHandle);
    return linkError(hiprtcLinkAddFile(linkHandle(state), type, path, count, options, values));
}
hipError_t hipLinkComplete(hipLinkState_t state, void** image, size_t* size) {
    if (!image || !size) return aurora::recordError(hipErrorInvalidValue);
    if (!validLink(state)) return aurora::recordError(hipErrorInvalidHandle);
    return linkError(hiprtcLinkComplete(linkHandle(state), image, size));
}
hipError_t hipLinkDestroy(hipLinkState_t state) {
    if (!validLink(state)) return aurora::recordError(hipErrorInvalidHandle);
    return linkError(hiprtcLinkDestroy(linkHandle(state)));
}
