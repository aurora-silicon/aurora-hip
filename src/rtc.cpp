// HIPRTC delegates to the same source translator as hipcc. Anonymous files
// avoid pipe deadlock when large shader bundles and diagnostics arrive together.
#include "handles.hpp"
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
                 const std::string& source, std::string& result, const char* cwd = nullptr) {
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
    if (!error && cwd)
        error = posix_spawn_file_actions_addchdir_np(&actions, cwd);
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
        return HIPRTC_ERROR_COMPILATION;
    }
    return readFile(output.get(), result) ? HIPRTC_SUCCESS : HIPRTC_ERROR_INTERNAL_ERROR;
}

// The translator accepts a fixed preprocessor dialect. Run the host preprocessor
// first when options or headers need it, retaining the private include tree.
hiprtcResult preprocess(_hiprtcProgram& program, std::vector<std::string>& options,
                        std::string& source) {
    namespace fs = std::filesystem;
    struct Directory {
        std::string path;
        ~Directory() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };
    Directory dir{(fs::absolute(fs::temp_directory_path()) / "hiprtc-XXXXXX").string()};
    if (!mkdtemp(dir.path.data())) {
        dir.path.clear();
        return HIPRTC_ERROR_INTERNAL_ERROR;
    }
    for (const auto& [name, contents] : program.headers) {
        auto path = fs::path(dir.path) / name;
        fs::create_directories(path.parent_path());
        std::ofstream header(path);
        header << contents;
        header.close();
        if (!header) return HIPRTC_ERROR_INTERNAL_ERROR;
    }
    std::vector<std::string> args{"c++", "-E", "-P", "-x", "c++", "-std=c++17", "-nostdinc",
                                  "-I" + dir.path, "-D__HIPCC_RTC__=1"};
    args.insert(args.end(), options.begin(), options.end());
    args.push_back("-");
    return run(program, args, program.source, source, dir.path.c_str());
}

hiprtcResult compile(_hiprtcProgram& program, std::vector<std::string>& options) {
    std::string source;
    const bool preprocessFirst = !options.empty() || !program.headers.empty();
    if (preprocessFirst) {
        if (auto rc = preprocess(program, options, source)) return rc;
    }
    const char* tool = std::getenv("AURORA_HIPRTC_COMPILER");
    std::vector<std::string> args{tool && *tool ? tool : "hiprtc-compile", "--headers=0"};
    for (const auto& name : program.names) args.push_back("--name=" + name.expression);
    std::string bundle;
    if (auto rc = run(program, args, preprocessFirst ? source : program.source, bundle)) return rc;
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
    if (bundle.find("AURORA_HIP_6\n") != 0 && bundle.find("AURORA_HIP_7\n") != 0)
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
    for (auto flag : {"-fgpu-rdc", "-ffast-math", "-w", "-Wall", "-Werror", "-fPIC",
                      "-mcumode", "-mwavefrontsize64", "--fmad=false", "--fmad=true"})
        if (arg == flag) return true;
    for (std::string_view prefix : {"--offload-arch=", "--gpu-architecture=", "--hip-device-lib-path="})
        if (arg.size() > prefix.size() && arg.substr(0, prefix.size()) == prefix) return true;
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
        if (ignored(arg)) continue;
        if (arg.compare(0, 6, "--std=") == 0) arg.erase(0, 1);
        auto prefix = arg.substr(0, 2);
        if (prefix == "-I" || prefix == "-D" || prefix == "-U") {
            if (arg.size() == 2 && i + 1 < n && options[i + 1]) arg += options[++i];
            auto start = arg.find_first_not_of(" \t", 2);
            if (start == std::string::npos) return HIPRTC_ERROR_INVALID_OPTION;
            arg.erase(2, start - 2);
            // Resolve client paths before entering the private header directory.
            if (prefix == "-I") arg = "-I" + std::filesystem::absolute(arg.substr(2)).string();
        } else if (prefix == "-O") {
            if (arg != "-O" && arg != "-Ofast" &&
                (arg.size() != 3 || !std::strchr("0123sgz", arg[2])))
                return HIPRTC_ERROR_INVALID_OPTION;
        } else if (arg.compare(0, 8, "-std=c++") && arg.compare(0, 10, "-std=gnu++")) {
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
    *size = prog->log.size() + 1;
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetProgramLog(hiprtcProgram prog, char* log) {
    if (!prog)
        return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!log)
        return HIPRTC_ERROR_INVALID_INPUT;
    std::memcpy(log, prog->log.c_str(), prog->log.size() + 1);
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetCodeSize(hiprtcProgram prog, size_t* size) {
    if (!size) return HIPRTC_ERROR_INVALID_INPUT;
    if (!prog || prog->code.empty()) return HIPRTC_ERROR_INVALID_PROGRAM;
    *size = prog->code.size() + 1;
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetCode(hiprtcProgram prog, char* code) {
    if (!code) return HIPRTC_ERROR_INVALID_INPUT;
    if (!prog || prog->code.empty()) return HIPRTC_ERROR_INVALID_PROGRAM;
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

// Aurora emits independently executable SPIR-V kernels. The linkable object
// and the loadable image therefore have the same NUL-terminated representation.
hiprtcResult hiprtcGetBitcodeSize(hiprtcProgram prog, size_t* size) {
    return hiprtcGetCodeSize(prog, size);
}
hiprtcResult hiprtcGetBitcode(hiprtcProgram prog, char* code) {
    return hiprtcGetCode(prog, code);
}

namespace aurora {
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
