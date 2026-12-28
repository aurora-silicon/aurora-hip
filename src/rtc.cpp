// HIPRTC delegates to the same source translator as hipcc. Anonymous files
// avoid pipe deadlock when large shader bundles and diagnostics arrive together.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hiprtc.h>
#include <memory>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

struct _hiprtcProgram {
    std::string source, name, code, log;
    struct Name { std::string expression, argument, lowered; };
    std::vector<Name> names;
    int headers{};
};

namespace {
using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
bool readFile(FILE* file, std::string& result) {
    std::rewind(file);
    char buffer[4096];
    while (auto n = std::fread(buffer, 1, sizeof(buffer), file))
        result.append(buffer, n);
    return !std::ferror(file);
}
hiprtcResult compile(_hiprtcProgram& program, std::vector<char*>& argv) {
    File input(std::tmpfile(), std::fclose), output(std::tmpfile(), std::fclose),
        errors(std::tmpfile(), std::fclose);
    if (!input || !output || !errors)
        return HIPRTC_ERROR_INTERNAL_ERROR;
    if (std::fwrite(program.source.data(), 1, program.source.size(), input.get()) !=
        program.source.size())
        return HIPRTC_ERROR_INTERNAL_ERROR;
    std::rewind(input.get());
    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions))
        return HIPRTC_ERROR_INTERNAL_ERROR;
    const char* tool = std::getenv("AURORA_HIPRTC_COMPILER");
    if (!tool || !*tool)
        tool = "hiprtc-compile";
    argv.front() = const_cast<char*>(tool);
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
        return HIPRTC_ERROR_COMPILATION;
    }
    std::string bundle;
    if (!readFile(output.get(), bundle))
        return HIPRTC_ERROR_INTERNAL_ERROR;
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
} // namespace
hiprtcResult hiprtcCreateProgram(hiprtcProgram* prog, const char* src, const char* name, int n,
                                 const char** headers, const char** names) try {
    if (!prog || !src || n < 0 || (n && (!headers || !names)))
        return HIPRTC_ERROR_INVALID_INPUT;
    auto program = std::make_unique<_hiprtcProgram>();
    program->name = name ? name : "kernel.hip";
    program->headers = n;
    // Inputs are C strings, so NUL separates virtual files without a
    // quoting convention or a command-line size limit for header contents.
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
        program->source.append(path).push_back(0);
        program->source.append(headers[i]).push_back(0);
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
    for (const auto& name : prog->names)
        if (name.expression == expression) return HIPRTC_SUCCESS;
    prog->names.push_back({expression, std::string("--name=") + expression, {}});
    return HIPRTC_SUCCESS;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcGetLoweredName(hiprtcProgram prog, const char* expression, const char** lowered) {
    if (!prog) return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!expression || !lowered) return HIPRTC_ERROR_INVALID_INPUT;
    if (prog->code.empty()) return HIPRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION;
    for (const auto& name : prog->names) {
        if (name.expression == expression) {
            *lowered = name.lowered.c_str();
            return HIPRTC_SUCCESS;
        }
    }
    return HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID;
}

hiprtcResult hiprtcCompileProgram(hiprtcProgram prog, int n, const char** options) try {
    if (!prog)
        return HIPRTC_ERROR_INVALID_PROGRAM;
    prog->code.clear();
    prog->log.clear();
    if (n < 0 || (n && !options))
        return HIPRTC_ERROR_INVALID_INPUT;
    std::vector<char*> args{nullptr};
    std::string count = "--headers=" + std::to_string(prog->headers);
    args.push_back(count.data());
    for (auto& name : prog->names)
        args.push_back(name.argument.data());
    for (int i = 0; i < n; ++i) {
        const char* option = options[i];
        if (!option)
            return HIPRTC_ERROR_INVALID_OPTION;
        if (!std::strcmp(option, "--std=c++17") || !std::strcmp(option, "-std=c++17"))
            continue;
        if ((std::strncmp(option, "-D", 2) && std::strncmp(option, "-U", 2)) || !option[2])
            return HIPRTC_ERROR_INVALID_OPTION;
        args.push_back(const_cast<char*>(option));
    }
    args.push_back(nullptr);
    return compile(*prog, args);
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcDestroyProgram(hiprtcProgram* prog) {
    if (!prog || !*prog)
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
    if (!prog || prog->code.empty())
        return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!size)
        return HIPRTC_ERROR_INVALID_INPUT;
    *size = prog->code.size() + 1;
    return HIPRTC_SUCCESS;
}
hiprtcResult hiprtcGetCode(hiprtcProgram prog, char* code) {
    if (!prog || prog->code.empty())
        return HIPRTC_ERROR_INVALID_PROGRAM;
    if (!code)
        return HIPRTC_ERROR_INVALID_INPUT;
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
        CASE(HIPRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION);
        CASE(HIPRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION);
        CASE(HIPRTC_ERROR_NAME_EXPRESSION_NOT_VALID);
        CASE(HIPRTC_ERROR_INTERNAL_ERROR);
    default:
        return "HIPRTC_ERROR_UNKNOWN";
    }
#undef CASE
}
