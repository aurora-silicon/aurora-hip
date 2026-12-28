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

struct _hiprtcProgram {
    std::string source, name, code, log;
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
hiprtcResult compile(_hiprtcProgram& program) {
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
    char* argv[] = {const_cast<char*>(tool), nullptr};
    pid_t pid;
    int error = posix_spawn_file_actions_adddup2(&actions, fileno(input.get()), 0);
    if (!error)
        error = posix_spawn_file_actions_adddup2(&actions, fileno(output.get()), 1);
    if (!error)
        error = posix_spawn_file_actions_adddup2(&actions, fileno(errors.get()), 2);
    if (!error)
        error = posix_spawnp(&pid, tool, &actions, nullptr, argv, environ);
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
    if (!readFile(output.get(), bundle) || bundle.find("AURORA_HIP_1\n") != 0)
        return HIPRTC_ERROR_INTERNAL_ERROR;
    program.code.swap(bundle);
    return HIPRTC_SUCCESS;
}
} // namespace
hiprtcResult hiprtcCreateProgram(hiprtcProgram* prog, const char* src, const char* name, int n,
                                 const char**, const char**) try {
    if (!prog || !src || n != 0)
        return HIPRTC_ERROR_INVALID_INPUT;
    *prog = new _hiprtcProgram{src, name ? name : "kernel.hip", {}, {}};
    return HIPRTC_SUCCESS;
} catch (const std::bad_alloc&) {
    return HIPRTC_ERROR_OUT_OF_MEMORY;
}

hiprtcResult hiprtcCompileProgram(hiprtcProgram prog, int n, const char** options) try {
    if (!prog)
        return HIPRTC_ERROR_INVALID_PROGRAM;
    prog->code.clear();
    prog->log.clear();
    if (n < 0 || (n && !options))
        return HIPRTC_ERROR_INVALID_INPUT;
    for (int i = 0; i < n; ++i)
        if (!options[i] || std::strcmp(options[i], "--std=c++17"))
            return HIPRTC_ERROR_INVALID_OPTION;
    return compile(*prog);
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
        CASE(HIPRTC_ERROR_INTERNAL_ERROR);
    default:
        return "HIPRTC_ERROR_UNKNOWN";
    }
#undef CASE
}
