// HIPRTC modules stay loaded for the lifetime of compiled graphs (including
// captured replays). Only the GIL-owning Python entry points access this cache.
#include "jit_launch.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <pybind11/stl.h>
#include <sstream>
#include <torch/csrc/autograd/python_variable.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ta {
namespace py = pybind11;
hipStream_t stream();
void check(hipError_t);

namespace {
constexpr size_t max_args = 64;
struct Kernel {
    hipFunction_t fn;
    std::string layout;
};
std::vector<Kernel> kernels;
std::unordered_map<std::string, size_t> cache;

void rtc(hiprtcResult result) {
    TORCH_CHECK(result == HIPRTC_SUCCESS, "Aurora HIPRTC: ", hiprtcGetErrorString(result));
}

struct Program {
    hiprtcProgram p = nullptr;
    ~Program() {
        if (p)
            hiprtcDestroyProgram(&p);
    }
};

// hipModuleLaunchKernel has no argument count and memcpy's the size from
// the bundle. Validate once so a malformed call cannot overread stack slots.
std::string signature(const std::string& code, const std::string& name) {
    std::istringstream lines(code);
    std::string version, line;
    std::getline(lines, version);
    while (std::getline(lines, line)) {
        std::istringstream fields(line);
        std::string symbol, layout;
        if (!(fields >> symbol >> layout) || symbol != name)
            continue;
        if (version == "AURORA_HIP_9") {
            // Skip static bytes through globals, then read the BDA descriptor.
            std::string field;
            for (int i = 0; i < 10; ++i)
                fields >> field;
            int bda;
            TORCH_CHECK(fields >> bda, "Invalid Aurora kernel header");
            if (bda) {
                for (int i = 0; i < 4; ++i)
                    fields >> field;
                std::string specs;
                TORCH_CHECK(fields >> specs, "Invalid Aurora argument descriptors");
                layout.clear();
                if (specs != "-") {
                    std::istringstream args(specs);
                    while (std::getline(args, field, ',')) {
                        unsigned offset, size, pointer;
                        TORCH_CHECK(
                            std::sscanf(field.c_str(), "%u:%u:%u", &offset, &size, &pointer) == 3 &&
                                (size == 8 || size == 4),
                            "Unsupported JIT parameter ", field);
                        layout += pointer ? 'p' : size == 8 ? 'q' : 's';
                    }
                }
            }
        }
        if (layout == "-")
            layout.clear();
        TORCH_CHECK(layout.size() <= max_args &&
                        layout.find_first_not_of("pqs") == std::string::npos,
                    "Unsupported JIT argument layout: ", layout);
        return layout;
    }
    TORCH_CHECK(false, "No HIPRTC kernel named ", name);
}

size_t compile(const std::string& source, const std::string& name,
               const std::vector<std::string>& opts) {
    std::string key;
    auto append = [&](const std::string& part) {
        TORCH_CHECK(part.find('\0') == std::string::npos, "Embedded NUL in JIT input");
        key.append(part).push_back('\0');
    };
    append(name);
    append(source);
    for (auto& opt : opts)
        append(opt);
    if (auto it = cache.find(key); it != cache.end())
        return it->second;

    // rtc.cpp already searches relative to libaurora_hip and on PATH.
    const char* tool = std::getenv("AURORA_HIPRTC_COMPILER");
    if (!tool || !*tool) {
        if (auto prefix = std::getenv("AURORA_HIP_PREFIX"); prefix && *prefix) {
            auto path = std::string(prefix) + "/bin/hiprtc-compile";
            if (!access(path.c_str(), X_OK))
                setenv("AURORA_HIPRTC_COMPILER", path.c_str(), 1);
        }
    }
    Program prog;
    rtc(hiprtcCreateProgram(&prog.p, source.c_str(), "torch_fused.hip", 0, nullptr, nullptr));
    std::vector<const char*> flags;
    for (auto& opt : opts)
        flags.push_back(opt.c_str());
    auto status = hiprtcCompileProgram(prog.p, flags.size(), flags.data());
    size_t bytes = 0;
    if (status != HIPRTC_SUCCESS) {
        rtc(hiprtcGetProgramLogSize(prog.p, &bytes));
        std::string log(bytes, '\0');
        if (bytes)
            rtc(hiprtcGetProgramLog(prog.p, log.data()));
        TORCH_CHECK(false, "HIPRTC ", name, ": ", hiprtcGetErrorString(status), "\n", log.c_str());
    }
    rtc(hiprtcGetCodeSize(prog.p, &bytes));
    std::string code(bytes, '\0');
    rtc(hiprtcGetCode(prog.p, code.data()));
    Kernel k{nullptr, signature(code, name)};
    hipModule_t mod;
    check(hipModuleLoadData(&mod, code.c_str()));
    if (auto err = hipModuleGetFunction(&k.fn, mod, name.c_str())) {
        hipModuleUnload(mod);
        check(err);
    }
    kernels.push_back(std::move(k));
    return cache.emplace(std::move(key), kernels.size()).first->second;
}

using Dim = std::array<unsigned, 3>;
void launch(PyTypeObject* tensor, size_t handle, Dim grid, Dim block, unsigned shared,
            py::list args) {
    TORCH_CHECK(handle && handle <= kernels.size(), "Invalid Aurora kernel handle");
    const Kernel& k = kernels[handle - 1];
    TORCH_CHECK(args.size() == k.layout.size(), "Expected ", k.layout.size(), " kernel arguments");
    union Slot {
        void* ptr;
        int64_t integer;
        float real;
    } slots[max_args];
    void* params[max_args];
    for (size_t i = 0; i < args.size(); ++i) {
        auto* arg = PyList_GET_ITEM(args.ptr(), i);
        if (k.layout[i] == 'p') {
            TORCH_CHECK(PyObject_TypeCheck(arg, tensor), "Expected tensor at index ", i);
            const auto& t = THPVariable_Unpack(arg);
            TORCH_CHECK(t.device().type() == at::kPrivateUse1, "Expected an Aurora tensor");
            slots[i].ptr = t.data_ptr();
        } else if (PyFloat_Check(arg) && k.layout[i] == 's') {
            slots[i].real = static_cast<float>(PyFloat_AS_DOUBLE(arg));
        } else {
            TORCH_CHECK(PyLong_Check(arg), "Expected integer kernel argument at index ", i);
            slots[i].integer = PyLong_AsLongLong(arg);
            if (PyErr_Occurred())
                throw py::error_already_set();
        }
        params[i] = &slots[i];
    }
    check(hipModuleLaunchKernel(k.fn, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                                shared, stream(), args.empty() ? nullptr : params, nullptr));
}
} // namespace

void register_jit_module(py::module_& m) {
    m.def("jit_compile", &compile, py::arg("source"), py::arg("kernel_name"),
          py::arg("extra_opts") = std::vector<std::string>{});
    auto tensor = py::module_::import("torch").attr("Tensor").cast<py::object>();
    m.def(
        "jit_launch",
        [tensor](size_t handle, Dim grid, Dim block, unsigned shared, py::list args) {
            launch(reinterpret_cast<PyTypeObject*>(tensor.ptr()), handle, grid, block, shared,
                   args);
        },
        py::arg("handle"), py::arg("grid"), py::arg("block"), py::arg("shared_bytes"),
        py::arg("args"));
}
} // namespace ta
