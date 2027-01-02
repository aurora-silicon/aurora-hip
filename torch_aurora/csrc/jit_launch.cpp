// HIPRTC modules stay loaded for the lifetime of compiled graphs (including
// captured replays). Only the GIL-owning Python entry points access this cache.
#include "jit_launch.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <pybind11/stl.h>
#include <sstream>
#include <string_view>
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

namespace fs = std::filesystem;
uint64_t disk_hits = 0, disk_misses = 0;

const char* env(const char* name) {
    const char* value = std::getenv(name);
    return value && *value ? value : nullptr;
}

fs::path cache_dir() {
    if (auto enabled = env("AURORA_JIT_CACHE"); enabled && std::string_view(enabled) == "0")
        return {};
    if (auto dir = env("AURORA_JIT_CACHE_DIR"))
        return dir;
    if (auto xdg = env("XDG_CACHE_HOME"))
        return fs::path(xdg) / "aurora-hip/jit";
    if (auto home = env("HOME"))
        return fs::path(home) / ".cache/aurora-hip/jit";
    return {};
}

// Match rtc.cpp's installed SDK search without invoking the compiler. If
// we cannot identify the helper, leave compilation to HIPRTC without caching.
fs::path compiler_path() {
    auto executable = [](const fs::path& p) {
        std::error_code ec;
        return fs::is_regular_file(p, ec) && !access(p.c_str(), X_OK);
    };
    const char* tool = env("AURORA_HIPRTC_COMPILER");
    if (!tool) {
        if (auto prefix = env("AURORA_HIP_PREFIX")) {
            auto path = fs::path(prefix) / "bin/hiprtc-compile";
            if (executable(path)) {
                setenv("AURORA_HIPRTC_COMPILER", path.c_str(), 1);
                return path;
            }
        }
        Dl_info info{};
        std::error_code ec;
        std::vector<fs::path> roots;
        if (dladdr(reinterpret_cast<void*>(&hiprtcCompileProgram), &info) && info.dli_fname)
            roots.push_back(fs::path(info.dli_fname).parent_path());
        if (auto exe = fs::read_symlink("/proc/self/exe", ec); !ec)
            roots.push_back(exe.parent_path());
        for (auto& root : roots)
            for (auto dir : {".", "../bin", "../tools", "tools"}) {
                auto path = root / dir / "hiprtc-compile";
                if (executable(path))
                    return path;
            }
        tool = "hiprtc-compile";
    }
    if (fs::path(tool).has_parent_path())
        return tool;
    if (auto paths = env("PATH")) {
        std::istringstream dirs(paths);
        std::string dir;
        while (std::getline(dirs, dir, ':'))
            if (auto path = fs::path(dir) / tool; executable(path))
                return path;
    }
    return {};
}

uint64_t hash_bytes(std::string_view bytes, uint64_t hash = 14695981039346656037ULL) {
    for (unsigned char c : bytes)
        hash = (hash ^ c) * 1099511628211ULL;
    return hash;
}

fs::path cache_file(const fs::path& tool, const std::string& key) {
    auto dir = cache_dir();
    std::error_code ec;
    auto stamp = fs::last_write_time(tool, ec);
    if (dir.empty() || ec)
        return {};
    std::ostringstream tag;
    tag << "aurora-jit-v1:" << tool << ':' << stamp.time_since_epoch().count();
    for (auto helper : {"hipvk.py", "hip_clang_spv.py", "hip_spv_ir.py", "hip_spv_wmma.py",
                        "hip_spv_recursion.py"}) {
        auto time = fs::last_write_time(tool.parent_path() / helper, ec);
        if (!ec)
            tag << ':' << helper << ':' << time.time_since_epoch().count();
    }
    return dir / (std::to_string(hash_bytes(key, hash_bytes(tag.str()))) + ".bundle");
}

// Keep a checksum after the HIPRTC terminating NUL. Reject a damaged file
// before the module loader sees any shader bytes or argument descriptors.
std::string read_bundle(const fs::path& file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    std::streamoff size = in.tellg();
    uint64_t checksum;
    if (size <= std::streamoff(sizeof(checksum)) || size > 64 * 1024 * 1024)
        return {};
    std::string code(size - sizeof(checksum), '\0');
    in.seekg(0);
    if (!in.read(code.data(), code.size()) ||
        !in.read(reinterpret_cast<char*>(&checksum), sizeof(checksum)) || code.back() != '\0' ||
        hash_bytes(code) != checksum)
        return {};
    return code;
}

void write_bundle(const fs::path& file, const std::string& code) {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    if (ec)
        return;
    auto tmp = file.string() + ".tmp." + std::to_string(getpid());
    FILE* out = std::fopen(tmp.c_str(), "wbx");
    if (!out)
        return;
    uint64_t checksum = hash_bytes(code);
    bool ok = std::fwrite(code.data(), 1, code.size(), out) == code.size() &&
              std::fwrite(&checksum, sizeof(checksum), 1, out) == 1;
    if (std::fclose(out) || !ok || std::rename(tmp.c_str(), file.c_str()))
        std::remove(tmp.c_str());
}

std::string compile_bundle(const std::string& source, const std::string& name,
                           const std::vector<std::string>& opts) {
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
    return code;
}

Kernel load_kernel(const std::string& code, const std::string& name) {
    Kernel k{nullptr, signature(code, name)};
    hipModule_t mod;
    check(hipModuleLoadData(&mod, code.c_str()));
    if (auto err = hipModuleGetFunction(&k.fn, mod, name.c_str())) {
        hipModuleUnload(mod);
        check(err);
    }
    return k;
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

    auto file = cache_file(compiler_path(), key);
    if (!file.empty()) {
        auto code = read_bundle(file);
        if (!code.empty()) {
            try {
                kernels.push_back(load_kernel(code, name));
                ++disk_hits;
                return cache.emplace(std::move(key), kernels.size()).first->second;
            } catch (const c10::Error&) {
                // A stale or incompatible module is a miss. Retry from source.
                hipGetLastError();
            }
        }
        ++disk_misses;
    }
    auto code = compile_bundle(source, name, opts);
    kernels.push_back(load_kernel(code, name));
    if (!file.empty())
        write_bundle(file, code);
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
// Cache the argument layout, never tensor references. Dynamo can reuse a
// graph for a different batch, stride or storage offset. Fall back to the
// Python indexer on a mismatch, including misaligned vector loads.
struct TensorSpec {
    std::vector<int64_t> sizes, strides;
    at::ScalarType type;
    explicit TensorSpec(const at::Tensor& t)
        : sizes(t.sizes().vec()), strides(t.strides().vec()), type(t.scalar_type()) {}
    bool matches(const at::Tensor& t, bool packed) const {
        return t.device().type() == at::kPrivateUse1 && t.scalar_type() == type &&
               t.sizes().equals(sizes) && t.strides().equals(strides) &&
               (!packed || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0);
    }
};

py::object plan(PyTypeObject* tensor, size_t handle, unsigned blocks, py::tuple args,
                py::list results, py::list scalars, bool packed) {
    std::vector<TensorSpec> inputs;
    for (auto t : args) {
        TORCH_CHECK(PyObject_TypeCheck(t.ptr(), tensor), "Expected tensor");
        inputs.emplace_back(THPVariable_Unpack(t.ptr()));
    }
    // The extension links libtorch without libtorch_python. Reuse the Python
    // allocation recipe to wrap each new output in the current interpreter.
    py::object empty = py::module_::import("torch").attr("empty");
    std::vector<std::pair<py::tuple, py::dict>> outputs;
    for (auto t : results) {
        py::dict options;
        options["device"] = t.attr("device");
        options["dtype"] = t.attr("dtype");
        outputs.emplace_back(py::make_tuple(t.attr("shape")), options);
    }
    return py::cpp_function([=](py::tuple actual) -> py::object {
        if (actual.size() != inputs.size())
            return py::none();
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto* arg = PyTuple_GET_ITEM(actual.ptr(), i);
            if (!PyObject_TypeCheck(arg, tensor) ||
                !inputs[i].matches(THPVariable_Unpack(arg), packed))
                return py::none();
        }
        py::list params(actual);
        py::tuple values(outputs.size());
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& [shape, options] = outputs[i];
            values[i] = empty(*shape, **options);
            params.append(values[i]);
        }
        for (auto s : scalars)
            params.append(s);
        launch(tensor, handle, {blocks, 1, 1}, {256, 1, 1}, 0, params);
        return values;
    });
}
} // namespace

void register_jit_module(py::module_& m) {
    m.def("jit_cache_stats", [] {
        py::dict stats;
        stats["disk_cache_hits"] = disk_hits;
        stats["disk_cache_misses"] = disk_misses;
        return stats;
    });
    m.def("jit_compile", &compile, py::arg("source"), py::arg("kernel_name"),
          py::arg("extra_opts") = std::vector<std::string>{});
    auto tensor = py::module_::import("torch").attr("Tensor").cast<py::object>();
    m.def("jit_plan", [tensor](size_t handle, unsigned blocks, py::tuple args, py::list results,
                               py::list scalars, bool packed) {
        return plan(reinterpret_cast<PyTypeObject*>(tensor.ptr()), handle, blocks, args, results,
                    scalars, packed);
    });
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
