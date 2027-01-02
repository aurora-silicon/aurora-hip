// PyTorch has one logical device. Use an explicit HIP stream even for
// stream id zero because the legacy HIP stream cannot capture graphs.
#include <ATen/ATen.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <hip/hip_runtime.h>
namespace ta {
using namespace c10;
const Device dev(kPrivateUse1, 0);
void check(hipError_t e) {
    TORCH_CHECK(e == hipSuccess, "Aurora HIP: ", hipGetErrorString(e), " (", int(e), ")");
}
void register_allocator();
void record_stream(const DataPtr &, hipStream_t);
void resize_storage(const Storage &, size_t);
std::map<std::string, size_t> stats();
void empty_cache();
void reset_peak();
void *begin_pool(hipStream_t);
void end_pool(hipStream_t);
void drop_pool(void *);
void strict(bool);
int64_t fallbacks();
static int count() {
    int n = 0;
    return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
}
static hipStream_t create() {
    hipStream_t s;
    check(hipStreamCreate(&s));
    return s;
}
// PyTorch 2.16 replaced the two event modes with combinable flags.
template <typename Flag> static bool timing_enabled(Flag flags) {
    if constexpr (requires { Flag::TIMING; })
        return flags & Flag::TIMING;
    else
        return flags == Flag::BACKEND_DEFAULT;
}
static thread_local StreamId current = 0;
static hipStream_t native_stream(StreamId id) {
    static hipStream_t base = create();
    return id ? reinterpret_cast<hipStream_t>(id) : base;
}
hipStream_t stream() { return native_stream(current); }
static hipStream_t native_stream(Stream s) { return native_stream(s.id()); }
static void validate(Device d) {
    TORCH_CHECK(d.type() == kPrivateUse1 && d.index() <= 0, "Invalid Aurora device ", d);
}
static bool ready(hipError_t rc) {
    if (rc == hipErrorNotReady)
        return false;
    check(rc);
    return true;
}
struct AuroraGuardImpl final : impl::DeviceGuardImplInterface {
    DeviceType type() const override { return kPrivateUse1; }
    Device getDevice() const override { return dev; }
    Device exchangeDevice(Device d) const override {
        validate(d);
        return dev;
    }
    void setDevice(Device d) const override { validate(d); }
    void uncheckedSetDevice(Device) const noexcept override {}
    DeviceIndex deviceCount() const noexcept override { return count(); }
    Stream getStream(Device) const override { return Stream(Stream::UNSAFE, dev, current); }
    Stream getDefaultStream(Device) const override { return Stream(Stream::DEFAULT, dev); }
    Stream getNewStream(Device, int) const override {
        return Stream(Stream::UNSAFE, dev, reinterpret_cast<StreamId>(create()));
    }
    Stream getStreamFromGlobalPool(Device d, bool) const override { return getNewStream(d, 0); }
    Stream exchangeStream(Stream s) const override {
        auto old = getStream(dev);
        current = s.id();
        return old;
    }
    void *getStreamNativeHandle(Stream s) const override { return native_stream(s); }
    bool queryStream(const Stream &s) const override { return ready(hipStreamQuery(native_stream(s))); }
    void synchronizeStream(const Stream &s) const override {
        check(hipStreamSynchronize(native_stream(s)));
    }
    void synchronizeDevice(DeviceIndex) const override { check(hipDeviceSynchronize()); }
    bool isStreamCapturing(const Stream &s) const override {
        hipStreamCaptureStatus status;
        check(hipStreamIsCapturing(native_stream(s), &status));
        return status == hipStreamCaptureStatusActive;
    }
    void record(void **p, const Stream &s, DeviceIndex, EventFlag flags) const override {
        if (!*p) {
            hipEvent_t event;
            unsigned options = timing_enabled(flags) ? hipEventDefault : hipEventDisableTiming;
            check(hipEventCreateWithFlags(&event, options));
            *p = event;
        }
        check(hipEventRecord(static_cast<hipEvent_t>(*p), native_stream(s)));
    }
    void block(void *p, const Stream &s) const override {
        if (p)
            check(hipStreamWaitEvent(native_stream(s), static_cast<hipEvent_t>(p), 0));
    }
    void destroyEvent(void *p, DeviceIndex) const noexcept override {
        if (p)
            hipEventDestroy(static_cast<hipEvent_t>(p));
    }
    bool queryEvent(void *p) const override {
        return !p || ready(hipEventQuery(static_cast<hipEvent_t>(p)));
    }
    void synchronizeEvent(void *p) const override {
        if (p)
            check(hipEventSynchronize(static_cast<hipEvent_t>(p)));
    }
    double elapsedTime(void *a, void *b, DeviceIndex) const override {
        float ms = 0;
        check(hipEventElapsedTime(&ms, static_cast<hipEvent_t>(a), static_cast<hipEvent_t>(b)));
        return ms;
    }
    void recordDataPtrOnStream(const DataPtr &p, const Stream &s) const override {
        record_stream(p, native_stream(s));
    }
};
C10_REGISTER_GUARD_IMPL(PrivateUse1, AuroraGuardImpl);

struct AuroraGeneratorImpl final : GeneratorImpl {
    uint64_t key = default_rng_seed_val, offset = 0;
    AuroraGeneratorImpl() : GeneratorImpl(dev, DispatchKeySet(DispatchKey::PrivateUse1)) {}
    void set_current_seed(uint64_t n) override {
        key = n;
        offset = 0;
    }
    uint64_t current_seed() const override { return key; }
    void set_offset(uint64_t n) override { offset = n; }
    uint64_t get_offset() const override { return offset; }
    uint64_t seed() override {
        set_current_seed(c10::detail::getNonDeterministicRandom());
        return key;
    }
    void set_state(const TensorImpl &t) override {
        TORCH_CHECK(t.device().is_cpu() && t.dtype() == at::kByte && t.is_contiguous() &&
                        t.numel() == 16,
                    "Invalid RNG state");
        uint64_t state[2];
        std::memcpy(state, t.data(), 16);
        key = state[0];
        offset = state[1];
    }
    intrusive_ptr<TensorImpl> get_state() const override {
        auto t = at::empty({16}, at::kByte);
        uint64_t state[] = {key, offset};
        std::memcpy(t.data_ptr(), state, 16);
        return t.getIntrusivePtr();
    }
    AuroraGeneratorImpl *clone_impl() const override {
        auto g = new AuroraGeneratorImpl;
        g->key = key;
        g->offset = offset;
        return g;
    }
};
at::Generator &generator() {
    static auto g = at::make_generator<AuroraGeneratorImpl>();
    return g;
}
// hipHostFree waits for outstanding DMA before releasing the Vulkan allocation.
// Thus a DataLoader can drop its last tensor reference immediately after copy_.
struct PinnedAllocator final : Allocator {
    DataPtr allocate(size_t n) override {
        void *p = nullptr;
        if (n)
            check(hipHostMalloc(&p, n));
        return {p, p, [](void *ptr) { hipHostFree(ptr); }, Device(kCPU)};
    }
    void copy_data(void *dst, const void *src, size_t n) const override {
        std::memcpy(dst, src, n);
    }
};
struct Hooks final : at::PrivateUse1HooksInterface {
    Allocator *getPinnedMemoryAllocator() const override {
        static PinnedAllocator allocator;
        return &allocator;
    }
    bool isPinnedPtr(const void *p) const override {
        hipPointerAttribute_t info;
        return p && hipPointerGetAttributes(&info, p) == hipSuccess &&
               info.type == hipMemoryTypeHost;
    }
    bool isBuilt() const override { return true; }
    bool isAvailable() const override { return count() > 0; }
    DeviceIndex deviceCount() const override { return count(); }
    bool hasPrimaryContext(DeviceIndex n) const override { return n == 0 && count() > 0; }
    DeviceIndex getCurrentDevice() const override { return 0; }
    void setCurrentDevice(DeviceIndex n) const override { validate(Device(kPrivateUse1, n)); }
    DeviceIndex exchangeDevice(DeviceIndex n) const override {
        setCurrentDevice(n);
        return 0;
    }
    DeviceIndex maybeExchangeDevice(DeviceIndex n) const override { return exchangeDevice(n); }
    Device getDeviceFromPtr(void *) const override { return dev; }
    const at::Generator &getDefaultGenerator(DeviceIndex) const override { return generator(); }
    at::Generator getNewGenerator(DeviceIndex n) const override {
        setCurrentDevice(n);
        return at::make_generator<AuroraGeneratorImpl>();
    }
    void resizePrivateUse1Bytes(const Storage &s, size_t n) const override { resize_storage(s, n); }
};
struct Graph {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    hipStream_t owner = nullptr;
    void *pins = nullptr;
    bool capturing = false;
    void begin() {
        TORCH_CHECK(!pins, "Graph already captured");
        owner = stream();
        check(hipStreamBeginCapture(owner, hipStreamCaptureModeRelaxed));
        capturing = true;
        pins = begin_pool(owner);
    }
    void end() {
        TORCH_CHECK(capturing && owner == stream(), "End capture on the original stream");
        capturing = false;
        end_pool(owner);
        check(hipStreamEndCapture(owner, &graph));
        check(hipGraphInstantiate(&exec, graph));
    }
    void replay() {
        TORCH_CHECK(exec && stream() == owner, "Replay on the original capture stream");
        check(hipGraphLaunch(exec, owner));
    }
    ~Graph() {
        if (capturing) {
            end_pool(owner);
            hipStreamEndCapture(owner, &graph);
        }
        if (exec)
            hipGraphExecDestroy(exec);
        if (graph)
            hipGraphDestroy(graph);
        if (pins)
            drop_pool(pins);
    }
};
namespace py = pybind11;
PYBIND11_MODULE(_C, m) {
    static Hooks hooks;
    register_allocator();
    at::RegisterPrivateUse1HooksInterface(&hooks);
#if defined(AURORA_HAS_TRAIN_LIB) || defined(AURORA_HAS_QLORA) || defined(AURORA_HAS_MOE) || defined(AURORA_HAS_FLASH_ATTN) || defined(AURORA_HAS_FP8)
    // Use the dispatcher bindings so the extension needs no libtorch_python linkage.
    auto ops = py::module_::import("torch").attr("ops").attr("torch_aurora");
#ifdef AURORA_HAS_TRAIN_LIB
    for (auto name : {"fused_rope", "fused_swiglu", "chunked_cross_entropy"})
        m.attr(name) = ops.attr(name);
#endif
#ifdef AURORA_HAS_QLORA
    for (auto name : {"qlora_quantize", "qlora_linear"})
        m.attr(name) = ops.attr(name);
#endif
#ifdef AURORA_HAS_MOE
    m.attr("adamw_8bit_step") = ops.attr("adamw_8bit_step");
    m.attr("moe_swiglu") = py::module_::import("torch").attr("ops").attr("aurora").attr("moe_swiglu");
#endif
#ifdef AURORA_HAS_FP8
    {
        auto aops = py::module_::import("torch").attr("ops").attr("aurora");
        for (auto name : {"fp8_caps", "fp8_quantize_e4m3", "fp8_dequantize_e4m3", "fp8_linear", "fp8_linear_train"})
            m.attr(name) = aops.attr(name);
    }
#endif
// Both dispatcher bindings live inside the training library block in ops.cpp.
#if defined(AURORA_HAS_FLASH_ATTN) && defined(AURORA_HAS_TRAIN_LIB)
    m.attr("flash_attn_varlen") = ops.attr("flash_attn_varlen");
    m.attr("flash_attn_window") = ops.attr("flash_attn_window");
#endif
#endif
    // UntypedStorage.to enters the backend's device context during checkpoint
    // loading. Aurora has one device, so there is no active index to restore.
    auto backend = py::module_::import("torch_aurora");
    if (!py::hasattr(backend, "device")) {
        backend.attr("device") = py::cpp_function([](py::object device) {
            if (py::isinstance<py::int_>(device)) {
                TORCH_CHECK(device.cast<int>() == 0, "Invalid Aurora device");
            } else if (!device.is_none()) {
                validate(Device(py::str(device).cast<std::string>()));
            }
            return py::module_::import("contextlib").attr("nullcontext")();
        });
    }
    m.def("device_count", &count);
    m.def(
        "synchronize", [] { check(hipDeviceSynchronize()); }, py::call_guard<py::gil_scoped_release>());

    m.def("manual_seed", [](uint64_t n) {
        auto &g = generator();
        std::lock_guard lock(g.mutex());
        g.set_current_seed(n);
    });
    m.def("initial_seed", [] {
        auto &g = generator();
        std::lock_guard lock(g.mutex());
        return g.current_seed();
    });
    m.def("rng", [] {
        auto &g = generator();
        std::lock_guard lock(g.mutex());
        auto t = g.get_state();
        return py::bytes(static_cast<char *>(t.data_ptr()), 16);
    });
    m.def("set_rng", [](std::string s) {
        TORCH_CHECK(s.size() == 16, "Invalid RNG state");
        auto &g = generator();
        std::lock_guard lock(g.mutex());
        g.set_state(at::from_blob(s.data(), {16}, at::kByte));
    });
    m.def("mem_get_info", [] {
        size_t free, total;
        check(hipMemGetInfo(&free, &total));
        return py::make_tuple(free, total);
    });
    m.def("device_properties", [] {
        hipDeviceProp_t p{};
        check(hipGetDeviceProperties(&p, 0));
        py::dict props;
        props["name"] = p.name;
        props["total_memory"] = p.totalGlobalMem;
        props["multi_processor_count"] = p.multiProcessorCount;
        props["major"] = p.major;
        props["minor"] = p.minor;
        props["warp_size"] = p.warpSize;
        props["gcn_arch_name"] = p.gcnArchName;
        return props;
    });
    m.def("is_bf16_supported", [] { return true; });
    m.def("memory_stats", &stats);
    m.def("empty_cache", &empty_cache);
    m.def("reset_peak", &reset_peak);
    m.def("strict_mode", &strict);
    m.def("cpu_fallback_count", &fallbacks);
    py::class_<Graph>(m, "Graph")
        .def(py::init<>())
        .def("capture_begin", &Graph::begin)
        .def("capture_end", &Graph::end)
        .def("replay", &Graph::replay);
    extern void register_jit_module(py::module_ &);
    register_jit_module(m);
    extern void register_ane_module(py::module_ &);
    register_ane_module(m);
    extern void register_gdn_module(py::module_ &);
    register_gdn_module(m);
}
} // namespace ta
