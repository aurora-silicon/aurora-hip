// Pybind11 bindings for Aurora external Vulkan/DMA-BUF interop capabilities
// and the optional Apple Neural Engine (libaurora_ane) acceleration library.
// Follows jit_launch.cpp's pattern: unpack tensors via THPVariable_Unpack and
// allocate outputs via Python torch.empty so _C needs no libtorch_python linkage.
#include <ATen/ATen.h>
#include <aurora/interop.h>
#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <string>

#ifdef AURORA_HAS_ANE
#include <aurora/ane.h>
#include <hipblas/hipblas.h>
#include <memory>
#include <vector>
#endif

namespace ta {
namespace py = pybind11;
hipStream_t stream();
void check(hipError_t);
#ifdef AURORA_HAS_ANE
hipblasHandle_t shared_blas_handle(hipStream_t);
#endif

namespace {

#ifdef AURORA_HAS_ANE

struct TensorRuntime {
    PyTypeObject *tensor_type = nullptr;
    py::object empty_fn;
    py::object dtype_f16;
    py::object dtype_f32;
    py::object dtype_bf16;
    py::object dtype_u8;
    py::object aurora_device;
};

TensorRuntime *&rt_slot() {
    static TensorRuntime *rt = nullptr;
    return rt;
}

TensorRuntime &get_rt() {
    TensorRuntime *&rt = rt_slot();
    if (!rt) {
        auto fresh = std::make_unique<TensorRuntime>();
        auto torch = py::module_::import("torch");
        auto tensor_cls = torch.attr("Tensor");
        fresh->tensor_type = reinterpret_cast<PyTypeObject *>(tensor_cls.ptr());
        fresh->empty_fn = torch.attr("empty");
        fresh->dtype_f16 = torch.attr("float16");
        fresh->dtype_f32 = torch.attr("float32");
        fresh->dtype_bf16 = torch.attr("bfloat16");
        fresh->dtype_u8 = torch.attr("uint8");
        fresh->aurora_device = torch.attr("device")("aurora");
        rt = fresh.release();
    }
    return *rt;
}

void destroy_rt(PyObject *) {
    TensorRuntime *&rt = rt_slot();
    if (!rt)
        return;
    TensorRuntime *old = rt;
    rt = nullptr;
    if (Py_IsInitialized()) {
        delete old;
    }
}

#endif // AURORA_HAS_ANE

py::dict interop_caps_dict() {
    AuroraExternalInteropCaps caps{};
    check(auroraGetExternalInteropCaps(&caps));
    py::dict d;
    d["has_dma_buf"] = static_cast<bool>(caps.hasDmaBuf);
    d["has_queue_family_foreign"] = static_cast<bool>(caps.hasQueueFamilyForeign);
    d["has_external_semaphore_fd"] = static_cast<bool>(caps.hasExternalSemaphoreFd);
    d["has_sync_file_import"] = static_cast<bool>(caps.hasSyncFileImport);
    d["has_sync_file_export"] = static_cast<bool>(caps.hasSyncFileExport);
    d["has_external_memory_host"] = static_cast<bool>(caps.hasExternalMemoryHost);
    d["min_imported_host_pointer_alignment"] = caps.minImportedHostPointerAlignment;
    d["has_pageable_device_local_memory"] = static_cast<bool>(caps.hasPageableDeviceLocalMemory);
    d["has_coop_mat_bf16_8x8x8"] = static_cast<bool>(caps.hasCoopMatBf16_8x8x8);
    d["has_coop_mat_fp16_8x8x8"] = static_cast<bool>(caps.hasCoopMatFp16_8x8x8);
    d["has_coop_mat_int8_16x16x16"] = static_cast<bool>(caps.hasCoopMatInt8_16x16x16);
    d["has_coop_mat_16x16x16"] = static_cast<bool>(caps.hasCoopMat16x16x16);
    return d;
}

#ifdef AURORA_HAS_ANE

template <class Fn>
void destroy_without_gil(Fn &&fn) {
    if (Py_IsInitialized() && PyGILState_Check()) {
        py::gil_scoped_release release;
        fn();
    } else {
        fn();
    }
}

const at::Tensor &unpack_tensor(const py::handle &obj, const char *name) {
    auto &rt = get_rt();
    TORCH_CHECK(PyObject_TypeCheck(obj.ptr(), rt.tensor_type), "Expected torch.Tensor for ", name);
    return THPVariable_Unpack(obj.ptr());
}

hipDataType to_hip_dtype(at::ScalarType dt) {
    switch (dt) {
    case at::kFloat:
        return HIP_R_32F;
    case at::kHalf:
        return HIP_R_16F;
    case at::kBFloat16:
        return HIP_R_16BF;
    default:
        TORCH_CHECK(false, "ANE ops require float32, float16, or bfloat16, got ", dt);
    }
}

py::object py_dtype_for(at::ScalarType dt) {
    auto &rt = get_rt();
    switch (dt) {
    case at::kFloat:
        return rt.dtype_f32;
    case at::kHalf:
        return rt.dtype_f16;
    case at::kBFloat16:
        return rt.dtype_bf16;
    default:
        TORCH_CHECK(false, "Unsupported dtype ", dt);
    }
}

void check_cpu_weight(const at::Tensor &t, const char *name) {
    TORCH_CHECK(t.device().is_cpu(), name, " must be a CPU tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    to_hip_dtype(t.scalar_type());
}

void check_aurora_tensor(const at::Tensor &t, const char *name) {
    TORCH_CHECK(t.device().type() == at::kPrivateUse1, name, " must be an Aurora tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    to_hip_dtype(t.scalar_type());
}

AuroraAneQuant parse_quant(const std::string &q) {
    if (q == "fp16" || q == "FP16")
        return AURORA_ANE_QUANT_FP16;
    if (q == "int8" || q == "INT8")
        return AURORA_ANE_QUANT_INT8;
    if (q == "int4" || q == "INT4")
        return AURORA_ANE_QUANT_INT4;
    TORCH_CHECK(false, "Unknown ANE quant mode '", q, "' (expected 'fp16', 'int8', or 'int4')");
}

AuroraAneSplitPolicy parse_policy(const std::string &p) {
    if (p == "auto" || p == "AUTO")
        return AURORA_ANE_SPLIT_AUTO;
    if (p == "full_ane" || p == "ane" || p == "FULL_ANE")
        return AURORA_ANE_SPLIT_FULL_ANE;
    if (p == "gpu_only" || p == "gpu" || p == "GPU_ONLY")
        return AURORA_ANE_SPLIT_GPU_ONLY;
    if (p == "explicit" || p == "EXPLICIT")
        return AURORA_ANE_SPLIT_EXPLICIT;
    TORCH_CHECK(false, "Unknown ANE split policy '", p,
                "' (expected 'auto', 'full_ane', 'gpu_only', or 'explicit')");
}

py::dict device_info_dict() {
    AuroraAneDeviceInfo info{};
    check(auroraAneGetDeviceInfo(&info));
    py::dict d;
    d["available"] = static_cast<bool>(info.available);
    d["compiled_with_lily_ane"] = static_cast<bool>(info.compiledWithLilyAne);
    d["device_path"] = std::string(info.devicePath);
    d["abi_version"] = info.abiVersion;
    d["chip_family"] = info.chipFamily;
    d["tile_count"] = info.tileCount;
    d["supports_dma_buf_sync"] = static_cast<bool>(info.supportsDmaBufSync);
    d["supports_external_surfaces"] = static_cast<bool>(info.supportsExternalSurfaces);
    d["drops_replay_snapshot"] = static_cast<bool>(info.dropsReplaySnapshot);
    return d;
}

AuroraAneCalibrationPoint parse_calib_point(const py::dict &d) {
    AuroraAneCalibrationPoint pt{};
    pt.share = d["share"].cast<double>();
    pt.aneNs = d["ane_ns"].cast<double>();
    pt.gpuNs = d["gpu_ns"].cast<double>();
    pt.combinedNs = d["combined_ns"].cast<double>();
    return pt;
}

py::object alloc_aurora(py::tuple shape, const py::object &dtype) {
    auto &rt = get_rt();
    return rt.empty_fn(shape, py::arg("dtype") = dtype, py::arg("device") = rt.aurora_device);
}

py::object pack_surface(const py::object &src_obj, py::object dst_obj, size_t row_stride_bytes) {
    const auto &src = unpack_tensor(src_obj, "src");
    check_aurora_tensor(src, "src");
    TORCH_CHECK(src.dim() == 2, "src must be 2D [m, channels]");
    const size_t m = static_cast<size_t>(src.size(0));
    const size_t channels = static_cast<size_t>(src.size(1));
    const size_t stride = row_stride_bytes ? row_stride_bytes : auroraAneSurfaceRowStrideBytes(m);
    const size_t required = channels * stride;
    if (dst_obj.is_none()) {
        auto &rt = get_rt();
        dst_obj = alloc_aurora(py::make_tuple(static_cast<int64_t>(required)), rt.dtype_u8);
    }
    const auto &dst = unpack_tensor(dst_obj, "dst");
    TORCH_CHECK(dst.device().type() == at::kPrivateUse1 && dst.is_contiguous(),
                "dst must be a contiguous Aurora tensor");
    TORCH_CHECK(dst.nbytes() >= required, "dst buffer too small: need ", required, " bytes, got ",
                dst.nbytes());
    const hipDataType dt = to_hip_dtype(src.scalar_type());
    const hipStream_t s = stream();
    {
        py::gil_scoped_release release;
        check(auroraAnePackSurface(src.data_ptr(), dst.data_ptr(), dt, m, channels, stride, s));
    }
    return dst_obj;
}

py::object unpack_surface(const py::object &src_obj, py::object dst_obj, size_t m, size_t channels,
                          size_t row_stride_bytes, bool accumulate) {
    const auto &src = unpack_tensor(src_obj, "src");
    TORCH_CHECK(src.device().type() == at::kPrivateUse1 && src.is_contiguous(),
                "src must be a contiguous Aurora tensor");
    if (dst_obj.is_none()) {
        TORCH_CHECK(m > 0 && channels > 0, "m and channels are required when dst is None");
        dst_obj = alloc_aurora(py::make_tuple(static_cast<int64_t>(m), static_cast<int64_t>(channels)),
                               get_rt().dtype_f16);
    }
    const auto &dst = unpack_tensor(dst_obj, "dst");
    check_aurora_tensor(dst, "dst");
    TORCH_CHECK(dst.dim() == 2, "dst must be 2D [m, channels]");
    if (m == 0)
        m = static_cast<size_t>(dst.size(0));
    if (channels == 0)
        channels = static_cast<size_t>(dst.size(1));
    TORCH_CHECK(static_cast<size_t>(dst.size(0)) == m &&
                    static_cast<size_t>(dst.size(1)) == channels,
                "dst shape mismatch");
    const size_t stride = row_stride_bytes ? row_stride_bytes : auroraAneSurfaceRowStrideBytes(m);
    const size_t required = channels * stride;
    TORCH_CHECK(src.nbytes() >= required, "src surface too small: need ", required, " bytes, got ",
                src.nbytes());
    const hipDataType dt = to_hip_dtype(dst.scalar_type());
    const hipStream_t s = stream();
    {
        py::gil_scoped_release release;
        check(auroraAneUnpackSurface(src.data_ptr(), dst.data_ptr(), dt, m, channels, stride,
                                     accumulate ? 1 : 0, s));
    }
    return dst_obj;
}

class AneSharedSurfaceWrapper {
  public:
    explicit AneSharedSurfaceWrapper(size_t size_bytes) : size_bytes_(size_bytes) {
        TORCH_CHECK(size_bytes_ > 0, "size_bytes must be positive");
        auroraAneSharedSurface_t h = nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneSharedSurfaceCreate(size_bytes_, &h));
        }
        handle_ = h;
    }

    ~AneSharedSurfaceWrapper() {
        if (handle_)
            auroraAneSharedSurfaceDestroy(handle_);
    }

    AneSharedSurfaceWrapper(const AneSharedSurfaceWrapper &) = delete;
    AneSharedSurfaceWrapper &operator=(const AneSharedSurfaceWrapper &) = delete;

    size_t size_bytes() const { return auroraAneSharedSurfaceSizeBytes(handle_); }
    auroraAneSharedSurface_t handle_ptr() const { return handle_; }

  private:
    auroraAneSharedSurface_t handle_ = nullptr;
    size_t size_bytes_ = 0;
};

hipDataType hip_dtype_from_py(const py::object &dt_obj) {
    auto &rt = get_rt();
    if (dt_obj.is(rt.dtype_f32))
        return HIP_R_32F;
    if (dt_obj.is(rt.dtype_f16))
        return HIP_R_16F;
    if (dt_obj.is(rt.dtype_bf16))
        return HIP_R_16BF;
    TORCH_CHECK(false, "ANE ops require torch.float32, torch.float16, or torch.bfloat16 dtype");
}

class AneLinearWrapper {
  public:
    AneLinearWrapper(size_t chunk_m, const py::object &weights_obj, const py::object &bias_obj,
                     const std::string &quant_str,
                     std::shared_ptr<AneSharedSurfaceWrapper> shared_input = nullptr,
                     std::shared_ptr<AneSharedSurfaceWrapper> shared_output = nullptr)
        : chunk_m_(chunk_m), shared_input_(std::move(shared_input)),
          shared_output_(std::move(shared_output)) {
        const auto &w = unpack_tensor(weights_obj, "weights");
        check_cpu_weight(w, "weights");
        TORCH_CHECK(w.dim() == 2, "weights must be 2D [out_features, in_features]");
        out_features_ = static_cast<size_t>(w.size(0));
        in_features_ = static_cast<size_t>(w.size(1));
        const hipDataType dt = to_hip_dtype(w.scalar_type());
        const void *bias_ptr = nullptr;
        if (!bias_obj.is_none()) {
            const auto &b = unpack_tensor(bias_obj, "bias");
            check_cpu_weight(b, "bias");
            TORCH_CHECK(b.dim() == 1 && static_cast<size_t>(b.size(0)) == out_features_,
                        "bias must have shape [out_features]");
            TORCH_CHECK(b.scalar_type() == w.scalar_type(), "bias dtype must match weights dtype");
            bias_ptr = b.data_ptr();
        }
        const AuroraAneQuant q = parse_quant(quant_str);
        const void *w_ptr = w.data_ptr();
        const auroraAneSharedSurface_t in_surf =
            shared_input_ ? shared_input_->handle_ptr() : nullptr;
        const auroraAneSharedSurface_t out_surf =
            shared_output_ ? shared_output_->handle_ptr() : nullptr;
        auroraAneLinear_t h = nullptr;
        {
            py::gil_scoped_release release;
            if (in_surf || out_surf) {
                check(auroraAneLinearCreateShared(chunk_m_, in_features_, out_features_, w_ptr,
                                                  bias_ptr, dt, q, in_surf, out_surf, &h));
            } else {
                check(auroraAneLinearCreate(chunk_m_, in_features_, out_features_, w_ptr, bias_ptr,
                                            dt, q, &h));
            }
        }
        handle_ = h;
    }

    ~AneLinearWrapper() {
        if (handle_) {
            destroy_without_gil([this] { auroraAneLinearDestroy(handle_); });
            handle_ = nullptr;
        }
    }

    AneLinearWrapper(const AneLinearWrapper &) = delete;
    AneLinearWrapper &operator=(const AneLinearWrapper &) = delete;

    size_t resident_bytes() const { return auroraAneLinearResidentBytes(handle_); }
    bool uses_dma_buf() const { return auroraAneLinearUsesDmaBuf(handle_) != 0; }
    size_t chunk_m() const { return auroraAneLinearChunkM(handle_); }
    size_t in_features() const { return in_features_; }
    size_t out_features() const { return out_features_; }

    py::object cached_split_decision(size_t m, const py::object &dtype_obj) const {
        const hipDataType dt = dtype_obj.is_none() ? HIP_R_16F : hip_dtype_from_py(dtype_obj);
        AuroraAneSplitDecision dec{};
        int found = 0;
        check(auroraAneGetCachedSplitDecision(handle_, m, dt, &dec, &found));
        if (!found)
            return py::none();
        py::dict out;
        out["ane_share"] = dec.aneShare;
        out["contention_factor"] = dec.contentionFactor;
        out["predicted_gain"] = dec.predictedGain;
        out["use_ane"] = static_cast<bool>(dec.useAne);
        return out;
    }

    void kick(const py::object &x_obj) {
        const auto &x = unpack_tensor(x_obj, "x");
        check_aurora_tensor(x, "x");
        TORCH_CHECK(x.dim() == 2 && static_cast<size_t>(x.size(1)) == in_features_,
                    "x must have shape [m, ", in_features_, "]");
        const size_t m = static_cast<size_t>(x.size(0));
        const hipDataType dt = to_hip_dtype(x.scalar_type());
        const hipStream_t s = stream();
        py::gil_scoped_release release;
        check(auroraAneLinearKick(handle_, x.data_ptr(), dt, m, s));
    }

    py::object finish(const py::object &y_obj, bool accumulate) {
        const auto &y = unpack_tensor(y_obj, "y");
        check_aurora_tensor(y, "y");
        TORCH_CHECK(y.dim() == 2 && static_cast<size_t>(y.size(1)) == out_features_,
                    "y must have shape [m, ", out_features_, "]");
        const size_t m = static_cast<size_t>(y.size(0));
        const hipDataType dt = to_hip_dtype(y.scalar_type());
        const hipStream_t s = stream();
        {
            py::gil_scoped_release release;
            check(auroraAneLinearFinish(handle_, y.data_ptr(), dt, m, accumulate ? 1 : 0, s));
        }
        return y_obj;
    }

    py::object forward(const py::object &x_obj, const py::object &gpu_w_obj,
                       const py::object &gpu_b_obj, py::object out_obj,
                       const std::string &policy_str, double explicit_ane_share) {
        const auto &x = unpack_tensor(x_obj, "x");
        check_aurora_tensor(x, "x");
        TORCH_CHECK(x.dim() == 2 && static_cast<size_t>(x.size(1)) == in_features_,
                    "x must have shape [m, ", in_features_, "]");
        const size_t m = static_cast<size_t>(x.size(0));
        const hipDataType dt = to_hip_dtype(x.scalar_type());
        const void *gw_ptr = nullptr;
        const void *gb_ptr = nullptr;
        if (!gpu_w_obj.is_none()) {
            const auto &gw = unpack_tensor(gpu_w_obj, "gpu_weights");
            check_aurora_tensor(gw, "gpu_weights");
            TORCH_CHECK(gw.scalar_type() == x.scalar_type(),
                        "gpu_weights dtype must match x dtype");
            TORCH_CHECK(gw.dim() == 2 && static_cast<size_t>(gw.size(0)) == out_features_ &&
                            static_cast<size_t>(gw.size(1)) == in_features_,
                        "gpu_weights must have shape [out_features, in_features]");
            gw_ptr = gw.data_ptr();
        }
        if (!gpu_b_obj.is_none()) {
            const auto &gb = unpack_tensor(gpu_b_obj, "gpu_bias");
            check_aurora_tensor(gb, "gpu_bias");
            TORCH_CHECK(gb.scalar_type() == x.scalar_type(), "gpu_bias dtype must match x dtype");
            TORCH_CHECK(gb.dim() == 1 && static_cast<size_t>(gb.size(0)) == out_features_,
                        "gpu_bias must have shape [out_features]");
            gb_ptr = gb.data_ptr();
        }
        if (out_obj.is_none()) {
            out_obj = alloc_aurora(
                py::make_tuple(static_cast<int64_t>(m), static_cast<int64_t>(out_features_)),
                py_dtype_for(x.scalar_type()));
        }
        const auto &out = unpack_tensor(out_obj, "out");
        check_aurora_tensor(out, "out");
        TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.dim() == 2 &&
                        static_cast<size_t>(out.size(0)) == m &&
                        static_cast<size_t>(out.size(1)) == out_features_,
                    "out shape or dtype mismatch");
        const AuroraAneSplitPolicy policy = parse_policy(policy_str);
        const hipStream_t s = stream();
        const hipblasHandle_t blas = gw_ptr ? shared_blas_handle(s) : nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneLinearForward(handle_, blas, x.data_ptr(), gw_ptr, gb_ptr,
                                         out.data_ptr(), dt, m, policy, explicit_ane_share, s));
        }
        return out_obj;
    }

  private:
    auroraAneLinear_t handle_ = nullptr;
    size_t chunk_m_ = 0;
    size_t in_features_ = 0;
    size_t out_features_ = 0;
    std::shared_ptr<AneSharedSurfaceWrapper> shared_input_;
    std::shared_ptr<AneSharedSurfaceWrapper> shared_output_;
};

class AneMultiLinearWrapper {
  public:
    AneMultiLinearWrapper(size_t chunk_m, size_t in_features, const py::sequence &weights_seq,
                          const py::object &biases_obj,
                          std::shared_ptr<AneSharedSurfaceWrapper> shared_input = nullptr,
                          const py::object &shared_outputs_obj = py::none())
        : chunk_m_(chunk_m), in_features_(in_features),
          shared_input_(std::move(shared_input)) {
        TORCH_CHECK(chunk_m_ > 0, "chunk_m must be positive");
        TORCH_CHECK(in_features_ > 0, "in_features must be positive");
        TORCH_CHECK(!py::isinstance<py::str>(weights_seq) && !py::isinstance<py::bytes>(weights_seq),
                    "weights must be a sequence of torch.Tensor");
        const size_t num_outputs = py::len(weights_seq);
        TORCH_CHECK(num_outputs >= 1 && num_outputs <= 15,
                    "num_outputs must be in [1, 15], got ", num_outputs);

        std::vector<AuroraAneProjectionSpec> specs(num_outputs);
        out_features_list_.resize(num_outputs);
        at::ScalarType weight_dtype = at::ScalarType::Undefined;
        for (size_t i = 0; i < num_outputs; ++i) {
            const auto &w = unpack_tensor(weights_seq[i], "weights[i]");
            check_cpu_weight(w, "weights[i]");
            TORCH_CHECK(w.dim() == 2, "each weight must be 2D [out_features, in_features]");
            TORCH_CHECK(static_cast<size_t>(w.size(1)) == in_features_,
                        "weight[", i, "] in_features mismatch: expected ", in_features_, ", got ",
                        w.size(1));
            const size_t out_f = static_cast<size_t>(w.size(0));
            TORCH_CHECK(out_f > 0, "weight[", i, "] out_features must be positive");
            if (i == 0) {
                weight_dtype = w.scalar_type();
            } else {
                TORCH_CHECK(w.scalar_type() == weight_dtype,
                            "all weights in AneMultiLinear must share the same dtype");
            }
            out_features_list_[i] = out_f;
            specs[i].outChannels = out_f;
            specs[i].weightsHost = w.data_ptr();
            specs[i].biasHost = nullptr;
        }

        if (!biases_obj.is_none()) {
            TORCH_CHECK(py::isinstance<py::sequence>(biases_obj) &&
                            !py::isinstance<py::str>(biases_obj) &&
                            !py::isinstance<py::bytes>(biases_obj),
                        "biases must be None or a sequence matching weights");
            py::sequence biases_seq = biases_obj.cast<py::sequence>();
            TORCH_CHECK(py::len(biases_seq) == num_outputs,
                        "biases length must match weights length (", num_outputs, ")");
            for (size_t i = 0; i < num_outputs; ++i) {
                py::object b_obj = biases_seq[i];
                if (b_obj.is_none())
                    continue;
                const auto &b = unpack_tensor(b_obj, "biases[i]");
                check_cpu_weight(b, "biases[i]");
                TORCH_CHECK(b.dim() == 1 && static_cast<size_t>(b.size(0)) == out_features_list_[i],
                            "bias[", i, "] must have shape [", out_features_list_[i], "]");
                TORCH_CHECK(b.scalar_type() == weight_dtype,
                            "bias[", i, "] dtype must match weights dtype");
                specs[i].biasHost = b.data_ptr();
            }
        }

        const auroraAneSharedSurface_t in_surf =
            shared_input_ ? shared_input_->handle_ptr() : nullptr;
        std::vector<auroraAneSharedSurface_t> out_surfs;
        const auroraAneSharedSurface_t *out_surfs_ptr = nullptr;
        if (!shared_outputs_obj.is_none()) {
            TORCH_CHECK(py::isinstance<py::sequence>(shared_outputs_obj) &&
                            !py::isinstance<py::str>(shared_outputs_obj) &&
                            !py::isinstance<py::bytes>(shared_outputs_obj),
                        "shared_outputs must be None or a sequence matching weights");
            py::sequence so_seq = shared_outputs_obj.cast<py::sequence>();
            TORCH_CHECK(py::len(so_seq) == num_outputs,
                        "shared_outputs length must match weights length (", num_outputs, ")");
            out_surfs.resize(num_outputs, nullptr);
            shared_outputs_.resize(num_outputs);
            for (size_t i = 0; i < num_outputs; ++i) {
                py::object s_obj = so_seq[i];
                if (s_obj.is_none())
                    continue;
                auto surf = s_obj.cast<std::shared_ptr<AneSharedSurfaceWrapper>>();
                out_surfs[i] = surf ? surf->handle_ptr() : nullptr;
                shared_outputs_[i] = std::move(surf);
            }
            out_surfs_ptr = out_surfs.data();
        }

        const hipDataType dt = to_hip_dtype(weight_dtype);
        auroraAneMultiLinear_t h = nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneMultiLinearCreate(chunk_m_, in_features_, num_outputs, specs.data(), dt,
                                             in_surf, out_surfs_ptr, &h));
        }
        handle_ = h;
    }

    ~AneMultiLinearWrapper() {
        if (handle_) {
            destroy_without_gil([this] { auroraAneMultiLinearDestroy(handle_); });
            handle_ = nullptr;
        }
    }

    AneMultiLinearWrapper(const AneMultiLinearWrapper &) = delete;
    AneMultiLinearWrapper &operator=(const AneMultiLinearWrapper &) = delete;

    size_t output_count() const { return auroraAneMultiLinearOutputCount(handle_); }
    size_t resident_bytes() const { return auroraAneMultiLinearResidentBytes(handle_); }
    bool uses_dma_buf() const { return auroraAneMultiLinearUsesDmaBuf(handle_) != 0; }
    size_t chunk_m() const { return auroraAneMultiLinearChunkM(handle_); }
    size_t in_features() const { return in_features_; }
    std::vector<size_t> out_features_list() const { return out_features_list_; }

    void kick(const py::object &x_obj) {
        const auto &x = unpack_tensor(x_obj, "x");
        check_aurora_tensor(x, "x");
        TORCH_CHECK(x.dim() == 2 && static_cast<size_t>(x.size(1)) == in_features_,
                    "x must have shape [m, ", in_features_, "]");
        const size_t m = static_cast<size_t>(x.size(0));
        const hipDataType dt = to_hip_dtype(x.scalar_type());
        const hipStream_t s = stream();
        py::gil_scoped_release release;
        check(auroraAneMultiLinearKick(handle_, x.data_ptr(), dt, m, s));
    }

    py::list finish(const py::object &outs_obj, const py::object &dtype_obj, size_t m,
                    bool accumulate) {
        const size_t num_outputs = out_features_list_.size();
        py::list out_list;
        at::ScalarType st = at::ScalarType::Undefined;

        if (outs_obj.is_none()) {
            TORCH_CHECK(m > 0, "m must be > 0 when outs is None");
            auto &rt = get_rt();
            py::object py_dt = dtype_obj.is_none() ? rt.dtype_f16 : dtype_obj;
            const hipDataType hip_dt = hip_dtype_from_py(py_dt);
            for (size_t i = 0; i < num_outputs; ++i) {
                out_list.append(alloc_aurora(
                    py::make_tuple(static_cast<int64_t>(m),
                                   static_cast<int64_t>(out_features_list_[i])),
                    py_dt));
            }
            std::vector<void *> y_devs(num_outputs);
            for (size_t i = 0; i < num_outputs; ++i) {
                const auto &y = unpack_tensor(out_list[i], "outs[i]");
                check_aurora_tensor(y, "outs[i]");
                y_devs[i] = y.data_ptr();
            }
            const hipStream_t s = stream();
            {
                py::gil_scoped_release release;
                check(auroraAneMultiLinearFinish(handle_, y_devs.data(), hip_dt, m,
                                                 accumulate ? 1 : 0, s));
            }
            return out_list;
        }

        TORCH_CHECK(py::isinstance<py::sequence>(outs_obj) &&
                        !py::isinstance<py::str>(outs_obj) &&
                        !py::isinstance<py::bytes>(outs_obj),
                    "outs must be None or a sequence of torch.Tensor");
        py::sequence outs_seq = outs_obj.cast<py::sequence>();
        TORCH_CHECK(py::len(outs_seq) == num_outputs,
                    "outs length must match output_count (", num_outputs, ")");
        std::vector<void *> y_devs(num_outputs);
        for (size_t i = 0; i < num_outputs; ++i) {
            py::object y_obj = outs_seq[i];
            const auto &y = unpack_tensor(y_obj, "outs[i]");
            check_aurora_tensor(y, "outs[i]");
            TORCH_CHECK(y.dim() == 2 && static_cast<size_t>(y.size(1)) == out_features_list_[i],
                        "outs[", i, "] must have shape [m, ", out_features_list_[i], "]");
            if (i == 0) {
                st = y.scalar_type();
                if (m == 0)
                    m = static_cast<size_t>(y.size(0));
            } else {
                TORCH_CHECK(y.scalar_type() == st, "all output tensors must have matching dtype");
            }
            TORCH_CHECK(static_cast<size_t>(y.size(0)) == m,
                        "outs[", i, "] row count mismatch: expected ", m, ", got ", y.size(0));
            y_devs[i] = y.data_ptr();
            out_list.append(y_obj);
        }
        const hipDataType hip_dt = to_hip_dtype(st);
        const hipStream_t s = stream();
        {
            py::gil_scoped_release release;
            check(auroraAneMultiLinearFinish(handle_, y_devs.data(), hip_dt, m, accumulate ? 1 : 0,
                                             s));
        }
        return out_list;
    }

  private:
    auroraAneMultiLinear_t handle_ = nullptr;
    size_t chunk_m_ = 0;
    size_t in_features_ = 0;
    std::vector<size_t> out_features_list_;
    std::shared_ptr<AneSharedSurfaceWrapper> shared_input_;
    std::vector<std::shared_ptr<AneSharedSurfaceWrapper>> shared_outputs_;
};

class AneSubgraphWrapper {
  public:
    static std::shared_ptr<AneSubgraphWrapper> create_gated(size_t chunk_m,
                                                            const py::object &gate_obj,
                                                            const py::object &up_obj,
                                                            const py::object &down_obj,
                                                            const std::string &quant_str,
                                                            bool geglu) {
        const auto &gate = unpack_tensor(gate_obj, "gate");
        const auto &up = unpack_tensor(up_obj, "up");
        const auto &down = unpack_tensor(down_obj, "down");
        check_cpu_weight(gate, "gate");
        check_cpu_weight(up, "up");
        check_cpu_weight(down, "down");
        TORCH_CHECK(gate.scalar_type() == up.scalar_type() && gate.scalar_type() == down.scalar_type(),
                    "gate, up, and down dtypes must match");
        TORCH_CHECK(gate.dim() == 2 && up.dim() == 2 && down.dim() == 2,
                    "gate, up, and down must be 2D matrices");
        const size_t ff = static_cast<size_t>(gate.size(0));
        const size_t hidden = static_cast<size_t>(gate.size(1));
        TORCH_CHECK(static_cast<size_t>(up.size(0)) == ff &&
                        static_cast<size_t>(up.size(1)) == hidden &&
                        static_cast<size_t>(down.size(0)) == hidden &&
                        static_cast<size_t>(down.size(1)) == ff,
                    "MLP weight shapes mismatch");
        const hipDataType dt = to_hip_dtype(gate.scalar_type());
        const AuroraAneQuant q = parse_quant(quant_str);
        auroraAneSubgraph_t h = nullptr;
        {
            py::gil_scoped_release release;
            hipError_t rc = geglu
                ? auroraAneSubgraphCreateGeglu(chunk_m, hidden, ff, gate.data_ptr(), up.data_ptr(),
                                               down.data_ptr(), dt, q, &h)
                : auroraAneSubgraphCreateSwiglu(chunk_m, hidden, ff, gate.data_ptr(), up.data_ptr(),
                                                down.data_ptr(), dt, q, &h);
            check(rc);
        }
        return std::shared_ptr<AneSubgraphWrapper>(new AneSubgraphWrapper(h, chunk_m, hidden, ff));
    }

    static std::shared_ptr<AneSubgraphWrapper> create_gelu_mlp(size_t chunk_m,
                                                               const py::object &up_obj,
                                                               const py::object &down_obj,
                                                               const std::string &quant_str) {
        const auto &up = unpack_tensor(up_obj, "up");
        const auto &down = unpack_tensor(down_obj, "down");
        check_cpu_weight(up, "up");
        check_cpu_weight(down, "down");
        TORCH_CHECK(up.scalar_type() == down.scalar_type(), "up and down dtypes must match");
        TORCH_CHECK(up.dim() == 2 && down.dim() == 2, "up and down must be 2D matrices");
        const size_t ff = static_cast<size_t>(up.size(0));
        const size_t hidden = static_cast<size_t>(up.size(1));
        TORCH_CHECK(static_cast<size_t>(down.size(0)) == hidden &&
                        static_cast<size_t>(down.size(1)) == ff,
                    "MLP weight shapes mismatch");
        const hipDataType dt = to_hip_dtype(up.scalar_type());
        const AuroraAneQuant q = parse_quant(quant_str);
        auroraAneSubgraph_t h = nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneSubgraphCreateGeluMlp(chunk_m, hidden, ff, up.data_ptr(),
                                                 down.data_ptr(), dt, q, &h));
        }
        return std::shared_ptr<AneSubgraphWrapper>(new AneSubgraphWrapper(h, chunk_m, hidden, ff));
    }

    ~AneSubgraphWrapper() {
        if (handle_) {
            destroy_without_gil([this] { auroraAneSubgraphDestroy(handle_); });
            handle_ = nullptr;
        }
    }

    AneSubgraphWrapper(const AneSubgraphWrapper &) = delete;
    AneSubgraphWrapper &operator=(const AneSubgraphWrapper &) = delete;

    size_t resident_bytes() const { return auroraAneSubgraphResidentBytes(handle_); }
    size_t chunk_m() const { return chunk_m_; }
    size_t hidden() const { return hidden_; }
    size_t ff() const { return ff_; }

    void kick(const py::object &x_obj) {
        const auto &x = unpack_tensor(x_obj, "x");
        check_aurora_tensor(x, "x");
        TORCH_CHECK(x.dim() == 2 && static_cast<size_t>(x.size(1)) == hidden_,
                    "x must have shape [m, ", hidden_, "]");
        const size_t m = static_cast<size_t>(x.size(0));
        const hipDataType dt = to_hip_dtype(x.scalar_type());
        const hipStream_t s = stream();
        py::gil_scoped_release release;
        check(auroraAneSubgraphKick(handle_, x.data_ptr(), dt, m, s));
    }

    py::object finish(const py::object &y_obj, bool accumulate) {
        const auto &y = unpack_tensor(y_obj, "y");
        check_aurora_tensor(y, "y");
        TORCH_CHECK(y.dim() == 2 && static_cast<size_t>(y.size(1)) == hidden_,
                    "y must have shape [m, ", hidden_, "]");
        const size_t m = static_cast<size_t>(y.size(0));
        const hipDataType dt = to_hip_dtype(y.scalar_type());
        const hipStream_t s = stream();
        {
            py::gil_scoped_release release;
            check(auroraAneSubgraphFinish(handle_, y.data_ptr(), dt, m, accumulate ? 1 : 0, s));
        }
        return y_obj;
    }

  private:
    AneSubgraphWrapper(auroraAneSubgraph_t h, size_t chunk_m, size_t hidden, size_t ff)
        : handle_(h), chunk_m_(chunk_m), hidden_(hidden), ff_(ff) {}

    auroraAneSubgraph_t handle_ = nullptr;
    size_t chunk_m_ = 0;
    size_t hidden_ = 0;
    size_t ff_ = 0;
};

class AneFrozenLinearWrapper;

struct AneSplitToken {
    std::shared_ptr<AneFrozenLinearWrapper> owner;
    AuroraAneSplitState state{};
    hipStream_t stream = nullptr;

    ~AneSplitToken();
    AneSplitToken() = default;
    AneSplitToken(const AneSplitToken &) = delete;
    AneSplitToken &operator=(const AneSplitToken &) = delete;

    bool active() const { return state.active != 0; }
    size_t ane_rows() const { return state.aneRows; }
    size_t tokens() const { return state.tokens; }
    bool kicked_ane() const { return state.kickedFirst != 0; }
};

class AneFrozenLinearWrapper : public std::enable_shared_from_this<AneFrozenLinearWrapper> {
  public:
    AneFrozenLinearWrapper(size_t chunk_m, const py::object &weights_obj,
                           const py::object &bias_obj, const std::string &quant_str,
                           bool compile_backward_transpose, size_t min_ane_tokens)
        : chunk_m_(chunk_m), min_ane_tokens_(min_ane_tokens) {
        const auto &w = unpack_tensor(weights_obj, "weights");
        check_cpu_weight(w, "weights");
        TORCH_CHECK(w.dim() == 2, "weights must be 2D [out_features, in_features]");
        out_features_ = static_cast<size_t>(w.size(0));
        in_features_ = static_cast<size_t>(w.size(1));
        const hipDataType dt = to_hip_dtype(w.scalar_type());
        const void *bias_ptr = nullptr;
        if (!bias_obj.is_none()) {
            const auto &b = unpack_tensor(bias_obj, "bias");
            check_cpu_weight(b, "bias");
            TORCH_CHECK(b.dim() == 1 && static_cast<size_t>(b.size(0)) == out_features_,
                        "bias must have shape [out_features]");
            TORCH_CHECK(b.scalar_type() == w.scalar_type(), "bias dtype must match weights dtype");
            bias_ptr = b.data_ptr();
        }
        const AuroraAneQuant q = parse_quant(quant_str);
        auroraAneFrozenLinear_t h = nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneFrozenLinearCreate(chunk_m_, in_features_, out_features_, w.data_ptr(),
                                              bias_ptr, dt, q,
                                              compile_backward_transpose ? 1 : 0, min_ane_tokens_,
                                              &h));
        }
        handle_ = h;
    }

    ~AneFrozenLinearWrapper() {
        if (handle_) {
            destroy_without_gil([this] { auroraAneFrozenLinearDestroy(handle_); });
            handle_ = nullptr;
        }
    }

    AneFrozenLinearWrapper(const AneFrozenLinearWrapper &) = delete;
    AneFrozenLinearWrapper &operator=(const AneFrozenLinearWrapper &) = delete;

    auroraAneFrozenLinear_t raw_handle() const { return handle_; }
    size_t chunk_m() const { return chunk_m_; }
    size_t in_features() const { return in_features_; }
    size_t out_features() const { return out_features_; }
    size_t min_ane_tokens() const { return min_ane_tokens_; }
    bool has_forward_ane() const { return auroraAneFrozenLinearHasForwardAne(handle_) != 0; }
    bool has_backward_ane() const { return auroraAneFrozenLinearHasBackwardAne(handle_) != 0; }

    py::object forward(const py::object &x_obj, const py::object &gpu_w_obj,
                       const py::object &gpu_b_obj, py::object out_obj,
                       const std::string &policy_str, double explicit_ane_share) {
        const auto &x = unpack_tensor(x_obj, "x");
        check_aurora_tensor(x, "x");
        TORCH_CHECK(x.dim() == 2 && static_cast<size_t>(x.size(1)) == in_features_,
                    "x must have shape [tokens, ", in_features_, "]");
        const size_t tokens = static_cast<size_t>(x.size(0));
        const hipDataType dt = to_hip_dtype(x.scalar_type());
        const void *gw_ptr = nullptr;
        const void *gb_ptr = nullptr;
        if (!gpu_w_obj.is_none()) {
            const auto &gw = unpack_tensor(gpu_w_obj, "gpu_weights");
            check_aurora_tensor(gw, "gpu_weights");
            TORCH_CHECK(gw.scalar_type() == x.scalar_type() && gw.dim() == 2 &&
                            static_cast<size_t>(gw.size(0)) == out_features_ &&
                            static_cast<size_t>(gw.size(1)) == in_features_,
                        "gpu_weights shape or dtype mismatch");
            gw_ptr = gw.data_ptr();
        }
        if (!gpu_b_obj.is_none()) {
            const auto &gb = unpack_tensor(gpu_b_obj, "gpu_bias");
            check_aurora_tensor(gb, "gpu_bias");
            TORCH_CHECK(gb.scalar_type() == x.scalar_type() && gb.dim() == 1 &&
                            static_cast<size_t>(gb.size(0)) == out_features_,
                        "gpu_bias shape or dtype mismatch");
            gb_ptr = gb.data_ptr();
        }
        if (out_obj.is_none()) {
            out_obj = alloc_aurora(
                py::make_tuple(static_cast<int64_t>(tokens), static_cast<int64_t>(out_features_)),
                py_dtype_for(x.scalar_type()));
        }
        const auto &out = unpack_tensor(out_obj, "out");
        check_aurora_tensor(out, "out");
        TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.dim() == 2 &&
                        static_cast<size_t>(out.size(0)) == tokens &&
                        static_cast<size_t>(out.size(1)) == out_features_,
                    "out shape or dtype mismatch");
        const AuroraAneSplitPolicy policy = parse_policy(policy_str);
        const hipStream_t s = stream();
        const hipblasHandle_t blas = gw_ptr ? shared_blas_handle(s) : nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneFrozenLinearForward(handle_, blas, x.data_ptr(), gw_ptr, gb_ptr,
                                               out.data_ptr(), dt, tokens, policy,
                                               explicit_ane_share, s));
        }
        return out_obj;
    }

    py::object backward_input(const py::object &dy_obj, const py::object &gpu_w_obj,
                              py::object out_obj, const std::string &policy_str,
                              double explicit_ane_share) {
        const auto &dy = unpack_tensor(dy_obj, "dy");
        check_aurora_tensor(dy, "dy");
        TORCH_CHECK(dy.dim() == 2 && static_cast<size_t>(dy.size(1)) == out_features_,
                    "dy must have shape [tokens, ", out_features_, "]");
        const size_t tokens = static_cast<size_t>(dy.size(0));
        const hipDataType dt = to_hip_dtype(dy.scalar_type());
        const void *gw_ptr = nullptr;
        if (!gpu_w_obj.is_none()) {
            const auto &gw = unpack_tensor(gpu_w_obj, "gpu_weights");
            check_aurora_tensor(gw, "gpu_weights");
            TORCH_CHECK(gw.scalar_type() == dy.scalar_type() && gw.dim() == 2 &&
                            static_cast<size_t>(gw.size(0)) == out_features_ &&
                            static_cast<size_t>(gw.size(1)) == in_features_,
                        "gpu_weights shape or dtype mismatch");
            gw_ptr = gw.data_ptr();
        }
        if (out_obj.is_none()) {
            out_obj = alloc_aurora(
                py::make_tuple(static_cast<int64_t>(tokens), static_cast<int64_t>(in_features_)),
                py_dtype_for(dy.scalar_type()));
        }
        const auto &dx = unpack_tensor(out_obj, "out");
        check_aurora_tensor(dx, "out");
        TORCH_CHECK(dx.scalar_type() == dy.scalar_type() && dx.dim() == 2 &&
                        static_cast<size_t>(dx.size(0)) == tokens &&
                        static_cast<size_t>(dx.size(1)) == in_features_,
                    "out shape or dtype mismatch");
        const AuroraAneSplitPolicy policy = parse_policy(policy_str);
        const hipStream_t s = stream();
        const hipblasHandle_t blas = gw_ptr ? shared_blas_handle(s) : nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneFrozenLinearBackwardInput(handle_, blas, dy.data_ptr(), gw_ptr,
                                                     dx.data_ptr(), dt, tokens, policy,
                                                     explicit_ane_share, s));
        }
        return out_obj;
    }

    std::shared_ptr<AneSplitToken> kick_forward(const py::object &x_obj,
                                                const py::object &gpu_w_obj,
                                                const py::object &gpu_b_obj,
                                                const std::string &policy_str,
                                                double explicit_ane_share) {
        const auto &x = unpack_tensor(x_obj, "x");
        check_aurora_tensor(x, "x");
        TORCH_CHECK(x.dim() == 2 && static_cast<size_t>(x.size(1)) == in_features_,
                    "x must have shape [tokens, ", in_features_, "]");
        const size_t tokens = static_cast<size_t>(x.size(0));
        const hipDataType dt = to_hip_dtype(x.scalar_type());
        const void *gw_ptr = nullptr;
        const void *gb_ptr = nullptr;
        if (!gpu_w_obj.is_none()) {
            const auto &gw = unpack_tensor(gpu_w_obj, "gpu_weights");
            check_aurora_tensor(gw, "gpu_weights");
            TORCH_CHECK(gw.scalar_type() == x.scalar_type() && gw.dim() == 2 &&
                            static_cast<size_t>(gw.size(0)) == out_features_ &&
                            static_cast<size_t>(gw.size(1)) == in_features_,
                        "gpu_weights shape or dtype mismatch");
            gw_ptr = gw.data_ptr();
        }
        if (!gpu_b_obj.is_none()) {
            const auto &gb = unpack_tensor(gpu_b_obj, "gpu_bias");
            check_aurora_tensor(gb, "gpu_bias");
            TORCH_CHECK(gb.scalar_type() == x.scalar_type() && gb.dim() == 1 &&
                            static_cast<size_t>(gb.size(0)) == out_features_,
                        "gpu_bias shape or dtype mismatch");
            gb_ptr = gb.data_ptr();
        }
        const AuroraAneSplitPolicy policy = parse_policy(policy_str);
        const hipStream_t s = stream();
        const hipblasHandle_t blas = gw_ptr ? shared_blas_handle(s) : nullptr;
        auto token = std::make_shared<AneSplitToken>();
        token->owner = shared_from_this();
        token->stream = s;
        {
            py::gil_scoped_release release;
            check(auroraAneFrozenLinearKickForward(handle_, blas, x.data_ptr(), gw_ptr, gb_ptr, dt,
                                                   tokens, policy, explicit_ane_share, s,
                                                   &token->state));
        }
        return token;
    }

    py::object finish_forward(const std::shared_ptr<AneSplitToken> &token,
                              const py::object &x_obj, const py::object &gpu_w_obj,
                              const py::object &gpu_b_obj, py::object out_obj, bool accumulate) {
        TORCH_CHECK(token && token->owner.get() == this,
                    "AneSplitToken does not belong to this AneFrozenLinear");
        TORCH_CHECK(token->state.active != 0, "AneSplitToken is already consumed or aborted");
        const hipStream_t s = stream();
        TORCH_CHECK(s == token->stream,
                    "finish_forward must be called on the same stream as kick_forward");
        const auto &x = unpack_tensor(x_obj, "x");
        check_aurora_tensor(x, "x");
        TORCH_CHECK(x.dim() == 2 && static_cast<size_t>(x.size(1)) == in_features_,
                    "x must have shape [tokens, ", in_features_, "]");
        const size_t tokens = static_cast<size_t>(x.size(0));
        const hipDataType dt = to_hip_dtype(x.scalar_type());
        TORCH_CHECK(tokens == token->state.tokens && dt == token->state.dtype,
                    "finish_forward x shape/dtype must match kick_forward");
        const void *gw_ptr = nullptr;
        const void *gb_ptr = nullptr;
        if (!gpu_w_obj.is_none()) {
            const auto &gw = unpack_tensor(gpu_w_obj, "gpu_weights");
            check_aurora_tensor(gw, "gpu_weights");
            TORCH_CHECK(gw.scalar_type() == x.scalar_type() && gw.dim() == 2 &&
                            static_cast<size_t>(gw.size(0)) == out_features_ &&
                            static_cast<size_t>(gw.size(1)) == in_features_,
                        "gpu_weights shape or dtype mismatch");
            gw_ptr = gw.data_ptr();
        }
        if (!gpu_b_obj.is_none()) {
            const auto &gb = unpack_tensor(gpu_b_obj, "gpu_bias");
            check_aurora_tensor(gb, "gpu_bias");
            TORCH_CHECK(gb.scalar_type() == x.scalar_type() && gb.dim() == 1 &&
                            static_cast<size_t>(gb.size(0)) == out_features_,
                        "gpu_bias shape or dtype mismatch");
            gb_ptr = gb.data_ptr();
        }
        if (out_obj.is_none()) {
            TORCH_CHECK(!accumulate, "finish_forward with accumulate=True requires an explicit out tensor");
            out_obj = alloc_aurora(
                py::make_tuple(static_cast<int64_t>(tokens), static_cast<int64_t>(out_features_)),
                py_dtype_for(x.scalar_type()));
        }
        const auto &out = unpack_tensor(out_obj, "out");
        check_aurora_tensor(out, "out");
        TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.dim() == 2 &&
                        static_cast<size_t>(out.size(0)) == tokens &&
                        static_cast<size_t>(out.size(1)) == out_features_,
                    "out shape or dtype mismatch");
        const hipblasHandle_t blas = gw_ptr ? shared_blas_handle(s) : nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneFrozenLinearFinishForward(handle_, &token->state, blas, x.data_ptr(),
                                                     gw_ptr, gb_ptr, out.data_ptr(),
                                                     accumulate ? 1 : 0, s));
        }
        return out_obj;
    }

    std::shared_ptr<AneSplitToken> kick_backward_input(const py::object &dy_obj,
                                                       const py::object &gpu_w_obj,
                                                       const std::string &policy_str,
                                                       double explicit_ane_share) {
        const auto &dy = unpack_tensor(dy_obj, "dy");
        check_aurora_tensor(dy, "dy");
        TORCH_CHECK(dy.dim() == 2 && static_cast<size_t>(dy.size(1)) == out_features_,
                    "dy must have shape [tokens, ", out_features_, "]");
        const size_t tokens = static_cast<size_t>(dy.size(0));
        const hipDataType dt = to_hip_dtype(dy.scalar_type());
        const void *gw_ptr = nullptr;
        if (!gpu_w_obj.is_none()) {
            const auto &gw = unpack_tensor(gpu_w_obj, "gpu_weights");
            check_aurora_tensor(gw, "gpu_weights");
            TORCH_CHECK(gw.scalar_type() == dy.scalar_type() && gw.dim() == 2 &&
                            static_cast<size_t>(gw.size(0)) == out_features_ &&
                            static_cast<size_t>(gw.size(1)) == in_features_,
                        "gpu_weights shape or dtype mismatch");
            gw_ptr = gw.data_ptr();
        }
        const AuroraAneSplitPolicy policy = parse_policy(policy_str);
        const hipStream_t s = stream();
        const hipblasHandle_t blas = gw_ptr ? shared_blas_handle(s) : nullptr;
        auto token = std::make_shared<AneSplitToken>();
        token->owner = shared_from_this();
        token->stream = s;
        {
            py::gil_scoped_release release;
            check(auroraAneFrozenLinearKickBackwardInput(handle_, blas, dy.data_ptr(), gw_ptr, dt,
                                                         tokens, policy, explicit_ane_share, s,
                                                         &token->state));
        }
        return token;
    }

    py::object finish_backward_input(const std::shared_ptr<AneSplitToken> &token,
                                     const py::object &dy_obj, const py::object &gpu_w_obj,
                                     py::object out_obj, bool accumulate) {
        TORCH_CHECK(token && token->owner.get() == this,
                    "AneSplitToken does not belong to this AneFrozenLinear");
        TORCH_CHECK(token->state.active != 0, "AneSplitToken is already consumed or aborted");
        const hipStream_t s = stream();
        TORCH_CHECK(
            s == token->stream,
            "finish_backward_input must be called on the same stream as kick_backward_input");
        const auto &dy = unpack_tensor(dy_obj, "dy");
        check_aurora_tensor(dy, "dy");
        TORCH_CHECK(dy.dim() == 2 && static_cast<size_t>(dy.size(1)) == out_features_,
                    "dy must have shape [tokens, ", out_features_, "]");
        const size_t tokens = static_cast<size_t>(dy.size(0));
        const hipDataType dt = to_hip_dtype(dy.scalar_type());
        TORCH_CHECK(tokens == token->state.tokens && dt == token->state.dtype,
                    "finish_backward_input dy shape/dtype must match kick_backward_input");
        const void *gw_ptr = nullptr;
        if (!gpu_w_obj.is_none()) {
            const auto &gw = unpack_tensor(gpu_w_obj, "gpu_weights");
            check_aurora_tensor(gw, "gpu_weights");
            TORCH_CHECK(gw.scalar_type() == dy.scalar_type() && gw.dim() == 2 &&
                            static_cast<size_t>(gw.size(0)) == out_features_ &&
                            static_cast<size_t>(gw.size(1)) == in_features_,
                        "gpu_weights shape or dtype mismatch");
            gw_ptr = gw.data_ptr();
        }
        if (out_obj.is_none()) {
            TORCH_CHECK(!accumulate,
                        "finish_backward_input with accumulate=True requires an explicit out tensor");
            out_obj = alloc_aurora(
                py::make_tuple(static_cast<int64_t>(tokens), static_cast<int64_t>(in_features_)),
                py_dtype_for(dy.scalar_type()));
        }
        const auto &dx = unpack_tensor(out_obj, "out");
        check_aurora_tensor(dx, "out");
        TORCH_CHECK(dx.scalar_type() == dy.scalar_type() && dx.dim() == 2 &&
                        static_cast<size_t>(dx.size(0)) == tokens &&
                        static_cast<size_t>(dx.size(1)) == in_features_,
                    "out shape or dtype mismatch");
        const hipblasHandle_t blas = gw_ptr ? shared_blas_handle(s) : nullptr;
        {
            py::gil_scoped_release release;
            check(auroraAneFrozenLinearFinishBackwardInput(handle_, &token->state, blas,
                                                           dy.data_ptr(), gw_ptr, dx.data_ptr(),
                                                           accumulate ? 1 : 0, s));
        }
        return out_obj;
    }

    void abort_split(const std::shared_ptr<AneSplitToken> &token) {
        if (!token)
            return;
        TORCH_CHECK(token->owner.get() == this,
                    "AneSplitToken does not belong to this AneFrozenLinear");
        if (token->state.active == 0)
            return;
        const hipStream_t s = token->stream ? token->stream : stream();
        py::gil_scoped_release release;
        check(auroraAneFrozenLinearAbortSplit(handle_, &token->state, s));
    }

  private:
    auroraAneFrozenLinear_t handle_ = nullptr;
    size_t chunk_m_ = 0;
    size_t in_features_ = 0;
    size_t out_features_ = 0;
    size_t min_ane_tokens_ = 0;
};

AneSplitToken::~AneSplitToken() {
    if (owner && state.active != 0) {
        auroraAneFrozenLinear_t h = owner->raw_handle();
        if (h) {
            destroy_without_gil(
                [this, h] { (void)auroraAneFrozenLinearAbortSplit(h, &state, stream); });
        }
    }
}

#endif // AURORA_HAS_ANE

} // namespace

void register_ane_module(py::module_ &m) {
    // External Vulkan/DMA-BUF/SYNC_FILE caps live in libaurora_hip (always available).
    m.def("interop_caps", &interop_caps_dict);

#ifdef AURORA_HAS_ANE
    PyObject *cleanup = PyCapsule_New(&rt_slot(), nullptr, &destroy_rt);
    if (!cleanup)
        throw py::error_already_set();
    m.attr("_ane_runtime_cleanup") = py::reinterpret_steal<py::object>(cleanup);
    m.def("ane_available", [] { return auroraAneAvailable() != 0; });
    m.def("ane_device_info", &device_info_dict);
    m.def("ane_default_channel_share",
          [](uint32_t chip_family, bool has_gpu_matrix_units) {
              return auroraAneDefaultChannelShare(chip_family, has_gpu_matrix_units ? 1 : 0);
          },
          py::arg("chip_family") = 17u, py::arg("has_gpu_matrix_units") = true);
    m.def("ane_default_token_share",
          [](uint32_t chip_family, bool has_gpu_matrix_units) {
              return auroraAneDefaultTokenShare(chip_family, has_gpu_matrix_units ? 1 : 0);
          },
          py::arg("chip_family") = 17u, py::arg("has_gpu_matrix_units") = true);
    m.def(
        "ane_solve_two_point_split",
        [](double gpu_only_ns, const py::dict &low_point, const py::dict &high_point,
           double min_gain) {
            AuroraAneCalibrationPoint low = parse_calib_point(low_point);
            AuroraAneCalibrationPoint high = parse_calib_point(high_point);
            AuroraAneSplitDecision dec{};
            check(auroraAneSolveTwoPointSplit(gpu_only_ns, &low, &high, min_gain, &dec));
            py::dict out;
            out["ane_share"] = dec.aneShare;
            out["contention_factor"] = dec.contentionFactor;
            out["predicted_gain"] = dec.predictedGain;
            out["use_ane"] = static_cast<bool>(dec.useAne);
            return out;
        },
        py::arg("gpu_only_ns"), py::arg("low_point"), py::arg("high_point"),
        py::arg("min_gain") = 0.02);
    m.def("ane_align_split_units", &auroraAneAlignSplitUnits, py::arg("total"), py::arg("share"),
          py::arg("unit"));
    m.def("ane_surface_row_stride_bytes", &auroraAneSurfaceRowStrideBytes, py::arg("chunk_m"));
    m.def("ane_surface_alloc_bytes", &auroraAneSurfaceAllocBytes, py::arg("channels"),
          py::arg("chunk_m"));
    m.def("ane_pack_surface", &pack_surface, py::arg("src"), py::arg("dst") = py::none(),
          py::arg("row_stride_bytes") = 0);
    m.def("ane_unpack_surface", &unpack_surface, py::arg("src"), py::arg("dst") = py::none(),
          py::arg("m") = 0, py::arg("channels") = 0, py::arg("row_stride_bytes") = 0,
          py::arg("accumulate") = false);
    m.def("ane_clear_calibration_cache", [] { auroraAneClearCalibrationCache(); });

    py::class_<AneSharedSurfaceWrapper, std::shared_ptr<AneSharedSurfaceWrapper>>(
        m, "AneSharedSurface")
        .def(py::init<size_t>(), py::arg("size_bytes"))
        .def_property_readonly("size_bytes", &AneSharedSurfaceWrapper::size_bytes);

    py::class_<AneLinearWrapper, std::shared_ptr<AneLinearWrapper>>(m, "AneLinear")
        .def(py::init<size_t, const py::object &, const py::object &, const std::string &,
                      std::shared_ptr<AneSharedSurfaceWrapper>,
                      std::shared_ptr<AneSharedSurfaceWrapper>>(),
             py::arg("chunk_m"), py::arg("weights"), py::arg("bias") = py::none(),
             py::arg("quant") = "int8", py::arg("shared_input") = nullptr,
             py::arg("shared_output") = nullptr, py::keep_alive<1, 6>(), py::keep_alive<1, 7>())
        .def_property_readonly("resident_bytes", &AneLinearWrapper::resident_bytes)
        .def_property_readonly("uses_dma_buf", &AneLinearWrapper::uses_dma_buf)
        .def_property_readonly("chunk_m", &AneLinearWrapper::chunk_m)
        .def_property_readonly("in_features", &AneLinearWrapper::in_features)
        .def_property_readonly("out_features", &AneLinearWrapper::out_features)
        .def("cached_split_decision", &AneLinearWrapper::cached_split_decision, py::arg("m"),
             py::arg("dtype") = py::none())
        .def("kick", &AneLinearWrapper::kick, py::arg("x"))
        .def("finish", &AneLinearWrapper::finish, py::arg("y"), py::arg("accumulate") = false)
        .def("forward", &AneLinearWrapper::forward, py::arg("x"),
             py::arg("gpu_weights") = py::none(), py::arg("gpu_bias") = py::none(),
             py::arg("out") = py::none(), py::arg("policy") = "auto",
             py::arg("explicit_ane_share") = 0.0);

    py::class_<AneMultiLinearWrapper, std::shared_ptr<AneMultiLinearWrapper>>(m, "AneMultiLinear")
        .def(py::init<size_t, size_t, const py::sequence &, const py::object &,
                      std::shared_ptr<AneSharedSurfaceWrapper>, const py::object &>(),
             py::arg("chunk_m"), py::arg("in_features"), py::arg("weights"),
             py::arg("biases") = py::none(), py::arg("shared_input") = nullptr,
             py::arg("shared_outputs") = py::none(), py::keep_alive<1, 6>(),
             py::keep_alive<1, 7>())
        .def_property_readonly("output_count", &AneMultiLinearWrapper::output_count)
        .def_property_readonly("resident_bytes", &AneMultiLinearWrapper::resident_bytes)
        .def_property_readonly("uses_dma_buf", &AneMultiLinearWrapper::uses_dma_buf)
        .def_property_readonly("chunk_m", &AneMultiLinearWrapper::chunk_m)
        .def_property_readonly("in_features", &AneMultiLinearWrapper::in_features)
        .def_property_readonly("out_features_list", &AneMultiLinearWrapper::out_features_list)
        .def("kick", &AneMultiLinearWrapper::kick, py::arg("x"))
        .def("finish", &AneMultiLinearWrapper::finish, py::arg("outs") = py::none(),
             py::arg("dtype") = py::none(), py::arg("m") = 0, py::arg("accumulate") = false);

    py::class_<AneSubgraphWrapper, std::shared_ptr<AneSubgraphWrapper>>(m, "AneSubgraph")
        .def_static("swiglu",
                    [](size_t chunk_m, const py::object &gate, const py::object &up,
                       const py::object &down, const std::string &quant) {
                        return AneSubgraphWrapper::create_gated(chunk_m, gate, up, down, quant,
                                                                false);
                    },
                    py::arg("chunk_m"), py::arg("gate"), py::arg("up"), py::arg("down"),
                    py::arg("quant") = "int8")
        .def_static("geglu",
                    [](size_t chunk_m, const py::object &gate, const py::object &up,
                       const py::object &down, const std::string &quant) {
                        return AneSubgraphWrapper::create_gated(chunk_m, gate, up, down, quant,
                                                                true);
                    },
                    py::arg("chunk_m"), py::arg("gate"), py::arg("up"), py::arg("down"),
                    py::arg("quant") = "int8")
        .def_static("gelu_mlp", &AneSubgraphWrapper::create_gelu_mlp, py::arg("chunk_m"),
                    py::arg("up"), py::arg("down"), py::arg("quant") = "int8")
        .def_property_readonly("resident_bytes", &AneSubgraphWrapper::resident_bytes)
        .def_property_readonly("chunk_m", &AneSubgraphWrapper::chunk_m)
        .def_property_readonly("hidden", &AneSubgraphWrapper::hidden)
        .def_property_readonly("ff", &AneSubgraphWrapper::ff)
        .def("kick", &AneSubgraphWrapper::kick, py::arg("x"))
        .def("finish", &AneSubgraphWrapper::finish, py::arg("y"), py::arg("accumulate") = false);

    py::class_<AneSplitToken, std::shared_ptr<AneSplitToken>>(m, "AneSplitToken")
        .def_property_readonly("active", &AneSplitToken::active)
        .def_property_readonly("ane_rows", &AneSplitToken::ane_rows)
        .def_property_readonly("tokens", &AneSplitToken::tokens)
        .def_property_readonly("kicked_ane", &AneSplitToken::kicked_ane);

    py::class_<AneFrozenLinearWrapper, std::shared_ptr<AneFrozenLinearWrapper>>(m, "AneFrozenLinear")
        .def(py::init<size_t, const py::object &, const py::object &, const std::string &, bool,
                      size_t>(),
             py::arg("chunk_m"), py::arg("weights"), py::arg("bias") = py::none(),
             py::arg("quant") = "int8", py::arg("compile_backward_transpose") = true,
             py::arg("min_ane_tokens") = 32)
        .def_property_readonly("chunk_m", &AneFrozenLinearWrapper::chunk_m)
        .def_property_readonly("in_features", &AneFrozenLinearWrapper::in_features)
        .def_property_readonly("out_features", &AneFrozenLinearWrapper::out_features)
        .def_property_readonly("min_ane_tokens", &AneFrozenLinearWrapper::min_ane_tokens)
        .def_property_readonly("has_forward_ane", &AneFrozenLinearWrapper::has_forward_ane)
        .def_property_readonly("has_backward_ane", &AneFrozenLinearWrapper::has_backward_ane)
        .def("forward", &AneFrozenLinearWrapper::forward, py::arg("x"),
             py::arg("gpu_weights") = py::none(), py::arg("gpu_bias") = py::none(),
             py::arg("out") = py::none(), py::arg("policy") = "auto",
             py::arg("explicit_ane_share") = 0.0)
        .def("backward_input", &AneFrozenLinearWrapper::backward_input, py::arg("dy"),
             py::arg("gpu_weights") = py::none(), py::arg("out") = py::none(),
             py::arg("policy") = "auto", py::arg("explicit_ane_share") = 0.0)
        .def("kick_forward", &AneFrozenLinearWrapper::kick_forward, py::arg("x"),
             py::arg("gpu_weights") = py::none(), py::arg("gpu_bias") = py::none(),
             py::arg("policy") = "auto", py::arg("explicit_ane_share") = 0.0)
        .def("finish_forward", &AneFrozenLinearWrapper::finish_forward, py::arg("token"),
             py::arg("x"), py::arg("gpu_weights") = py::none(), py::arg("gpu_bias") = py::none(),
             py::arg("out") = py::none(), py::arg("accumulate") = false)
        .def("kick_backward_input", &AneFrozenLinearWrapper::kick_backward_input, py::arg("dy"),
             py::arg("gpu_weights") = py::none(), py::arg("policy") = "auto",
             py::arg("explicit_ane_share") = 0.0)
        .def("finish_backward_input", &AneFrozenLinearWrapper::finish_backward_input,
             py::arg("token"), py::arg("dy"), py::arg("gpu_weights") = py::none(),
             py::arg("out") = py::none(), py::arg("accumulate") = false)
        .def("abort_split", &AneFrozenLinearWrapper::abort_split, py::arg("token"));
#else
    m.def("ane_available", [] { return false; });
    m.def("ane_device_info", [] {
        py::dict d;
        d["available"] = false;
        d["compiled_with_lily_ane"] = false;
        d["device_path"] = "";
        d["abi_version"] = 0;
        d["chip_family"] = 0;
        d["tile_count"] = 0;
        d["supports_dma_buf_sync"] = false;
        d["supports_external_surfaces"] = false;
        d["drops_replay_snapshot"] = false;
        return d;
    });
#endif
}

} // namespace ta
