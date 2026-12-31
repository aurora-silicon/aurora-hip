// Pybind11 bindings for Gated DeltaNet (libaurora_gdn) and quantized NAX /
// sorted grouped MoE kernels (libaurora_quant).
// Follows jit_launch.cpp's pattern: unpack tensors via THPVariable_Unpack and
// allocate outputs via Python torch.empty so _C needs no libtorch_python linkage.
#include <ATen/ATen.h>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>

#if defined(AURORA_HAS_GDN) || defined(AURORA_HAS_QUANT)
#include <memory>
#endif

#ifdef AURORA_HAS_GDN
#include <aurora/gdn.h>
#endif
#ifdef AURORA_HAS_QUANT
#include <aurora/nvfp4.h>
#include <aurora/quant_nax.h>
#endif

namespace ta {
namespace py = pybind11;
hipStream_t stream();
void check(hipError_t);

namespace {

#if defined(AURORA_HAS_GDN) || defined(AURORA_HAS_QUANT)

struct TensorRuntime {
    PyTypeObject *tensor_type = nullptr;
    py::object empty_fn;
    py::object dtype_f16;
    py::object dtype_f32;
    py::object dtype_bf16;
    py::object dtype_i8;
    py::object dtype_u8;
    py::object dtype_u16;
    py::object dtype_u32;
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
        fresh->tensor_type = reinterpret_cast<PyTypeObject *>(torch.attr("Tensor").ptr());
        fresh->empty_fn = torch.attr("empty");
        fresh->dtype_f16 = torch.attr("float16");
        fresh->dtype_f32 = torch.attr("float32");
        fresh->dtype_bf16 = torch.attr("bfloat16");
        fresh->dtype_i8 = torch.attr("int8");
        fresh->dtype_u8 = torch.attr("uint8");
        // Allocate int16/int32 so returned bit-packed tensors work with all
        // torch_aurora PrivateUse1 ATen ops (e.g. torch.stack, copy_); inputs
        // still accept both signed and unsigned 16/32-bit integer dtypes.
        fresh->dtype_u16 = torch.attr("int16");
        fresh->dtype_u32 = torch.attr("int32");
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
        TORCH_CHECK(false, "Expected float32, float16, or bfloat16 tensor, got ", dt);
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

void check_aurora(const at::Tensor &t, const char *name) {
    TORCH_CHECK(t.device().type() == at::kPrivateUse1, name, " must be an Aurora tensor");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

void check_aurora_fp(const at::Tensor &t, const char *name) {
    check_aurora(t, name);
    to_hip_dtype(t.scalar_type());
}

void check_aurora_f32(const at::Tensor &t, const char *name) {
    check_aurora(t, name);
    TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32");
}

py::object alloc_aurora(py::tuple shape, const py::object &dtype) {
    auto &rt = get_rt();
    return rt.empty_fn(shape, py::arg("dtype") = dtype, py::arg("device") = rt.aurora_device);
}

#endif // AURORA_HAS_GDN || AURORA_HAS_QUANT

#ifdef AURORA_HAS_GDN

py::object gdn_causal_conv1d_op(const py::object &x_obj, const py::object &weight_obj,
                                const py::object &bias_obj, const py::object &state_in_obj,
                                const py::object &state_out_obj, py::object out_obj,
                                bool apply_silu) {
    const auto &x = unpack_tensor(x_obj, "x");
    const auto &weight = unpack_tensor(weight_obj, "weight");
    check_aurora_fp(x, "x");
    check_aurora_f32(weight, "weight");
    TORCH_CHECK(x.dim() == 2, "x must be 2D [seq_len, channels]");
    TORCH_CHECK(weight.dim() == 2, "weight must be 2D [channels, kernel_size]");
    const int64_t seq_len = x.size(0);
    const int64_t channels = x.size(1);
    const int kernel_size = static_cast<int>(weight.size(1));
    TORCH_CHECK(weight.size(0) == channels, "weight channel mismatch");
    TORCH_CHECK(kernel_size >= 1, "kernel_size must be >= 1");

    const float *bias_ptr = nullptr;
    if (!bias_obj.is_none()) {
        const auto &b = unpack_tensor(bias_obj, "bias");
        check_aurora_f32(b, "bias");
        TORCH_CHECK(b.dim() == 1 && b.size(0) == channels, "bias must have shape [channels]");
        bias_ptr = b.data_ptr<float>();
    }
    const float *state_in_ptr = nullptr;
    if (!state_in_obj.is_none()) {
        const auto &si = unpack_tensor(state_in_obj, "state_in");
        check_aurora_f32(si, "state_in");
        TORCH_CHECK(si.dim() == 2 && si.size(0) == kernel_size - 1 && si.size(1) == channels,
                    "state_in must have shape [kernel_size - 1, channels]");
        state_in_ptr = si.data_ptr<float>();
    }
    float *state_out_ptr = nullptr;
    if (!state_out_obj.is_none()) {
        const auto &so = unpack_tensor(state_out_obj, "state_out");
        check_aurora_f32(so, "state_out");
        TORCH_CHECK(so.dim() == 2 && so.size(0) == kernel_size - 1 && so.size(1) == channels,
                    "state_out must have shape [kernel_size - 1, channels]");
        state_out_ptr = so.data_ptr<float>();
    }
    if (out_obj.is_none()) {
        out_obj = alloc_aurora(py::make_tuple(seq_len, channels), py_dtype_for(x.scalar_type()));
    }
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.sizes().equals(x.sizes()),
                "out shape or dtype mismatch");

    check(auroraGdnCausalConv1d(x.data_ptr(), weight.data_ptr<float>(), bias_ptr, state_in_ptr,
                                state_out_ptr, out.data_ptr(), to_hip_dtype(x.scalar_type()),
                                seq_len, channels, kernel_size, apply_silu ? 1 : 0, stream()));
    return out_obj;
}

py::object gdn_gated_rmsnorm_op(const py::object &x_obj, const py::object &z_obj,
                                const py::object &weight_obj, double eps, py::object out_obj) {
    const auto &x = unpack_tensor(x_obj, "x");
    const auto &z = unpack_tensor(z_obj, "z");
    const auto &weight = unpack_tensor(weight_obj, "weight");
    check_aurora_fp(x, "x");
    check_aurora_fp(z, "z");
    check_aurora_f32(weight, "weight");
    TORCH_CHECK(x.scalar_type() == z.scalar_type() && x.sizes().equals(z.sizes()),
                "x and z shapes and dtypes must match");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    const int64_t dim = x.size(-1);
    TORCH_CHECK(dim > 0, "x last dimension must be positive");
    const int64_t rows = x.numel() / dim;
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == dim, "weight must have shape [dim]");
    if (out_obj.is_none()) {
        out_obj = alloc_aurora(py::tuple(py::cast(x.sizes().vec())), py_dtype_for(x.scalar_type()));
    }
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.sizes().equals(x.sizes()),
                "out shape or dtype mismatch");

    check(auroraGdnGatedRmsNorm(x.data_ptr(), z.data_ptr(), weight.data_ptr<float>(),
                                out.data_ptr(), to_hip_dtype(x.scalar_type()), rows, dim,
                                static_cast<float>(eps), stream()));
    return out_obj;
}

py::object gdn_step_op(const py::object &q_obj, const py::object &k_obj, const py::object &v_obj,
                       const py::object &decay_obj, const py::object &beta_obj,
                       const py::object &state_obj, py::object out_obj, double scale,
                       bool l2_norm_qk) {
    const auto &q = unpack_tensor(q_obj, "q");
    const auto &k = unpack_tensor(k_obj, "k");
    const auto &v = unpack_tensor(v_obj, "v");
    const auto &decay = unpack_tensor(decay_obj, "decay");
    const auto &beta = unpack_tensor(beta_obj, "beta");
    const auto &state = unpack_tensor(state_obj, "state");
    check_aurora_fp(q, "q");
    check_aurora_fp(k, "k");
    check_aurora_fp(v, "v");
    check_aurora_f32(decay, "decay");
    check_aurora_f32(beta, "beta");
    check_aurora_f32(state, "state");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "q, k, v dtypes must match");
    TORCH_CHECK(q.dim() == 2 || (q.dim() == 3 && q.size(0) == 1),
                "q must have shape [num_k_heads, dk] or [1, num_k_heads, dk]");
    TORCH_CHECK(k.sizes().equals(q.sizes()), "k shape must match q shape");
    TORCH_CHECK(v.dim() == 2 || (v.dim() == 3 && v.size(0) == 1),
                "v must have shape [num_heads, dv] or [1, num_heads, dv]");
    const int num_k_heads = static_cast<int>(q.size(-2));
    const int dk = static_cast<int>(q.size(-1));
    const int num_heads = static_cast<int>(v.size(-2));
    const int dv = static_cast<int>(v.size(-1));
    TORCH_CHECK(decay.numel() == num_heads && beta.numel() == num_heads,
                "decay and beta must have num_heads elements");
    TORCH_CHECK(state.dim() == 3 && state.size(0) == num_heads && state.size(1) == dk &&
                    state.size(2) == dv,
                "state must have shape [num_heads, dk, dv]");
    if (out_obj.is_none()) {
        out_obj = alloc_aurora(py::tuple(py::cast(v.sizes().vec())), py_dtype_for(v.scalar_type()));
    }
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.scalar_type() == v.scalar_type() && out.sizes().equals(v.sizes()),
                "out shape or dtype mismatch");

    check(auroraGdnStep(q.data_ptr(), k.data_ptr(), v.data_ptr(), decay.data_ptr<float>(),
                        beta.data_ptr<float>(), state.data_ptr<float>(), out.data_ptr(),
                        to_hip_dtype(q.scalar_type()), num_k_heads, num_heads, dk, dv,
                        static_cast<float>(scale), l2_norm_qk ? 1 : 0, stream()));
    return out_obj;
}

py::object gdn_prefill_op(const py::object &q_obj, const py::object &k_obj,
                          const py::object &v_obj, const py::object &decay_obj,
                          const py::object &beta_obj, const py::object &state_obj,
                          py::object out_obj, double scale, bool l2_norm_qk) {
    const auto &q = unpack_tensor(q_obj, "q");
    const auto &k = unpack_tensor(k_obj, "k");
    const auto &v = unpack_tensor(v_obj, "v");
    const auto &decay = unpack_tensor(decay_obj, "decay");
    const auto &beta = unpack_tensor(beta_obj, "beta");
    const auto &state = unpack_tensor(state_obj, "state");
    check_aurora_fp(q, "q");
    check_aurora_fp(k, "k");
    check_aurora_fp(v, "v");
    check_aurora_f32(decay, "decay");
    check_aurora_f32(beta, "beta");
    check_aurora_f32(state, "state");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "q, k, v dtypes must match");
    TORCH_CHECK(q.dim() == 3 && k.sizes().equals(q.sizes()) && v.dim() == 3,
                "q, k must be [seq_len, num_k_heads, dk] and v must be [seq_len, num_heads, dv]");
    const int64_t seq_len = q.size(0);
    const int num_k_heads = static_cast<int>(q.size(1));
    const int dk = static_cast<int>(q.size(2));
    const int num_heads = static_cast<int>(v.size(1));
    const int dv = static_cast<int>(v.size(2));
    TORCH_CHECK(v.size(0) == seq_len, "v seq_len must match q seq_len");
    TORCH_CHECK(decay.dim() == 2 && decay.size(0) == seq_len && decay.size(1) == num_heads &&
                    beta.dim() == 2 && beta.size(0) == seq_len && beta.size(1) == num_heads,
                "decay and beta must have shape [seq_len, num_heads]");
    TORCH_CHECK(state.dim() == 3 && state.size(0) == num_heads && state.size(1) == dk &&
                    state.size(2) == dv,
                "state must have shape [num_heads, dk, dv]");
    if (out_obj.is_none()) {
        out_obj = alloc_aurora(py::make_tuple(seq_len, num_heads, dv), py_dtype_for(v.scalar_type()));
    }
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.scalar_type() == v.scalar_type() && out.sizes().equals(v.sizes()),
                "out shape or dtype mismatch");

    check(auroraGdnPrefill(q.data_ptr(), k.data_ptr(), v.data_ptr(), decay.data_ptr<float>(),
                           beta.data_ptr<float>(), state.data_ptr<float>(), out.data_ptr(),
                           to_hip_dtype(q.scalar_type()), seq_len, num_k_heads, num_heads, dk, dv,
                           static_cast<float>(scale), l2_norm_qk ? 1 : 0, stream()));
    return out_obj;
}

py::tuple state_codec_encode_op(const py::object &src_obj, py::object codes_obj,
                                py::object scales_obj) {
    const auto &src = unpack_tensor(src_obj, "src");
    check_aurora_f32(src, "src");
    TORCH_CHECK(src.dim() == 2, "src must be 2D [rows, cols]");
    const int64_t rows = src.size(0);
    const int64_t cols = src.size(1);
    TORCH_CHECK(cols % 32 == 0, "src cols must be divisible by 32");
    auto &rt = get_rt();
    if (codes_obj.is_none()) {
        codes_obj = alloc_aurora(py::make_tuple(rows, cols), rt.dtype_i8);
    }
    if (scales_obj.is_none()) {
        scales_obj = alloc_aurora(py::make_tuple(rows, cols / 32), rt.dtype_u16);
    }
    const auto &codes = unpack_tensor(codes_obj, "codes");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    check_aurora(codes, "codes");
    check_aurora(scales, "scales");
    TORCH_CHECK(codes.scalar_type() == at::kChar && codes.sizes().equals({rows, cols}),
                "codes must be int8[rows, cols]");
    TORCH_CHECK((scales.scalar_type() == at::kUInt16 || scales.scalar_type() == at::kShort) &&
                    scales.sizes().equals({rows, cols / 32}),
                "scales must be uint16/int16[rows, cols/32]");

    check(auroraStateCodecEncode(src.data_ptr<float>(), codes.data_ptr<int8_t>(),
                                 static_cast<uint16_t *>(scales.data_ptr()), rows, cols,
                                 stream()));
    return py::make_tuple(codes_obj, scales_obj);
}

py::object state_codec_decode_op(const py::object &codes_obj, const py::object &scales_obj,
                                 py::object dst_obj) {
    const auto &codes = unpack_tensor(codes_obj, "codes");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    check_aurora(codes, "codes");
    check_aurora(scales, "scales");
    TORCH_CHECK(codes.dim() == 2 && codes.scalar_type() == at::kChar,
                "codes must be int8[rows, cols]");
    const int64_t rows = codes.size(0);
    const int64_t cols = codes.size(1);
    TORCH_CHECK(cols % 32 == 0, "codes cols must be divisible by 32");
    TORCH_CHECK((scales.scalar_type() == at::kUInt16 || scales.scalar_type() == at::kShort) &&
                    scales.sizes().equals({rows, cols / 32}),
                "scales must be uint16/int16[rows, cols/32]");
    if (dst_obj.is_none()) {
        dst_obj = alloc_aurora(py::make_tuple(rows, cols), get_rt().dtype_f32);
    }
    const auto &dst = unpack_tensor(dst_obj, "dst");
    check_aurora_f32(dst, "dst");
    TORCH_CHECK(dst.sizes().equals({rows, cols}), "dst must have shape [rows, cols]");

    check(auroraStateCodecDecode(codes.data_ptr<int8_t>(),
                                 static_cast<const uint16_t *>(scales.data_ptr()),
                                 dst.data_ptr<float>(), rows, cols, stream()));
    return dst_obj;
}

py::object lora_add_op(const py::object &x_obj, const py::object &a_obj, const py::object &b_obj,
                       const py::object &y_obj, int64_t y_col_offset, double scale,
                       const py::object &scratch_obj) {
    const auto &x = unpack_tensor(x_obj, "x");
    const auto &a = unpack_tensor(a_obj, "lora_a");
    const auto &b = unpack_tensor(b_obj, "lora_b");
    const auto &y = unpack_tensor(y_obj, "y");
    check_aurora_fp(x, "x");
    check_aurora_fp(a, "lora_a");
    check_aurora_fp(b, "lora_b");
    check_aurora_fp(y, "y");
    TORCH_CHECK(x.scalar_type() == a.scalar_type() && x.scalar_type() == b.scalar_type() &&
                    x.scalar_type() == y.scalar_type(),
                "x, lora_a, lora_b, and y dtypes must match");
    TORCH_CHECK(x.dim() == 2 && a.dim() == 2 && b.dim() == 2 && y.dim() == 2,
                "x, lora_a, lora_b, and y must be 2D");
    const int64_t m = x.size(0);
    const int64_t in_dim = x.size(1);
    const int64_t rank = a.size(0);
    const int64_t out_dim = b.size(0);
    const int64_t y_stride = y.size(1);
    TORCH_CHECK(a.size(1) == in_dim && b.size(1) == rank && y.size(0) == m &&
                    y_col_offset >= 0 && y_col_offset + out_dim <= y_stride,
                "lora_add tensor shapes mismatch");
    float *scratch_ptr = nullptr;
    if (!scratch_obj.is_none()) {
        const auto &sc = unpack_tensor(scratch_obj, "scratch");
        check_aurora_f32(sc, "scratch");
        TORCH_CHECK(sc.numel() >= m * rank, "scratch must have at least m * rank float32 elements");
        scratch_ptr = sc.data_ptr<float>();
    }
    check(auroraLoraAdd(x.data_ptr(), a.data_ptr(), b.data_ptr(), y.data_ptr(),
                        to_hip_dtype(x.scalar_type()), m, in_dim, out_dim, rank, y_stride,
                        y_col_offset, static_cast<float>(scale), scratch_ptr, stream()));
    return y_obj;
}

#endif // AURORA_HAS_GDN

#ifdef AURORA_HAS_QUANT

void check_packed_u32(const at::Tensor &t, const char *name) {
    check_aurora(t, name);
    TORCH_CHECK(t.scalar_type() == at::kUInt32 || t.scalar_type() == at::kInt, name,
                " must be uint32 or int32");
}

void check_bits_group(int bits, int group_size, int64_t cols) {
    TORCH_CHECK(bits == 4 || bits == 8, "bits must be 4 or 8, got ", bits);
    TORCH_CHECK(group_size == 32 || group_size == 64, "group_size must be 32 or 64, got ",
                group_size);
    TORCH_CHECK(cols % group_size == 0, "cols (", cols, ") must be divisible by group_size (",
                group_size, ")");
}

py::tuple affine_quantize_op(const py::object &src_obj, int bits, int group_size,
                             py::object packed_obj, py::object scales_obj, py::object biases_obj) {
    const auto &src = unpack_tensor(src_obj, "src");
    check_aurora_fp(src, "src");
    TORCH_CHECK(src.dim() == 2, "src must be 2D [rows, cols]");
    const int64_t rows = src.size(0);
    const int64_t cols = src.size(1);
    check_bits_group(bits, group_size, cols);
    const int64_t words_per_row = cols / (32 / bits);
    const int64_t groups_per_row = cols / group_size;
    auto &rt = get_rt();
    if (packed_obj.is_none())
        packed_obj = alloc_aurora(py::make_tuple(rows, words_per_row), rt.dtype_u32);
    if (scales_obj.is_none())
        scales_obj = alloc_aurora(py::make_tuple(rows, groups_per_row), rt.dtype_f32);
    if (biases_obj.is_none())
        biases_obj = alloc_aurora(py::make_tuple(rows, groups_per_row), rt.dtype_f32);
    const auto &packed = unpack_tensor(packed_obj, "packed_words");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    const auto &biases = unpack_tensor(biases_obj, "biases");
    check_packed_u32(packed, "packed_words");
    check_aurora_f32(scales, "scales");
    check_aurora_f32(biases, "biases");
    TORCH_CHECK(packed.sizes().equals({rows, words_per_row}) &&
                    scales.sizes().equals({rows, groups_per_row}) &&
                    biases.sizes().equals({rows, groups_per_row}),
                "affine_quantize output shape mismatch");
    check(auroraAffineQuantize(src.data_ptr(), static_cast<uint32_t *>(packed.data_ptr()),
                               scales.data_ptr<float>(), biases.data_ptr<float>(),
                               to_hip_dtype(src.scalar_type()), rows, cols, bits, group_size,
                               stream()));
    return py::make_tuple(packed_obj, scales_obj, biases_obj);
}

py::object affine_dequantize_op(const py::object &packed_obj, const py::object &scales_obj,
                                const py::object &biases_obj, py::object dtype_obj, int bits,
                                int group_size, py::object dst_obj) {
    const auto &packed = unpack_tensor(packed_obj, "packed_words");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    const auto &biases = unpack_tensor(biases_obj, "biases");
    check_packed_u32(packed, "packed_words");
    check_aurora_f32(scales, "scales");
    check_aurora_f32(biases, "biases");
    TORCH_CHECK(packed.dim() == 2 && scales.dim() == 2 && biases.dim() == 2,
                "packed_words, scales, and biases must be 2D");
    TORCH_CHECK(bits == 4 || bits == 8, "bits must be 4 or 8, got ", bits);
    const int64_t rows = packed.size(0);
    const int64_t cols = packed.size(1) * (32 / bits);
    check_bits_group(bits, group_size, cols);
    const int64_t groups_per_row = cols / group_size;
    TORCH_CHECK(scales.sizes().equals({rows, groups_per_row}) &&
                    biases.sizes().equals({rows, groups_per_row}),
                "scales and biases must have shape [rows, cols / group_size]");
    if (dst_obj.is_none()) {
        if (dtype_obj.is_none())
            dtype_obj = get_rt().dtype_f16;
        dst_obj = alloc_aurora(py::make_tuple(rows, cols), dtype_obj);
    }
    const auto &dst = unpack_tensor(dst_obj, "dst");
    check_aurora_fp(dst, "dst");
    TORCH_CHECK(dst.sizes().equals({rows, cols}), "dst shape mismatch");
    check(auroraAffineDequantize(static_cast<const uint32_t *>(packed.data_ptr()),
                                 scales.data_ptr<float>(), biases.data_ptr<float>(),
                                 dst.data_ptr(), to_hip_dtype(dst.scalar_type()), rows, cols, bits,
                                 group_size, stream()));
    return dst_obj;
}

py::object linear_affine_op(const py::object &x_obj, const py::object &w_packed_obj,
                            const py::object &w_scales_obj, const py::object &w_biases_obj,
                            const py::object &out_bias_obj, int bits, int group_size,
                            py::object out_obj) {
    const auto &x = unpack_tensor(x_obj, "x");
    const auto &wp = unpack_tensor(w_packed_obj, "w_packed");
    const auto &ws = unpack_tensor(w_scales_obj, "w_scales");
    const auto &wb = unpack_tensor(w_biases_obj, "w_biases");
    check_aurora_fp(x, "x");
    check_packed_u32(wp, "w_packed");
    check_aurora_f32(ws, "w_scales");
    check_aurora_f32(wb, "w_biases");
    TORCH_CHECK(x.dim() == 2 && wp.dim() == 2, "x and w_packed must be 2D");
    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = wp.size(0);
    check_bits_group(bits, group_size, k);
    TORCH_CHECK(wp.size(1) == k / (32 / bits) && ws.sizes().equals({n, k / group_size}) &&
                    wb.sizes().equals({n, k / group_size}),
                "linear_affine weight shape mismatch");
    const void *bias_ptr = nullptr;
    if (!out_bias_obj.is_none()) {
        const auto &b = unpack_tensor(out_bias_obj, "out_bias");
        check_aurora_fp(b, "out_bias");
        TORCH_CHECK(b.scalar_type() == x.scalar_type() && b.dim() == 1 && b.size(0) == n,
                    "out_bias shape or dtype mismatch");
        bias_ptr = b.data_ptr();
    }
    if (out_obj.is_none())
        out_obj = alloc_aurora(py::make_tuple(m, n), py_dtype_for(x.scalar_type()));
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.sizes().equals({m, n}),
                "out shape or dtype mismatch");
    check(auroraLinearAffineForward(x.data_ptr(), static_cast<const uint32_t *>(wp.data_ptr()),
                                    ws.data_ptr<float>(), wb.data_ptr<float>(), bias_ptr,
                                    out.data_ptr(), to_hip_dtype(x.scalar_type()), m, n, k, bits,
                                    group_size, stream()));
    return out_obj;
}

py::tuple quantize_int8_symmetric_op(const py::object &src_obj, int group_size,
                                     py::object dst_i8_obj, py::object scales_obj) {
    const auto &src = unpack_tensor(src_obj, "src");
    check_aurora_fp(src, "src");
    TORCH_CHECK(src.dim() == 2, "src must be 2D [rows, cols]");
    const int64_t rows = src.size(0);
    const int64_t cols = src.size(1);
    TORCH_CHECK(group_size > 0 && cols % group_size == 0,
                "cols must be divisible by group_size");
    auto &rt = get_rt();
    if (dst_i8_obj.is_none())
        dst_i8_obj = alloc_aurora(py::make_tuple(rows, cols), rt.dtype_i8);
    if (scales_obj.is_none())
        scales_obj = alloc_aurora(py::make_tuple(rows, cols / group_size), rt.dtype_f32);
    const auto &dst = unpack_tensor(dst_i8_obj, "dst_i8");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    check_aurora(dst, "dst_i8");
    check_aurora_f32(scales, "scales");
    TORCH_CHECK(dst.scalar_type() == at::kChar && dst.sizes().equals({rows, cols}) &&
                    scales.sizes().equals({rows, cols / group_size}),
                "quantize_int8_symmetric output shape mismatch");
    check(auroraQuantizeInt8Symmetric(src.data_ptr(), dst.data_ptr<int8_t>(),
                                      scales.data_ptr<float>(), to_hip_dtype(src.scalar_type()),
                                      rows, cols, group_size, stream()));
    return py::make_tuple(dst_i8_obj, scales_obj);
}

py::object linear_int8_act_op(const py::object &x_obj, const py::object &w_i8_obj,
                              const py::object &w_scales_obj, const py::object &out_bias_obj,
                              int group_size, py::object out_obj) {
    const auto &x = unpack_tensor(x_obj, "x");
    const auto &w = unpack_tensor(w_i8_obj, "w_i8");
    const auto &ws = unpack_tensor(w_scales_obj, "w_scales");
    check_aurora_fp(x, "x");
    check_aurora(w, "w_i8");
    check_aurora_f32(ws, "w_scales");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && w.scalar_type() == at::kChar,
                "x must be 2D FP and w_i8 must be 2D int8");
    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = w.size(0);
    TORCH_CHECK(w.size(1) == k && group_size > 0 && k % group_size == 0 &&
                    ws.sizes().equals({n, k / group_size}),
                "linear_int8_act weight shape mismatch");
    const void *bias_ptr = nullptr;
    if (!out_bias_obj.is_none()) {
        const auto &b = unpack_tensor(out_bias_obj, "out_bias");
        check_aurora_fp(b, "out_bias");
        TORCH_CHECK(b.scalar_type() == x.scalar_type() && b.dim() == 1 && b.size(0) == n,
                    "out_bias shape or dtype mismatch");
        bias_ptr = b.data_ptr();
    }
    if (out_obj.is_none())
        out_obj = alloc_aurora(py::make_tuple(m, n), py_dtype_for(x.scalar_type()));
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.sizes().equals({m, n}),
                "out shape or dtype mismatch");
    check(auroraLinearInt8ActForward(x.data_ptr(), w.data_ptr<int8_t>(), ws.data_ptr<float>(),
                                     bias_ptr, out.data_ptr(), to_hip_dtype(x.scalar_type()), m, n,
                                     k, group_size, stream()));
    return out_obj;
}

py::object moe_sorted_grouped_gemm_op(const py::object &a_obj, const py::object &b_obj,
                                      const py::object &offsets_obj, double alpha, double beta,
                                      int small_threshold, py::object c_obj) {
    const auto &a = unpack_tensor(a_obj, "a");
    const auto &b = unpack_tensor(b_obj, "b");
    const auto &offsets = unpack_tensor(offsets_obj, "expert_offsets");
    check_aurora_fp(a, "a");
    check_aurora_fp(b, "b");
    check_aurora(offsets, "expert_offsets");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b dtypes must match");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 3, "a must be [total_tokens, K], b must be [E, N, K]");
    const int num_experts = static_cast<int>(b.size(0));
    const int n = static_cast<int>(b.size(1));
    const int k = static_cast<int>(b.size(2));
    TORCH_CHECK(a.size(1) == k, "a K dim mismatch");
    TORCH_CHECK(offsets.scalar_type() == at::kInt && offsets.dim() == 1 &&
                    offsets.size(0) == num_experts + 1,
                "expert_offsets must be int32[num_experts + 1]");
    if (c_obj.is_none())
        c_obj = alloc_aurora(py::make_tuple(a.size(0), static_cast<int64_t>(n)),
                             py_dtype_for(a.scalar_type()));
    const auto &c = unpack_tensor(c_obj, "c");
    check_aurora_fp(c, "c");
    TORCH_CHECK(c.scalar_type() == a.scalar_type() && c.sizes().equals({a.size(0), n}),
                "c shape or dtype mismatch");
    check(auroraMoeSortedGroupedGemm(a.data_ptr(), b.data_ptr(), c.data_ptr(),
                                     offsets.data_ptr<int32_t>(), to_hip_dtype(a.scalar_type()),
                                     num_experts, k, n, static_cast<float>(alpha),
                                     static_cast<float>(beta), small_threshold, stream()));
    return c_obj;
}

py::object moe_affine_grouped_gemm_op(const py::object &a_obj, const py::object &wp_obj,
                                      const py::object &ws_obj, const py::object &wb_obj,
                                      const py::object &offsets_obj, int bits, int group_size,
                                      py::object c_obj) {
    const auto &a = unpack_tensor(a_obj, "a");
    const auto &wp = unpack_tensor(wp_obj, "w_packed");
    const auto &ws = unpack_tensor(ws_obj, "w_scales");
    const auto &wb = unpack_tensor(wb_obj, "w_biases");
    const auto &offsets = unpack_tensor(offsets_obj, "expert_offsets");
    check_aurora_fp(a, "a");
    check_packed_u32(wp, "w_packed");
    check_aurora_f32(ws, "w_scales");
    check_aurora_f32(wb, "w_biases");
    check_aurora(offsets, "expert_offsets");
    TORCH_CHECK(a.dim() == 2 && wp.dim() == 3 && ws.dim() == 3 && wb.dim() == 3,
                "a must be 2D and w_packed/w_scales/w_biases must be 3D");
    const int num_experts = static_cast<int>(wp.size(0));
    const int n = static_cast<int>(wp.size(1));
    const int k = static_cast<int>(a.size(1));
    check_bits_group(bits, group_size, k);
    TORCH_CHECK(wp.size(2) == k / (32 / bits) &&
                    ws.sizes().equals({num_experts, n, k / group_size}) &&
                    wb.sizes().equals({num_experts, n, k / group_size}),
                "moe_affine_grouped_gemm weight shape mismatch");
    TORCH_CHECK(offsets.scalar_type() == at::kInt && offsets.dim() == 1 &&
                    offsets.size(0) == num_experts + 1,
                "expert_offsets must be int32[num_experts + 1]");
    if (c_obj.is_none())
        c_obj = alloc_aurora(py::make_tuple(a.size(0), static_cast<int64_t>(n)),
                             py_dtype_for(a.scalar_type()));
    const auto &c = unpack_tensor(c_obj, "c");
    check_aurora_fp(c, "c");
    TORCH_CHECK(c.scalar_type() == a.scalar_type() && c.sizes().equals({a.size(0), n}),
                "c shape or dtype mismatch");
    check(auroraMoeAffineGroupedGemm(a.data_ptr(), static_cast<const uint32_t *>(wp.data_ptr()),
                                     ws.data_ptr<float>(), wb.data_ptr<float>(), c.data_ptr(),
                                     offsets.data_ptr<int32_t>(), to_hip_dtype(a.scalar_type()),
                                     num_experts, k, n, bits, group_size, stream()));
    return c_obj;
}

void check_u8(const at::Tensor &t, const char *name) {
    check_aurora(t, name);
    TORCH_CHECK(t.scalar_type() == at::kByte, name, " must be uint8");
    if (t.numel() > 0) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 3u) == 0u, name,
                    " must be 4-byte aligned");
    }
}

py::tuple nvfp4_quantize_op(const py::object &src_obj, py::object packed_obj,
                            py::object scales_obj) {
    const auto &src = unpack_tensor(src_obj, "src");
    check_aurora_fp(src, "src");
    TORCH_CHECK(src.dim() == 2, "src must be 2D [rows, cols]");
    const int64_t rows = src.size(0);
    const int64_t cols = src.size(1);
    TORCH_CHECK(cols > 0 && cols % 16 == 0, "src cols (", cols,
                ") must be positive and divisible by 16");
    auto &rt = get_rt();
    if (packed_obj.is_none())
        packed_obj = alloc_aurora(py::make_tuple(rows, cols / 8), rt.dtype_u32);
    if (scales_obj.is_none())
        scales_obj = alloc_aurora(py::make_tuple(rows, cols / 16), rt.dtype_u8);
    const auto &packed = unpack_tensor(packed_obj, "packed");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    check_packed_u32(packed, "packed");
    check_u8(scales, "scales");
    TORCH_CHECK(packed.sizes().equals({rows, cols / 8}) &&
                    scales.sizes().equals({rows, cols / 16}),
                "nvfp4_quantize output shape mismatch");
    check(auroraNvfp4Quantize(src.data_ptr(), static_cast<uint32_t *>(packed.data_ptr()),
                              scales.data_ptr<uint8_t>(), to_hip_dtype(src.scalar_type()), rows,
                              cols, stream()));
    return py::make_tuple(packed_obj, scales_obj);
}

py::object nvfp4_dequantize_op(const py::object &packed_obj, const py::object &scales_obj,
                               py::object dtype_obj, py::object out_obj) {
    const auto &packed = unpack_tensor(packed_obj, "packed");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    check_packed_u32(packed, "packed");
    check_u8(scales, "scales");
    TORCH_CHECK(packed.dim() == 2 && scales.dim() == 2, "packed and scales must be 2D");
    const int64_t rows = packed.size(0);
    const int64_t packed_cols = packed.size(1);
    TORCH_CHECK(packed_cols > 0 && packed_cols % 2 == 0,
                "packed cols (", packed_cols, ") must be positive and divisible by 2");
    TORCH_CHECK(packed_cols <= INT32_MAX / 8,
                "packed cols (", packed_cols, ") exceeds maximum supported size");
    const int64_t cols = packed_cols * 8;
    TORCH_CHECK(scales.sizes().equals({rows, cols / 16}),
                "scales must have shape [rows, cols // 16]");
    if (out_obj.is_none()) {
        if (dtype_obj.is_none())
            dtype_obj = get_rt().dtype_f32;
        out_obj = alloc_aurora(py::make_tuple(rows, cols), dtype_obj);
    }
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.sizes().equals({rows, cols}), "out shape mismatch");
    check(auroraNvfp4Dequantize(static_cast<const uint32_t *>(packed.data_ptr()),
                                scales.data_ptr<uint8_t>(), out.data_ptr(),
                                to_hip_dtype(out.scalar_type()), rows, cols, stream()));
    return out_obj;
}

py::object linear_nvfp4_op(const py::object &x_obj, const py::object &w_packed_obj,
                           const py::object &w_scales_obj, const py::object &bias_obj,
                           py::object out_obj) {
    const auto &x = unpack_tensor(x_obj, "x");
    const auto &wp = unpack_tensor(w_packed_obj, "w_packed");
    const auto &ws = unpack_tensor(w_scales_obj, "w_scales");
    check_aurora_fp(x, "x");
    check_packed_u32(wp, "w_packed");
    check_u8(ws, "w_scales");
    TORCH_CHECK(x.dim() == 2 && wp.dim() == 2 && ws.dim() == 2,
                "x, w_packed, and w_scales must be 2D");
    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = wp.size(0);
    TORCH_CHECK(k > 0 && k % 16 == 0, "x K dim (", k, ") must be positive and divisible by 16");
    const int64_t packed_cols = wp.size(1);
    TORCH_CHECK(packed_cols > 0 && packed_cols % 2 == 0,
                "w_packed cols (", packed_cols, ") must be positive and divisible by 2");
    TORCH_CHECK(packed_cols <= INT32_MAX / 8,
                "w_packed cols (", packed_cols, ") exceeds maximum supported size");
    TORCH_CHECK(packed_cols == k / 8 && ws.sizes().equals({n, k / 16}),
                "linear_nvfp4 weight shape mismatch");
    const void *bias_ptr = nullptr;
    if (!bias_obj.is_none()) {
        const auto &b = unpack_tensor(bias_obj, "bias");
        check_aurora_fp(b, "bias");
        TORCH_CHECK(b.scalar_type() == x.scalar_type() && b.dim() == 1 && b.size(0) == n,
                    "bias shape or dtype mismatch");
        bias_ptr = b.data_ptr();
    }
    if (out_obj.is_none())
        out_obj = alloc_aurora(py::make_tuple(m, n), py_dtype_for(x.scalar_type()));
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.sizes().equals({m, n}),
                "out shape or dtype mismatch");
    check(auroraLinearNvfp4Forward(x.data_ptr(), static_cast<const uint32_t *>(wp.data_ptr()),
                                   ws.data_ptr<uint8_t>(), bias_ptr, out.data_ptr(),
                                   to_hip_dtype(x.scalar_type()), m, n, k, stream()));
    return out_obj;
}

py::tuple nvfp4_wht_quantize_op(const py::object &src_obj, py::object packed_obj,
                                py::object scales_obj) {
    const auto &src = unpack_tensor(src_obj, "src");
    check_aurora_fp(src, "src");
    TORCH_CHECK(src.dim() == 2, "src must be 2D [rows, cols]");
    const int64_t rows = src.size(0);
    const int64_t cols = src.size(1);
    TORCH_CHECK(cols > 0 && cols % 256 == 0, "src cols (", cols,
                ") must be positive and divisible by 256");
    auto &rt = get_rt();
    if (packed_obj.is_none())
        packed_obj = alloc_aurora(py::make_tuple(rows, cols / 8), rt.dtype_u32);
    if (scales_obj.is_none())
        scales_obj = alloc_aurora(py::make_tuple(rows, cols / 16), rt.dtype_u8);
    const auto &packed = unpack_tensor(packed_obj, "packed");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    check_packed_u32(packed, "packed");
    check_u8(scales, "scales");
    TORCH_CHECK(packed.sizes().equals({rows, cols / 8}) &&
                    scales.sizes().equals({rows, cols / 16}),
                "nvfp4_wht_quantize output shape mismatch");
    check(auroraNvfp4WhtQuantize(src.data_ptr(), static_cast<uint32_t *>(packed.data_ptr()),
                                 scales.data_ptr<uint8_t>(), to_hip_dtype(src.scalar_type()), rows,
                                 cols, stream()));
    return py::make_tuple(packed_obj, scales_obj);
}

py::object nvfp4_wht_dequantize_op(const py::object &packed_obj, const py::object &scales_obj,
                                   py::object dtype_obj, py::object out_obj) {
    const auto &packed = unpack_tensor(packed_obj, "packed");
    const auto &scales = unpack_tensor(scales_obj, "scales");
    check_packed_u32(packed, "packed");
    check_u8(scales, "scales");
    TORCH_CHECK(packed.dim() == 2 && scales.dim() == 2, "packed and scales must be 2D");
    const int64_t rows = packed.size(0);
    const int64_t packed_cols = packed.size(1);
    TORCH_CHECK(packed_cols > 0 && packed_cols % 32 == 0,
                "packed cols (", packed_cols, ") must be positive and divisible by 32");
    TORCH_CHECK(packed_cols <= INT32_MAX / 8,
                "packed cols (", packed_cols, ") exceeds maximum supported size");
    const int64_t cols = packed_cols * 8;
    TORCH_CHECK(scales.sizes().equals({rows, cols / 16}),
                "scales must have shape [rows, cols // 16]");
    if (out_obj.is_none()) {
        if (dtype_obj.is_none())
            dtype_obj = get_rt().dtype_f32;
        out_obj = alloc_aurora(py::make_tuple(rows, cols), dtype_obj);
    }
    const auto &out = unpack_tensor(out_obj, "out");
    check_aurora_fp(out, "out");
    TORCH_CHECK(out.sizes().equals({rows, cols}), "out shape mismatch");
    check(auroraNvfp4WhtDequantize(static_cast<const uint32_t *>(packed.data_ptr()),
                                   scales.data_ptr<uint8_t>(), out.data_ptr(),
                                   to_hip_dtype(out.scalar_type()), rows, cols, stream()));
    return out_obj;
}

#endif // AURORA_HAS_QUANT

} // namespace

void register_gdn_module(py::module_ &m) {
#if defined(AURORA_HAS_GDN) || defined(AURORA_HAS_QUANT)
    PyObject *cleanup = PyCapsule_New(&rt_slot(), nullptr, &destroy_rt);
    if (!cleanup)
        throw py::error_already_set();
    m.attr("_gdn_runtime_cleanup") = py::reinterpret_steal<py::object>(cleanup);
#endif
#ifdef AURORA_HAS_GDN
    m.def("gdn_causal_conv1d", &gdn_causal_conv1d_op, py::arg("x"), py::arg("weight"),
          py::arg("bias") = py::none(), py::arg("state_in") = py::none(),
          py::arg("state_out") = py::none(), py::arg("out") = py::none(),
          py::arg("apply_silu") = true);
    m.def("gdn_gated_rmsnorm", &gdn_gated_rmsnorm_op, py::arg("x"), py::arg("z"),
          py::arg("weight"), py::arg("eps") = 1e-6, py::arg("out") = py::none());
    m.def("gdn_step", &gdn_step_op, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("decay"),
          py::arg("beta"), py::arg("state"), py::arg("out") = py::none(), py::arg("scale") = 0.0,
          py::arg("l2_norm_qk") = true);
    m.def("gdn_prefill", &gdn_prefill_op, py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("decay"), py::arg("beta"), py::arg("state"), py::arg("out") = py::none(),
          py::arg("scale") = 0.0, py::arg("l2_norm_qk") = true);
    m.def("state_codec_encode", &state_codec_encode_op, py::arg("src"),
          py::arg("codes") = py::none(), py::arg("scales") = py::none());
    m.def("state_codec_decode", &state_codec_decode_op, py::arg("codes"), py::arg("scales"),
          py::arg("dst") = py::none());
    m.def("lora_add", &lora_add_op, py::arg("x"), py::arg("lora_a"), py::arg("lora_b"),
          py::arg("y"), py::arg("y_col_offset") = 0, py::arg("scale") = 1.0,
          py::arg("scratch") = py::none());
#endif
#ifdef AURORA_HAS_QUANT
    m.def("affine_quantize", &affine_quantize_op, py::arg("src"), py::arg("bits") = 4,
          py::arg("group_size") = 64, py::arg("packed_words") = py::none(),
          py::arg("scales") = py::none(), py::arg("biases") = py::none());
    m.def("affine_dequantize", &affine_dequantize_op, py::arg("packed_words"), py::arg("scales"),
          py::arg("biases"), py::arg("dtype") = py::none(), py::arg("bits") = 4,
          py::arg("group_size") = 64, py::arg("dst") = py::none());
    m.def("linear_affine", &linear_affine_op, py::arg("x"), py::arg("w_packed"), py::arg("w_scales"),
          py::arg("w_biases"), py::arg("out_bias") = py::none(), py::arg("bits") = 4,
          py::arg("group_size") = 64, py::arg("out") = py::none());
    m.def("quantize_int8_symmetric", &quantize_int8_symmetric_op, py::arg("src"),
          py::arg("group_size") = 32, py::arg("dst_i8") = py::none(),
          py::arg("scales") = py::none());
    m.def("linear_int8_act", &linear_int8_act_op, py::arg("x"), py::arg("w_i8"), py::arg("w_scales"),
          py::arg("out_bias") = py::none(), py::arg("group_size") = 32,
          py::arg("out") = py::none());
    m.def("moe_sorted_grouped_gemm", &moe_sorted_grouped_gemm_op, py::arg("a"), py::arg("b"),
          py::arg("expert_offsets"), py::arg("alpha") = 1.0, py::arg("beta") = 0.0,
          py::arg("small_threshold") = 16, py::arg("c") = py::none());
    m.def("moe_affine_grouped_gemm", &moe_affine_grouped_gemm_op, py::arg("a"), py::arg("w_packed"),
          py::arg("w_scales"), py::arg("w_biases"), py::arg("expert_offsets"), py::arg("bits") = 4,
          py::arg("group_size") = 64, py::arg("c") = py::none());
    m.def("nvfp4_quantize", &nvfp4_quantize_op, py::arg("src"), py::arg("packed") = py::none(),
          py::arg("scales") = py::none());
    m.def("nvfp4_dequantize", &nvfp4_dequantize_op, py::arg("packed"), py::arg("scales"),
          py::arg("dtype") = py::none(), py::arg("out") = py::none());
    m.def("linear_nvfp4", &linear_nvfp4_op, py::arg("x"), py::arg("w_packed"), py::arg("w_scales"),
          py::arg("bias") = py::none(), py::arg("out") = py::none());
    m.def("nvfp4_wht_quantize", &nvfp4_wht_quantize_op, py::arg("src"),
          py::arg("packed") = py::none(), py::arg("scales") = py::none());
    m.def("nvfp4_wht_dequantize", &nvfp4_wht_dequantize_op, py::arg("packed"), py::arg("scales"),
          py::arg("dtype") = py::none(), py::arg("out") = py::none());
#endif
}

} // namespace ta
