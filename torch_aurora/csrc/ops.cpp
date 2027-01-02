#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>
#include <ATen/autocast_mode.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_native.h>
#include <ATen/ops/set_native.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <torch/library.h>
#if defined(USE_C10D_GLOO) && __has_include(<torch/csrc/distributed/c10d/GroupRegistry.hpp>)
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#define TA_C10D_GROUPS
#endif
#include <cstdlib>
#include <cstring>
#include <hipblas/hipblas.h>
#define TORCH_AURORA_DECLARATIONS
#include "aten_kernels.cu"
#ifdef AURORA_HAS_TRAIN_LIB
#include <aurora/train.h>
#endif
#ifdef AURORA_HAS_FLASH_ATTN
#include <aurora/flash_attn.h>
#endif
#ifdef AURORA_HAS_QLORA
#include <aurora/qlora.h>
#endif
#ifdef AURORA_HAS_FP8
#include <aurora/fp8.h>
#endif
#ifdef AURORA_HAS_MOE
#include <aurora/moe.h>
#endif
#include <torch/csrc/autograd/custom_function.h>

namespace ta {
using at::IntArrayRef;
using at::Scalar;
using at::ScalarType;
using at::Tensor;
using Shape = std::vector<int64_t>;
using Opt = std::optional<Tensor>;
using Stack = torch::jit::Stack;
using Handle = c10::OperatorHandle;
using c10::IValue;
const auto key = at::kPrivateUse1;
hipStream_t stream();
void check(hipError_t);
void record_stream(const c10::DataPtr &, hipStream_t);
void resize_storage(const c10::Storage &, size_t);
at::Generator &generator();
static std::atomic<bool> strict_mode = false;
static std::atomic<int64_t> count = 0;
void strict(bool enabled) { strict_mode = enabled; }
int64_t fallbacks() { return count; }
static void fallback(const Handle &op, Stack *stack) {
    TORCH_CHECK(!strict_mode, "Aurora strict mode: ", op.schema());
    ++count;
    at::native::cpu_fallback(op, stack);
}
static int type(const Tensor &t) {
    if (!t.defined())
        return -1;
    TORCH_CHECK(t.device().type() == key, "Expected Aurora tensor, got ", t.device());
    switch (t.scalar_type()) {
    case at::kFloat:
        return F32;
    case at::kHalf:
        return F16;
    case at::kBFloat16:
        return BF16;
    case at::kInt:
        return I32;
    case at::kLong:
        return I64;
    case at::kBool:
        return BOOL;
    case at::kByte:
        return BYTE;
    default:
        TORCH_CHECK(false, "Unsupported Aurora dtype ", t.scalar_type());
    }
}
static Tensor make(IntArrayRef size, ScalarType dt) {
    return at::empty(size, at::TensorOptions().device(key).dtype(dt));
}
static void allocate(const Handle &h, Stack *stack) {
    auto &s = *stack;
    bool strided = h.operator_name().name == "aten::empty_strided";
    int d = strided ? 2 : 1;
    auto dt = s[d].isNone() ? at::get_default_dtype_as_scalartype() : s[d].toScalarType();
    TORCH_CHECK(s[d + 1].isNone() || s[d + 1].toLayout() == at::kStrided,
                "Only strided tensors supported");
    TORCH_CHECK(s[d + 2].isNone() || s[d + 2].toDevice().index() <= 0, "Invalid device");
    TORCH_CHECK(s[d + 3].isNone() || !s[d + 3].toBool(), "Cannot pin device memory");
    auto allocator = c10::GetAllocator(key);
    c10::DispatchKeySet keys(c10::DispatchKey::PrivateUse1);
    Tensor out(strided ? at::detail::empty_strided_generic(s[0].toIntVector(), s[1].toIntVector(),
                                                           allocator, keys, dt)
                       : at::detail::empty_generic(s[0].toIntVector(), allocator, keys, dt,
                                                   s[5].toOptional<at::MemoryFormat>()));
    s = {out};
}
static const Tensor &resize(const Tensor &t, IntArrayRef size, std::optional<at::MemoryFormat> fmt) {
    if (!t.sizes().equals(size)) {
        at::detail::check_size_nonnegative(size);
        size_t bytes =
            at::detail::computeStorageNbytesContiguous(size, t.element_size(), t.storage_offset());
        if (bytes > t.storage().nbytes())
            resize_storage(t.storage(), bytes);
        t.unsafeGetTensorImpl()->set_sizes_contiguous(size);
    }
    if (fmt)
        t.unsafeGetTensorImpl()->empty_tensor_restride(*fmt);
    return t;
}
static View view_of(const Tensor &t) {
    View v{};
    if (!t.is_contiguous()) {
        TORCH_CHECK(t.dim() <= 8, "Aurora strided copy supports up to eight axes");
        v.rank = t.dim();
        std::copy(t.sizes().begin(), t.sizes().end(), v.size);
        std::copy(t.strides().begin(), t.strides().end(), v.stride);
    }
    return v;
}
// Only direct, pinned host buffers may outlive a non-blocking copy. Device
// casts always use a shader, including during command buffer capture.
static Tensor copy_to(const Tensor &src, const Tensor &dst, bool non_blocking = false) {
    auto a = src.expand(dst.sizes());
    if (!dst.numel() || src.is_same(dst))
        return dst;
    TORCH_CHECK((a.is_cpu() || a.device().type() == key) &&
                    (dst.is_cpu() || dst.device().type() == key),
                "Unsupported cross-backend copy");
    if (a.is_cpu()) {
        auto host = a.contiguous();
        auto tmp =
            dst.is_contiguous() && dst.dtype() == a.dtype() ? dst : make(dst.sizes(), a.scalar_type());
        check(hipMemcpyAsync(tmp.data_ptr(), host.data_ptr(), host.nbytes(), hipMemcpyHostToDevice,
                             stream()));
        if (!tmp.is_same(dst))
            copy_to(tmp, dst);
        if (!non_blocking || !host.is_pinned())
            check(hipStreamSynchronize(stream()));
    } else if (dst.is_cpu()) {
        Tensor gpu = a;
        if (!a.is_contiguous() || dst.dtype() != a.dtype())
            gpu = copy_to(a, make(dst.sizes(), dst.scalar_type()));
        auto host = dst.is_contiguous() ? dst : at::empty(dst.sizes(), dst.options());
        check(hipMemcpyAsync(host.data_ptr(), gpu.data_ptr(), host.nbytes(), hipMemcpyDeviceToHost,
                             stream()));
        if (!non_blocking || !host.is_same(dst) || !host.is_pinned())
            check(hipStreamSynchronize(stream()));
        if (!host.is_same(dst))
            dst.copy_(host);
    } else {
        Args t{};
        t.n = dst.numel();
        if ((a.scalar_type() == at::kDouble || dst.scalar_type() == at::kDouble) &&
            a.is_contiguous() && dst.is_contiguous() &&
            (a.scalar_type() == at::kFloat || dst.scalar_type() == at::kFloat)) {
            scale_cast(stream(), t.n, dst.data_ptr(), a.data_ptr(), a.scalar_type() == at::kDouble);
            check(hipGetLastError());
            return dst;
        }
        t.a = type(a);
        t.out = type(dst);
        strided(stream(), t, dst.data_ptr(), a.data_ptr(), view_of(dst), view_of(a));
        check(hipGetLastError());
    }
    return dst;
}
static void *ptr(const Tensor &t, const Tensor &dummy) {
    return t.defined() ? t.data_ptr() : dummy.data_ptr();
}
static hipDataType blas_type(const Tensor &);
// RMS weights and rotary tables repeat along leading axes. Read the
// smaller operand directly and fold a dense head transpose into the load.
static bool broadcast_mul(const Tensor &a, const Tensor &b, const Tensor &dst) {
    const auto &x = a.numel() >= b.numel() ? a : b;
    const auto &w = a.numel() >= b.numel() ? b : a;
    if (x.numel() != dst.numel() || x.numel() > INT_MAX || w.numel() < 4 ||
        w.numel() % 4 || w.numel() >= x.numel() || !w.is_contiguous() ||
        w.scalar_type() != at::kFloat || w.device() != x.device() ||
        (x.scalar_type() != at::kFloat && x.scalar_type() != at::kBFloat16))
        return false;
    auto suffix = w.sizes();
    while (!suffix.empty() && suffix.front() == 1)
        suffix = suffix.slice(1);
    if (suffix.size() > size_t(x.dim()) ||
        !x.sizes().slice(x.dim() - suffix.size()).equals(suffix))
        return false;
    unsigned heads = 0, seq = 0, dim = 0;
    if (!x.is_contiguous()) {
        if (x.dim() != 4 || x.size(3) % 4 || !x.transpose(1, 2).is_contiguous())
            return false;
        heads = x.size(1);
        seq = x.size(2);
        dim = x.size(3);
    }
    if (!mul_columns(stream(), x.data_ptr(), w.data_ptr<float>(), dst.data_ptr<float>(),
                     type(x), x.numel(), w.numel(), heads, seq, dim))
        return false;
    check(hipGetLastError());
    return true;
}

static void pointwise(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name.substr(6);
    auto &overload = h.operator_name().overload_name;
    bool inplace = name.back() == '_';
    if (inplace)
        name.pop_back();
    static const std::unordered_map<std::string, Op> ops = {{"fill", Fill},
                                                            {"zero", Fill},
                                                            {"add", Add},
                                                            {"sub", Sub},
                                                            {"mul", Mul},
                                                            {"div", Div},
                                                            {"pow", Pow},
                                                            {"bitwise_and", BitAnd},
                                                            {"bitwise_or", BitOr},
                                                            {"logical_and", LogicalAnd},
                                                            {"logical_or", LogicalOr},
                                                            {"isnan", IsNan},
                                                            {"isinf", IsInf},
                                                            {"isfinite", IsFinite},
                                                            {"maximum", Maximum},
                                                            {"minimum", Minimum},
                                                            {"floor", Floor},
                                                            {"floor_divide", FloorDiv},
                                                            {"ceil", Ceil},
                                                            {"round", Round},
                                                            {"trunc", Trunc},
                                                            {"remainder", Remainder},
                                                            {"fmod", Fmod},
                                                            {"neg", Neg},
                                                            {"abs", Abs},
                                                            {"exp", Exp},
                                                            {"expm1", Expm1},
                                                            {"softplus", Softplus},
                                                            {"softplus_backward", DSoftplus},
                                                            {"log", Log},
                                                            {"sqrt", Sqrt},
                                                            {"rsqrt", Rsqrt},
                                                            {"sin", Sin},
                                                            {"cos", Cos},
                                                            {"clamp", Clamp},
                                                            {"clamp_min", Clamp},
                                                            {"clamp_max", Clamp},
                                                            {"masked_fill", Mask},
                                                            {"where", Where},
                                                            {"eq", Eq},
                                                            {"ne", Ne},
                                                            {"lt", Lt},
                                                            {"le", Le},
                                                            {"gt", Gt},
                                                            {"ge", Ge},
                                                            {"bitwise_not", BitNot},
                                                            {"logical_not", LogicalNot},
                                                            {"addcmul", Addcmul},
                                                            {"addcdiv", Addcdiv},
                                                            {"lerp", Lerp},
                                                            {"silu", Silu},
                                                            {"silu_backward", DSilu},
                                                            {"gelu", Gelu},
                                                            {"gelu_backward", DGelu},
                                                            {"relu", Relu},
                                                            {"threshold_backward", Threshold},
                                                            {"tanh", Tanh},
                                                            {"tanh_backward", DTanh},
                                                            {"sigmoid", Sigmoid},
                                                            {"sigmoid_backward", DSigmoid},
                                                            {"triu", Triu},
                                                            {"tril", Tril},
                                                            {"uniform", Uniform},
                                                            {"normal", Normal},
                                                            {"bernoulli", Bernoulli},
                                                            {"arange", Arange},
                                                            {"reciprocal", Div},
                                                            {"rsub", Sub}};
    Args t{};
    t.op = ops.at(name);
    t.z = 1;
    Tensor a, b, c, dst;
    auto input = [&](size_t i, float &scalar) -> Tensor {
        if (i >= s.size() || s[i].isNone())
            return {};
        if (s[i].isTensor()) {
            auto x = s[i].toTensor();
            if (!x.is_cpu())
                return x;
            TORCH_CHECK(x.dim() == 0, "Only CPU scalars can participate in Aurora operations");
            scalar = x.item().toFloat();
        } else
            scalar = s[i].toScalar().toFloat();
        return {};
    };
    if (t.op == Arange) {
        dst = s.back().toTensor();
        double from = overload == "out" ? 0 : s[0].toScalar().toDouble();
        double end = s[overload == "out" ? 0 : 1].toScalar().toDouble();
        double step = overload == "out" ? 1 : s[2].toScalar().toDouble();
        TORCH_CHECK(step != 0 && (end - from) / step >= 0 && std::isfinite((end - from) / step),
                    "Invalid arange bounds");
        dst.resize_({int64_t(std::ceil((end - from) / step))});
        t.x = from;
        t.y = step;
        if (dst.scalar_type() == at::kLong || dst.scalar_type() == at::kInt) {
            t.seed = overload == "out" ? 0 : s[0].toScalar().toLong();
            t.offset = overload == "out" ? 1 : s[2].toScalar().toLong();
        }
    } else if (t.op == Fill || t.op == Normal || t.op == Uniform || t.op == Bernoulli) {
        dst = s[0].toTensor();
        if (name != "zero")
            t.x = s[1].toScalar().toFloat();
        if (t.op == Fill && (dst.scalar_type() == at::kLong || dst.scalar_type() == at::kInt)) {
            t.seed = name == "zero" ? 0 : s[1].toScalar().toLong();
        }
        if (t.op != Fill) {
            if (t.op != Bernoulli)
                t.y = s[2].toScalar().toFloat();
            auto g = s.back().isNone() ? generator() : s.back().toGenerator();
            TORCH_CHECK(g.device().type() == key, "Expected an Aurora generator");
            std::lock_guard lock(g.mutex());
            t.seed = g.current_seed();
            t.offset = g.get_offset();
            g.set_offset(t.offset + 2 * dst.numel());
        }
    } else {
        a = input(0, t.x);
        if (name == "reciprocal" && a.scalar_type() == at::kDouble && a.is_contiguous()) {
            auto out = inplace ? a : make(a.sizes(), at::kDouble);
            scale_cast(stream(), a.numel(), out.data_ptr(), a.data_ptr(), 2);
            check(hipGetLastError());
            s = {out};
            return;
        }
        if (t.op == Clamp && (overload == "Tensor" || overload == "Tensor_out")) {
            t.op = Maximum;
            b = input(1, t.y);
        } else if (t.op == Clamp) {
            t.y = -INFINITY;
            t.z = INFINITY;
            if (name != "clamp_max" && !s[1].isNone())
                t.y = s[1].toScalar().toFloat();
            if (name != "clamp_min" && !s.back().isNone())
                t.z = s.back().toScalar().toFloat();
        } else if (t.op == Softplus || t.op == DSoftplus) {
            TORCH_CHECK(a.is_floating_point(), "Softplus requires a floating-point input");
            if (t.op == DSoftplus)
                b = input(1, t.y);
            t.x = s[s.size() - 2].toScalar().toFloat();
            t.z = s.back().toScalar().toFloat();
        } else if (t.op == Triu || t.op == Tril) {
            t.x = s[1].toInt();
            t.width = a.size(-1);
            t.inner = a.size(-2);
        } else if (name == "reciprocal") {
            b = a;
            a = Tensor();
            t.x = 1;
        } else if (t.op == Gelu || t.op == DGelu) {
            if (t.op == DGelu)
                b = input(1, t.y);
            t.z = s.back().toStringRef() == "tanh";
        } else {
            b = input(1, t.y);
            if (t.op == Add || t.op == Sub) {
                t.z = s[2].toScalar().toFloat();
                if (name == "rsub") {
                    std::swap(a, b);
                    std::swap(t.x, t.y);
                }
            }
            if (t.op == Mask || t.op == Where || t.op == Addcmul || t.op == Addcdiv || t.op == Lerp)
                c = input(2, t.z);
            if (t.op == Addcmul || t.op == Addcdiv)
                t.x = s[3].toScalar().toFloat();
            if (t.op == Threshold) {
                t.y = s[2].toScalar().toFloat();
                t.z = 0;
            }
        }
        Shape shape;
        for (auto &x : {a, b, c})
            if (x.defined())
                shape = at::infer_size(shape, x.sizes());
        ScalarType dt = (a.defined() ? a : b).scalar_type();
        if (t.op == Expm1 && at::isIntegralType(dt, true)) {
            TORCH_CHECK(!inplace, "Cannot write expm1 into an integer tensor");
            dt = at::kFloat;
        }
        if (t.op == Where)
            dt = at::result_type(s[1].toTensor(), s[2].toTensor());
        else if ((t.op >= Eq && t.op <= Ge) || t.op == LogicalNot ||
                 (t.op >= LogicalAnd && t.op <= IsFinite))
            dt = at::kBool;
        else if ((t.op >= Add && t.op <= BitOr && s.size() > 1) || t.op == Maximum || t.op == Minimum ||
                 t.op == Remainder || t.op == Fmod || t.op == FloorDiv) {
            dt = s[0].isTensor() ? (s[1].isTensor() ? at::result_type(s[0].toTensor(), s[1].toTensor())
                                                    : at::result_type(s[0].toTensor(), s[1].toScalar()))
                                 : at::result_type(s[0].toScalar(), s[1].toTensor());
            if (t.op == Div && at::isIntegralType(dt, true))
                dt = at::kFloat;
        }
        if (t.op == BitAnd || t.op == BitOr)
            TORCH_CHECK(at::isIntegralType(dt, true), "Bitwise operations require integer inputs");
        bool divides = t.op == Remainder || t.op == Fmod || t.op == FloorDiv;
        if (at::isIntegralType(dt, true) && (t.op == BitAnd || t.op == BitOr || t.op == Minimum ||
                                             t.op == Maximum || divides)) {
            if (!a.defined()) {
                TORCH_CHECK(!divides, "Expected Aurora dividend");
                std::swap(a, b);
                t.seed = s[0].toTensor().item<int64_t>();
            } else if (!b.defined()) {
                t.seed = s[1].isTensor() ? s[1].toTensor().item<int64_t>() : s[1].toScalar().toLong();
                TORCH_CHECK(t.seed || !divides, "Zero divisor");
            }
        }
        if (overload == "out" || overload == "Tensor_out") {
            dst = s.back().toTensor();
            TORCH_CHECK(dst.device().type() == key && at::canCast(dt, dst.scalar_type()),
                        "Invalid output device or dtype");
            if (!dst.sizes().equals(shape))
                dst.resize_(shape);
            at::assert_no_internal_overlap(dst);
            for (const auto &x : {a, b, c})
                if (x.defined())
                    at::assert_no_partial_overlap(dst, x);
        } else
            dst = inplace ? s[0].toTensor() : make(shape, dt);
        TORCH_CHECK(dst.sizes().equals(shape), "In-place broadcast would change shape");
        if (t.op == Mul && !inplace && overload == "Tensor" && dt == at::kFloat &&
            a.defined() && b.defined() && dst.numel() >= 32768 && broadcast_mul(a, b, dst)) {
            s = {dst};
            return;
        }
        // Scalar tensors and trailing contiguous dimensions can be reused
        // directly, particularly AdamW's scale and the affine norm weights.
        for (auto x : {&a, &b, &c})
            if (x->defined()) {
                // An unreduced autocast CE supplies one FP32 upstream gradient per
                // row. Expanding it here would allocate a full FP32 logits tensor.
                if (x == &b && t.op == Mul && shape.size() == 2 && x->dim() == 2 &&
                    x->size(0) == shape[0] && x->size(1) == 1 && shape[1] > 1) {
                    *x = x->contiguous();
                    t.inner = shape[1];
                } else if (x == &b && t.op != DSilu && t.op != DGelu && x->is_contiguous() && x->numel() &&
                    x->numel() != dst.numel() &&
                    IntArrayRef(shape).slice(shape.size() - x->dim()).equals(x->sizes())) {
                    t.width = x->numel();
                } else
                    *x = x->expand(shape).contiguous();
            }
    }
    auto out = dst.is_contiguous() ? dst : make(dst.sizes(), dst.scalar_type());
    t.n = out.numel();
    t.out = type(out);
    t.a = type(a);
    t.b = type(b);
    t.c = type(c);
    point(stream(), t, out.data_ptr(), ptr(a, out), ptr(b, out), ptr(c, out));
    check(hipGetLastError());
    if (!dst.is_same(out))
        copy_to(out, dst);
    s = {dst};
}
static void reduction(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name.substr(6);
    static const std::unordered_map<std::string, Op> ops = {
        {"all", All},
        {"any", Any},
        {"sum", Sum},
        {"nansum", Sum},
        {"mean", Mean},
        {"amax", Max},
        {"amin", Min},
        {"max", Max},
        {"min", Min},
        {"argmax", Max},
        {"linalg_vector_norm", Norm},
        {"_softmax", Softmax},
        {"_log_softmax", LogSoftmax},
        {"_softmax_backward_data", DSoftmax},
        {"_log_softmax_backward_data", DLogSoftmax}};
    auto a = s[0].toTensor();
    if (name == "nansum" && a.is_floating_point())
        a = a.masked_fill(a.isnan(), 0.);
    Args t{};
    t.op = ops.at(name);
    t.a = type(a);
    bool soft = t.op >= Softmax, backward = t.op >= DSoftmax;
    bool indices = ((name == "max" || name == "min") && s.size() > 1) || name == "argmax";
    bool keep = false;
    Tensor b, idx;
    Shape dims;
    ScalarType dt = a.scalar_type();
    if (soft) {
        dims = {s[backward ? 2 : 1].toInt()};
        if (backward) {
            b = s[1].toTensor().contiguous();
            TORCH_CHECK(a.sizes() == b.sizes(), "Invalid softmax gradient shape");
            dt = s[3].toScalarType();
            t.b = type(b);
        } else if (s[2].toBool())
            dt = at::kFloat;
    } else {
        int d = t.op == Norm ? 2 : 1;
        if (t.op == Norm) {
            t.x = s[1].toScalar().toFloat();
            TORCH_CHECK(t.x > 0 && std::isfinite(t.x),
                        "Only finite positive vector norm orders supported");
        }
        if (s.size() > size_t(d + 1)) {
            if (!s[d].isNone())
                dims = s[d].isInt() ? Shape{s[d].toInt()} : s[d].toIntVector();
            keep = s[d + 1].toBool();
        }
        if ((t.op == All || t.op == Any) && dt != at::kByte)
            dt = at::kBool;
        if (t.op == Mean || t.op == Sum || t.op == Norm) {
            if (!s.back().isNone())
                dt = s.back().toScalarType();
            else if (t.op == Sum && at::isIntegralType(dt, true))
                dt = at::kLong;
        }
    }
    if ((t.op == All || t.op == Any) && h.operator_name().overload_name == "dims" &&
        !s[1].isNone() && dims.empty()) {
        s = {a.ne(0).to(dt)};
        return;
    }
    if (dims.empty())
        for (int64_t d = 0; d < a.dim(); ++d)
            dims.push_back(d);
    std::vector<bool> axes(std::max<int64_t>(1, a.dim()));
    for (auto &d : dims) {
        d = at::maybe_wrap_dim(d, a.dim());
        TORCH_CHECK(!axes[d], "Duplicate reduction axis");
        axes[d] = true;
    }
    Shape shape, order;
    t.n = 1;
    t.width = 1;
    t.inner = 1;
    for (int64_t d = 0; d < a.dim(); d++) {
        if (axes[d]) {
            t.width *= a.size(d);
            if (keep)
                shape.push_back(1);
        } else {
            shape.push_back(a.size(d));
            order.push_back(d);
            t.n *= a.size(d);
            if (dims.size() == 1 && d > dims[0])
                t.inner *= a.size(d);
        }
    }
    // Broadcast weight gradients sum all leading axes of [B, S, H, D].
    // Split long columns across blocks without transposing the activation.
    // The second pass has at most 128 rows and a fixed summation order.
    // Round BF16 results only once, after both FP32 reduction passes.
    if (t.op == Sum && ((a.scalar_type() == at::kFloat && dt == at::kFloat) ||
                        (a.scalar_type() == at::kBFloat16 && (dt == at::kBFloat16 || dt == at::kFloat))) &&
        t.width >= 1024 && t.n >= 32 && t.n <= 4096 && t.n % 32 == 0 &&
        order.size() == 1 && order.front() == a.dim() - 1 && a.is_contiguous() &&
        a.numel() <= INT_MAX) {
        int tiles = std::min<I>(128, (t.width + 31) / 32);
        auto partial = make({tiles, t.n}, at::kFloat);
        auto out = make(shape, dt);
        sum_columns(stream(), a.data_ptr(), partial.data_ptr(), t.width, t.n, tiles, type(a), F32);
        check(hipGetLastError());
        sum_columns(stream(), partial.data_ptr(), out.data_ptr(), tiles, t.n, 1, F32, type(out));
        check(hipGetLastError());
        s = {out};
        return;
    }
    if (dims.size() > 1 && dims.size() != size_t(a.dim())) {
        order.insert(order.end(), dims.begin(), dims.end());
        a = a.permute(order);
    }
    if (soft)
        shape = a.sizes().vec();
    if (indices) {
        idx = make(shape, at::kLong);
        t.y = 1;
    }
    if (!t.width && (t.op == Max || t.op == Min))
        TORCH_CHECK(false, "Empty extreme reduction");
    auto out = make(shape, dt);
    t.out = type(out);
    a = a.contiguous();
#ifdef AURORA_HAS_TRAIN_LIB
    bool fp_in = a.scalar_type() == at::kFloat || a.scalar_type() == at::kHalf ||
                 a.scalar_type() == at::kBFloat16;
    if (t.n == 1 && t.width > 0 && t.op == Norm && t.x == 2 && fp_in) {
        auto sumsq = make({1}, at::kFloat);
        check(auroraFill(sumsq.data_ptr(), HIP_R_32F, 1, 0.0, stream()));
        check(auroraGradNormSq(a.data_ptr(), blas_type(a), t.width, sumsq.data_ptr<float>(),
                               stream()));
        out.copy_(sumsq.sqrt().reshape(shape).to(dt));
        s = {out};
        return;
    }
#endif
    // Split large flattened sums and norms across many lanes. Keeping
    // adjacent lanes on adjacent input values coalesces global loads.
    Tensor partial;
    if (t.n == 1 && t.width >= 16384 && (t.op == Sum || t.op == Mean || (t.op == Norm && t.x == 2))) {
        int64_t lanes = std::min<int64_t>(16384, (t.width + 63) / 64);
        partial = make({lanes}, at::kFloat);
        Args first = t;
        first.op = Sum;
        first.out = F32;
        first.n = first.inner = lanes;
        first.width = (t.width + lanes - 1) / lanes;
        first.offset = t.width;
        first.z = t.op == Norm;
        reduce(stream(), first, partial.data_ptr(), a.data_ptr(), partial.data_ptr(),
               partial.data_ptr());
        check(hipGetLastError());
#ifdef AURORA_HAS_TRAIN_LIB
        auto reduced = make({1}, at::kFloat);
        check(auroraReduceAxis(partial.data_ptr(), reduced.data_ptr(), nullptr, HIP_R_32F,
                               AURORA_SUM, 1, lanes, 1, stream()));
        if (t.op == Mean)
            reduced.div_(double(t.width));
        else if (t.op == Norm)
            reduced.sqrt_();
        out.copy_(reduced.reshape(shape).to(dt));
        s = {out};
        return;
#endif
        t.offset = t.width;
        t.width = lanes;
        t.a = F32;
        a = partial;
    }
    if (t.width || !soft)
        reduce(stream(), t, out.data_ptr(), ptr(a, out), ptr(b, out), ptr(idx, out));
    check(hipGetLastError());
    if (name == "argmax")
        s = {idx};
    else if (indices)
        s = {out, idx};
    else
        s = {out};
}
static hipDataType blas_type(const Tensor &a) {
    switch (type(a)) {
    case F32:
        return HIP_R_32F;
    case F16:
        return HIP_R_16F;
    case BF16:
        return HIP_R_16BF;
    default:
        TORCH_CHECK(false, "Aurora GEMM requires float, half or bfloat16");
    }
}
static void blas_check(hipblasStatus_t e) {
    TORCH_CHECK(e == HIPBLAS_STATUS_SUCCESS, "hipBLAS status ", int(e));
}
struct Blas {
    hipblasHandle_t handle;
    Blas() { blas_check(hipblasCreate(&handle)); }
    ~Blas() { hipblasDestroy(handle); }
};
hipblasHandle_t shared_blas_handle(hipStream_t s) {
    static thread_local Blas blas;
    blas_check(hipblasSetStream(blas.handle, s));
    return blas.handle;
}
struct Matrix {
    Tensor x;
    hipblasOperation_t op;
    int ld;
    int64_t batch;
    explicit Matrix(Tensor v) : x(v) {
        if (x.stride(-1) == 1 && x.stride(-2) >= x.size(-1)) {
            op = HIPBLAS_OP_N;
            ld = x.stride(-2);
        } else if (x.stride(-2) == 1 && x.stride(-1) >= x.size(-2)) {
            op = HIPBLAS_OP_T;
            ld = x.stride(-1);
        } else {
            x = x.contiguous();
            op = HIPBLAS_OP_N;
            ld = x.size(-1);
        }
        batch = x.dim() == 3 ? x.stride(0) : 0;
    }
};
// The chunked loss writes into a reusable logits buffer and accumulates
// weight gradients directly in their destination with beta=1.
static void gemm_into(const Tensor &a, const Tensor &b, Tensor out, float alpha = 1, float beta = 0) {
    bool batched = a.dim() == 3;
    if (out.numel() && !a.size(-1)) {
        if (beta)
            out.mul_(beta);
        else
            out.zero_();
    } else if (out.numel()) {
        Matrix A(a), B(b);
        int64_t m = a.size(-2), n = b.size(-1), k = a.size(-1), batches = batched ? a.size(0) : 1;
        TORCH_CHECK(std::max({m, n, k, batches}) <= INT_MAX, "GEMM dimension too large");
        hipblasHandle_t blas = shared_blas_handle(stream());
        auto dt = blas_type(a);
        // Column-major BLAS sees C^T = B^T A^T. Both common backward
        // transposes are expressible by leading dimension and operation alone.
        blas_check(hipblasGemmStridedBatchedEx(blas, B.op, A.op, n, m, k, &alpha, B.x.data_ptr(),
                                               dt, B.ld, B.batch, A.x.data_ptr(), dt, A.ld, A.batch,
                                               &beta, out.data_ptr(), dt, n, m * n, batches,
                                               HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
}
static void gemm(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name;
    bool inplace = name == "aten::addmm_";
    bool add = inplace || name == "aten::addmm" || name == "aten::baddbmm";
    bool batched = name == "aten::bmm" || name == "aten::baddbmm";
    auto a = s[add].toTensor(), b = s[1 + add].toTensor();
    TORCH_CHECK(a.dim() == (batched ? 3 : 2) && a.dim() == b.dim() && a.size(-1) == b.size(-2) &&
                    (!batched || a.size(0) == b.size(0)) && a.dtype() == b.dtype() &&
                    a.device().type() == key && b.device() == a.device(),
                "Invalid GEMM shapes/dtypes");
    auto shape = a.sizes().vec();
    shape.back() = b.size(-1);
    Tensor dst;
    if (inplace || h.operator_name().overload_name == "out") {
        dst = (inplace ? s[0] : s.back()).toTensor();
        TORCH_CHECK(dst.device() == a.device() && dst.dtype() == a.dtype(),
                    "Invalid GEMM destination device or dtype");
        TORCH_CHECK(!inplace || dst.sizes().equals(shape), "Cannot resize in-place addmm");
        TORCH_CHECK(dst.sizes().equals(shape) || (!dst.is_alias_of(a) && !dst.is_alias_of(b)),
                    "Cannot resize a GEMM output aliasing an input");
        if (!dst.sizes().equals(shape))
            dst.resize_(shape);
        at::assert_no_internal_overlap(dst);
    }
    auto out = dst.defined() && dst.is_contiguous() && !dst.is_alias_of(a) && !dst.is_alias_of(b)
                   ? dst : make(shape, a.scalar_type());
    float alpha = add ? s[4].toScalar().toFloat() : 1, beta = add ? s[3].toScalar().toFloat() : 0;
    if (beta) {
        auto src0 = s[0].toTensor();
        bool same_buf = out.is_alias_of(src0) && out.storage_offset() == src0.storage_offset() &&
                        out.sizes().equals(src0.sizes()) && out.strides().equals(src0.strides()) &&
                        out.scalar_type() == src0.scalar_type();
        if (!same_buf)
            copy_to(src0, out);
    }
    gemm_into(a, b, out, alpha, beta);
    s = {dst.defined() ? copy_to(out, dst) : out};
}

// Count accepted dispatches (including capture, not graph replays). The
// opt-in is read per call so the same process can compare both paths.
static std::atomic<int64_t> lora_fwd_count{0}, lora_dx_count{0};
static bool lora_fusion_enabled(ScalarType dt, int64_t rank) {
    if (dt != at::kBFloat16 || rank != 16)
        return false;
    const char *flag = std::getenv("AURORA_HIP_LORA_FUSED");
    return flag && std::strcmp(flag, "1") == 0;
}

// All operands are contiguous here. Column-major BLAS sees the original
// [out, in] and [out, rank] weights transposed for forward, and the
// [out, in] and [rank, in] weights untransposed for dX.
static bool lora_gemm(bool forward, const Tensor &x, const Tensor &weight, const Tensor &adapter,
                      const Tensor &mid, Tensor &out) {
    int64_t m = out.size(1), n = out.size(0), k = x.size(1);
    TORCH_CHECK(std::max({m, n, k}) <= INT_MAX, "GEMM dimension too large");
    bool launched = false;
    check(auroraTryLoraGemmBF16(forward, m, n, k, weight.data_ptr(), x.data_ptr(),
                                 adapter.data_ptr(), mid.data_ptr(), out.data_ptr(), stream(),
                                 &launched));
    if (launched)
        (forward ? lora_fwd_count : lora_dx_count).fetch_add(1, std::memory_order_relaxed);
    return launched;
}

struct LoraLinearFn : torch::autograd::Function<LoraLinearFn> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    // Keep optional `base_bias` after all required tensors: libtorch's C++
    // `ExtractVariables` skips `std::nullopt` when building `next_edges`, so
    // putting `Opt` last keeps `needs_input_grad(0..3)` stable for required
    // inputs and guards `needs_input_grad(4)` with `has_bias`.
    static Tensor forward(Context *ctx, Tensor x, Tensor base_w, Tensor lora_a, Tensor lora_b,
                          Opt base_bias, double scaling) {
        auto x_shape = x.sizes().vec();
        int64_t out_f = base_w.size(0), in_f = base_w.size(1), rank = lora_a.size(0);
        int64_t tokens = c10::multiply_integers(x.sizes().slice(0, x.dim() - 1));
        auto dt = x.scalar_type();
        auto x2d = x.contiguous().view({tokens, in_f});
        auto bw = base_w.contiguous();
        auto la = lora_a.contiguous();
        auto lb = lora_b.contiguous();
        auto base_out = make({tokens, out_f}, dt);
        const bool fuse = scaling != 0.0 && tokens && lora_fusion_enabled(dt, rank);
        auto mid = make({tokens, rank}, dt);
        if (fuse)
            gemm_into(x2d, la.t(), mid, float(scaling), 0.f);
        if (!fuse || !lora_gemm(true, x2d, bw, lb, mid, base_out)) {
            gemm_into(x2d, bw.t(), base_out, 1.f, 0.f);
            if (scaling != 0.0) {
                if (!fuse)
                    gemm_into(x2d, la.t(), mid, float(scaling), 0.f);
                gemm_into(mid, lb.t(), base_out, 1.f, 1.f);
            } else {
                mid.zero_();
            }
        }
        bool has_bias = base_bias && base_bias->defined();
        if (has_bias && tokens)
            base_out.add_(base_bias->contiguous());
        ctx->save_for_backward({(lora_a.requires_grad() || base_w.requires_grad()) ? x2d : Tensor(),
                                lora_b.requires_grad() ? mid : Tensor(), bw, la, lb});
        ctx->saved_data["scaling"] = scaling;
        ctx->saved_data["has_bias"] = has_bias;
        ctx->saved_data["x_shape"] = x_shape;
        auto out_shape = x_shape;
        out_shape.back() = out_f;
        return base_out.view(out_shape);
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto x2d = saved[0], mid = saved[1], bw = saved[2], la = saved[3], lb = saved[4];
        double scaling = ctx->saved_data["scaling"].toDouble();
        bool has_bias = ctx->saved_data["has_bias"].toBool();
        auto x_shape = ctx->saved_data["x_shape"].toIntVector();
        int64_t out_f = bw.size(0), in_f = bw.size(1), rank = la.size(0);
        int64_t tokens = c10::multiply_integers(IntArrayRef(x_shape).slice(0, x_shape.size() - 1));
        auto dt = bw.scalar_type();
        auto dy2d = grads[0].to(dt).contiguous().view({tokens, out_f});
        Tensor dx, d_base_w, d_lora_a, d_lora_b, d_bias;
        if (ctx->needs_input_grad(3)) {
            d_lora_b = make({out_f, rank}, dt);
            if (tokens && scaling != 0.0)
                gemm_into(dy2d.t(), mid, d_lora_b, 1.f, 0.f);
            else
                d_lora_b.zero_();
        }
        Tensor d_mid;
        if ((ctx->needs_input_grad(2) || ctx->needs_input_grad(0)) && scaling != 0.0 && tokens) {
            d_mid = make({tokens, rank}, dt);
            gemm_into(dy2d, lb, d_mid, float(scaling), 0.f);
        }
        if (ctx->needs_input_grad(2)) {
            d_lora_a = make({rank, in_f}, dt);
            if (d_mid.defined())
                gemm_into(d_mid.t(), x2d, d_lora_a, 1.f, 0.f);
            else
                d_lora_a.zero_();
        }
        if (ctx->needs_input_grad(0)) {
            auto dx2d = make({tokens, in_f}, dt);
            if (!d_mid.defined() || !lora_fusion_enabled(dt, rank) ||
                !lora_gemm(false, dy2d, bw, la, d_mid, dx2d)) {
                gemm_into(dy2d, bw, dx2d, 1.f, 0.f);
                if (d_mid.defined())
                    gemm_into(d_mid, la, dx2d, 1.f, 1.f);
            }
            dx = dx2d.view(x_shape);
        }
        if (ctx->needs_input_grad(1)) {
            d_base_w = make({out_f, in_f}, dt);
            if (tokens)
                gemm_into(dy2d.t(), x2d, d_base_w, 1.f, 0.f);
            else
                d_base_w.zero_();
        }
        if (has_bias && ctx->needs_input_grad(4))
            d_bias = tokens ? dy2d.sum(0) : at::zeros({out_f}, dy2d.options());
        return {dx, d_base_w, d_lora_a, d_lora_b, d_bias, Tensor()};
    }
};

static Tensor lora_linear_op(Tensor x, Tensor base_w, Opt base_bias, Tensor lora_a, Tensor lora_b,
                             double scaling) {
    TORCH_CHECK(x.dim() >= 1 && base_w.dim() == 2 && lora_a.dim() == 2 && lora_b.dim() == 2,
                "lora_linear expects x[..., in], base_weight[out, in], lora_a[r, in], lora_b[out, r]");
    int64_t out_f = base_w.size(0), in_f = base_w.size(1), rank = lora_a.size(0);
    TORCH_CHECK(x.size(-1) == in_f && lora_a.size(1) == in_f && lora_b.size(0) == out_f &&
                    lora_b.size(1) == rank,
                "lora_linear shape mismatch");
    TORCH_CHECK(x.device().type() == key && base_w.device() == x.device() &&
                    lora_a.device() == x.device() && lora_b.device() == x.device(),
                "lora_linear expects Aurora tensors");
    if (base_bias && !base_bias->defined())
        base_bias.reset();
    if (base_bias) {
        TORCH_CHECK(base_bias->device() == x.device() && base_bias->dim() == 1 &&
                        base_bias->size(0) == out_f,
                    "lora_linear expects 1D bias of shape [out]");
        blas_type(*base_bias);
    }
    blas_type(x);
    blas_type(base_w);
    blas_type(lora_a);
    blas_type(lora_b);
    auto dt = x.scalar_type();
    Tensor bw = base_w.scalar_type() == dt ? base_w : base_w.to(dt);
    Tensor la = lora_a.scalar_type() == dt ? lora_a : lora_a.to(dt);
    Tensor lb = lora_b.scalar_type() == dt ? lora_b : lora_b.to(dt);
    Opt bb = base_bias ? Opt(base_bias->scalar_type() == dt ? *base_bias : base_bias->to(dt))
                       : std::nullopt;
    return LoraLinearFn::apply(x, bw, la, lb, bb, scaling);
}

static Tensor lora_linear_autocast(Tensor x, Tensor base_w, Opt base_bias, Tensor lora_a,
                                   Tensor lora_b, double scaling) {
    c10::impl::ExcludeDispatchKeyGuard no_autocast(c10::DispatchKey::AutocastPrivateUse1);
    auto dt = at::autocast::get_autocast_dtype(key);
    auto cast = [&](const Tensor &t) { return at::autocast::cached_cast(dt, t, key); };
    Opt bb = (base_bias && base_bias->defined()) ? Opt(cast(*base_bias)) : std::nullopt;
    static auto op = c10::Dispatcher::singleton()
                         .findSchemaOrThrow("aurora::lora_linear", "")
                         .typed<Tensor(Tensor, Tensor, Opt, Tensor, Tensor, double)>();
    return op.call(cast(x), cast(base_w), bb, cast(lora_a), cast(lora_b), scaling);
}

TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("_lora_gemm_counts() -> (int, int)", [] {
        return std::make_tuple(lora_fwd_count.load(std::memory_order_relaxed),
                               lora_dx_count.load(std::memory_order_relaxed));
    });
    m.def("lora_linear(Tensor x, Tensor base_weight, Tensor? base_bias, Tensor lora_a, "
          "Tensor lora_b, float scaling) -> Tensor");
}
TORCH_LIBRARY_IMPL(aurora, PrivateUse1, m) { m.impl("lora_linear", lora_linear_op); }
TORCH_LIBRARY_IMPL(aurora, AutogradPrivateUse1, m) { m.impl("lora_linear", lora_linear_op); }
TORCH_LIBRARY_IMPL(aurora, AutocastPrivateUse1, m) { m.impl("lora_linear", lora_linear_autocast); }

static std::atomic<int64_t> cat_copies_saved{0};
TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("_cat_copies_saved() -> int", [] {
        return cat_copies_saved.load(std::memory_order_relaxed);
    });
}

static Tensor cat_into(const at::ITensorListRef &values, int64_t dim, Tensor out = {}) {
    auto xs = values.materialize();
    TORCH_CHECK(!xs.empty(), "Empty tensor list");
    auto first = xs[0].get();
    // Dynamic KV caches start with a one-dimensional empty placeholder.
    for (auto &ref : xs)
        if (ref.get().dim() != 1 || ref.get().numel()) {
            first = ref.get();
            break;
        }
    TORCH_CHECK(first.dim(), "Cannot concatenate scalar tensors");
    dim = at::maybe_wrap_dim(dim, first.dim());
    auto shape = first.sizes().vec();
    shape[dim] = 0;
    auto dtype = first.scalar_type();
    for (auto &ref : xs) {
        auto &x = ref.get();
        dtype = at::promote_types(dtype, x.scalar_type());
        if (x.dim() == 1 && !x.numel())
            continue;
        TORCH_CHECK(x.dim() == first.dim(), "Inconsistent ranks for cat");
        for (int64_t i = 0; i < x.dim(); ++i)
            TORCH_CHECK(i == dim || x.size(i) == shape[i], "Inconsistent sizes for cat");
        shape[dim] += x.size(dim);
    }
    const bool scalar_stack = !out.defined() && first.dim() == 1 &&
                              (dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16);
    if (out.defined()) {
        // FSDP packs gradients directly into a preallocated reduce-scatter buffer.
        TORCH_CHECK(out.device() == first.device() && at::canCast(dtype, out.scalar_type()),
                    "Incompatible cat output device or dtype");
        for (auto &ref : xs)
            at::assert_no_overlap(out, ref.get());
        ta::resize(out, shape, std::nullopt);
        at::assert_no_internal_overlap(out);
    } else {
        out = make(shape, dtype);
    }
    int64_t offset = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
        auto &x = xs[i].get();
        if (x.dim() == 1 && !x.numel())
            continue;
        // stack(_foreach_norm(...)) unsqueezes adjacent scalars from one vector.
        // Only widen the source view. Stack still owns a separate result, and
        // cat.out keeps its original overlap checks and strided writes.
        if (scalar_stack && x.numel() == 1 && x.scalar_type() == dtype &&
            x.device() == out.device() && x.has_storage() && !x.is_neg()) {
            const auto *storage = x.storage().unsafeGetStorageImpl();
            int64_t run = 1;
            while (i + run < xs.size()) {
                auto &y = xs[i + run].get();
                if (y.numel() != 1 || y.scalar_type() != dtype || y.device() != x.device() ||
                    !y.has_storage() || y.storage().unsafeGetStorageImpl() != storage ||
                    y.storage_offset() - x.storage_offset() != run || y.is_neg())
                    break;
                ++run;
            }
            if (run > 1) {
                copy_to(x.as_strided({run}, {1}), out.narrow(0, offset, run));
                cat_copies_saved.fetch_add(run - 1, std::memory_order_relaxed);
                offset += run;
                i += run - 1;
                continue;
            }
        }
        copy_to(x, out.narrow(dim, offset, x.size(dim)));
        offset += x.size(dim);
    }
    return out;
}
static Tensor cumulative(const Tensor &x, int64_t dim, std::optional<ScalarType> dtype, bool product) {
    dim = at::maybe_wrap_dim(dim, x.dim());
    auto dt = dtype.value_or(at::isIntegralType(x.scalar_type(), true) ? at::kLong : x.scalar_type());
    TORCH_CHECK(dt != at::kBool, "cumsum does not support boolean output");
    auto a = x.to(dt).contiguous();
    auto out = make(a.sizes(), dt);
    if (!x.numel())
        return out;
    Args t{};
    t.op = product;
    t.width = x.dim() ? x.size(dim) : 1;
    t.inner = x.dim() && t.width > 1 ? a.stride(dim) : 1;
    t.n = x.numel() / t.width;
    t.out = type(a);
    scan(stream(), t, out.data_ptr(), a.data_ptr());
    check(hipGetLastError());
    return out;
}
static void scan_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    s = {cumulative(s[0].toTensor(), s[1].toInt(), s[2].toOptional<ScalarType>(),
                    h.operator_name().name == "aten::cumprod")};
}
static void flip_op(const Handle &, Stack *stack) {
    auto &s = *stack;
    auto x = s[0].toTensor().contiguous();
    TORCH_CHECK(x.dim() <= 8, "flip supports up to eight dimensions");
    View v{};
    v.rank = x.dim();
    std::copy(x.sizes().begin(), x.sizes().end(), v.size);
    std::copy(x.strides().begin(), x.strides().end(), v.stride);
    int64_t start = 0;
    for (auto axis : s[1].toIntVector()) {
        auto d = at::maybe_wrap_dim(axis, x.dim());
        if (!x.dim())
            continue;
        TORCH_CHECK(v.stride[d] > 0, "Repeated flip dimension");
        start += (v.size[d] - 1) * v.stride[d];
        v.stride[d] *= -1;
    }
    auto out = make(x.sizes(), x.scalar_type());
    if (x.numel()) {
        Args t{};
        t.n = x.numel();
        t.a = t.out = type(x);
        strided(stream(), t, out.data_ptr(),
                static_cast<char *>(x.data_ptr()) + start * x.element_size(), {}, v);
        check(hipGetLastError());
    }
    s = {out};
}
static void replace_nonfinite(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto x = s[0].toTensor(), src = x.contiguous();
    bool inplace = h.operator_name().name.back() == '_';
    if (!x.is_floating_point()) {
        s = {inplace ? x : x.clone()};
        return;
    }
    Args t{};
    t.op = NanToNum;
    t.n = x.numel();
    t.out = t.a = type(x);
    t.b = t.c = -1;
    float lim = t.a == F16    ? 65504.f
                : t.a == BF16 ? 0x1.fep127f
                              : std::numeric_limits<float>::max();
    t.x = s[1].toOptional<double>().value_or(0);
    t.y = s[2].toOptional<double>().value_or(lim);
    t.z = s[3].toOptional<double>().value_or(-lim);
    auto out = make(x.sizes(), x.scalar_type());
    point(stream(), t, out.data_ptr(), src.data_ptr(), src.data_ptr(), src.data_ptr());
    check(hipGetLastError());
    s = {inplace ? copy_to(out, x) : out};
}
// Prefix-scan short tiles independently. Only the combined count crosses
// the bus, and the second pass emits coordinates in logical row-major order.
static void mask_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name;
    auto x = s[0].toTensor();
    bool coords = name == "aten::nonzero", scatter = s.size() == 3;
    auto mask = coords ? x.ne(0) : s[1].toTensor();
    TORCH_CHECK(mask.scalar_type() == at::kBool && mask.device() == x.device(),
                "Expected a boolean mask");
    auto shape = at::infer_size(x.sizes(), mask.sizes());
    auto flat = mask.expand(shape).reshape({-1});
    int64_t n = flat.numel(), width = std::min<int64_t>(1024, std::max<int64_t>(n, 1));
    int64_t tiles = (n + width - 1) / width;
    auto padded = make({tiles * width}, at::kLong);
    if (tiles * width > n)
        padded.narrow(0, n, tiles * width - n).zero_();
    padded.narrow(0, 0, n).copy_(flat);
    auto prefix = padded.view({tiles, width}).cumsum(1);
    auto offsets = make({tiles + 1}, at::kLong).zero_();
    offsets.narrow(0, 1, tiles).copy_(prefix.select(1, width - 1).cumsum(0));
    auto count = n ? offsets[tiles].item<int64_t>() : 0;
    Tensor src, out;
    View v{};
    if (coords) {
        TORCH_CHECK(x.dim() <= 8, "nonzero supports up to eight dimensions");
        v.rank = x.dim();
        std::copy(x.sizes().begin(), x.sizes().end(), v.size);
        out = make({count, x.dim()}, at::kLong);
        src = prefix;
    } else if (scatter) {
        src = s[2].toTensor().contiguous();
        TORCH_CHECK(src.numel() >= count && src.dtype() == x.dtype() && src.device() == x.device(),
                    "Invalid masked_scatter source");
        out = x.expand(shape).clone(at::MemoryFormat::Contiguous);
    } else {
        src = x.expand(shape).contiguous();
        out = make({count}, x.scalar_type());
    }
    if (count && out.numel()) {
        Args t{};
        t.n = n;
        t.width = width;
        t.a = type(x);
        t.op = coords ? 0 : scatter ? 2 : 1;
        compact_mask(stream(), t, v, out.data_ptr(), src.data_ptr(), prefix.data_ptr(),
                     offsets.data_ptr());
        check(hipGetLastError());
    }
    s = {name == "aten::masked_scatter_" ? copy_to(out, x) : out};
}
static Tensor integer_ids(const Tensor &x) {
    TORCH_CHECK(x.scalar_type() == at::kLong || x.scalar_type() == at::kInt,
                "Expected integer indices");
    return x.to(key, at::kLong);
}
static void advanced_index(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name.substr(6);
    bool put = name == "index_put" || name == "index_put_" || name == "_index_put_impl_";
    bool advanced = put || name == "index";
    bool read = name == "index" || name == "gather";
    bool index_add = name == "index_add" || name == "index_add_";
    bool index_copy = name == "index_copy" || name == "index_copy_";
    bool vector_index = index_add || index_copy;
    bool add =
        index_add || name == "scatter_add" || name == "scatter_add_" || (put && s[3].toBool());
    auto self = s[0].toTensor(), x = self.contiguous();
    IndexPlan p{};
    Args t{};
    t.c = advanced;
    t.op = read ? 0 : add ? 2 : 1;
    t.inner = t.width = 1;
    t.x = 1;
    t.seed = 1;
    Shape shape;
    std::vector<Tensor> ids;
    auto append = [&](int64_t size, int64_t stride) {
        TORCH_CHECK(shape.size() < 8, "Index result exceeds eight dimensions");
        p.base.size[shape.size()] = size;
        p.base.stride[shape.size()] = stride;
        shape.push_back(size);
    };
    auto add_axis = [&](int64_t d, const Tensor &id) {
        TORCH_CHECK(ids.size() < 4 && d < x.dim(), "Expected at most four valid index dimensions");
        p.size[ids.size()] = x.size(d);
        p.stride[ids.size()] = x.stride(d);
        ids.push_back(integer_ids(id));
    };
    if (advanced) {
        Shape axes, broadcast;
        int64_t dim = 0;
        for (const auto &idx : s[1].toOptionalTensorVector()) {
            if (!idx || !idx->defined()) {
                ++dim;
                continue;
            }
            if (idx->scalar_type() == at::kBool) {
                TORCH_CHECK(idx->dim() && dim + idx->dim() <= x.dim() &&
                                x.sizes().slice(dim, idx->dim()).equals(idx->sizes()),
                            "Invalid mask shape");
                auto coords = idx->to(key).nonzero();
                for (int64_t j = 0; j < idx->dim(); ++j) {
                    axes.push_back(dim);
                    add_axis(dim++, coords.select(1, j));
                }
            } else {
                axes.push_back(dim);
                add_axis(dim++, *idx);
            }
        }
        TORCH_CHECK(!ids.empty() && dim <= x.dim(), "Invalid index list");
        for (const auto &id : ids)
            broadcast = at::infer_size(broadcast, id.sizes());
        for (auto &id : ids)
            id = id.expand(broadcast).contiguous();
        int64_t insert = axes.back() - axes.front() + 1 == int64_t(axes.size()) ? axes.front() : 0;
        for (int64_t d = 0; d < x.dim(); ++d) {
            if (d == insert)
                for (auto size : broadcast)
                    append(size, 0);
            if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
                append(x.size(d), x.stride(d));
                if (d >= insert)
                    t.inner *= x.size(d);
            }
        }
        t.width = ids.front().numel();
    } else {
        auto dim = at::maybe_wrap_dim(s[1].toInt(), x.dim());
        auto id = s[2].toTensor();
        if (!x.dim())
            x = x.view({1});
        if (!id.dim())
            id = id.view({1});
        TORCH_CHECK(vector_index ? id.dim() == 1 : id.dim() == x.dim(), "Invalid index rank");
        if (index_copy)
            TORCH_CHECK(id.scalar_type() == at::kLong, "index_copy expects long indices");
        add_axis(dim, id.contiguous());
        t.width = id.numel();
        for (int64_t d = 0; d < x.dim(); ++d) {
            auto size = vector_index ? (d == dim ? id.numel() : x.size(d)) : id.size(d);
            TORCH_CHECK(d == dim || size <= x.size(d), "Index exceeds input shape");
            append(size, d == dim ? 0 : x.stride(d));
            if (vector_index && d > dim)
                t.inner *= size;
        }
        if (index_add) {
            t.x = s[4].toScalar().toFloat();
            if (!x.is_floating_point())
                t.seed = s[4].toScalar().toLong();
        }
    }
    p.count = ids.size();
    p.base.rank = shape.size();
    Tensor out, src;
    if (read) {
        src = x;
        out = make(shape, x.scalar_type());
    } else {
        if (!put && !s[3].isTensor())
            src = at::full(shape, s[3].toScalar(), x.options());
        else {
            src = s[put ? 2 : 3].toTensor();
            if (src.is_cpu() && !src.dim())
                src = src.to(key);
            TORCH_CHECK(src.dtype() == x.dtype() && src.device() == x.device(),
                        "Invalid source dtype or device");
            if (put)
                src = src.expand(shape);
            else {
                if (index_copy && !src.dim())
                    src = src.view({1});
                TORCH_CHECK(src.dim() == int64_t(shape.size()), "Invalid source rank");
                for (int64_t d = 0; d < src.dim(); ++d) {
                    TORCH_CHECK(vector_index ? src.size(d) == shape[d] : src.size(d) >= shape[d],
                                "Invalid source size");
                    src = src.narrow(d, 0, shape[d]);
                }
            }
            src = src.contiguous();
        }
        TORCH_CHECK(!add || type(x) <= I64, "Unsupported accumulation dtype");
        if (index_copy && name.back() == '_') {
            at::assert_no_internal_overlap(self);
            at::assert_no_overlap(self, s[3].toTensor());
            at::assert_no_overlap(self, s[2].toTensor());
        }
        out = add && x.is_floating_point() && x.scalar_type() != at::kFloat ? x.to(at::kFloat)
              : name.back() == '_'                                          ? x
                                                                            : x.clone();
    }
    t.a = type(src);
    t.out = type(out);
    t.n = read ? out.numel() : src.numel();
    const void *raw[4];
    for (int i = 0; i < 4; ++i)
        raw[i] = ids[i < p.count ? i : 0].data_ptr();
    indexed(stream(), t, p, out.data_ptr(), src.data_ptr(), raw);
    check(hipGetLastError());
    if (!advanced && read && s[2].toTensor().dim() == 0)
        out = out.reshape({});
    if (name.back() == '_') {
        if (!out.is_same(x) || !self.is_contiguous())
            copy_to(out.view(self.sizes()), self);
        out = self;
    } else if (!read)
        out = out.to(self.scalar_type()).view(self.sizes());
    s = {out};
}
static void sort_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name;
    bool top = name == "aten::topk";
    int axis = top || h.operator_name().overload_name == "stable" ? 2 : 1;
    auto x = s[0].toTensor();
    auto dim = at::maybe_wrap_dim(s[axis].toInt(), x.dim());
    auto a = x.dim() ? x.transpose(dim, -1).contiguous() : x.view({1});
    Args t{};
    t.n = a.numel();
    t.a = type(a);
    t.op = s[axis + 1].toBool();
    t.width = a.size(-1);
    t.inner = top ? s[1].toInt() : t.width;
    TORCH_CHECK(t.inner >= 0 && t.inner <= t.width, "Invalid topk count");
    if (!x.dim())
        t.inner = 1;
    auto shape = a.sizes().vec();
    shape.back() = t.inner;
    auto values = make(shape, x.scalar_type()), ids = make(shape, at::kLong);
    auto scratch = make({2, t.inner > 1 ? t.n : 0}, at::kLong);
    // sorted=False permits sorted results. Stable ties also give a total order for NaNs.
    order(stream(), t, values.data_ptr(), a.data_ptr(), ids.data_ptr(), scratch.data_ptr());
    check(hipGetLastError());
    auto restore = [&](const Tensor &v) { return x.dim() ? v.transpose(dim, -1) : v.view({}); };
    if (name == "aten::argsort")
        s = {restore(ids)};
    else
        s = {restore(values), restore(ids)};
}
static void multinomial_op(const Handle &, Stack *stack) {
    auto &s = *stack;
    auto x = s[0].toTensor();
    TORCH_CHECK((x.dim() == 1 || x.dim() == 2) && x.is_floating_point(),
                "Invalid probability tensor");
    Args t{};
    t.n = x.dim() == 1 ? 1 : x.size(0);
    t.width = x.size(-1);
    t.inner = s[1].toInt();
    t.op = s[2].toBool();
    TORCH_CHECK(t.width && t.inner > 0 && (t.op || t.inner <= t.width), "Invalid sample count");
    auto g = s[3].isNone() ? generator() : s[3].toGenerator();
    TORCH_CHECK(g.device().type() == key, "Expected Aurora generator");
    {
        std::lock_guard lock(g.mutex());
        t.seed = g.current_seed();
        t.offset = g.get_offset();
        g.set_offset(t.offset + t.n * t.inner);
    }
    auto shape = x.sizes().vec();
    shape.back() = t.inner;
    auto result = make(shape, at::kLong);
    auto weights = x.to(at::kFloat).contiguous();
    if (!t.op && t.inner > 1 && weights.is_alias_of(x))
        weights = weights.clone();
    sample(stream(), t, result.data_ptr(), weights.data_ptr());
    check(hipGetLastError());
    s = {result};
}
static void histc_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto x = s[0].toTensor();
    auto bins = s[1].toInt();
    auto lo = s[2].toScalar().toDouble(), hi = s[3].toScalar().toDouble();
    // Transformers requests integer counts over [0, num_experts]. Keep the
    // existing fallback for floating-point histograms and inferred ranges.
    if (x.scalar_type() != at::kInt || bins <= 0 || bins > INT32_MAX ||
        !(lo >= INT32_MIN && hi <= INT32_MAX && lo < hi) || lo != int(lo) || hi != int(hi))
        return fallback(h, stack);
    x = x.contiguous();
    auto out = make({bins}, at::kInt).zero_();
    histc_int(stream(), x.numel(), x.data_ptr<int>(), out.data_ptr<int>(), bins, lo, hi);
    check(hipGetLastError());
    s = {out};
}
static void bincount_op(const Handle &, Stack *stack) {
    auto &s = *stack;
    auto x = integer_ids(s[0].toTensor());
    auto weights = s[1].toOptional<Tensor>();
    int64_t bins = s[2].toInt();
    TORCH_CHECK(x.dim() == 1 && bins >= 0, "Invalid bincount arguments");
    if (x.numel()) {
        auto bounds = at::stack({std::get<0>(x.min(0)), std::get<0>(x.max(0))}).cpu();
        auto lo = bounds.data_ptr<int64_t>()[0], hi = bounds.data_ptr<int64_t>()[1];
        TORCH_CHECK(lo >= 0 && hi < INT64_MAX, "Expected nonnegative bin indices");
        bins = std::max(bins, hi + 1);
    }
    auto out = make({bins}, weights ? at::kFloat : at::kLong).zero_();
    auto src = weights ? weights->to(at::kFloat) : at::ones_like(x);
    TORCH_CHECK(src.sizes() == x.sizes(), "Invalid bincount weights");
    s = {out.scatter_add_(0, x, src)};
}
static void indexing(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name.substr(6);
    bool scatter = name == "embedding_dense_backward";
    auto a = s[0].toTensor().contiguous();
    Tensor ids;
    int64_t dim = 0, rows = a.size(0), pad = -1;
    if (name == "index_select") {
        dim = at::maybe_wrap_dim(s[1].toInt(), a.dim());
        ids = s[2].toTensor();
    } else
        ids = s[1].toTensor();
    if (ids.is_cpu())
        ids = ids.to(key);
    ids = ids.contiguous();
    Args t{};
    t.a = type(a);
    t.b = type(ids);
    t.width = ids.numel();
    TORCH_CHECK(t.b == I32 || t.b == I64, "Expected int32 or int64 indices");
    Shape shape = a.sizes().vec();
    if (scatter) {
        rows = s[2].toInt();
        pad = s[3].toInt();
        TORCH_CHECK(!s[4].toBool(), "Embedding frequency scaling unsupported");
        shape = {rows, a.size(-1)};
        t.inner = a.size(-1);
        t.n = a.numel();
        TORCH_CHECK(t.n == t.width * t.inner, "Invalid embedding gradient size");
    } else {
        rows = a.size(dim);
        t.inner = 1;
        for (int64_t i = dim + 1; i < a.dim(); i++)
            t.inner *= a.size(i);
        shape.erase(shape.begin() + dim);
        if (name == "index_select")
            shape.insert(shape.begin() + dim, ids.numel());
        else
            shape.insert(shape.begin() + dim, ids.sizes().begin(), ids.sizes().end());
    }
    auto out = make(shape, scatter ? at::kFloat : a.scalar_type());
    t.out = type(out);
#ifdef AURORA_HAS_TRAIN_LIB
    if ((scatter || (name == "embedding" && a.dim() == 2)) && t.b == I64 && t.a <= BF16 &&
        rows && t.inner && t.width) {
        if (scatter)
            check(auroraEmbeddingBackward(a.data_ptr(), ids.data_ptr<int64_t>(), out.data_ptr(),
                                           blas_type(a), rows, t.inner, t.width, pad, stream()));
        else
            check(auroraEmbeddingForward(a.data_ptr(), ids.data_ptr<int64_t>(), out.data_ptr(),
                                          blas_type(a), rows, t.inner, t.width, s[2].toInt(), stream()));
        s = {out.to(a.scalar_type())};
        return;
    }
#endif
    if (scatter)
        out.zero_();
    else
        t.n = out.numel();
    gather(stream(), t, out.data_ptr(), a.data_ptr(), ids.data_ptr(), rows, pad, scatter);
    check(hipGetLastError());
    s = {out.to(a.scalar_type())};
}
static void amp_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    bool update = h.operator_name().name == "aten::_amp_update_scale_";
    auto found = s[update ? 2 : 1].toTensor(), scale = s[update ? 0 : 2].toTensor();
    TORCH_CHECK(found.numel() == 1 && scale.numel() == 1 && type(found) == F32 &&
                    type(scale) == F32,
                "Expected FP32 AMP scalars");
    Args t{};
    if (update) {
        auto tracker = s[1].toTensor();
        TORCH_CHECK(tracker.numel() == 1 && type(tracker) == I32, "Expected int32 growth tracker");
        t.x = s[3].toDouble();
        t.y = s[4].toDouble();
        t.width = s[5].toInt();
        update_scale(stream(), t, scale.data_ptr(), tracker.data_ptr(), found.data_ptr());
        check(hipGetLastError());
        s = {scale};
        return;
    }
    for (auto &grad : s[0].toTensorVector()) {
        auto tmp = grad.contiguous();
        t.a = type(tmp);
        t.n = tmp.numel();
        TORCH_CHECK(t.a <= BF16, "Expected floating point gradients");
        unscale(stream(), t, tmp.data_ptr(), found.data_ptr(), scale.data_ptr());
        check(hipGetLastError());
        if (!tmp.is_same(grad))
            copy_to(tmp, grad);
    }
    s.clear();
}
static void foreach_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto &name = h.operator_name().name;
    auto xs = s[0].toTensorVector();
    TORCH_CHECK(!xs.empty(), "Expected at least one tensor");
    if (name == "aten::_foreach_sub_" && s[1].isTensorList()) {
        auto ys = s[1].toTensorVector();
        TORCH_CHECK(ys.size() == xs.size(), "Mismatched tensor list lengths");
        for (size_t i = 0; i < xs.size(); ++i)
            xs[i].sub_(ys[i], s[2].toScalar());
        s.clear();
        return;
    }
    if (name == "aten::_foreach_norm") {
        auto order = s[1].toScalar();
        auto dt = s[2].toOptional<ScalarType>();
        std::vector<Tensor> result;
        result.reserve(xs.size());
#ifdef AURORA_HAS_TRAIN_LIB
        if (order.toDouble() == 2) {
            bool all_fp = true;
            for (const auto &x : xs) {
                auto st = x.scalar_type();
                if (x.device().type() != key ||
                    (st != at::kFloat && st != at::kHalf && st != at::kBFloat16)) {
                    all_fp = false;
                    break;
                }
            }
            if (all_fp) {
                auto squares = make({int64_t(xs.size())}, at::kFloat).zero_();
                static constexpr hipDataType kDtypes[3] = {HIP_R_32F, HIP_R_16F, HIP_R_16BF};
                AuroraMultiTensorItem buckets[3][AURORA_MULTI_TENSOR_MAX];
                int counts[3] = {};
                std::vector<Tensor> keep;
                auto flush = [&](int bi) {
                    if (!counts[bi])
                        return;
                    check(auroraMultiTensorNormSq(buckets[bi], counts[bi], kDtypes[bi],
                                                  squares.data_ptr<float>(), stream()));
                    counts[bi] = 0;
                };
                for (size_t i = 0; i < xs.size(); ++i) {
                    if (!xs[i].numel())
                        continue;
                    Tensor x = xs[i].is_contiguous() ? xs[i] : xs[i].contiguous();
                    if (!x.is_same(xs[i]))
                        keep.push_back(x);
                    int bi = x.scalar_type() == at::kFloat ? 0
                           : x.scalar_type() == at::kHalf  ? 1
                                                           : 2;
                    buckets[bi][counts[bi]++] = {x.data_ptr(), x.numel(), int32_t(i), 0};
                    if (counts[bi] == AURORA_MULTI_TENSOR_MAX)
                        flush(bi);
                }
                for (int bi = 0; bi < 3; ++bi)
                    flush(bi);
                auto norms = squares.sqrt();
                auto first_dt = dt.value_or(xs[0].scalar_type());
                bool same_dt = true;
                for (size_t i = 1; i < xs.size(); ++i) {
                    if (dt.value_or(xs[i].scalar_type()) != first_dt) {
                        same_dt = false;
                        break;
                    }
                }
                if (same_dt) {
                    auto cast = norms.scalar_type() == first_dt ? norms : norms.to(first_dt);
                    for (size_t i = 0; i < xs.size(); ++i)
                        result.push_back(cast[i]);
                } else {
                    for (size_t i = 0; i < xs.size(); ++i)
                        result.push_back(norms[i].to(dt.value_or(xs[i].scalar_type())));
                }
                s = {result};
                return;
            }
        }
#endif
        for (auto &x : xs)
            result.push_back(at::linalg_vector_norm(x, order, std::nullopt, false, dt));
        s = {result};
        return;
    }
#ifdef AURORA_HAS_TRAIN_LIB
    {
        int mt_op = -1;
        float host_scalar = 0.f;
        const void *dev_scalar = nullptr;
        hipDataType scalar_dt = HIP_R_32F;
        Tensor scalar_keep;
        bool valid_mt = true;
        if (name == "aten::_foreach_zero_") {
            mt_op = AURORA_MT_ZERO;
        } else if (name == "aten::_foreach_add_") {
            mt_op = AURORA_MT_ADD_SCALAR;
            host_scalar = float(s[1].toScalar().toDouble());
        } else if (name == "aten::_foreach_sub_") {
            mt_op = AURORA_MT_SUB_SCALAR;
            host_scalar = float(s[1].toScalar().toDouble());
        } else if (s[1].isTensor()) {
            auto st = s[1].toTensor();
            TORCH_CHECK(!st.dim(), "Expected a scalar multiplier");
            mt_op = AURORA_MT_MUL_SCALAR;
            if (st.device().type() == key &&
                (st.scalar_type() == at::kFloat || st.scalar_type() == at::kHalf ||
                 st.scalar_type() == at::kBFloat16)) {
                bool aliases_scalar = false;
                if (st.has_storage()) {
                    const auto &st_storage = st.storage();
                    for (const auto &x : xs) {
                        if (x.has_storage() && x.storage().is_alias_of(st_storage)) {
                            aliases_scalar = true;
                            break;
                        }
                    }
                }
                scalar_keep = aliases_scalar ? st.clone() : st.contiguous();
                dev_scalar = scalar_keep.data_ptr();
                scalar_dt = blas_type(scalar_keep);
            } else if (st.is_cpu()) {
                host_scalar = st.item<float>();
            } else {
                valid_mt = false;
            }
        } else {
            mt_op = AURORA_MT_MUL_SCALAR;
            host_scalar = float(s[1].toScalar().toDouble());
        }
        if (valid_mt && mt_op >= 0) {
            static constexpr hipDataType kDtypes[3] = {HIP_R_32F, HIP_R_16F, HIP_R_16BF};
            AuroraMultiTensorItem buckets[3][AURORA_MULTI_TENSOR_MAX];
            int counts[3] = {};
            auto flush = [&](int bi) {
                if (!counts[bi])
                    return;
                check(auroraMultiTensorPointwise(buckets[bi], counts[bi], kDtypes[bi], mt_op,
                                                 host_scalar, dev_scalar, scalar_dt, stream()));
                counts[bi] = 0;
            };
            for (auto &x : xs) {
                auto dt = x.scalar_type();
                bool fast = x.device().type() == key && x.is_contiguous() &&
                            (dt == at::kFloat || dt == at::kHalf || dt == at::kBFloat16);
                if (fast) {
                    if (!x.numel())
                        continue;
                    int bi = dt == at::kFloat ? 0 : dt == at::kHalf ? 1 : 2;
                    buckets[bi][counts[bi]++] = {x.data_ptr(), x.numel(), 0, 0};
                    if (counts[bi] == AURORA_MULTI_TENSOR_MAX)
                        flush(bi);
                } else {
                    if (name == "aten::_foreach_zero_")
                        x.zero_();
                    else if (name == "aten::_foreach_add_")
                        x.add_(s[1].toScalar());
                    else if (name == "aten::_foreach_sub_")
                        x.sub_(s[1].toScalar());
                    else if (s[1].isTensor())
                        x.mul_(scalar_keep.defined() ? scalar_keep : s[1].toTensor());
                    else
                        x.mul_(s[1].toScalar());
                }
            }
            for (int bi = 0; bi < 3; ++bi)
                flush(bi);
            s.clear();
            return;
        }
    }
#endif
    Tensor fallback_scalar;
    if (name != "aten::_foreach_zero_" && name != "aten::_foreach_add_" &&
        name != "aten::_foreach_sub_" && s[1].isTensor()) {
        auto st = s[1].toTensor();
        TORCH_CHECK(!st.dim(), "Expected a scalar multiplier");
        bool aliases_scalar = false;
        if (st.has_storage()) {
            const auto &st_storage = st.storage();
            for (const auto &x : xs) {
                if (x.has_storage() && x.storage().is_alias_of(st_storage)) {
                    aliases_scalar = true;
                    break;
                }
            }
        }
        fallback_scalar = aliases_scalar ? st.clone() : st;
    }
    for (auto &x : xs) {
        if (name == "aten::_foreach_zero_")
            x.zero_();
        else if (name == "aten::_foreach_add_")
            x.add_(s[1].toScalar());
        else if (name == "aten::_foreach_sub_")
            x.sub_(s[1].toScalar());
        else if (s[1].isTensor())
            x.mul_(fallback_scalar);
        else
            x.mul_(s[1].toScalar());
    }
    s.clear();
}
static void nll(const Handle &h, Stack *stack) {
    auto &s = *stack;
    bool back = h.operator_name().name == "aten::nll_loss_backward";
    auto a = s[back].toTensor().contiguous(), ids = s[1 + back].toTensor().contiguous();
    auto w = s[2 + back].isNone() ? Tensor() : s[2 + back].toTensor().contiguous();
    auto grad = back ? s[0].toTensor().contiguous() : Tensor();
    auto reduction = s[3 + back].toInt();
    Args t{};
    t.op = back;
    t.n = ids.numel();
    t.width = a.size(-1);
    t.inner = reduction;
    t.out = t.a = type(a);
    t.b = type(ids);
    t.c = type(w);
    TORCH_CHECK((t.b == I64 || t.b == I32) && a.numel() == t.n * t.width &&
                    (!w.defined() || (w.numel() == t.width && w.dtype() == a.dtype())),
                "Invalid NLL inputs");
    auto out = make(back ? a.sizes() : ids.sizes(), a.scalar_type());
    auto total = back ? s[6].toTensor() : make(ids.sizes(), a.scalar_type());
    if (back) {
        TORCH_CHECK(grad.numel() == (reduction ? 1 : t.n) && grad.dtype() == a.dtype() &&
                        total.numel() == 1 && total.dtype() == a.dtype(),
                    "Invalid NLL gradient");
        out.zero_();
    }
    loss(stream(), t, out.data_ptr(), a.data_ptr(), ids.data_ptr(), ptr(w, out), total.data_ptr(),
         ptr(grad, out), s[4 + back].toInt());
    check(hipGetLastError());
    if (back) {
        s = {out};
        return;
    }
    total = total.sum();
    if (reduction)
        out = out.sum();
    if (reduction == 1)
        out = out / total;
    if (!reduction && a.dim() == 2)
        total.zero_();
    s = {out, total};
}
#ifdef AURORA_HAS_FP8
static Shape fp8_scale_shape(const Tensor &w, int64_t block) {
    TORCH_CHECK(w.dim() == 2 && (block == 0 || block == 128),
                "FP8 expects a matrix and block_size 0 or 128");
    return {w.size(0), block ? (w.size(1) + block - 1) / block : 1};
}

static void check_fp8(const Tensor &packed, const Tensor &scales, int64_t block) {
    auto shape = fp8_scale_shape(packed, block);
    // The Python FP8Linear buffer squeezes the singleton per-row axis.
    TORCH_CHECK(type(packed) == BYTE && type(scales) == F32 &&
                    (scales.sizes().equals(shape) ||
                     (!block && scales.dim() == 1 && scales.size(0) == shape[0])),
                "Expected uint8 FP8 matrix and matching float32 scales");
}

static std::tuple<Tensor, Tensor> fp8_quantize(Tensor src, int64_t block) {
    auto dt = blas_type(src);
    auto scales = make(fp8_scale_shape(src, block), at::kFloat);
    auto packed = make(src.sizes(), at::kByte);
    src = src.contiguous();
    check(auroraFp8QuantizeE4M3(src.data_ptr(), packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
                               dt, src.size(0), src.size(1), block, stream()));
    return {packed, scales};
}

static Tensor fp8_dequantize(Tensor packed, Tensor scales, ScalarType dtype, int64_t block) {
    check_fp8(packed, scales, block);
    auto out = make(packed.sizes(), dtype);
    packed = packed.contiguous();
    scales = scales.contiguous();
    check(auroraFp8DequantizeE4M3(packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
                                 out.data_ptr(), blas_type(out), out.size(0), out.size(1),
                                 block, stream()));
    return out;
}

// Both directions consume the same packed matrix. Use the graph-pinned
// allocator for temporary strips, with no workspace for the small-token GEMV.
static Tensor fp8_product(const Tensor &x, const Tensor &packed, const Tensor &scales,
                          const Tensor &bias, int64_t block, bool backward) {
    int64_t rows = packed.size(0), cols = packed.size(1);
    auto shape = x.sizes().vec();
    int64_t tokens = c10::multiply_integers(x.sizes().slice(0, x.dim() - 1));
    shape.back() = backward ? cols : rows;
    auto out = make(shape, x.scalar_type());
    auto dt = blas_type(x);
    size_t bytes = tokens > 8 ? auroraFp8RecommendedScratchBytes(rows, cols, dt) : 0;
    auto scratch = bytes ? make({int64_t(bytes)}, at::kByte) : Tensor();
    void *ptr = bytes ? scratch.data_ptr() : nullptr;
    hipblasHandle_t blas = shared_blas_handle(stream());
    if (backward)
        check(auroraFp8LinearBackwardInput(
            blas, x.data_ptr(), packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
            out.data_ptr(), dt, tokens, rows, cols, block, ptr, bytes, stream()));
    else
        check(auroraFp8LinearForward(
            blas, x.data_ptr(), packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
            bias.defined() ? bias.data_ptr() : nullptr, out.data_ptr(), dt, tokens, rows, cols,
            block, ptr, bytes, stream()));
    return out;
}

struct Fp8LinearFn : torch::autograd::Function<Fp8LinearFn> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static Tensor forward(Context *ctx, Tensor x, Tensor weight, Opt bias, Opt scales, int64_t block) {
        TORCH_CHECK(x.dim() >= 1 && weight.dim() == 2 && x.size(-1) == weight.size(1),
                    "FP8 linear expects x[..., K] and weight[N, K]");
        auto dt = x.scalar_type();
        Tensor b, packed, scale;
        if (bias) {
            TORCH_CHECK(type(*bias) <= BF16 && bias->dim() == 1 && bias->size(0) == weight.size(0),
                        "Expected FP8 linear bias of shape [N]");
            b = bias->to(dt).contiguous();
        }
        if (scales) {
            check_fp8(weight, *scales, block);
            packed = weight.contiguous();
            scale = scales->contiguous();
        } else {
            blas_type(weight);
            std::tie(packed, scale) = fp8_quantize(weight.to(dt), block);
        }
        x = x.contiguous();
        ctx->save_for_backward({packed, scale, !scales && weight.requires_grad() ? x : Tensor()});
        ctx->saved_data["block"] = block;
        ctx->saved_data["weight_dtype"] = weight.scalar_type();
        ctx->saved_data["bias_dtype"] = bias ? bias->scalar_type() : dt;
        ctx->saved_data["bias_grad"] = bias && bias->requires_grad();
        return fp8_product(x, packed, scale, b, block, false);
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto packed = saved[0], scale = saved[1], x = saved[2];
        auto dy = grads[0].contiguous();
        auto tokens = c10::multiply_integers(dy.sizes().slice(0, dy.dim() - 1));
        auto dy2 = dy.view({tokens, packed.size(0)});
        Tensor dx, dw, db;
        if (ctx->needs_input_grad(0))
            dx = fp8_product(dy, packed, scale, {}, ctx->saved_data["block"].toInt(), true);
        if (x.defined() && ctx->needs_input_grad(1)) {
            dw = make(packed.sizes(), x.scalar_type());
            gemm_into(dy2.t(), x.view({dy2.size(0), packed.size(1)}), dw);
            dw = dw.to(ctx->saved_data["weight_dtype"].toScalarType());
        }
        if (ctx->saved_data["bias_grad"].toBool() && ctx->needs_input_grad(2))
            db = dy2.sum(0).to(ctx->saved_data["bias_dtype"].toScalarType());
        return {dx, dw, db, Tensor(), Tensor()};
    }
};

static Tensor fp8_input(Tensor x) {
    blas_type(x);
    return at::autocast::is_autocast_enabled(key) ? x.to(at::autocast::get_autocast_dtype(key)) : x;
}
static Tensor fp8_linear(Tensor x, Tensor packed, Tensor scales, Opt bias, int64_t block) {
    return Fp8LinearFn::apply(fp8_input(x), packed, bias, Opt(scales), block);
}
static Tensor fp8_linear_train(Tensor x, Tensor weight, Opt bias, int64_t block) {
    return Fp8LinearFn::apply(fp8_input(x), weight, bias, Opt(), block);
}

TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("fp8_caps() -> int[]", []() -> Shape {
        AuroraFp8Caps caps{};
        check(auroraFp8QueryCaps(&caps));
        return {caps.hasExtShaderFloat8, caps.hasCoopMatFp8E4M3,
                caps.hasCoopMatFp8E5M2, caps.coopMatFp8Count};
    });
    m.def("fp8_quantize_e4m3(Tensor src, int block_size) -> (Tensor, Tensor)");
    m.def("fp8_dequantize_e4m3(Tensor packed, Tensor scales, ScalarType out_dtype, "
          "int block_size) -> Tensor");
    m.def("fp8_linear(Tensor x, Tensor w_fp8, Tensor w_scales, Tensor? bias, int block_size) -> Tensor");
    m.def("fp8_linear_train(Tensor x, Tensor weight, Tensor? bias, int block_size) -> Tensor");
}
TORCH_LIBRARY_IMPL(aurora, PrivateUse1, m) {
    m.impl("fp8_quantize_e4m3", fp8_quantize);
    m.impl("fp8_dequantize_e4m3", fp8_dequantize);
    m.impl("fp8_linear", fp8_linear);
    m.impl("fp8_linear_train", fp8_linear_train);
}
TORCH_LIBRARY_IMPL(aurora, AutogradPrivateUse1, m) {
    // Packing and unpacking are non-differentiable storage operations.
    m.impl("fp8_quantize_e4m3", torch::CppFunction::makeFallthrough());
    m.impl("fp8_dequantize_e4m3", torch::CppFunction::makeFallthrough());
    m.impl("fp8_linear", fp8_linear);
    m.impl("fp8_linear_train", fp8_linear_train);
}
TORCH_LIBRARY_IMPL(aurora, AutocastPrivateUse1, m) {
    // Cast only activations at dispatch. Scales and master gradients stay FP32.
    m.impl("fp8_linear", fp8_linear);
    m.impl("fp8_linear_train", fp8_linear_train);
}
#endif

#ifdef AURORA_HAS_TRAIN_LIB
using Context = torch::autograd::AutogradContext;
using Tensors = torch::autograd::variable_list;

struct SwiGLU : torch::autograd::Function<SwiGLU> {
    static Tensor forward(Context *ctx, Tensor gate, Tensor up) {
        TORCH_CHECK(gate.device() == up.device() && gate.dtype() == up.dtype() &&
                        gate.sizes().equals(up.sizes()), "Expected matching gate and up tensors");
        auto dt = blas_type(gate);
        gate = gate.contiguous();
        up = up.contiguous();
        auto out = make(gate.sizes(), gate.scalar_type());
        if (gate.numel())
            check(auroraSwigluForward(gate.data_ptr(), up.data_ptr(), out.data_ptr(), dt,
                                      gate.numel(), stream()));
        ctx->save_for_backward({gate, up});
        return out;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto gate = saved[0], up = saved[1], dy = grads[0].contiguous();
        auto dg = at::empty_like(gate), du = at::empty_like(up);
        if (gate.numel())
            check(auroraSwigluBackward(dy.data_ptr(), gate.data_ptr(), up.data_ptr(), dg.data_ptr(),
                                       du.data_ptr(), blas_type(gate), gate.numel(), stream()));
        return {dg, du};
    }
};

static Tensor swiglu_fwd_op(Tensor gate, Tensor up) {
    TORCH_CHECK(gate.device() == up.device() && gate.dtype() == up.dtype() &&
                    gate.sizes().equals(up.sizes()),
                "Expected matching gate and up tensors");
    auto dt = blas_type(gate);
    gate = gate.contiguous();
    up = up.contiguous();
    auto out = make(gate.sizes(), gate.scalar_type());
    if (gate.numel())
        check(auroraSwigluForward(gate.data_ptr(), up.data_ptr(), out.data_ptr(), dt,
                                  gate.numel(), stream()));
    return out;
}

static std::tuple<Tensor, Tensor> swiglu_bwd_op(Tensor grad_out, Tensor gate, Tensor up) {
    TORCH_CHECK(grad_out.device() == gate.device() && up.device() == gate.device() &&
                    grad_out.dtype() == gate.dtype() && up.dtype() == gate.dtype() &&
                    grad_out.sizes().equals(gate.sizes()) && up.sizes().equals(gate.sizes()),
                "Expected matching grad_out, gate and up tensors");
    auto dt = blas_type(gate);
    grad_out = grad_out.contiguous();
    gate = gate.contiguous();
    up = up.contiguous();
    auto dg = make(gate.sizes(), gate.scalar_type());
    auto du = make(up.sizes(), up.scalar_type());
    if (gate.numel())
        check(auroraSwigluBackward(grad_out.data_ptr(), gate.data_ptr(), up.data_ptr(),
                                   dg.data_ptr(), du.data_ptr(), dt, gate.numel(), stream()));
    return {dg, du};
}

// The benchmark keeps the ordinary forward and weight gradient. Report
// whether this product actually fused so tests can distinguish the fallback.
static std::tuple<Tensor, Tensor, bool> swiglu_down_backward(
    Tensor dy, Tensor weight, Tensor gate, Tensor up, bool eager) {
    for (const auto& t : {dy, weight, gate, up})
        TORCH_CHECK(t.device().type() == key && t.device() == gate.device() &&
                    t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.is_contiguous(),
                    "Expected contiguous BF16 matrices on one Aurora device");
    const auto m = gate.size(1), n = gate.size(0), k = dy.size(1);
    TORCH_CHECK(std::max({m, n, k}) <= INT_MAX && dy.size(0) == n && weight.size(0) == k &&
                weight.size(1) == m && up.sizes().equals(gate.sizes()),
                "Incompatible SwiGLU down projection shapes");
    auto dg = at::empty_like(gate), du = at::empty_like(up);
    bool launched = false;
    auto launch = eager ? auroraTryEagerSwigluDxBF16 : auroraTrySwigluDxBF16;
    check(launch(m, n, k, weight.data_ptr(), dy.data_ptr(), gate.data_ptr(), up.data_ptr(),
                 dg.data_ptr(), du.data_ptr(), stream(), &launched));
    if (!launched && gate.numel()) {
        auto grad = at::empty_like(gate);
        gemm_into(dy, weight, grad);
        if (eager)
            return {at::silu_backward(grad * up, gate), grad * at::silu(gate), false};
        check(auroraSwigluBackward(grad.data_ptr(), gate.data_ptr(), up.data_ptr(), dg.data_ptr(),
                                   du.data_ptr(), HIP_R_16BF, gate.numel(), stream()));
    }
    return {dg, du, launched};
}

struct Rope : torch::autograd::Function<Rope> {
    static Tensor rotate(Tensor x, Tensor cos, Tensor sin, bool pairs, bool bshd, bool back) {
        auto out = make(x.sizes(), x.scalar_type());
        auto fn = back ? auroraRopeBackward : auroraRopeForward;
        if (x.numel())
            check(fn(x.data_ptr(), cos.data_ptr(), sin.data_ptr(), out.data_ptr(), blas_type(x),
                     x.size(0), x.size(bshd ? 2 : 1), cos.size(0), x.size(3), 2 * cos.size(1),
                     pairs, bshd, stream()));
        return out;
    }
    static Tensor forward(Context *ctx, Tensor x, Tensor cos, Tensor sin, bool pairs, bool bshd) {
        // The usual fixed tables need no saved activation.
        ctx->save_for_backward({cos, sin, cos.requires_grad() || sin.requires_grad() ? x : Tensor()});
        ctx->saved_data["pairs"] = pairs;
        ctx->saved_data["bshd"] = bshd;
        return rotate(x, cos, sin, pairs, bshd, false);
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto cos = saved[0], sin = saved[1], x = saved[2], dy = grads[0].contiguous();
        bool pairs = ctx->saved_data["pairs"].toBool(), bshd = ctx->saved_data["bshd"].toBool();
        auto dx = rotate(dy, cos, sin, pairs, bshd, true);
        Tensor dc, ds;
        if (x.defined()) {
            int64_t n = cos.size(1);
            auto part = [&](const Tensor &v, int i) {
                return v.slice(-1, pairs ? i : i * n, pairs ? 2 * n : (i + 1) * n,
                               pairs ? 2 : 1).to(at::kFloat);
            };
            auto a = part(x, 0), b = part(x, 1), u = part(dy, 0), v = part(dy, 1);
            Shape axes{0, bshd ? 2 : 1};
            dc = (a * u + b * v).sum(axes).to(cos.scalar_type());
            ds = (a * v - b * u).sum(axes).to(sin.scalar_type());
        }
        return {dx, dc, ds, Tensor(), Tensor()};
    }
};

static Tensor rope_table(Tensor t, int64_t seq, int64_t dim, ScalarType dtype) {
    if (t.dim() == 4) {
        TORCH_CHECK(t.size(0) == 1 && t.size(1) == 1 && t.size(3) == dim && dim % 2 == 0,
                    "Expected [1, 1, seq, head_dim] RoPE table");
        t = t[0][0].narrow(1, 0, dim / 2);
    }
    TORCH_CHECK(t.dim() == 2 && t.size(0) >= seq && t.size(1) > 0 && t.size(1) <= dim / 2,
                "Invalid [seq, rotary_dim / 2] RoPE table");
    return t.narrow(0, 0, seq).to(dtype).contiguous();
}

static Tensor fused_rope(Tensor x, Tensor cos, Tensor sin, bool interleaved, bool bshd) {
    TORCH_CHECK(x.dim() == 4 && cos.device() == x.device() && sin.device() == x.device() &&
                    cos.sizes().equals(sin.sizes()), "Expected 4-D input and matching RoPE tables");
    blas_type(x);
    int64_t seq = x.size(bshd ? 1 : 2), dim = x.size(-1);
    auto dt = x.scalar_type();
    return Rope::apply(x.contiguous(), rope_table(cos, seq, dim, dt),
                       rope_table(sin, seq, dim, dt), interleaved, bshd);
}

static Tensor rope_kernel_op(Tensor x, Tensor cos, Tensor sin, bool interleaved, bool bshd,
                             bool back) {
    TORCH_CHECK(x.dim() == 4 && cos.device() == x.device() && sin.device() == x.device() &&
                    cos.sizes().equals(sin.sizes()), "Expected 4-D input and matching RoPE tables");
    blas_type(x);
    int64_t seq = x.size(bshd ? 1 : 2), dim = x.size(-1);
    auto dt = x.scalar_type();
    return Rope::rotate(x.contiguous(), rope_table(cos, seq, dim, dt),
                        rope_table(sin, seq, dim, dt), interleaved, bshd, back);
}

static Tensor rope_fwd_op(Tensor x, Tensor cos, Tensor sin, bool interleaved, bool bshd) {
    return rope_kernel_op(std::move(x), std::move(cos), std::move(sin), interleaved, bshd, false);
}

static Tensor rope_bwd_op(Tensor grad_out, Tensor cos, Tensor sin, bool interleaved, bool bshd) {
    return rope_kernel_op(std::move(grad_out), std::move(cos), std::move(sin), interleaved, bshd,
                          true);
}

struct ChunkedCE : torch::autograd::Function<ChunkedCE> {
    // Allocate once per pass, including during capture (which pins all
    // allocations). The SDK supports overwriting logits with their gradient.
    static Tensor run(Tensor x, Tensor w, Tensor ids, int64_t ignore, double smoothing,
                      int64_t chunk, Tensor scale, Tensor dx, Tensor dw, Tensor cache = {}) {
        int64_t n = x.size(0), vocab = w.size(0);
        // A retained graph can run backward more than once. Read the original
        // logits on every backward and write dLogits into separate scratch.
        bool write_grad = dx.defined() || dw.defined();
        auto buffer = cache.defined() && !write_grad
                          ? Tensor()
                          : make({std::min(n, chunk), vocab}, x.scalar_type());
        auto losses = make({n}, at::kFloat);
        // For cached FP16 gradients, shift the bounded softmax residual into
        // normal range even for large vocabularies. Undo this exact power of
        // two in the FP32 GEMM epilogue, before applying the user's scale.
        bool mixed = dx.defined() && x.scalar_type() == at::kHalf && dx.scalar_type() == at::kFloat;
        constexpr float boost = 0x1p14f;
        for (int64_t start = 0; start < n; start += chunk) {
            int64_t rows = std::min(chunk, n - start);
            auto h = x.narrow(0, start, rows);
            auto scores = cache.defined() ? cache.narrow(0, start, rows)
                                          : buffer.narrow(0, 0, rows);
            if (!cache.defined() || !write_grad)
                gemm_into(h, w.t(), scores);
            auto logits = write_grad ? buffer.narrow(0, 0, rows) : Tensor();
            check(auroraCrossEntropyForwardBackwardDevScale(
                scores.data_ptr(), ids.data_ptr<int64_t>() + start, losses.data_ptr<float>() + start,
                write_grad ? logits.data_ptr() : nullptr, blas_type(x), rows, vocab, ignore,
                float(smoothing), mixed ? boost : 1.f,
                scale.defined() ? scale.data_ptr<float>() : nullptr, write_grad, stream()));
            if (mixed) {
                // The projection above checked all three dimensions. Both
                // operands are contiguous, so BLAS sees dX^T = W^T dLogits^T.
                int width = w.size(1);
                float alpha = 1.f / boost, beta = 0.f;
                blas_check(hipblasGemmEx(shared_blas_handle(stream()), HIPBLAS_OP_N, HIPBLAS_OP_N,
                                         width, rows, vocab, &alpha, w.data_ptr(), HIP_R_16F, width,
                                         logits.data_ptr(), HIP_R_16F, vocab, &beta,
                                         dx.data_ptr<float>() + start * width, HIP_R_32F, width,
                                         HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            } else if (dx.defined()) {
                gemm_into(logits, w, dx.narrow(0, start, rows));
            }
            if (dw.defined())
                gemm_into(logits.t(), h, dw, 1.f, start ? 1.f : 0.f);
        }
        return losses;
    }
    static Tensor forward(Context *ctx, Tensor x, Tensor w, Tensor ids, int64_t ignore,
                          double smoothing, int64_t chunk, bool save_logits) {
        auto valid = ids.ne(ignore).sum().to(at::kFloat);
        auto cache = save_logits ? make({x.size(0), w.size(0)}, x.scalar_type()) : Tensor();
        ctx->save_for_backward({x, w, ids, valid, cache});
        ctx->saved_data["ignore"] = ignore;
        ctx->saved_data["smoothing"] = smoothing;
        ctx->saved_data["chunk"] = chunk;
        return run(x, w, ids, ignore, smoothing, chunk, {}, {}, {}, cache).sum() / valid;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto x = saved[0], w = saved[1], ids = saved[2];
        auto dx = ctx->needs_input_grad(0) ? at::empty_like(x) : Tensor();
        auto dw = ctx->needs_input_grad(1) ? at::empty_like(w) : Tensor();
        if (!x.size(0) && dw.defined())
            dw.zero_();
        auto scale = (grads[0].to(at::kFloat) / saved[3].clamp_min(1)).contiguous();
        run(x, w, ids, ctx->saved_data["ignore"].toInt(), ctx->saved_data["smoothing"].toDouble(),
            ctx->saved_data["chunk"].toInt(), scale, dx, dw, saved[4]);
        return {dx, dw, Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
    }
};

// A frozen head needs only dX. Consume each chunk's softmax residual while
// it is live, saving the sum gradient in place of the input activation.
// For a small trainable head the caller can also retain dW, limited to
// one chunk of logits. Larger trainable heads continue to recompute.
struct PrecomputedCE : torch::autograd::Function<PrecomputedCE> {
    // Counts nonempty forward dispatches, including graph capture but not replay.
    static inline std::atomic<int64_t> count{0};

    static Tensor forward(Context *ctx, Tensor x, Tensor w, Tensor ids, int64_t ignore,
                          double smoothing, int64_t chunk) {
        auto mask = ids.ne(ignore);
        auto valid = mask.sum().to(at::kFloat);
        auto dt = x.scalar_type();
        // An unnormalized dX can overflow FP16 even when the final result fits.
        auto dx = make(x.sizes(), dt == at::kHalf ? at::kFloat : dt);
        auto dw = w.requires_grad() ? at::empty_like(w) : Tensor();
        auto losses = ChunkedCE::run(x, w, ids, ignore, smoothing, chunk, {}, dx, dw);
        if (x.size(0))
            count.fetch_add(1, std::memory_order_relaxed);
        ctx->save_for_backward({dx, valid, mask, dw});
        ctx->saved_data["dtype"] = dt;
        return losses.sum() / valid;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        // Scale in FP32 on device, rounding only the result. Never modify the
        // saved gradient: retained graphs can receive a different scale next time.
        at::NoGradGuard guard;
        // Mask the scale before multiplying so ignored rows stay zero even
        // for a NaN upstream gradient (e.g. a function of an all-ignored loss).
        auto mean = grads[0].to(at::kFloat) / saved[1];
        auto scale = at::where(saved[2], mean, at::zeros_like(saved[2], at::kFloat));
        auto dx = make(saved[0].sizes(), ctx->saved_data["dtype"].toScalarType());
        at::mul_out(dx, saved[0], scale.unsqueeze(1));
        Tensor dw;
        if (saved[3].defined()) {
            dw = at::empty_like(saved[3]);
            auto factor = at::where(saved[1].gt(0), mean, at::zeros_like(mean));
            at::mul_out(dw, saved[3], factor);
        }
        return {dx, dw, Tensor(), Tensor(), Tensor(), Tensor()};
    }
};

TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("_ce_precompute_count() -> int", [] {
        return PrecomputedCE::count.load(std::memory_order_relaxed);
    });
}

static Tensor chunked_cross_entropy(Tensor hidden, Tensor weight, Tensor targets, int64_t ignore,
                                    double smoothing, int64_t chunk) {
    TORCH_CHECK(chunk > 0 && smoothing >= 0 && smoothing <= 1, "Invalid chunk size or smoothing");
    TORCH_CHECK(hidden.dim() == 2 && weight.dim() == 2 && hidden.size(1) == weight.size(1) &&
                    weight.size(0) && weight.size(1) && targets.dim() == 1 &&
                    targets.size(0) == hidden.size(0) && targets.scalar_type() == at::kLong &&
                    hidden.device() == weight.device() && hidden.device() == targets.device(),
                "Expected [N,D] hidden, [V,D] weight and [N] int64 targets on Aurora");
    blas_type(hidden);
    blas_type(weight);
    bool autocast = at::autocast::is_autocast_enabled(key);
    auto dt = autocast ? at::autocast::get_autocast_dtype(key) : hidden.scalar_type();
    TORCH_CHECK(autocast || hidden.dtype() == weight.dtype(),
                "Hidden and weight must have the same dtype outside autocast");
    hidden = hidden.to(dt).contiguous();
    weight = weight.to(dt).contiguous();
    targets = targets.contiguous();
    // Check grad mode here because custom Function::forward runs under no_grad.
    bool save_logits = false;
    if (at::GradMode::is_enabled() && hidden.requires_grad()) {
        bool precompute = !weight.requires_grad();
        if (weight.requires_grad() && dt == at::kBFloat16) {
            const char *cache = std::getenv("AURORA_HIP_TRAIN_CE_PRECOMPUTE");
            precompute = weight.size(1) <= std::min(chunk, hidden.size(0)) && cache &&
                         std::strcmp(cache, "1") == 0;
            // Bound the extra saved BF16 activation independently of chunk size.
            const char* wide = std::getenv("AURORA_HIP_TRAIN_CE_WIDE");
            const int64_t max_elements = ((wide && std::strcmp(wide, "1") == 0 ? 512LL : 128LL) << 20) / 2;
            if (hidden.size(0) && hidden.size(0) <= max_elements / weight.size(0)) {
                const char *enabled = std::getenv("AURORA_HIP_TRAIN_CE_LOGITS");
                save_logits = enabled && std::strcmp(enabled, "1") == 0;
            }
        }
        if (precompute) {
            const char *disable = std::getenv("AURORA_HIP_DISABLE_CE_PRECOMPUTE");
            if (!disable || std::strcmp(disable, "1") != 0)
                return PrecomputedCE::apply(hidden, weight, targets, ignore, smoothing, chunk);
        }
    }
    return ChunkedCE::apply(hidden, weight, targets, ignore, smoothing, chunk, save_logits);
}

#ifdef AURORA_HAS_QLORA
static std::tuple<Tensor, Tensor> qlora_quantize(Tensor weight, int64_t block_size, int64_t fmt) {
    TORCH_CHECK(weight.dim() == 2 && weight.device().type() == key,
                "qlora_quantize expects a 2D Aurora weight tensor");
    auto wc = weight.contiguous();
    int64_t rows = wc.size(0), cols = wc.size(1), total = rows * cols;
    TORCH_CHECK((block_size == 64 || block_size == 128) && (total % block_size == 0) &&
                    (cols % 2 == 0),
                "Invalid QLoRA dimensions or block_size");
    auto packed = make({total / 2}, at::kByte);
    auto scales = make({total / block_size}, at::kFloat);
    check(auroraQloraQuantize(wc.data_ptr(), packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
                              blas_type(wc), rows, cols, int(block_size), int(fmt), stream()));
    return {packed, scales};
}

// At 8192 x 28672 the SDK's 32 MiB slab needs 14 separate products
// and repeatedly rounds the input gradient to BF16. With enough memory,
// use one allocator-owned workspace per invocation. It is recycled on
// stream order, including within a captured graph, and never saved in ctx.
static Tensor qlora_workspace(int64_t tokens, int64_t rows, int64_t cols, ScalarType dt,
                              bool forward) {
    constexpr int64_t max_elems = (512LL << 20) / 2;
    if (dt != at::kBFloat16 || tokens < 256 || rows <= 0 || cols <= 0 ||
        rows > max_elems / cols || rows * cols <= (32LL << 20) / 2)
        return {};
    const char *wide = std::getenv("AURORA_HIP_QLORA_WIDE");
    if (!wide || std::strcmp(wide, "1") != 0)
        return {};
    // Long down projections reuse the activation tile better with only
    // 2048 weight rows live at once. A 1024-row multiple keeps even the
    // final strip above the split-K threshold. Backward must retain the
    // full workspace to avoid rounding partial input gradients to BF16.
    if (forward && tokens >= 2048 && tokens % 64 == 0 && rows % 1024 == 0 &&
        rows > 2048 && rows <= 8192 && cols >= 24576 && cols <= 32768 && cols % 64 == 0)
        rows = 2048;
    return make({rows, cols}, dt);
}

struct QloraLinearFn : torch::autograd::Function<QloraLinearFn> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static Tensor forward(Context *ctx, Tensor x, Tensor packed, Tensor scales, Opt bias,
                          int64_t out_features, int64_t in_features, int64_t block_size,
                          int64_t fmt) {
        auto xc = x.contiguous();
        auto bc = (bias && bias->defined()) ? bias->to(xc.scalar_type()).contiguous() : Tensor();
        int64_t tokens = xc.numel() / in_features;
        auto out_shape = xc.sizes().vec();
        out_shape.back() = out_features;
        auto y = make(out_shape, xc.scalar_type());
        hipblasHandle_t blas = shared_blas_handle(stream());
        auto workspace = qlora_workspace(tokens, out_features, in_features, xc.scalar_type(), true);
        check(auroraQloraLinearForward(
            blas, xc.data_ptr(), packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
            bc.defined() ? bc.data_ptr() : nullptr, y.data_ptr(), blas_type(xc), tokens,
            out_features, in_features, int(block_size), int(fmt),
            workspace.defined() ? workspace.data_ptr() : nullptr,
            workspace.defined() ? workspace.nbytes() : 0, stream()));
        ctx->save_for_backward({packed, scales});
        ctx->saved_data["out_features"] = out_features;
        ctx->saved_data["in_features"] = in_features;
        ctx->saved_data["block_size"] = block_size;
        ctx->saved_data["fmt"] = fmt;
        ctx->saved_data["has_bias"] = bc.defined();
        ctx->saved_data["x_shape"] = xc.sizes().vec();
        ctx->saved_data["x_dtype"] = static_cast<int64_t>(xc.scalar_type());
        return y;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto packed = saved[0], scales = saved[1];
        int64_t out_features = ctx->saved_data["out_features"].toInt();
        int64_t in_features = ctx->saved_data["in_features"].toInt();
        int64_t block_size = ctx->saved_data["block_size"].toInt();
        int64_t fmt = ctx->saved_data["fmt"].toInt();
        bool has_bias = ctx->saved_data["has_bias"].toBool();
        auto x_shape = ctx->saved_data["x_shape"].toIntVector();
        auto dt = static_cast<ScalarType>(ctx->saved_data["x_dtype"].toInt());
        auto dy = grads[0].to(dt).contiguous();
        int64_t tokens = dy.numel() / out_features;
        Tensor dx;
        if (ctx->needs_input_grad(0)) {
            dx = make(x_shape, dt);
            hipblasHandle_t blas = shared_blas_handle(stream());
            auto workspace = qlora_workspace(tokens, out_features, in_features, dt, false);
            check(auroraQloraLinearBackwardInput(
                blas, dy.data_ptr(), packed.data_ptr<uint8_t>(), scales.data_ptr<float>(),
                dx.data_ptr(), blas_type(dy), tokens, out_features, in_features, int(block_size),
                int(fmt), workspace.defined() ? workspace.data_ptr() : nullptr,
                workspace.defined() ? workspace.nbytes() : 0, stream()));
        }
        Tensor db;
        if (has_bias && ctx->needs_input_grad(3))
            db = dy.reshape({tokens, out_features}).sum(0);
        return {dx, Tensor(), Tensor(), db, Tensor(), Tensor(), Tensor(), Tensor()};
    }
};

static Tensor qlora_linear(Tensor x, Tensor packed, Tensor scales, Opt bias, int64_t out_features,
                           int64_t in_features, int64_t block_size, int64_t fmt) {
    bool autocast = at::autocast::is_autocast_enabled(key);
    auto dt = autocast ? at::autocast::get_autocast_dtype(key) : x.scalar_type();
    return QloraLinearFn::apply(x.to(dt), packed.contiguous(), scales.contiguous(), bias,
                                out_features, in_features, block_size, fmt);
}
#endif

#ifdef AURORA_HAS_MOE
// K and N always refer to the forward weight [E,N,K], including in both adjoints.
static void moe_gemm(const Tensor &a, const Tensor &b, Tensor &out, const Tensor &offsets,
                     int k, int n, int mode, float beta = 0.f) {
    check(auroraMoeGroupedGemm(a.data_ptr(), b.data_ptr(), out.data_ptr(),
                               offsets.data_ptr<int32_t>(), blas_type(a), offsets.numel() - 1,
                               k, n, mode, 1.f, beta, stream()));
}

struct MoeSwiGLU : torch::autograd::Function<MoeSwiGLU> {
    static Tensor forward(Context *ctx, Tensor x, Tensor logits, Tensor wg, Tensor wu, Tensor wd,
                          int64_t k, bool renorm) {
        const int h = x.size(-1), f = wg.size(1), e = logits.size(-1);
        const int64_t t = x.numel() / h, slots = t * k;
        auto dt = x.scalar_type();
        auto ids = make({t, k}, at::kInt), weights = make({t, k}, at::kFloat);
        auto counts = make({e}, at::kInt), offsets = make({e + 1}, at::kInt);
        auto map = make({slots}, at::kInt), inv = make({slots}, at::kInt);
        auto xp = make({slots, h}, dt), yp = make({slots, h}, dt);
        auto gate = make({slots, f}, dt), up = make({slots, f}, dt), act = make({slots, f}, dt);
        auto out = make(x.sizes(), dt);
        if (t) {
            check(auroraMoeTopkSoftmaxForward(logits.data_ptr(), ids.data_ptr<int32_t>(),
                                              weights.data_ptr<float>(), blas_type(logits), t,
                                              e, k, renorm, stream()));
            check(auroraMoeCountAndSort(ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
                                        offsets.data_ptr<int32_t>(), map.data_ptr<int32_t>(),
                                        inv.data_ptr<int32_t>(), t, k, e, stream()));
            check(auroraMoePermute(x.data_ptr(), map.data_ptr<int32_t>(), xp.data_ptr(),
                                   blas_type(x), t, k, h, stream()));
            moe_gemm(xp, wg, gate, offsets, h, f, AURORA_MOE_FWD);
            moe_gemm(xp, wu, up, offsets, h, f, AURORA_MOE_FWD);
            check(auroraSwigluForward(gate.data_ptr(), up.data_ptr(), act.data_ptr(), blas_type(x),
                                      act.numel(), stream()));
            moe_gemm(act, wd, yp, offsets, f, h, AURORA_MOE_FWD);
            check(auroraMoeUnpermuteWeighted(yp.data_ptr(), inv.data_ptr<int32_t>(),
                                             weights.data_ptr<float>(), out.data_ptr(),
                                             blas_type(x), t, k, h, stream()));
        }
        // The inverse map suffices for both reductions. Neither x nor the sort scratch
        // needs to survive forward. Frozen experts don't need their inputs for dW.
        ctx->save_for_backward({logits, wg, wu, wd, ids, weights, offsets, inv,
                                wg.requires_grad() || wu.requires_grad() ? xp : Tensor(),
                                gate, up, wd.requires_grad() ? act : Tensor(), yp});
        ctx->saved_data["renorm"] = renorm;
        return out;
    }

    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto logits = saved[0], wg = saved[1], wu = saved[2], wd = saved[3];
        auto ids = saved[4], weights = saved[5], offsets = saved[6], inv = saved[7];
        auto xp = saved[8], gate = saved[9], up = saved[10], act = saved[11], yp = saved[12];
        const int h = wg.size(2), f = wg.size(1), e = wg.size(0), k = ids.size(1);
        const int64_t t = ids.size(0);
        auto dy = grads[0].contiguous();
        Tensors result(7);
        if (!t) {
            Tensors inputs{dy, logits, wg, wu, wd};
            for (size_t i = 0; i < inputs.size(); ++i)
                if (ctx->needs_input_grad(i))
                    result[i] = at::zeros_like(inputs[i]);
            return result;
        }
        auto dyp = at::empty_like(yp), dw = at::empty_like(weights);
        check(auroraMoeUnpermuteBackward(dy.data_ptr(), yp.data_ptr(), inv.data_ptr<int32_t>(),
                                         weights.data_ptr<float>(), dyp.data_ptr(),
                                         dw.data_ptr<float>(), blas_type(dy), t, k, h, stream()));
        if (ctx->needs_input_grad(4)) {
            result[4] = at::empty_like(wd);
            moe_gemm(dyp, act, result[4], offsets, f, h, AURORA_MOE_BWD_W);
        }
        if (ctx->needs_input_grad(0) || ctx->needs_input_grad(2) || ctx->needs_input_grad(3)) {
            auto da = at::empty_like(gate), dg = at::empty_like(gate), du = at::empty_like(up);
            moe_gemm(dyp, wd, da, offsets, f, h, AURORA_MOE_BWD_X);
            check(auroraSwigluBackward(da.data_ptr(), gate.data_ptr(), up.data_ptr(), dg.data_ptr(),
                                       du.data_ptr(), blas_type(da), da.numel(), stream()));
            if (ctx->needs_input_grad(2)) {
                result[2] = at::empty_like(wg);
                moe_gemm(dg, xp, result[2], offsets, h, f, AURORA_MOE_BWD_W);
            }
            if (ctx->needs_input_grad(3)) {
                result[3] = at::empty_like(wu);
                moe_gemm(du, xp, result[3], offsets, h, f, AURORA_MOE_BWD_W);
            }
            if (ctx->needs_input_grad(0)) {
                auto dxp = at::empty_like(yp);
                moe_gemm(dg, wg, dxp, offsets, h, f, AURORA_MOE_BWD_X);
                moe_gemm(du, wu, dxp, offsets, h, f, AURORA_MOE_BWD_X, 1.f);
                // dyp already includes routing weights. Permute's adjoint is a plain sum.
                auto ones = at::ones_like(weights);
                result[0] = make(dy.sizes(), dy.scalar_type());
                check(auroraMoeUnpermuteWeighted(dxp.data_ptr(), inv.data_ptr<int32_t>(),
                                                 ones.data_ptr<float>(), result[0].data_ptr(),
                                                 blas_type(dy), t, k, h, stream()));
            }
        }
        if (ctx->needs_input_grad(1)) {
            result[1] = at::empty_like(logits);
            check(auroraMoeTopkSoftmaxBackward(dw.data_ptr<float>(), logits.data_ptr(),
                                               ids.data_ptr<int32_t>(), weights.data_ptr<float>(),
                                               result[1].data_ptr(), blas_type(logits), t, e, k,
                                               ctx->saved_data["renorm"].toBool(), stream()));
        }
        return result;
    }
};

static Tensor moe_swiglu(Tensor x, Tensor logits, Tensor wg, Tensor wu, Tensor wd, int64_t k,
                         bool renorm) {
    TORCH_CHECK((x.dim() == 2 || x.dim() == 3) && logits.dim() == x.dim() &&
                    x.sizes().slice(0, x.dim() - 1).equals(logits.sizes().slice(0, x.dim() - 1)) &&
                    wg.dim() == 3,
                "moe_swiglu expects [T,H] or [B,S,H], matching router logits and 3D weights");
    auto h = x.size(-1), f = wg.size(1), e = logits.size(-1);
    TORCH_CHECK(e >= 2 && e <= 256 && k >= 1 && k <= 16 && k <= e,
                "moe_swiglu requires 2..256 experts and 1..min(16,E) routes");
    TORCH_CHECK(h > 0 && h <= INT32_MAX && f > 0 && f <= INT32_MAX &&
                    x.numel() / h <= INT32_MAX / k && wg.sizes().equals({e, f, h}) &&
                    wu.sizes().equals(wg.sizes()) && wd.sizes().equals({e, h, f}),
                "moe_swiglu expects [E,F,H], [E,F,H], [E,H,F] weights and int32 slot indices");
    bool autocast = at::autocast::is_autocast_enabled(key);
    auto dt = autocast ? at::autocast::get_autocast_dtype(key) : x.scalar_type();
    for (const auto &tensor : {x, logits, wg, wu, wd}) {
        blas_type(tensor);
        TORCH_CHECK(tensor.device() == x.device(), "moe_swiglu inputs must share a device");
    }
    TORCH_CHECK(autocast || (wg.scalar_type() == dt && wu.scalar_type() == dt &&
                             wd.scalar_type() == dt), "moe_swiglu weights must match hidden dtype");
    // Keep casts outside the custom Function to preserve master-parameter gradients.
    // The router has its own dtype and may deliberately run in FP32.
    return MoeSwiGLU::apply(x.to(dt).contiguous(), logits.contiguous(), wg.to(dt).contiguous(),
                            wu.to(dt).contiguous(), wd.to(dt).contiguous(), k, renorm)
        .to(x.scalar_type());
}

TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("moe_swiglu(Tensor hidden, Tensor router_logits, Tensor w_gate, Tensor w_up, "
          "Tensor w_down, int top_k, bool norm_topk_prob) -> Tensor");
}
TORCH_LIBRARY_IMPL(aurora, PrivateUse1, m) { m.impl("moe_swiglu", moe_swiglu); }
TORCH_LIBRARY_IMPL(aurora, AutogradPrivateUse1, m) { m.impl("moe_swiglu", moe_swiglu); }

static void adamw_8bit_step_op(Tensor param, Tensor grad, Tensor m_quant, Tensor m_scales,
                               Tensor v_quant, Tensor v_scales, double lr, double beta1,
                               double beta2, double eps, double weight_decay, double bc1,
                               double bc2, int64_t block_size) {
    TORCH_CHECK(param.is_contiguous() && grad.is_contiguous() && m_quant.is_contiguous() &&
                    m_scales.is_contiguous() && v_quant.is_contiguous() && v_scales.is_contiguous(),
                "adamw_8bit_step expects contiguous Aurora tensors");
    TORCH_CHECK((m_quant.scalar_type() == at::kChar || m_quant.scalar_type() == at::kByte) &&
                    v_quant.scalar_type() == at::kByte && m_scales.scalar_type() == at::kFloat &&
                    v_scales.scalar_type() == at::kFloat,
                "adamw_8bit_step expects int8/uint8 m_quant, uint8 v_quant, float32 scales");
    check(auroraAdamW8bitStep(param.data_ptr(), grad.data_ptr(),
                              static_cast<int8_t *>(m_quant.data_ptr()),
                              m_scales.data_ptr<float>(), v_quant.data_ptr<uint8_t>(),
                              v_scales.data_ptr<float>(), nullptr, blas_type(param),
                              blas_type(grad), param.numel(), int(block_size), float(lr),
                              float(beta1), float(beta2), float(eps), float(weight_decay),
                              float(bc1), float(bc2), 1.0f, stream()));
}
#endif

#ifdef AURORA_HAS_FLASH_ATTN
static void check_flash_window_inputs(const Tensor &q, const Tensor &k, const Tensor &v,
                                      int64_t radius, double scale) {
    for (const auto &x : {q, k, v})
        TORCH_CHECK(x.device().type() == key && x.device() == q.device() &&
                        x.dtype() == q.dtype() && (x.scalar_type() == at::kBFloat16 ||
                                                   x.scalar_type() == at::kHalf) &&
                        x.dim() == 4 && x.size(3) == 64 && x.numel() && x.numel() <= INT_MAX,
                    "Expected nonempty Aurora FP16 or BF16 [B,H,S,64] tensors");
    TORCH_CHECK(k.sizes().equals(v.sizes()) && q.size(0) == k.size(0) &&
                    q.size(2) == k.size(2) && q.size(1) % k.size(1) == 0,
                "Incompatible sliding window attention shapes");
    TORCH_CHECK(radius >= 0 && radius <= INT_MAX && float(scale) > 0 &&
                    std::isfinite(float(scale)),
                "Invalid window radius or scale");
}

static std::tuple<Tensor, Tensor> flash_attn_window_fwd_op(Tensor q, Tensor k, Tensor v,
                                                           int64_t radius, bool causal,
                                                           double scale) {
    check_flash_window_inputs(q, k, v, radius, scale);
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    auto out = make(q.sizes(), q.scalar_type());
    auto lse = make(q.sizes().slice(0, 3), at::kFloat);
    check(auroraFlashAttentionWindowForward(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr<float>(),
        blas_type(q), q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3), scale,
        causal, radius, stream()));
    return {out, lse};
}

static std::tuple<Tensor, Tensor, Tensor> flash_attn_window_bwd_op(
    Tensor grad_out, Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, int64_t radius,
    bool causal, double scale) {
    check_flash_window_inputs(q, k, v, radius, scale);
    TORCH_CHECK(grad_out.device() == q.device() && grad_out.dtype() == q.dtype() &&
                    grad_out.sizes().equals(q.sizes()) && out.device() == q.device() &&
                    out.dtype() == q.dtype() && out.sizes().equals(q.sizes()) &&
                    lse.device() == q.device() && lse.scalar_type() == at::kFloat &&
                    lse.sizes().equals(q.sizes().slice(0, 3)),
                "Incompatible sliding window attention backward tensors");
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    out = out.contiguous();
    lse = lse.contiguous();
    auto dy = grad_out.contiguous();
    auto dq = make(q.sizes(), q.scalar_type());
    auto dk = make(k.sizes(), k.scalar_type());
    auto dv = make(v.sizes(), v.scalar_type());
    check(auroraFlashAttentionWindowBackward(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), dy.data_ptr(),
        lse.data_ptr<float>(), dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), blas_type(q),
        q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3), scale, causal, radius,
        stream()));
    return {dq, dk, dv};
}

struct FlashWindow : torch::autograd::Function<FlashWindow> {
    static Tensor forward(Context *ctx, Tensor q, Tensor k, Tensor v, int64_t radius,
                          bool causal, double scale) {
        for (const auto &x : {q, k, v})
            TORCH_CHECK(x.device().type() == key && x.device() == q.device() &&
                        x.dtype() == q.dtype() && (x.scalar_type() == at::kBFloat16 ||
                                                   x.scalar_type() == at::kHalf) &&
                        x.dim() == 4 && x.size(3) == 64 && x.numel() && x.numel() <= INT_MAX,
                        "Expected nonempty Aurora FP16 or BF16 [B,H,S,64] tensors");
        TORCH_CHECK(k.sizes().equals(v.sizes()) && q.size(0) == k.size(0) &&
                    q.size(2) == k.size(2) && q.size(1) % k.size(1) == 0,
                    "Incompatible sliding window attention shapes");
        TORCH_CHECK(radius >= 0 && radius <= INT_MAX && float(scale) > 0 &&
                    std::isfinite(float(scale)), "Invalid window radius or scale");
        q = q.contiguous();
        k = k.contiguous();
        v = v.contiguous();
        auto out = at::empty_like(q);
        auto lse = make(q.sizes().slice(0, 3), at::kFloat);
        check(auroraFlashAttentionWindowForward(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr<float>(),
            blas_type(q), q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3),
            scale, causal, radius, stream()));
        ctx->save_for_backward({q, k, v, out, lse});
        ctx->saved_data["radius"] = radius;
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["causal"] = causal;
        return out;
    }

    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto q = saved[0], k = saved[1], v = saved[2], out = saved[3], lse = saved[4];
        auto dq = at::empty_like(q), dk = at::empty_like(k), dv = at::empty_like(v);
        auto dy = grads[0].contiguous();
        check(auroraFlashAttentionWindowBackward(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), dy.data_ptr(),
            lse.data_ptr<float>(), dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), blas_type(q),
            q.size(0), q.size(1), k.size(1), q.size(2), k.size(2), q.size(3),
            ctx->saved_data["scale"].toDouble(), ctx->saved_data["causal"].toBool(),
            ctx->saved_data["radius"].toInt(), stream()));
        return {dq, dk, dv, Tensor(), Tensor(), Tensor()};
    }
};

struct FlashVarlen : torch::autograd::Function<FlashVarlen> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static Tensor forward(Context *ctx, Tensor q, Tensor k, Tensor v, Tensor cu_q, Tensor cu_kv,
                          int64_t max_q, int64_t max_kv, double scale, bool causal,
                          int64_t window_left) {
        auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
        auto cqc = cu_q.to(at::kInt).contiguous(), ckvc = cu_kv.to(at::kInt).contiguous();
        int batch = int(cqc.numel()) - 1;
        int heads = int(qc.size(1)), kv_heads = int(kc.size(1)), dim = int(qc.size(2));
        auto out = make(qc.sizes(), qc.scalar_type());
        auto lse = make({qc.size(0), heads}, at::kFloat);
        check(auroraFlashAttentionVarlenForward(
            qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), out.data_ptr(), lse.data_ptr<float>(),
            cqc.data_ptr<int32_t>(), ckvc.data_ptr<int32_t>(), blas_type(qc), batch, heads,
            kv_heads, int(max_q), int(max_kv), dim, float(scale), int(causal), int(window_left),
            stream()));
        ctx->save_for_backward({qc, kc, vc, out, lse, cqc, ckvc});
        ctx->saved_data["max_q"] = max_q;
        ctx->saved_data["max_kv"] = max_kv;
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["causal"] = causal;
        ctx->saved_data["window_left"] = window_left;
        return out;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto q = saved[0], k = saved[1], v = saved[2], out = saved[3], lse = saved[4];
        auto cqc = saved[5], ckvc = saved[6];
        auto dy = grads[0].to(q.scalar_type()).contiguous();
        auto dq = make(q.sizes(), q.scalar_type());
        auto dk = make(k.sizes(), k.scalar_type());
        auto dv = make(v.sizes(), v.scalar_type());
        int batch = int(cqc.numel()) - 1;
        check(auroraFlashAttentionVarlenBackward(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), dy.data_ptr(),
            lse.data_ptr<float>(), cqc.data_ptr<int32_t>(), ckvc.data_ptr<int32_t>(),
            dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), blas_type(q), batch, int(q.size(1)),
            int(k.size(1)), int(ctx->saved_data["max_q"].toInt()),
            int(ctx->saved_data["max_kv"].toInt()), int(q.size(2)),
            float(ctx->saved_data["scale"].toDouble()), int(ctx->saved_data["causal"].toBool()),
            int(ctx->saved_data["window_left"].toInt()), stream()));
        return {dq, dk, dv, Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
    }
};

static Tensor flash_attn_varlen(Tensor q, Tensor k, Tensor v, Tensor cu_q, Tensor cu_kv,
                                int64_t max_q, int64_t max_kv, bool causal, int64_t window_left,
                                std::optional<double> scale) {
    return FlashVarlen::apply(q, k, v, cu_q, cu_kv, max_q, max_kv, scale.value_or(0.0), causal,
                              window_left);
}
#endif

struct FusedResidualRmsNorm : torch::autograd::Function<FusedResidualRmsNorm> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static Tensors forward(Context *ctx, Tensor residual, Tensor addend, Opt weight, double eps,
                           int64_t norm_dt_i) {
        auto rc = residual.contiguous();
        auto ac = addend.contiguous();
        auto wc = weight ? weight->contiguous() : Tensor();
        auto res_dt = rc.scalar_type();
        auto add_dt = ac.scalar_type();
        auto norm_dt = static_cast<ScalarType>(norm_dt_i);
        int64_t cols = rc.size(-1);
        int64_t rows = cols ? (rc.numel() / cols) : 0;
        auto sum_out = make(rc.sizes(), res_dt);
        auto norm_out = make(rc.sizes(), norm_dt);
        auto rstd = make({rows}, at::kFloat);
        bool all_same =
            (add_dt == res_dt) && (norm_dt == res_dt) && (!wc.defined() || wc.scalar_type() == res_dt);
        if (rows && cols) {
            if (all_same) {
                check(auroraResidualRmsNormForward(
                    rc.data_ptr(), ac.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr,
                    sum_out.data_ptr(), norm_out.data_ptr(), rstd.data_ptr<float>(), blas_type(rc),
                    rows, cols, float(eps), stream()));
            } else {
                auto res_hip = blas_type(rc);
                check(auroraResidualRmsNormForwardMixed(
                    rc.data_ptr(), ac.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr,
                    sum_out.data_ptr(), norm_out.data_ptr(), rstd.data_ptr<float>(), res_hip,
                    blas_type(ac), wc.defined() ? blas_type(wc) : res_hip, blas_type(norm_out),
                    rows, cols, float(eps), stream()));
            }
        }
        ctx->save_for_backward({sum_out, wc, rstd});
        ctx->saved_data["addend_dtype"] = static_cast<int64_t>(add_dt);
        return {norm_out, sum_out};
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto sum_in = saved[0], wc = saved[1], rstd = saved[2];
        auto res_dt = sum_in.scalar_type();
        auto add_dt = static_cast<ScalarType>(ctx->saved_data["addend_dtype"].toInt());
        int64_t cols = sum_in.size(-1);
        int64_t rows = cols ? (sum_in.numel() / cols) : 0;
        bool need_dres = ctx->needs_input_grad(0);
        bool need_dadd = ctx->needs_input_grad(1);
        bool need_dw = wc.defined() && ctx->needs_input_grad(2);
        auto dnorm = grads[0];
        auto dsum_next = grads[1];
        if (!dnorm.defined()) {
            Tensor dres, dadd;
            if (need_dres)
                dres = dsum_next.defined() ? dsum_next.to(res_dt) : at::zeros_like(sum_in);
            if (need_dadd)
                dadd = dsum_next.defined() ? dsum_next.to(add_dt)
                                           : at::zeros(sum_in.sizes(), sum_in.options().dtype(add_dt));
            Tensor dw = need_dw ? at::zeros_like(wc) : Tensor();
            return {dres, dadd, dw, Tensor(), Tensor()};
        }
        auto dnorm_c = dnorm.contiguous();
        blas_type(dnorm_c);
        auto dsum_next_c =
            dsum_next.defined()
                ? (dsum_next.scalar_type() == res_dt ? dsum_next.contiguous()
                                                     : dsum_next.to(res_dt).contiguous())
                : Tensor();
        auto dsum_out = make(sum_in.sizes(), res_dt);
        bool separate_add = need_dadd && add_dt != res_dt;
        auto dadd_out = separate_add ? make(sum_in.sizes(), add_dt) : Tensor();
        bool deterministic = need_dw && at::globalContext().deterministicAlgorithms();
        auto dw_f32 = need_dw && !deterministic ? make({cols}, at::kFloat) : Tensor();
        bool all_same = (add_dt == res_dt) && (dnorm_c.scalar_type() == res_dt) &&
                        (!wc.defined() || wc.scalar_type() == res_dt);
        if (rows && cols) {
            if (all_same) {
                check(auroraResidualRmsNormBackward(
                    dnorm_c.data_ptr(), dsum_next_c.defined() ? dsum_next_c.data_ptr() : nullptr,
                    sum_in.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr, rstd.data_ptr<float>(),
                    dsum_out.data_ptr(), dw_f32.defined() ? dw_f32.data_ptr<float>() : nullptr,
                    blas_type(sum_in), rows, cols, stream()));
            } else {
                auto res_hip = blas_type(sum_in);
                hipDataType add_hip = add_dt == at::kFloat      ? HIP_R_32F
                                      : add_dt == at::kHalf     ? HIP_R_16F
                                      : add_dt == at::kBFloat16 ? HIP_R_16BF
                                                                : res_hip;
                check(auroraResidualRmsNormBackwardMixed(
                    dnorm_c.data_ptr(), dsum_next_c.defined() ? dsum_next_c.data_ptr() : nullptr,
                    sum_in.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr, rstd.data_ptr<float>(),
                    dsum_out.data_ptr(), dadd_out.defined() ? dadd_out.data_ptr() : nullptr,
                    dw_f32.defined() ? dw_f32.data_ptr<float>() : nullptr, res_hip, add_hip,
                    wc.defined() ? blas_type(wc) : res_hip, blas_type(dnorm_c), rows, cols, stream()));
            }
            if (deterministic) {
                auto normalized = sum_in.view({rows, cols}).to(at::kFloat) * rstd.view({rows, 1});
                dw_f32 = (dnorm_c.view({rows, cols}).to(at::kFloat) * normalized).sum(0);
            }
        } else if (need_dw) {
            dw_f32 = at::zeros({cols}, sum_in.options().dtype(at::kFloat));
        }
        auto dw = dw_f32.defined() ? dw_f32.to(wc.scalar_type()) : Tensor();
        return {need_dres ? dsum_out : Tensor(),
                need_dadd ? (separate_add ? dadd_out : dsum_out) : Tensor(), dw, Tensor(), Tensor()};
    }
};

// Returns (norm_out, sum_out) where sum_out = residual + addend and
// norm_out = rms_norm(sum_out, weight, eps).
static std::tuple<Tensor, Tensor> fused_residual_rms_norm(Tensor residual, Tensor addend,
                                                          Opt weight, double eps) {
    TORCH_CHECK(residual.device().type() == key && addend.device() == residual.device() &&
                    residual.sizes().equals(addend.sizes()) && residual.dim() >= 1 && eps >= 0.0,
                "fused_residual_rms_norm expects matching >=1D Aurora tensors and non-negative eps");
    if (weight && !weight->defined())
        weight.reset();
    if (weight) {
        TORCH_CHECK(weight->device() == residual.device() && weight->dim() == 1 &&
                        weight->size(0) == residual.size(-1),
                    "fused_residual_rms_norm expects 1D weight matching last dimension");
        blas_type(*weight);
    }
    blas_type(residual);
    blas_type(addend);
    auto r_dt = residual.scalar_type();
    auto a_dt = addend.scalar_type();
    bool ac = at::autocast::is_autocast_enabled(key);
    ScalarType ac_dt = ac ? at::autocast::get_autocast_dtype(key) : r_dt;
    bool ac_low = ac && (ac_dt == at::kBFloat16 || ac_dt == at::kHalf);

    Tensor r = residual;
    Tensor a = addend;
    ScalarType norm_dt;
    if (r_dt == at::kFloat && (a_dt == at::kBFloat16 || a_dt == at::kHalf || ac_low)) {
        norm_dt = (a_dt == at::kBFloat16 || a_dt == at::kHalf) ? a_dt : ac_dt;
    } else if (r_dt == a_dt) {
        norm_dt = r_dt;
    } else {
        auto dt = at::promote_types(r_dt, a_dt);
        if (r_dt != dt)
            r = residual.to(dt);
        if (a_dt != dt)
            a = addend.to(dt);
        norm_dt = ac_low ? ac_dt : dt;
    }
    auto outs = FusedResidualRmsNorm::apply(r, a, weight, eps, static_cast<int64_t>(norm_dt));
    return {outs[0], outs[1]};
}

// The full-training example owns distinct dense tensors and a single step
// counter. Keep moments and master weights in FP32 across BF16 model updates.
static void master_adamw(at::TensorList params, at::TensorList grads, at::TensorList masters,
                         at::TensorList first, at::TensorList second, int64_t step,
                         double lr, double wd, double scale,
                         Opt step_device, Opt scale_device) {
    const auto n = params.size();
    TORCH_CHECK(n && grads.size() == n && masters.size() == n && first.size() == n &&
                    second.size() == n && step > 0 && lr >= 0 && wd >= 0,
                "Invalid master AdamW state");
    auto scalar = [&](const Opt &x) -> const float* {
        if (!x) return nullptr;
        TORCH_CHECK(x->device() == params[0].device() && x->scalar_type() == at::kFloat &&
                    x->numel() == 1, "Expected a single FP32 value on the parameter device");
        return x->data_ptr<float>();
    };
    const float *step_ptr = scalar(step_device), *scale_ptr = scalar(scale_device);
    // Validate the entire list before any batch writes parameters.
    std::vector<AuroraAdamWTensorDesc> items;
    items.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const auto &p = params[i];
        auto validate = [&](const Tensor &x, ScalarType dtype) {
            TORCH_CHECK(x.device().type() == key && x.device() == p.device() &&
                            x.scalar_type() == dtype && x.is_contiguous() && x.sizes() == p.sizes(),
                        "Expected matching contiguous Aurora AdamW tensors at index ", i);
        };
        validate(p, at::kBFloat16);
        validate(grads[i], at::kBFloat16);
        validate(masters[i], at::kFloat);
        validate(first[i], at::kFloat);
        validate(second[i], at::kFloat);
        items.push_back({p.data_ptr(), grads[i].data_ptr(), first[i].data_ptr<float>(),
                         second[i].data_ptr<float>(), masters[i].data_ptr<float>(), step_ptr,
                         p.numel()});
    }
    for (size_t i = 0; i < n; i += AURORA_ADAMW_BATCH_MAX) {
        int count = int(std::min<size_t>(n - i, AURORA_ADAMW_BATCH_MAX));
        check(auroraAdamWMultiTensorStepScaled(items.data() + i, count, HIP_R_16BF, HIP_R_16BF,
                                         float(lr), nullptr, .9f, .95f, 1.e-8f, float(wd),
                                         float(step), float(scale), scale_ptr, stream()));
    }
}

TORCH_LIBRARY(torch_aurora, m) {
    m.def("_master_adamw_(Tensor(a!)[] params, Tensor[] grads, Tensor(b!)[] masters, "
          "Tensor(c!)[] first, Tensor(d!)[] second, int step, float lr, float wd, float scale, "
          "Tensor? step_device=None, Tensor? scale_device=None) -> ()",
          master_adamw);
    m.def("fused_rope(Tensor x, Tensor cos, Tensor sin, bool interleaved=False, bool bshd=False) -> Tensor",
          fused_rope);
    m.def("_can_swiglu_down(int m, int n, int k) -> bool", [](int64_t m, int64_t n, int64_t k) {
        if (std::min({m, n, k}) <= 0 || std::max({m, n, k}) > INT_MAX)
            return false;
        bool eligible;
        check(auroraCanSwigluDxBF16(m, n, k, &eligible));
        return eligible;
    });
    m.def("_swiglu_down_backward(Tensor dy, Tensor weight, Tensor gate, Tensor up, bool eager=False) "
          "-> (Tensor, Tensor, bool)", swiglu_down_backward);
    m.def("fused_swiglu(Tensor gate, Tensor up) -> Tensor",
          [](Tensor gate, Tensor up) { return SwiGLU::apply(gate, up); });
    m.def("fused_residual_rms_norm(Tensor residual, Tensor addend, Tensor? weight=None, "
          "float eps=1e-6) -> (Tensor, Tensor)", fused_residual_rms_norm);
    m.def("chunked_cross_entropy(Tensor hidden, Tensor weight, Tensor targets, int ignore_index=-100, "
          "float label_smoothing=0., int chunk_size=1024) -> Tensor", chunked_cross_entropy);
#ifdef AURORA_HAS_QLORA
    m.def("qlora_quantize(Tensor weight, int block_size=64, int format=0) -> (Tensor, Tensor)",
          qlora_quantize);
    m.def("qlora_linear(Tensor x, Tensor w_packed, Tensor w_scales, Tensor? bias=None, "
          "int out_features=0, int in_features=0, int block_size=64, int format=0) -> Tensor",
          qlora_linear);
#endif
#ifdef AURORA_HAS_MOE
    m.def("adamw_8bit_step(Tensor(a!) param, Tensor grad, Tensor(b!) m_quant, Tensor(c!) m_scales, "
          "Tensor(d!) v_quant, Tensor(e!) v_scales, float lr, float beta1, float beta2, float eps, "
          "float weight_decay, float bc1, float bc2, int block_size=256) -> ()",
          adamw_8bit_step_op);
#endif
#ifdef AURORA_HAS_FLASH_ATTN
    m.def("flash_attn_window(Tensor q, Tensor k, Tensor v, int radius, bool causal=False, "
          "float scale=0.125) -> Tensor",
          [](Tensor q, Tensor k, Tensor v, int64_t radius, bool causal, double scale) {
              return FlashWindow::apply(q, k, v, radius, causal, scale);
          });
    m.def("flash_attn_varlen(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, "
          "Tensor cu_seqlens_kv, int max_seqlen_q, int max_seqlen_kv, bool causal=False, "
          "int window_left=-1, float? scale=None) -> Tensor",
          flash_attn_varlen);
#endif
}

// Stateless PrivateUse1 primitives under the public `aurora` namespace.
// Fake/Meta and AOTAutograd-safe autograd formulas are attached in Python
// (`torch_aurora._compiler_ops`) so Dynamo/AOTAutograd trace without graph breaks
// while executing the exact same native kernels.
TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("fused_swiglu(Tensor gate, Tensor up) -> Tensor");
    m.def("_fused_swiglu_backward(Tensor grad_out, Tensor gate, Tensor up) -> (Tensor, Tensor)");
    m.def("fused_rope(Tensor x, Tensor cos, Tensor sin, bool interleaved=False, bool bshd=False) "
          "-> Tensor");
    m.def("_fused_rope_backward(Tensor grad_out, Tensor cos, Tensor sin, bool interleaved=False, "
          "bool bshd=False) -> Tensor");
#ifdef AURORA_HAS_FLASH_ATTN
    m.def("_flash_attn_window_forward(Tensor q, Tensor k, Tensor v, int radius, "
          "bool causal=False, float scale=0.125) -> (Tensor, Tensor)");
    m.def("_flash_attn_window_backward(Tensor grad_out, Tensor q, Tensor k, Tensor v, "
          "Tensor out, Tensor lse, int radius, bool causal=False, float scale=0.125) "
          "-> (Tensor, Tensor, Tensor)");
    m.def("flash_attn_window(Tensor q, Tensor k, Tensor v, int radius, bool causal=False, "
          "float scale=0.125) -> Tensor");
#endif
}
TORCH_LIBRARY_IMPL(aurora, PrivateUse1, m) {
    m.impl("fused_swiglu", swiglu_fwd_op);
    m.impl("_fused_swiglu_backward", swiglu_bwd_op);
    m.impl("fused_rope", rope_fwd_op);
    m.impl("_fused_rope_backward", rope_bwd_op);
#ifdef AURORA_HAS_FLASH_ATTN
    m.impl("_flash_attn_window_forward", flash_attn_window_fwd_op);
    m.impl("_flash_attn_window_backward", flash_attn_window_bwd_op);
#endif
}

struct FusedRmsNorm : torch::autograd::Function<FusedRmsNorm> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static std::tuple<Tensor, Tensor> run(const Tensor &xc, const Tensor &wc, double eps) {
        int64_t cols = xc.size(-1);
        int64_t rows = xc.numel() / cols;
        auto out = make(xc.sizes(), xc.scalar_type());
        auto rstd = make({rows}, at::kFloat);
        check(auroraRmsNormForward(xc.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr,
                                   out.data_ptr(), rstd.data_ptr<float>(), blas_type(xc), rows,
                                   cols, float(eps), stream()));
        return {out, rstd};
    }
    static std::tuple<Tensor, Tensor> grad(const Tensor &g, const Tensor &xc, const Tensor &wc,
                                            const Tensor &rstd, bool need_dw) {
        int64_t cols = xc.size(-1);
        int64_t rows = xc.numel() / cols;
        auto dy = g.contiguous();
        auto dx = make(xc.sizes(), xc.scalar_type());
        bool deterministic = need_dw && at::globalContext().deterministicAlgorithms();
        auto dw_f32 = need_dw && !deterministic ? make({cols}, at::kFloat) : Tensor();
        check(auroraRmsNormBackward(dy.data_ptr(), xc.data_ptr(),
                                    wc.defined() ? wc.data_ptr() : nullptr, rstd.data_ptr<float>(),
                                    dx.data_ptr(),
                                    dw_f32.defined() ? dw_f32.data_ptr<float>() : nullptr,
                                    blas_type(xc), rows, cols, stream()));
        // The fused weight gradient uses unordered cross-block atomic adds.
        // Keep the fused dX and use a fixed reduction order only when requested.
        if (deterministic) {
            auto normalized = xc.view({rows, cols}).to(at::kFloat) * rstd.view({rows, 1});
            dw_f32 = (dy.view({rows, cols}).to(at::kFloat) * normalized).sum(0);
        }
        auto dw = dw_f32.defined() ? dw_f32.to(wc.scalar_type()) : Tensor();
        return {dx, dw};
    }
    static Tensor forward(Context *ctx, Tensor x, Opt weight, double eps) {
        auto xc = x.contiguous();
        auto wc = weight ? weight->contiguous() : Tensor();
        auto [out, rstd] = run(xc, wc, eps);
        ctx->save_for_backward({xc, wc, rstd});
        if (!wc.defined())
            ctx->saved_data["eps"] = eps;
        return out;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto xc = saved[0], wc = saved[1], rstd = saved[2];
        // The unweighted FP32 normalization used by eager training also
        // supports create_graph. Recompute rstd with its history in this case.
        if (!wc.defined() && at::GradMode::is_enabled() && xc.scalar_type() == at::kFloat) {
            auto inv = (xc.square().mean({-1}, true) + ctx->saved_data["eps"].toDouble()).rsqrt();
            auto cross = (xc * grads[0]).mean({-1}, true);
            return {(grads[0] - xc * cross * inv.square()) * inv, Tensor(), Tensor()};
        }
        auto [dx, dw] = grad(grads[0], xc, wc, rstd, wc.defined() && ctx->needs_input_grad(1));
        return {dx, dw, Tensor()};
    }
};

struct FusedCrossEntropy : torch::autograd::Function<FusedCrossEntropy> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static std::tuple<Tensor, Tensor> run(const Tensor &xc, const Tensor &tc, int64_t reduction,
                                           int64_t ignore_index, double label_smoothing, bool fp32) {
        int64_t rows = xc.size(0), vocab = xc.size(1);
        auto losses = make({rows}, at::kFloat);
        check(auroraCrossEntropyForwardBackward(
            xc.data_ptr(), tc.data_ptr<int64_t>(), losses.data_ptr<float>(), nullptr,
            blas_type(xc), rows, vocab, ignore_index, float(label_smoothing), 1.0f, 0, stream()));
        auto loss_type = fp32 ? at::kFloat : xc.scalar_type();
        Tensor valid;
        Tensor out;
        if (reduction == 0) {
            out = losses.to(loss_type);
        } else if (reduction == 2) {
            out = losses.sum().to(loss_type);
        } else {
            valid = tc.ne(ignore_index).sum().to(at::kFloat);
            out = (losses.sum() / valid).to(loss_type);
        }
        return {out, valid};
    }
    static Tensor grad(const Tensor &dy, const Tensor &xc, const Tensor &tc, const Tensor &valid,
                       int64_t reduction, int64_t ignore_index, double label_smoothing) {
        int64_t rows = xc.size(0), vocab = xc.size(1);
        auto dlogits = make(xc.sizes(), xc.scalar_type());
        auto dummy_losses = make({rows}, at::kFloat);
        auto g = dy.to(at::kFloat);
        Tensor scale;
        if (reduction == 1)
            scale = at::where(valid.gt(0), g / valid, at::zeros_like(valid)).contiguous();
        else if (reduction == 2)
            scale = g.contiguous();
        check(auroraCrossEntropyForwardBackwardDevScale(
            xc.data_ptr(), tc.data_ptr<int64_t>(), dummy_losses.data_ptr<float>(),
            dlogits.data_ptr(), blas_type(xc), rows, vocab, ignore_index, float(label_smoothing),
            1.0f, scale.defined() ? scale.data_ptr<float>() : nullptr, 1, stream()));
        if (reduction == 0)
            dlogits.mul_(g.unsqueeze(1));
        return dlogits;
    }
    static Tensor forward(Context *ctx, Tensor logits, Tensor target, int64_t reduction,
                          int64_t ignore_index, double label_smoothing) {
        auto xc = logits.contiguous();
        auto tc = target.contiguous();
        auto [out, valid] = run(xc, tc, reduction, ignore_index, label_smoothing,
                                at::autocast::is_autocast_enabled(key));
        ctx->save_for_backward({xc, tc, valid});
        ctx->saved_data["reduction"] = reduction;
        ctx->saved_data["ignore_index"] = ignore_index;
        ctx->saved_data["label_smoothing"] = label_smoothing;
        return out;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto xc = saved[0], tc = saved[1], valid = saved[2];
        int64_t reduction = ctx->saved_data["reduction"].toInt();
        int64_t ignore_index = ctx->saved_data["ignore_index"].toInt();
        double label_smoothing = ctx->saved_data["label_smoothing"].toDouble();
        auto dlogits = grad(grads[0], xc, tc, valid, reduction, ignore_index, label_smoothing);
        return {dlogits, Tensor(), Tensor(), Tensor(), Tensor()};
    }
};

static void cross_entropy(const Handle &, Stack *stack) {
    auto &s = *stack;
    auto logits = s[0].toTensor();
    auto target = s[1].toTensor();
    auto weight = s[2].isNone() ? Tensor() : s[2].toTensor();
    int64_t reduction = s[3].toInt();
    int64_t ignore_index = s[4].toInt();
    double label_smoothing = s[5].toDouble();
    auto dt = logits.scalar_type();
    TORCH_CHECK(target.device() == logits.device() && logits.device().type() == key,
                "Expected Aurora logits and targets");
    if (!weight.defined() && logits.dim() == 2 && target.dim() == 1 &&
        target.scalar_type() == at::kLong && logits.size(0) == target.size(0) &&
        logits.size(0) > 0 && logits.size(1) > 0 &&
        (dt == at::kFloat || dt == at::kHalf || dt == at::kBFloat16) && reduction >= 0 &&
        reduction <= 2) {
        s = {FusedCrossEntropy::apply(logits, target, reduction, ignore_index, label_smoothing)};
        return;
    }
    TORCH_CHECK(label_smoothing == 0.0, "Weighted cross_entropy with label_smoothing unsupported");
    if (at::autocast::is_autocast_enabled(key)) {
        logits = logits.to(at::kFloat);
        if (weight.defined())
            weight = weight.to(at::kFloat);
    }
    s = {at::nll_loss_nd(at::log_softmax(logits, 1), target, weight, reduction, ignore_index)};
}
static void fused_adamw(const Handle &, Stack *stack) {
    auto &s = *stack;
    auto params = s[0].toTensorVector();
    auto grads = s[1].toTensorVector();
    auto exp_avgs = s[2].toTensorVector();
    auto exp_avg_sqs = s[3].toTensorVector();
    auto state_steps = s[5].toTensorVector();
    bool lr_is_tensor = s[6].isTensor();
    Tensor lr_tensor = lr_is_tensor ? s[6].toTensor() : Tensor();
    bool lr_on_device = lr_is_tensor && lr_tensor.device().type() == key &&
                        lr_tensor.scalar_type() == at::kFloat && lr_tensor.numel() == 1;
    bool have_host_lr = !lr_on_device;
    float lr = have_host_lr ? (lr_is_tensor ? lr_tensor.item<float>() : float(s[6].toDouble()))
                            : 0.0f;
    const float *lr_dev_ptr = lr_on_device ? lr_tensor.data_ptr<float>() : nullptr;
    auto get_host_lr = [&]() -> float {
        if (!have_host_lr) {
            lr = lr_tensor.item<float>();
            have_host_lr = true;
        }
        return lr;
    };
    double beta1 = s[7].toDouble();
    double beta2 = s[8].toDouble();
    double weight_decay = s[9].toDouble();
    double eps = s[10].toDouble();
    bool amsgrad = s[11].toBool();
    bool maximize = s[12].toBool();
    auto grad_scale = s[13].isNone() ? Tensor() : s[13].toTensor();
    auto found_inf = s[14].isNone() ? Tensor() : s[14].toTensor();
    TORCH_CHECK(!amsgrad, "Aurora _fused_adamw_ does not support amsgrad=True");
    if (params.empty()) {
        s.clear();
        return;
    }
    TORCH_CHECK(grads.size() == params.size() && exp_avgs.size() == params.size() &&
                    exp_avg_sqs.size() == params.size() && state_steps.size() == params.size(),
                "Invalid AdamW state");
    float gscale = maximize ? -1.0f : 1.0f;
    // GradScaler passes device scalars. Keep overflow, unscale and bias correction
    // on the same stream as the gradient checks, including skipped steps.
    if (found_inf.defined() || grad_scale.defined()) {
        if (!found_inf.defined())
            found_inf = make({}, at::kFloat).zero_();
        if (!grad_scale.defined())
            grad_scale = make({}, at::kFloat).fill_(1);
        TORCH_CHECK(type(grad_scale) == F32 && type(found_inf) == F32 && grad_scale.numel() == 1 &&
                        found_inf.numel() == 1,
                    "Invalid AMP state");
        float host_lr = get_host_lr();
        for (size_t i = 0; i < params.size(); ++i) {
            auto p = params[i].contiguous(), g = grads[i].contiguous();
            auto m = exp_avgs[i].contiguous(), v = exp_avg_sqs[i].contiguous();
            auto step = state_steps[i];
            TORCH_CHECK(type(step) == F32 && step.numel() == 1 && type(p) <= BF16 &&
                            type(g) <= BF16 && type(m) <= BF16 && type(m) == type(v) &&
                            p.sizes() == g.sizes() && p.sizes() == m.sizes() &&
                            p.sizes() == v.sizes(),
                        "Invalid scaled AdamW operands");
            Adam args{p.numel(),  type(p),      type(g),      type(m),
                      host_lr,    float(beta1), float(beta2), float(weight_decay),
                      float(eps), gscale};
            scaled_adam(stream(), args, p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(),
                        step.data_ptr(), grad_scale.data_ptr(), found_inf.data_ptr());
            check(hipGetLastError());
            copy_to(p, params[i]);
            copy_to(g, grads[i]);
            copy_to(m, exp_avgs[i]);
            copy_to(v, exp_avg_sqs[i]);
        }
        s.clear();
        return;
    }
    // Batch contiguous fast-path parameters by (param_dtype, grad_dtype) into
    // multi-tensor device-step launches: zero D2H syncs and ~32x fewer launches.
    static constexpr hipDataType kDtypes[3] = {HIP_R_32F, HIP_R_16F, HIP_R_16BF};
    auto fp_bucket = [](ScalarType st) -> int {
        return st == at::kFloat ? 0 : st == at::kHalf ? 1 : st == at::kBFloat16 ? 2 : -1;
    };
    AuroraAdamWTensorDesc buckets[9][AURORA_ADAMW_BATCH_MAX];
    int counts[9] = {};
    // Default torch.optim.AdamW keeps its step counters on the host. Batch
    // equal steps without moving state or assuming every parameter had a grad.
    float host_steps[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    auto flush = [&](int b) {
        if (!counts[b])
            return;
        check(auroraAdamWMultiTensorStep(buckets[b], counts[b], kDtypes[b / 3], kDtypes[b % 3], lr,
                                         lr_dev_ptr, float(beta1), float(beta2), float(eps),
                                         float(weight_decay), host_steps[b], gscale, stream()));
        counts[b] = 0;
    };
    for (size_t i = 0; i < params.size(); ++i) {
        auto &p = params[i];
        auto &g = grads[i];
        auto &m = exp_avgs[i];
        auto &v = exp_avg_sqs[i];
        auto &step_t = state_steps[i];
        if (!p.numel())
            continue;
        int pi = fp_bucket(p.scalar_type());
        int gi = fp_bucket(g.scalar_type());
        bool dense = pi >= 0 && gi >= 0 && p.device().type() == key && g.device().type() == key &&
                    m.device().type() == key && v.device().type() == key && p.is_contiguous() &&
                    g.is_contiguous() && m.is_contiguous() && v.is_contiguous() &&
                    p.sizes() == g.sizes() && p.sizes() == m.sizes() && p.sizes() == v.sizes() &&
                    (step_t.device().type() == key || step_t.is_cpu()) &&
                    step_t.scalar_type() == at::kFloat &&
                    step_t.numel() == 1;
        if (dense && step_t.is_cpu() && !lr_is_tensor && pi == BF16 && gi == BF16 &&
            m.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16) {
            const double step = step_t.item<float>();
            const double rate = s[6].toDouble();
            EagerAdamBF16 args{p.numel(), float(1 - rate * weight_decay), gscale,
                               float(1 - beta1), float(beta2), float(1 - beta2),
                               float(std::sqrt(1 - std::pow(beta2, step))), float(eps),
                               float(-rate / (1 - std::pow(beta1, step)))};
            eager_adam_bf16(stream(), args, p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr());
            check(hipGetLastError());
        } else if (dense && m.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat) {
            int b = pi * 3 + gi;
            const float *device_step = nullptr;
            if (step_t.is_cpu()) {
                float step = step_t.item<float>();
                if (step != host_steps[b]) {
                    flush(b);
                    host_steps[b] = step;
                }
            } else {
                device_step = step_t.data_ptr<float>();
            }
            buckets[b][counts[b]++] = {p.data_ptr(), g.data_ptr(), m.data_ptr<float>(),
                                       v.data_ptr<float>(), nullptr, device_step,
                                       p.numel()};
            if (counts[b] == AURORA_ADAMW_BATCH_MAX)
                flush(b);
        } else {
            float host_lr = get_host_lr();
            float step = step_t.item<float>();
            double bc1 = 1.0 - std::pow(beta1, double(step));
            double bc2 = 1.0 - std::pow(beta2, double(step));
            auto gf = g.to(at::kFloat);
            if (gscale != 1.0f)
                gf = gf * gscale;
            if (weight_decay != 0.0)
                p.mul_(1.0 - double(host_lr) * weight_decay);
            m.lerp_(gf.to(m.scalar_type()), 1.0 - beta1);
            v.mul_(beta2).addcmul_(gf.to(v.scalar_type()), gf.to(v.scalar_type()), 1.0 - beta2);
            auto denom = (v.to(at::kFloat).sqrt() / std::sqrt(bc2)).add_(eps);
            p.addcdiv_(m.to(p.scalar_type()), denom.to(p.scalar_type()), -double(host_lr) / bc1);
        }
    }
    for (int b = 0; b < 9; ++b)
        flush(b);
    s.clear();
}
#endif
static void return_result(const Handle &h, Stack &s, const Tensor &result) {
    if (!h.schema().is_mutable()) {
        s = {result};
        return;
    }
    auto dst = s.back().toTensor();
    TORCH_CHECK(dst.device() == result.device() && dst.dtype() == result.dtype(),
                "Invalid output device or dtype");
    if (!dst.sizes().equals(result.sizes()))
        dst.resize_(result.sizes());
    at::assert_no_internal_overlap(dst);
    s = {copy_to(result, dst)};
}
static void interpolate_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    const auto &name = h.operator_name().name;
    bool back = name.ends_with("_backward");
    bool cubic = name.find("bicubic") != std::string::npos;
    bool smooth = name.find("nearest") == std::string::npos;
    size_t rank = name.find("3d") != std::string::npos ? 3 : 2;
    auto x = s[0].toTensor().contiguous();
    auto size = s[1].toIntVector();
    auto input = back ? s[2].toIntVector() : x.sizes().vec();
    auto positive = [](int64_t n) { return n > 0; };
    TORCH_CHECK(input.size() == rank + 2 && size.size() == rank &&
                    std::all_of(input.begin() + 1, input.end(), positive) &&
                    std::all_of(size.begin(), size.end(), positive) && type(x) <= BF16,
                "Expected floating NCHW or NCDHW input and positive spatial sizes");
    Shape output{input[0], input[1]};
    output.insert(output.end(), size.begin(), size.end());
    TORCH_CHECK(!back || x.sizes().equals(output), "Invalid interpolation gradient shape");
    bool align = smooth && s[2 + back].toBool();
    auto scale = [&](size_t axis) -> float {
        auto factor = s[2 + back + smooth + axis].toOptional<double>();
        auto in = input[2 + axis], out = size[axis];
        if (align)
            return out == 1 ? 0.f : float(in - 1) / (out - 1);
        // CPU nearest backward retains ATen's legacy identity/double
        // shortcuts even when the explicit factor rounded to that size.
        // Cubic backward only copies when every spatial size is unchanged.
        if (!smooth && back && (in == out || out == 2 * in))
            return in == out ? 1.f : .5f;
        if ((smooth && !cubic && in == out) || (cubic && back && input == output))
            return 1.f;
        return factor && *factor > 0 ? 1. / *factor : float(in) / out;
    };
    auto out = make(back ? input : output, x.scalar_type());
    Resize p{out.numel(), input[rank], input[rank + 1], size[rank - 2], size[rank - 1],
             rank == 3 ? input[2] : 1, rank == 3 ? size[0] : 1,
             scale(rank - 2), scale(rank - 1), rank == 3 ? scale(0) : 1.f,
             smooth && !align ? .5f : 0.f, type(x), smooth};
    interpolate(stream(), p, out.data_ptr(), x.data_ptr(), back, cubic);
    check(hipGetLastError());
    return_result(h, s, out);
}
static void isin_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto x = s[0].toTensor(), tests = s[1].toTensor();
    TORCH_CHECK(x.device().type() == key && tests.device() == x.device(), "Expected Aurora tensors");
    auto dt = at::result_type(x, tests);
    x = x.to(dt).contiguous();
    tests = tests.to(dt).contiguous();
    auto out = make(x.sizes(), at::kBool);
    Args t{};
    t.a = type(x);
    t.n = x.numel();
    t.width = tests.numel();
    t.op = s[3].toBool();
    membership(stream(), t, out.data_ptr(), x.data_ptr(), t.width ? tests.data_ptr() : out.data_ptr());
    check(hipGetLastError());
    return_result(h, s, out);
}
static void mse_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    bool back = h.operator_name().name == "aten::mse_loss_backward";
    auto diff = s[back].toTensor() - s[1 + back].toTensor();
    auto reduction = s[2 + back].toInt();
    TORCH_CHECK(reduction >= 0 && reduction <= 2, "Invalid MSE reduction");
    if (back) {
        double factor = reduction == 1 && diff.numel() ? 2. / diff.numel() : 2.;
        return_result(h, s, diff * s[0].toTensor() * factor);
    } else {
        auto loss = diff * diff;
        return_result(h, s, reduction == 1 ? loss.mean() : reduction == 2 ? loss.sum() : loss);
    }
}
static void convolution_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    bool back = h.operator_name().name == "aten::convolution_backward";
    auto x = s[back].toTensor().contiguous(), w = s[1 + back].toTensor().contiguous();
    auto stride = s[3 + back].toIntVector(), pad = s[4 + back].toIntVector();
    auto dilation = s[5 + back].toIntVector();
    int64_t groups = s[8 + back].toInt();
    int rank = x.dim() - 2;
    TORCH_CHECK(rank >= 1 && rank <= 3 && x.dim() == w.dim() && !s[6 + back].toBool(),
                "Expected a non-transposed 1D, 2D or 3D convolution");
    TORCH_CHECK(groups > 0 && x.size(1) > 0 && w.size(0) > 0 && x.size(1) % groups == 0 &&
                    x.size(1) / groups == w.size(1) && w.size(0) % groups == 0 &&
                    x.device() == w.device() && x.dtype() == w.dtype() && type(x) <= BF16,
                "Invalid convolution channels, groups or dtype");
    auto expand = [rank](Shape &v, int64_t def) {
        TORCH_CHECK(v.size() == 1 || v.size() == size_t(rank), "Invalid convolution parameter rank");
        v.resize(rank, v.front());
        v.insert(v.begin(), 3 - rank, def);
    };
    expand(stride, 1);
    expand(pad, 0);
    expand(dilation, 1);
    Conv p{x.size(0), x.size(1),
           rank >= 2 ? x.size(-2) : 1, x.size(-1),
           rank >= 2 ? w.size(-2) : 1, w.size(-1),
           0, 0, stride[1], stride[2], pad[1], pad[2], dilation[1], dilation[2],
           rank == 3 ? x.size(-3) : 1, rank == 3 ? w.size(-3) : 1,
           0, stride[0], pad[0], dilation[0]};
    auto output_size = [](I in, I kernel, I stride, I padding, I dilation) {
        TORCH_CHECK(in > 0 && kernel > 0 && stride > 0 && padding >= 0 && dilation > 0,
                    "Invalid convolution geometry");
        auto extent = in + 2 * padding - dilation * (kernel - 1) - 1;
        TORCH_CHECK(extent >= 0, "Kernel exceeds padded input");
        return extent / stride + 1;
    };
    p.od = output_size(p.d, p.kd, p.sd, p.pd, p.dd);
    p.oh = output_size(p.h, p.kh, p.sh, p.ph, p.dh);
    p.ow = output_size(p.w, p.kw, p.sw, p.pw, p.dw);
    int64_t channels = w.size(0), rows = channels / groups;
    int64_t k = w.numel() / channels, spatial = p.od * p.oh * p.ow;
    int64_t cols = p.batch * spatial;
    auto dt = x.scalar_type();
    Shape shape{p.batch, channels};
    if (rank == 3)
        shape.push_back(p.od);
    if (rank >= 2)
        shape.push_back(p.oh);
    shape.push_back(p.ow);
    auto weight = w.view({groups, rows, k});
    auto unfold = [&] {
        auto col = make({groups, k, cols}, dt);
        Args t{};
        t.a = type(x);
        t.n = col.numel();
        columns(stream(), t, p, col.data_ptr(), x.data_ptr());
        check(hipGetLastError());
        return col;
    };
    if (!back) {
        auto y = make({groups, rows, cols}, dt);
        gemm_into(weight, unfold(), y);
        if (!s[2].isNone() && s[2].toTensor().defined()) {
            auto bias = s[2].toTensor();
            TORCH_CHECK(bias.dim() == 1 && bias.numel() == channels && bias.dtype() == x.dtype() &&
                            bias.device() == x.device(),
                        "Invalid convolution bias");
            y.view({channels, cols}).add_(bias.reshape({channels, 1}));
        }
        s = {y.view({channels, p.batch, spatial}).transpose(0, 1).contiguous().view(shape)};
        return;
    }
    auto grad = s[0].toTensor();
    TORCH_CHECK(grad.sizes().equals(shape) && grad.device() == x.device() &&
                    grad.dtype() == x.dtype(),
                "Invalid convolution gradient");
    auto dy = grad.transpose(0, 1).contiguous().view({groups, rows, cols});
    auto mask = s[10].toBoolList();
    Tensor dx, dw, db;
    if (mask[0]) {
        auto dcol = make({groups, k, cols}, dt);
        gemm_into(weight.transpose(1, 2), dy, dcol);
        dx = make(x.sizes(), dt);
        Args t{};
        t.op = 1;
        t.a = type(x);
        t.n = dx.numel();
        columns(stream(), t, p, dx.data_ptr(), dcol.data_ptr());
        check(hipGetLastError());
    }
    if (mask[1]) {
        dw = make(w.sizes(), dt);
        gemm_into(dy, unfold().transpose(1, 2), dw.view({groups, rows, k}));
    }
    if (mask[2])
        db = dy.view({channels, cols}).sum(1);
    s = {dx, dw, db};
}
static void group_norm_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    bool back = h.operator_name().name == "aten::native_group_norm_backward";
    auto in = s[back].toTensor();
    auto w = s[back ? 4 : 1].toOptional<Tensor>();
    if (w && !w->defined())
        w.reset();
    int start = back ? 5 : 3;
    int64_t n = s[start].toInt(), c = s[start + 1].toInt(), spatial = s[start + 2].toInt();
    int64_t groups = s[start + 3].toInt();
    TORCH_CHECK(groups > 0 && c > 0 && c % groups == 0 && in.dim() >= 2 && n == in.size(0) &&
                    c == in.size(1) && in.numel() == n * c * spatial && type(in) <= BF16,
                "Invalid GroupNorm dimensions or dtype");
    auto affine = [&](const Tensor &a) {
        TORCH_CHECK(a.device() == in.device() && a.dim() == 1 && a.size(0) == c,
                    "Invalid GroupNorm affine parameter");
        return a.to(at::kFloat).view({1, c, 1});
    };
    auto dt = in.scalar_type();
    Shape grouped{n, groups, c / groups * spatial}, channels{n, c, spatial};
    auto x = in.to(at::kFloat).reshape(grouped);
    if (!back) {
        auto mean = x.mean(-1, true);
        auto centered = x - mean;
        auto inv = (centered.square().mean(-1, true) + s[7].toDouble()).rsqrt();
        auto y = (centered * inv).view(channels);
        if (w)
            y = y * affine(*w);
        if (!s[2].isNone() && s[2].toTensor().defined())
            y = y + affine(s[2].toTensor());
        s = {y.view(in.sizes()).to(dt), mean.view({n, groups}), inv.view({n, groups})};
        return;
    }
    auto dy = s[0].toTensor().to(at::kFloat).reshape(channels);
    auto mean = s[2].toTensor().to(at::kFloat).view({n, groups, 1});
    auto inv = s[3].toTensor().to(at::kFloat).view({n, groups, 1});
    auto z = (x - mean) * inv;
    auto mask = s[9].toBoolList();
    auto param_dt = w ? w->scalar_type() : dt;
    Tensor dx, dw, db;
    if (mask[0]) {
        auto g = (w ? dy * affine(*w) : dy).reshape(grouped);
        dx = ((g - g.mean(-1, true) - z * (g * z).mean(-1, true)) * inv).view(in.sizes()).to(dt);
    }
    if (mask[1])
        dw = (dy * z.view(channels)).sum({0, 2}).to(param_dt);
    if (mask[2])
        db = dy.sum({0, 2}).to(param_dt);
    s = {dx, dw, db};
}
static void norm(const Handle &h, Stack *stack) {
    auto &s = *stack;
    bool back = h.operator_name().name == "aten::native_layer_norm_backward";
    bool rms = h.operator_name().name == "aten::rms_norm";
    auto in = s[back].toTensor();
    auto normalized = s[1 + back].toIntVector();
    TORCH_CHECK(normalized.size() && normalized.size() <= size_t(in.dim()) &&
                    in.sizes().slice(in.dim() - normalized.size()).equals(normalized),
                "Invalid normalized shape");
    auto w = s[back ? 5 : 2].toOptional<Tensor>();
    if (w && !w->defined())
        w.reset();
    auto dt = in.scalar_type();
    auto affine = [&](const Opt &param) {
        if (param)
            TORCH_CHECK(param->device() == in.device() && param->sizes().equals(normalized),
                        "Invalid norm parameter shape or device");
    };
    affine(w);
    bool fp_dt = dt == at::kFloat || dt == at::kHalf || dt == at::kBFloat16;
    if (rms) {
        double eps = s[3].isNone() ? (dt == at::kBFloat16 ? 0x1p-7
                                      : dt == at::kHalf   ? 0x1p-10
                                                          : 0x1p-23)
                                   : s[3].toDouble();
#ifdef AURORA_HAS_TRAIN_LIB
        if (normalized.size() == 1 && fp_dt && in.numel()) {
            Opt weight = w ? Opt(w->to(dt)) : std::nullopt;
            s = {FusedRmsNorm::apply(in, weight, eps)};
            return;
        }
#endif
        auto x = in.to(at::kFloat);
        Shape axes;
        for (int64_t d = x.dim() - int64_t(normalized.size()); d < x.dim(); ++d)
            axes.push_back(d);
        auto out = (x * (x.square().mean(axes, true) + eps).rsqrt()).to(dt);
        s = {w ? out * (*w) : out};
        return;
    }
    auto b = s[back ? 6 : 3].toOptional<Tensor>();
    if (b && !b->defined())
        b.reset();
    affine(b);
#ifdef AURORA_HAS_TRAIN_LIB
    if (normalized.size() == 1 && fp_dt && in.numel()) {
        int64_t cols = normalized[0], rows = in.numel() / cols;
        Shape stat_shape(in.sizes().begin(), in.sizes().end() - 1);
        stat_shape.push_back(1);
        auto xc = in.contiguous();
        auto wc = w ? w->to(dt).contiguous() : Tensor();
        auto bc = b && !back ? b->to(dt).contiguous() : Tensor();
        if (!back) {
            auto out = make(xc.sizes(), dt);
            auto mean = make(stat_shape, at::kFloat);
            auto rstd = make(stat_shape, at::kFloat);
            check(auroraLayerNormForward(xc.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr,
                                         bc.defined() ? bc.data_ptr() : nullptr, out.data_ptr(),
                                         mean.data_ptr<float>(), rstd.data_ptr<float>(),
                                         blas_type(xc), rows, cols, float(s[4].toDouble()),
                                         stream()));
            s = {out, mean, rstd};
            return;
        }
        auto mask = s[7].toBoolList();
        auto dy = s[0].toTensor().to(dt).contiguous();
        auto mean = s[3].toTensor().to(at::kFloat).contiguous();
        auto rstd = s[4].toTensor().to(at::kFloat).contiguous();
        TORCH_CHECK(dy.device() == in.device() && mean.device() == in.device() &&
                        rstd.device() == in.device() && dy.sizes().equals(in.sizes()) &&
                        mean.numel() == rows && rstd.numel() == rows, "Invalid layer norm backward inputs");
        auto dx = make(xc.sizes(), dt);
        auto dw_f32 = (mask[1] && wc.defined()) ? make({cols}, at::kFloat) : Tensor();
        auto db_f32 = (mask[2] && b.has_value()) ? make({cols}, at::kFloat) : Tensor();
        check(auroraLayerNormBackward(
            dy.data_ptr(), xc.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr,
            mean.data_ptr<float>(), rstd.data_ptr<float>(), dx.data_ptr(),
            dw_f32.defined() ? dw_f32.data_ptr<float>() : nullptr,
            db_f32.defined() ? db_f32.data_ptr<float>() : nullptr, blas_type(xc), rows, cols,
            stream()));
        s = {mask[0] ? dx : Tensor(), dw_f32.defined() ? dw_f32.to(w->scalar_type()) : Tensor(),
             db_f32.defined() ? db_f32.to(b->scalar_type()) : Tensor()};
        return;
    }
#endif
    auto x = in.to(at::kFloat);
    Shape axes, outer;
    for (int64_t d = 0; d < x.dim(); ++d)
        (d < x.dim() - int64_t(normalized.size()) ? outer : axes).push_back(d);
    if (!back) {
        auto mean = x.mean(axes, true);
        auto z = x - mean;
        auto inv = (z.square().mean(axes, true) + s[4].toDouble()).rsqrt();
        auto out = z * inv;
        if (w)
            out = out * (*w);
        if (b)
            out = out + (*b);
        s = {out.to(dt), mean, inv};
        return;
    }
    auto g = s[0].toTensor().to(at::kFloat);
    auto inv = s[4].toTensor();
    auto z = (x - s[3].toTensor()) * inv;
    auto mask = s[7].toBoolList();
    Tensor dx, dw, db;
    if (mask[0]) {
        auto dy = w ? g * (*w) : g;
        dx = ((dy - dy.mean(axes, true) - z * (dy * z).mean(axes, true)) * inv).to(dt);
    }
    if (mask[1] && w)
        dw = (outer.empty() ? g * z : (g * z).sum(outer)).to(w->scalar_type());
    if (mask[2] && b)
        db = (outer.empty() ? g : g.sum(outer)).to(b->scalar_type());
    s = {dx, dw, db};
}
#ifdef AURORA_HAS_FLASH_ATTN
struct Flash : torch::autograd::Function<Flash> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static std::tuple<Tensor, Tensor> run(const Tensor &q, const Tensor &k, const Tensor &v,
                                           double scale, bool causal) {
        auto out = at::empty_like(q);
        auto lse = make(q.sizes().slice(0, 3), at::kFloat);
        check(auroraFlashAttentionForward(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                                          lse.data_ptr<float>(), blas_type(q), q.size(0), q.size(1),
                                          k.size(1), q.size(2), k.size(2), q.size(3), scale, causal,
                                          stream()));
        return {out, lse};
    }
    static std::tuple<Tensor, Tensor, Tensor> grad(const Tensor &g, const Tensor &q,
                                                    const Tensor &k, const Tensor &v,
                                                    const Tensor &out, const Tensor &lse,
                                                    double scale, bool causal) {
        auto dq = at::empty_like(q), dk = at::empty_like(k), dv = at::empty_like(v);
        auto dy = g.contiguous();
        check(auroraFlashAttentionBackward(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), dy.data_ptr(),
            lse.data_ptr<float>(), dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), blas_type(q), q.size(0),
            q.size(1), k.size(1), q.size(2), k.size(2), q.size(3), scale, causal, stream()));
        return {dq, dk, dv};
    }
    static Tensor forward(Context *ctx, Tensor q, Tensor k, Tensor v, double scale, bool causal) {
        auto [out, lse] = run(q, k, v, scale, causal);
        ctx->save_for_backward({q, k, v, out, lse});
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["causal"] = causal;
        return out;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto q = saved[0], k = saved[1], v = saved[2], out = saved[3], lse = saved[4];
        auto [dq, dk, dv] = grad(grads[0], q, k, v, out, lse, ctx->saved_data["scale"].toDouble(),
                                 ctx->saved_data["causal"].toBool());
        return {dq, dk, dv, Tensor(), Tensor()};
    }
};
#endif
static Tensor attention(const Tensor &q, const Tensor &k, const Tensor &v, const Opt &mask,
                        double dropout, bool causal, std::optional<double> scale, bool gqa) {
    TORCH_CHECK(!causal || !mask, "Cannot combine causal and explicit masks");
#ifdef AURORA_HAS_FLASH_ATTN
    if (!mask && dropout == 0 && q.dim() == 4 && k.dim() == 4 && q.numel() && k.numel() &&
        k.sizes() == v.sizes() && q.size(0) == k.size(0) && q.size(3) == k.size(3) &&
        (q.size(1) == k.size(1) || (gqa && q.size(1) % k.size(1) == 0)) &&
        (q.size(3) == 64 || q.size(3) == 128 || q.size(3) == 256) &&
        (q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16) && q.dtype() == k.dtype() &&
        q.dtype() == v.dtype() && scale.value_or(1) > 0) {
        return Flash::apply(q.contiguous(), k.contiguous(), v.contiguous(), scale.value_or(0), causal);
    }
#endif
    auto expand = [&](const Tensor &x) {
        if (!gqa || x.size(-3) == q.size(-3))
            return x;
        TORCH_CHECK(x.size(-3) && q.size(-3) % x.size(-3) == 0, "Invalid GQA heads");
        auto shape = x.sizes().vec();
        shape.insert(shape.end() - 2, q.size(-3) / x.size(-3));
        return x.unsqueeze(-3).expand(shape).flatten(-4, -3);
    };
    auto scores = at::matmul(q, expand(k).transpose(-1, -2)).to(at::kFloat) *
                  scale.value_or(1 / std::sqrt(double(q.size(-1))));
    if (causal) {
        auto blocked = at::ones({q.size(-2), k.size(-2)}, q.options().dtype(at::kBool)).triu(1);
        scores.masked_fill_(blocked, -INFINITY);
    } else if (mask) {
        if (mask->scalar_type() == at::kBool)
            scores.masked_fill_(mask->logical_not(), -INFINITY);
        else
            scores = scores + *mask;
    }
    // A fully masked query has zero attention and zero gradient. Avoid
    // differentiating through softmax of a row of negative infinities.
    Tensor blocked;
    if (mask && scores.size(-1)) {
        blocked = scores.amax(-1, true).eq(-INFINITY);
        scores = scores.masked_fill(blocked, 0.);
    }
    auto p = scores.softmax(-1).to(q.scalar_type());
    if (blocked.defined())
        p = p.masked_fill(blocked, 0.);
    if (dropout)
        p = at::dropout(p, dropout, true);
    return at::matmul(p, expand(v));
}
static std::tuple<Tensor, Tensor> dropout(const Tensor &x, double p, std::optional<bool> train) {
    TORCH_CHECK(p >= 0 && p <= 1, "Dropout probability must be in [0,1]");
    auto mask = make(x.sizes(), at::kBool);
    if (!train.value_or(true) || !p)
        return {x.clone(), mask.fill_(true)};
    mask.bernoulli_(1 - p);
    return {x * mask * (p == 1 ? 0. : 1. / (1. - p)), mask};
}
static void scalar(const Handle &, Stack *stack) {
    auto a = stack->front().toTensor();
    TORCH_CHECK(a.numel() == 1, "Expected scalar");
    *stack = {copy_to(a, at::empty(a.sizes(), a.options().device(at::kCPU))).item()};
}
static void record(const Handle &, Stack *stack) {
    auto &s = *stack;
    auto guard = c10::impl::getDeviceGuardImpl(key);
    guard->recordDataPtrOnStream(s[0].toTensor().storage().data_ptr(), s[1].toStream());
    s.clear();
}
static bool has_compatible_shallow_copy_type(const Tensor &self, const Tensor &from) {
    auto dense = [](const Tensor &t) {
        return t.layout() == at::kStrided && (t.is_cpu() || t.device().type() == key);
    };
    return dense(self) && dense(from);
}
TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
    m.fallback(torch::CppFunction::makeFromBoxedFunction<&fallback>());
}
TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) { m.fallback(torch::CppFunction::makeFallthrough()); }
#ifdef TA_C10D_GROUPS
// DTensor.full_tensor uses the functional collective, whose default implementation
// looks up a native backend for the device. Route it through the registered Aurora
// c10d bridge and leave completion to the ordinary functional wait_tensor.
static void functional_all_gather(const Handle &, Stack *stack) {
    auto &args = *stack;
    auto x = args[0].toTensor().contiguous();
    auto group = args[2].isString() ? c10d::resolve_process_group(args[2].toStringRef())
                                    : args[2].toCustomClass<c10d::ProcessGroup>();
    auto size = args[1].toInt();
    TORCH_CHECK(group && size > 0 && size == group->getSize(), "Invalid all-gather group size");
    TORCH_CHECK(x.dim() && x.size(0) <= INT64_MAX / size, "Invalid all-gather input shape");
    auto shape = x.sizes().vec();
    shape[0] *= size;
    auto out = make(shape, x.scalar_type());
    static auto op = c10::Dispatcher::singleton().findSchemaOrThrow("c10d::_allgather_base_", "");
    Stack call{out, x, group, true, int64_t(-1)};
    if (op.schema().arguments().size() > call.size())
        call.push_back(args.size() > 3 ? args[3] : IValue());
    op.callBoxed(&call);
    c10d::register_work(out, call[1].toCustomClass<c10d::Work>());
    args = {out};
}
TORCH_LIBRARY_IMPL(_c10d_functional, PrivateUse1, m) {
    m.impl("all_gather_into_tensor",
           torch::CppFunction::makeFromBoxedFunction<&functional_all_gather>());
}
#endif
// AOTAutograd saves the auxiliary tensors as graph outputs. Eager and
// compiled execution share the same kernels and reduction order.
#ifdef AURORA_HAS_TRAIN_LIB
static void check_rms(const Tensor &x, const Opt &w) {
    TORCH_CHECK(x.device().type() == key && x.dim() && x.numel() && x.is_contiguous(),
                "Expected dense Aurora RMS input");
    TORCH_CHECK(!w || (w->device() == x.device() && w->dtype() == x.dtype() &&
                       w->dim() == 1 && w->numel() == x.size(-1) && w->is_contiguous()),
                "Invalid RMS weight");
}

static void check_ce(const Tensor &x, const Tensor &t, int64_t reduction) {
    TORCH_CHECK(x.device().type() == key && t.device() == x.device() && x.dim() == 2 &&
                    x.numel() && t.dim() == 1 && t.size(0) == x.size(0) &&
                    t.scalar_type() == at::kLong && x.is_contiguous() && t.is_contiguous() &&
                    reduction >= 0 && reduction <= 2,
                "Invalid cross entropy inputs");
}

TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("_rms_forward(Tensor x, Tensor? w, float eps) -> (Tensor, Tensor)");
    m.def("_rms_backward(Tensor dy, Tensor x, Tensor? w, Tensor inv, bool dw) -> (Tensor, Tensor?)");
    m.def("_ce_forward(Tensor x, Tensor t, int reduction, int ignore, float smoothing, bool fp32) "
          "-> (Tensor, Tensor?)");
    m.def("_ce_backward(Tensor dy, Tensor x, Tensor t, Tensor? valid, int reduction, int ignore, "
          "float smoothing) -> Tensor");
}
TORCH_LIBRARY_IMPL(aurora, PrivateUse1, m) {
    m.impl("_rms_forward", [](const Tensor &x, const Opt &w, double eps) {
        check_rms(x, w);
        return FusedRmsNorm::run(x, w.value_or(Tensor()), eps);
    });
    m.impl("_rms_backward", [](const Tensor &dy, const Tensor &x, const Opt &w,
                               const Tensor &inv, bool dw) -> std::tuple<Tensor, Opt> {
        check_rms(x, w);
        TORCH_CHECK(dy.device() == x.device() && dy.dtype() == x.dtype() &&
                        dy.sizes() == x.sizes() && inv.device() == x.device() &&
                        inv.scalar_type() == at::kFloat && inv.is_contiguous() &&
                        inv.numel() == x.numel() / x.size(-1) && (!dw || w),
                    "Invalid RMS backward inputs");
        auto [dx, weight] = FusedRmsNorm::grad(dy, x, w.value_or(Tensor()), inv, dw);
        return {dx, dw ? Opt(weight) : std::nullopt};
    });
    m.impl("_ce_forward", [](const Tensor &x, const Tensor &t, int64_t reduction, int64_t ignore,
                             double smoothing, bool fp32) -> std::tuple<Tensor, Opt> {
        check_ce(x, t, reduction);
        auto [out, valid] = FusedCrossEntropy::run(x, t, reduction, ignore, smoothing, fp32);
        return {out, reduction == 1 ? Opt(valid) : std::nullopt};
    });
    m.impl("_ce_backward", [](const Tensor &dy, const Tensor &x, const Tensor &t, const Opt &valid,
                              int64_t reduction, int64_t ignore, double smoothing) {
        check_ce(x, t, reduction);
        TORCH_CHECK(dy.device() == x.device() &&
                        (reduction ? dy.dim() == 0 : dy.sizes() == t.sizes()) &&
                        (reduction != 1 || (valid && valid->device() == x.device() &&
                                            valid->dim() == 0 && valid->scalar_type() == at::kFloat)),
                    "Invalid cross entropy backward inputs");
        return FusedCrossEntropy::grad(dy, x, t, valid.value_or(Tensor()), reduction, ignore, smoothing);
    });
}
#endif

#ifdef AURORA_HAS_FLASH_ATTN
static void check_flash(const Tensor &q, const Tensor &k, const Tensor &v) {
    TORCH_CHECK(q.device().type() == key && (q.scalar_type() == at::kHalf ||
                q.scalar_type() == at::kBFloat16), "Expected FP16 or BF16 Aurora query");
    for (auto *x : {&q, &k, &v})
        TORCH_CHECK(x->device() == q.device() && x->dtype() == q.dtype() &&
                        x->dim() == 4 && x->numel() && x->is_contiguous(),
                    "Invalid flash attention input");
    TORCH_CHECK(k.sizes() == v.sizes() && q.size(0) == k.size(0) && q.size(1) % k.size(1) == 0 &&
                    q.size(3) == k.size(3) && (q.size(3) == 64 || q.size(3) == 128 || q.size(3) == 256),
                "Invalid flash attention shapes");
}
TORCH_LIBRARY_FRAGMENT(aurora, m) {
    m.def("_sdpa_forward(Tensor q, Tensor k, Tensor v, float scale, bool causal) -> (Tensor, Tensor)");
    m.def("_sdpa_backward(Tensor dy, Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, "
          "float scale, bool causal) -> (Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(aurora, PrivateUse1, m) {
    m.impl("_sdpa_forward", [](const Tensor &q, const Tensor &k, const Tensor &v,
                               double scale, bool causal) {
        check_flash(q, k, v);
        return Flash::run(q, k, v, scale, causal);
    });
    m.impl("_sdpa_backward", [](const Tensor &dy, const Tensor &q, const Tensor &k, const Tensor &v,
                                const Tensor &out, const Tensor &lse, double scale, bool causal) {
        check_flash(q, k, v);
        TORCH_CHECK(dy.device() == q.device() && dy.dtype() == q.dtype() && dy.sizes() == q.sizes() &&
                        out.device() == q.device() && out.dtype() == q.dtype() &&
                        out.sizes() == q.sizes() && out.is_contiguous() && lse.device() == q.device() &&
                        lse.scalar_type() == at::kFloat && lse.is_contiguous() &&
                        lse.sizes() == q.sizes().slice(0, 3), "Invalid flash attention backward inputs");
        return Flash::grad(dy, q, k, v, out, lse, scale, causal);
    });
}
#endif

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
#define BOX(op, fn) m.impl(op, torch::CppFunction::makeFromBoxedFunction<&fn>())
    BOX("empty.memory_format", allocate);
    BOX("empty_strided", allocate);
    BOX("_local_scalar_dense", scalar);
    BOX("record_stream", record);
    m.impl("native_dropout", ta::dropout);
    m.impl("native_dropout_backward",
           [](const Tensor &grad, const Tensor &mask, double scale) { return grad * mask * scale; });
    m.impl("_has_compatible_shallow_copy_type", has_compatible_shallow_copy_type);
    m.impl("set_.source_Tensor", at::native::set_tensor_);
    m.impl("set_.source_Storage",
           static_cast<Tensor &(*)(Tensor &, at::Storage)>(at::native::set_));
    m.impl("set_.source_Storage_storage_offset",
           [](Tensor &x, at::Storage storage, int64_t offset, IntArrayRef sizes,
              IntArrayRef strides) -> Tensor & {
               at::detail::check_size_nonnegative(sizes);
               at::native::checkSetStorage(x, storage, offset, sizes, strides);
               auto bytes =
                   strides.empty()
                       ? at::detail::computeStorageNbytesContiguous(sizes, x.element_size(), offset)
                       : at::detail::computeStorageNbytes(sizes, strides, x.element_size(), offset);
               if (bytes > storage.nbytes())
                   resize_storage(storage, bytes);
               auto impl = x.unsafeGetTensorImpl();
               impl->set_storage_offset(offset);
               if (strides.empty())
                   impl->set_sizes_contiguous(sizes);
               else
                   impl->set_sizes_and_strides(sizes, strides);
               return x;
           });
    m.impl("view", at::native::view);
    m.impl("as_strided", at::native::as_strided_tensorimpl);
    m.impl("_reshape_alias", at::native::_reshape_alias);
    m.impl("resize_", resize);
    m.impl("_copy_from", copy_to);
    m.impl("_copy_from_and_resize", [](const Tensor &a, const Tensor &b) {
        b.resize_(a.sizes());
        return copy_to(a, b);
    });
    m.impl("cat", [](const at::ITensorListRef &xs, int64_t dim) { return cat_into(xs, dim); });
    m.impl("cat.out", [](const at::ITensorListRef &xs, int64_t dim, Tensor &out) -> Tensor & {
        cat_into(xs, dim, out);
        return out;
    });
    for (auto name : {"_foreach_norm.Scalar", "_foreach_mul_.Scalar", "_foreach_mul_.Tensor",
                      "_foreach_add_.Scalar", "_foreach_sub_.Scalar", "_foreach_sub_.List", "_foreach_zero_"})
        BOX(name, foreach_op);
    for (auto name : {"cumsum", "cumprod"})
        BOX(name, scan_op);
    for (auto name : {"nonzero", "masked_select", "masked_scatter_", "masked_scatter"})
        BOX(name, mask_op);
    for (auto name : {"index.Tensor", "index_put_", "_index_put_impl_", "index_put", "scatter_.src",
                      "scatter.src", "scatter_.value", "scatter.value", "scatter_add_",
                      "scatter_add", "gather", "index_add", "index_add_", "index_copy",
                      "index_copy_"})
        BOX(name, advanced_index);
    for (auto name : {"topk", "sort", "sort.stable", "argsort", "argsort.stable"})
        BOX(name, sort_op);
    BOX("multinomial", multinomial_op);
    BOX("mul.out", pointwise);
    BOX("clamp_min.Tensor", pointwise);
    BOX("clamp_min.Tensor_out", pointwise);
    BOX("isin.Tensor_Tensor", isin_op);
    BOX("isin.Tensor_Tensor_out", isin_op);
    BOX("mse_loss", mse_op);
    BOX("mse_loss.out", mse_op);
    BOX("mse_loss_backward", mse_op);
    BOX("mse_loss_backward.grad_input", mse_op);
    for (auto name : {"upsample_nearest2d", "upsample_nearest2d_backward",
                      "upsample_bilinear2d", "upsample_bilinear2d_backward",
                      "upsample_nearest2d.out", "upsample_nearest2d_backward.grad_input",
                      "upsample_bilinear2d.out", "upsample_bilinear2d_backward.grad_input",
                      "upsample_bicubic2d", "upsample_bicubic2d_backward",
                      "upsample_bicubic2d.out", "upsample_bicubic2d_backward.grad_input",
                      "upsample_nearest3d", "upsample_nearest3d_backward",
                      "upsample_nearest3d.out", "upsample_nearest3d_backward.grad_input",
                      "upsample_trilinear3d", "upsample_trilinear3d_backward",
                      "upsample_trilinear3d.out", "upsample_trilinear3d_backward.grad_input"})
        BOX(name, interpolate_op);
    BOX("bincount", bincount_op);
    BOX("histc", histc_op);
    BOX("flip", flip_op);
    BOX("convolution", convolution_op);
    BOX("convolution_backward", convolution_op);
    BOX("native_group_norm", group_norm_op);
    BOX("native_group_norm_backward", group_norm_op);
    BOX("nan_to_num", replace_nonfinite);
    BOX("nan_to_num_", replace_nonfinite);
    BOX("_amp_foreach_non_finite_check_and_unscale_", amp_op);
    BOX("_amp_update_scale_", amp_op);
    for (auto name : {"mm", "mm.out", "bmm", "addmm", "addmm_", "baddbmm"})
        BOX(name, gemm);
    for (auto name : {"index_select", "embedding", "embedding_dense_backward"})
        BOX(name, indexing);
    for (auto name : {"nll_loss_forward", "nll_loss_backward"})
        BOX(name, nll);
#ifdef AURORA_HAS_TRAIN_LIB
    BOX("cross_entropy_loss", cross_entropy);
    BOX("_fused_adamw_", fused_adamw);
    BOX("_fused_adamw_.tensor_lr", fused_adamw);
#endif
    for (auto name : {"native_layer_norm", "native_layer_norm_backward", "rms_norm"})
        BOX(name, norm);
    m.impl("scaled_dot_product_attention", attention);
    for (auto name : {"all", "all.dim", "all.dims", "any", "any.dim", "any.dims",
                      "sum", "sum.dim_IntList", "nansum", "mean", "mean.dim", "amax", "amin",
                      "max", "min", "max.dim",
                      "min.dim", "argmax", "linalg_vector_norm", "_softmax", "_log_softmax",
                      "_softmax_backward_data", "_log_softmax_backward_data"})
        BOX(name, reduction);
    for (auto name : {"add", "sub", "mul", "div", "eq", "ne", "lt", "le", "gt", "ge", "masked_fill",
                      "bitwise_and", "bitwise_or", "fmod", "remainder"}) {
        for (auto suffix : {".Scalar", ".Tensor", "_.Scalar", "_.Tensor"})
            BOX((std::string(name) + suffix).c_str(), pointwise);
    }
    for (auto name : {"fill_.Scalar",      "zero_",
                      "arange.start_out",  "arange.out",
                      "normal_",           "uniform_",
                      "bernoulli_.float",  "rsub.Tensor",
                      "rsub.Scalar",       "pow.Tensor_Scalar",
                      "pow.Tensor_Tensor", "pow.Scalar",
                      "pow_.Scalar",       "pow_.Tensor",
                      "where.self",        "lerp.Scalar",
                      "lerp_.Scalar",      "silu_backward",
                      "gelu_backward",     "threshold_backward",
                      "sigmoid_backward",  "tanh_backward"})
        BOX(name, pointwise);
    for (auto name : {"isnan", "isinf", "isfinite", "maximum", "minimum", "softplus",
                      "softplus_backward", "expm1", "expm1_", "floor_divide", "floor_divide.Scalar"})
        BOX(name, pointwise);
    for (auto name : {"floor", "ceil", "round", "trunc", "logical_and", "logical_or",
                      "neg",         "abs",         "exp",     "log",     "sqrt",      "rsqrt",
                      "reciprocal",  "sin",         "cos",     "clamp",   "clamp_min", "clamp_max",
                      "bitwise_not", "logical_not", "addcmul", "addcdiv", "silu",      "gelu",
                      "relu",        "tanh",        "sigmoid", "triu",    "tril"}) {
        BOX(name, pointwise);
        BOX((std::string(name) + "_").c_str(), pointwise);
    }
}
TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
    BOX("rms_norm", norm);
#ifdef AURORA_HAS_TRAIN_LIB
    BOX("cross_entropy_loss", cross_entropy);
    BOX("_fused_adamw_", fused_adamw);
    BOX("_fused_adamw_.tensor_lr", fused_adamw);
#endif
    m.impl("scaled_dot_product_attention", attention);
}
TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
    KERNEL_PRIVATEUSEONE(mm, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(bmm, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(addmm, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(linear, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(convolution, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(conv1d, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(conv2d, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(conv3d, lower_precision_fp)
    KERNEL_PRIVATEUSEONE(mse_loss, fp32)
    KERNEL_PRIVATEUSEONE(scaled_dot_product_attention, lower_precision_fp)
#ifndef AURORA_HAS_TRAIN_LIB
    KERNEL_PRIVATEUSEONE(layer_norm, fp32)
    KERNEL_PRIVATEUSEONE(rms_norm, fp32)
    KERNEL_PRIVATEUSEONE(cross_entropy_loss, fp32)
#endif
    KERNEL_PRIVATEUSEONE(softmax, int, fp32)
    KERNEL_PRIVATEUSEONE(log_softmax, int, fp32)
    KERNEL_PRIVATEUSEONE(nll_loss, fp32)
    KERNEL_PRIVATEUSEONE(mean, fp32)
    KERNEL_PRIVATEUSEONE(mean, dim, fp32)
    KERNEL_PRIVATEUSEONE(sum, fp32)
    KERNEL_PRIVATEUSEONE(sum, dim_IntList, fp32)
}
} // namespace ta
