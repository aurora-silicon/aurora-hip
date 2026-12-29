#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/ExpandUtils.h>
#include <ATen/autocast_mode.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_native.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <torch/library.h>
#include <hipblas/hipblas.h>
#define TORCH_AURORA_DECLARATIONS
#include "aten_kernels.cu"
#ifdef AURORA_HAS_TRAIN_LIB
#include <aurora/train.h>
#endif
#ifdef AURORA_HAS_FLASH_ATTN
#include <aurora/flash_attn.h>
#endif
#if defined(AURORA_HAS_FLASH_ATTN) || defined(AURORA_HAS_TRAIN_LIB)
#include <torch/csrc/autograd/custom_function.h>
#endif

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
// Host transfers finish before returning. Broadcast, striding and device
// casts always use a shader, including during command buffer capture.
static Tensor copy_to(const Tensor &src, const Tensor &dst, bool = false) {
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
        check(hipStreamSynchronize(stream()));
        if (!tmp.is_same(dst))
            copy_to(tmp, dst);
    } else if (dst.is_cpu()) {
        Tensor gpu = a;
        if (!a.is_contiguous() || dst.dtype() != a.dtype())
            gpu = copy_to(a, make(dst.sizes(), dst.scalar_type()));
        auto host = dst.is_contiguous() ? dst : at::empty(dst.sizes(), dst.options());
        check(hipMemcpyAsync(host.data_ptr(), gpu.data_ptr(), host.nbytes(), hipMemcpyDeviceToHost,
                             stream()));
        check(hipStreamSynchronize(stream()));
        if (!host.is_same(dst))
            dst.copy_(host);
    } else {
        Args t{};
        t.n = dst.numel();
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
                                                            {"ceil", Ceil},
                                                            {"round", Round},
                                                            {"trunc", Trunc},
                                                            {"remainder", Remainder},
                                                            {"fmod", Fmod},
                                                            {"neg", Neg},
                                                            {"abs", Abs},
                                                            {"exp", Exp},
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
        if (t.op == Clamp) {
            t.y = -INFINITY;
            t.z = INFINITY;
            if (name != "clamp_max" && !s[1].isNone())
                t.y = s[1].toScalar().toFloat();
            if (name != "clamp_min" && !s.back().isNone())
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
        if (t.op == Where)
            dt = at::result_type(s[1].toTensor(), s[2].toTensor());
        else if ((t.op >= Eq && t.op <= Ge) || t.op == LogicalNot ||
                 (t.op >= LogicalAnd && t.op <= IsFinite))
            dt = at::kBool;
        else if ((t.op >= Add && t.op <= BitOr && s.size() > 1) || t.op == Maximum || t.op == Minimum ||
                 t.op == Remainder || t.op == Fmod) {
            dt = s[0].isTensor() ? (s[1].isTensor() ? at::result_type(s[0].toTensor(), s[1].toTensor())
                                                    : at::result_type(s[0].toTensor(), s[1].toScalar()))
                                 : at::result_type(s[0].toScalar(), s[1].toTensor());
            if (t.op == Div && at::isIntegralType(dt, true))
                dt = at::kFloat;
        }
        if (t.op == BitAnd || t.op == BitOr)
            TORCH_CHECK(at::isIntegralType(dt, true), "Bitwise operations require integer inputs");
        if (at::isIntegralType(dt, true) && (t.op == BitAnd || t.op == BitOr || t.op == Minimum ||
                                             t.op == Maximum || t.op == Remainder || t.op == Fmod)) {
            if (!a.defined()) {
                TORCH_CHECK(t.op != Remainder && t.op != Fmod, "Expected Aurora dividend");
                std::swap(a, b);
                t.seed = s[0].toTensor().item<int64_t>();
            } else if (!b.defined()) {
                t.seed = s[1].isTensor() ? s[1].toTensor().item<int64_t>() : s[1].toScalar().toLong();
                TORCH_CHECK(t.seed || (t.op != Remainder && t.op != Fmod), "Zero divisor");
            }
        }
        dst = inplace ? s[0].toTensor() : make(shape, dt);
        TORCH_CHECK(dst.sizes().equals(shape), "In-place broadcast would change shape");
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
    Args t{};
    t.op = ops.at(name);
    t.a = type(a);
    bool soft = t.op >= Softmax, backward = t.op >= DSoftmax;
    bool indices = name == "max" || name == "min" || name == "argmax";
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
        static thread_local Blas blas;
        blas_check(hipblasSetStream(blas.handle, stream()));
        auto dt = blas_type(a);
        // Column-major BLAS sees C^T = B^T A^T. Both common backward
        // transposes are expressible by leading dimension and operation alone.
        blas_check(hipblasGemmStridedBatchedEx(blas.handle, B.op, A.op, n, m, k, &alpha, B.x.data_ptr(),
                                               dt, B.ld, B.batch, A.x.data_ptr(), dt, A.ld, A.batch,
                                               &beta, out.data_ptr(), dt, n, m * n, batches,
                                               HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
}
static void gemm(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name;
    bool add = name == "aten::addmm" || name == "aten::baddbmm";
    bool batched = name == "aten::bmm" || name == "aten::baddbmm";
    auto a = s[add].toTensor(), b = s[1 + add].toTensor();
    TORCH_CHECK(a.dim() == (batched ? 3 : 2) && a.dim() == b.dim() && a.size(-1) == b.size(-2) &&
                    (!batched || a.size(0) == b.size(0)) && a.dtype() == b.dtype(),
                "Invalid GEMM shapes/dtypes");
    auto shape = a.sizes().vec();
    shape.back() = b.size(-1);
    auto out = make(shape, a.scalar_type());
    float alpha = add ? s[4].toScalar().toFloat() : 1, beta = add ? s[3].toScalar().toFloat() : 0;
    if (beta)
        copy_to(s[0].toTensor(), out);
    gemm_into(a, b, out, alpha, beta);
    s = {out};
}
static Tensor cat(const at::ITensorListRef &values, int64_t dim) {
    auto xs = values.materialize();
    TORCH_CHECK(!xs.empty(), "Empty tensor list");
    auto first = xs[0].get();
    dim = at::maybe_wrap_dim(dim, first.dim());
    auto shape = first.sizes().vec();
    shape[dim] = 0;
    auto dtype = first.scalar_type();
    for (auto &ref : xs) {
        auto &x = ref.get();
        shape[dim] += x.size(dim);
        dtype = at::promote_types(dtype, x.scalar_type());
    }
    auto out = make(shape, dtype);
    int64_t offset = 0;
    for (auto &ref : xs) {
        auto &x = ref.get();
        copy_to(x, out.narrow(dim, offset, x.size(dim)));
        offset += x.size(dim);
    }
    return out;
}
static Tensor cumulative(const Tensor &x, int64_t dim, std::optional<ScalarType> dtype) {
    dim = at::maybe_wrap_dim(dim, x.dim());
    auto dt = dtype.value_or(at::isIntegralType(x.scalar_type(), true) ? at::kLong : x.scalar_type());
    TORCH_CHECK(dt != at::kBool, "cumsum does not support boolean output");
    auto a = x.to(dt).contiguous();
    auto out = make(a.sizes(), dt);
    if (!x.numel())
        return out;
    Args t{};
    t.width = x.dim() ? x.size(dim) : 1;
    t.inner = x.dim() && t.width > 1 ? a.stride(dim) : 1;
    t.n = x.numel() / t.width;
    t.out = type(a);
    scan(stream(), t, out.data_ptr(), a.data_ptr());
    check(hipGetLastError());
    return out;
}
static void indexing(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto name = h.operator_name().name.substr(6);
    bool scatter = name == "embedding_dense_backward", advanced = name == "index";
    auto a = s[0].toTensor().contiguous();
    Tensor ids;
    int64_t dim = 0, rows = a.size(0), pad = -1;
    if (advanced) {
        auto indices = s[1].toOptionalTensorVector();
        if (a.dim() == 2 && indices.size() == 2 && indices[0] && indices[1]) {
            auto shape = at::infer_size(indices[0]->sizes(), indices[1]->sizes());
            auto expand = [&](const Tensor &idx) {
                TORCH_CHECK(idx.scalar_type() == at::kLong || idx.scalar_type() == at::kInt,
                            "Expected integer indices");
                return idx.to(key, at::kLong).expand(shape).contiguous();
            };
            auto row = expand(*indices[0]), col = expand(*indices[1]);
            auto out = make(shape, a.scalar_type());
            Args t{};
            t.n = out.numel();
            t.width = a.size(0);
            t.inner = a.size(1);
            t.a = type(a);
            pairs(stream(), t, out.data_ptr(), a.data_ptr(), (const I *)row.data_ptr(),
                  (const I *)col.data_ptr());
            check(hipGetLastError());
            s = {out};
            return;
        }
        int64_t i = 0;
        for (auto v : indices) {
            auto x = static_cast<Opt>(v);
            if (x) {
                TORCH_CHECK(!ids.defined(), "Only one advanced index supported");
                dim = i;
                ids = *x;
            }
            ++i;
        }
        TORCH_CHECK(ids.defined(), "Missing index");
    } else if (name == "index_select") {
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
    t.x = advanced;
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
static void foreach_op(const Handle &h, Stack *stack) {
    auto &s = *stack;
    auto &name = h.operator_name().name;
    auto xs = s[0].toTensorVector();
    TORCH_CHECK(!xs.empty(), "Expected at least one tensor");
    if (name == "aten::_foreach_norm") {
        auto order = s[1].toScalar();
        auto dt = s[2].toOptional<ScalarType>();
        std::vector<Tensor> result;
        result.reserve(xs.size());
#ifdef AURORA_HAS_TRAIN_LIB
        if (order.toDouble() == 2) {
            auto squares = make({int64_t(xs.size())}, at::kFloat).zero_();
            for (size_t i = 0; i < xs.size(); ++i) {
                auto x = xs[i].contiguous();
                if (x.numel())
                    check(auroraGradNormSq(x.data_ptr(), blas_type(x), x.numel(),
                                           squares.data_ptr<float>() + i, stream()));
            }
            auto norms = squares.sqrt();
            for (size_t i = 0; i < xs.size(); ++i)
                result.push_back(norms[i].to(dt.value_or(xs[i].scalar_type())));
            s = {result};
            return;
        }
#endif
        for (auto &x : xs)
            result.push_back(at::linalg_vector_norm(x, order, std::nullopt, false, dt));
        s = {result};
        return;
    }
    for (auto &x : xs) {
        if (name == "aten::_foreach_zero_")
            x.zero_();
        else if (name == "aten::_foreach_add_")
            x.add_(s[1].toScalar());
        else if (name == "aten::_foreach_sub_")
            x.sub_(s[1].toScalar());
        else if (s[1].isTensor()) {
            TORCH_CHECK(!s[1].toTensor().dim(), "Expected a scalar multiplier");
            x.mul_(s[1].toTensor());
        } else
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

static Tensor fused_rope(Tensor x, Tensor cos, Tensor sin, bool interleaved, bool bshd) {
    TORCH_CHECK(x.dim() == 4 && cos.device() == x.device() && sin.device() == x.device() &&
                    cos.sizes().equals(sin.sizes()), "Expected 4-D input and matching RoPE tables");
    blas_type(x);
    int64_t seq = x.size(bshd ? 1 : 2), dim = x.size(-1);
    auto table = [&](Tensor t) {
        if (t.dim() == 4) {
            TORCH_CHECK(t.size(0) == 1 && t.size(1) == 1 && t.size(3) == dim && dim % 2 == 0,
                        "Expected [1, 1, seq, head_dim] RoPE table");
            t = t[0][0].narrow(1, 0, dim / 2);
        }
        TORCH_CHECK(t.dim() == 2 && t.size(0) >= seq && t.size(1) > 0 && t.size(1) <= dim / 2,
                    "Invalid [seq, rotary_dim / 2] RoPE table");
        return t.narrow(0, 0, seq).to(x.scalar_type()).contiguous();
    };
    return Rope::apply(x.contiguous(), table(cos), table(sin), interleaved, bshd);
}

struct ChunkedCE : torch::autograd::Function<ChunkedCE> {
    // Allocate once per pass, including during capture (which pins all
    // allocations). The SDK supports overwriting logits with their gradient.
    static Tensor run(Tensor x, Tensor w, Tensor ids, int64_t ignore, double smoothing,
                      int64_t chunk, Tensor grad, Tensor dx, Tensor dw) {
        int64_t n = x.size(0), vocab = w.size(0);
        auto buffer = make({std::min(n, chunk), vocab}, x.scalar_type());
        auto losses = make({n}, at::kFloat);
        auto valid = ids.ne(ignore).sum().to(at::kFloat);
        bool back = grad.defined();
        Tensor scale;
        if (back)
            scale = grad.to(at::kFloat) / valid.clamp_min(1);
        for (int64_t start = 0; start < n; start += chunk) {
            int64_t rows = std::min(chunk, n - start);
            auto h = x.narrow(0, start, rows);
            auto logits = buffer.narrow(0, 0, rows);
            gemm_into(h, w.t(), logits);
            check(auroraCrossEntropyForwardBackward(
                logits.data_ptr(), ids.data_ptr<int64_t>() + start, losses.data_ptr<float>() + start,
                back ? logits.data_ptr() : nullptr, blas_type(x), rows, vocab, ignore,
                float(smoothing), 1.f, back, stream()));
            if (back) {
                logits.mul_(scale);
                if (dx.defined())
                    gemm_into(logits, w, dx.narrow(0, start, rows));
                if (dw.defined())
                    gemm_into(logits.t(), h, dw, 1.f, start ? 1.f : 0.f);
            }
        }
        return back ? Tensor() : losses.sum() / valid;
    }
    static Tensor forward(Context *ctx, Tensor x, Tensor w, Tensor ids, int64_t ignore,
                          double smoothing, int64_t chunk) {
        ctx->save_for_backward({x, w, ids});
        ctx->saved_data["ignore"] = ignore;
        ctx->saved_data["smoothing"] = smoothing;
        ctx->saved_data["chunk"] = chunk;
        return run(x, w, ids, ignore, smoothing, chunk, {}, {}, {});
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto x = saved[0], w = saved[1], ids = saved[2];
        auto dx = ctx->needs_input_grad(0) ? at::empty_like(x) : Tensor();
        auto dw = ctx->needs_input_grad(1) ? at::empty_like(w) : Tensor();
        if (!x.size(0) && dw.defined())
            dw.zero_();
        run(x, w, ids, ctx->saved_data["ignore"].toInt(), ctx->saved_data["smoothing"].toDouble(),
            ctx->saved_data["chunk"].toInt(), grads[0], dx, dw);
        return {dx, dw, Tensor(), Tensor(), Tensor(), Tensor()};
    }
};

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
    return ChunkedCE::apply(hidden.to(dt).contiguous(), weight.to(dt).contiguous(),
                            targets.contiguous(), ignore, smoothing, chunk);
}

TORCH_LIBRARY(torch_aurora, m) {
    m.def("fused_rope(Tensor x, Tensor cos, Tensor sin, bool interleaved=False, bool bshd=False) -> Tensor",
          fused_rope);
    m.def("fused_swiglu(Tensor gate, Tensor up) -> Tensor",
          [](Tensor gate, Tensor up) { return SwiGLU::apply(gate, up); });
    m.def("chunked_cross_entropy(Tensor hidden, Tensor weight, Tensor targets, int ignore_index=-100, "
          "float label_smoothing=0., int chunk_size=1024) -> Tensor", chunked_cross_entropy);
}

struct FusedRmsNorm : torch::autograd::Function<FusedRmsNorm> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static Tensor forward(Context *ctx, Tensor x, Opt weight, double eps) {
        auto xc = x.contiguous();
        auto wc = weight ? weight->contiguous() : Tensor();
        int64_t cols = xc.size(-1);
        int64_t rows = xc.numel() / cols;
        auto out = make(xc.sizes(), xc.scalar_type());
        auto rstd = make({rows}, at::kFloat);
        check(auroraRmsNormForward(xc.data_ptr(), wc.defined() ? wc.data_ptr() : nullptr,
                                   out.data_ptr(), rstd.data_ptr<float>(), blas_type(xc), rows,
                                   cols, float(eps), stream()));
        ctx->save_for_backward({xc, wc, rstd});
        return out;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto xc = saved[0], wc = saved[1], rstd = saved[2];
        int64_t cols = xc.size(-1);
        int64_t rows = xc.numel() / cols;
        auto dy = grads[0].contiguous();
        auto dx = make(xc.sizes(), xc.scalar_type());
        auto dw_f32 = (wc.defined() && ctx->needs_input_grad(1)) ? make({cols}, at::kFloat) : Tensor();
        check(auroraRmsNormBackward(dy.data_ptr(), xc.data_ptr(),
                                    wc.defined() ? wc.data_ptr() : nullptr, rstd.data_ptr<float>(),
                                    dx.data_ptr(),
                                    dw_f32.defined() ? dw_f32.data_ptr<float>() : nullptr,
                                    blas_type(xc), rows, cols, stream()));
        auto dw = dw_f32.defined() ? dw_f32.to(wc.scalar_type()) : Tensor();
        return {dx, dw, Tensor()};
    }
};

struct FusedCrossEntropy : torch::autograd::Function<FusedCrossEntropy> {
    using Context = torch::autograd::AutogradContext;
    using Tensors = torch::autograd::variable_list;
    static Tensor forward(Context *ctx, Tensor logits, Tensor target, int64_t reduction,
                          int64_t ignore_index, double label_smoothing) {
        auto xc = logits.contiguous();
        auto tc = target.contiguous();
        int64_t rows = xc.size(0), vocab = xc.size(1);
        auto losses = make({rows}, at::kFloat);
        check(auroraCrossEntropyForwardBackward(
            xc.data_ptr(), tc.data_ptr<int64_t>(), losses.data_ptr<float>(), nullptr,
            blas_type(xc), rows, vocab, ignore_index, float(label_smoothing), 1.0f, 0, stream()));
        auto loss_type = at::autocast::is_autocast_enabled(key) ? at::kFloat : xc.scalar_type();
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
        int64_t rows = xc.size(0), vocab = xc.size(1);
        auto dlogits = make(xc.sizes(), xc.scalar_type());
        auto dummy_losses = make({rows}, at::kFloat);
        check(auroraCrossEntropyForwardBackward(
            xc.data_ptr(), tc.data_ptr<int64_t>(), dummy_losses.data_ptr<float>(),
            dlogits.data_ptr(), blas_type(xc), rows, vocab, ignore_index, float(label_smoothing),
            1.0f, 1, stream()));
        auto g = grads[0].to(at::kFloat);
        if (reduction == 0)
            dlogits.mul_(g.unsqueeze(1));
        else if (reduction == 1)
            dlogits.mul_(at::where(valid.gt(0), g / valid, at::zeros_like(valid)));
        else
            dlogits.mul_(g);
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
    float lr = s[6].isTensor() ? s[6].toTensor().item<float>() : float(s[6].toDouble());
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
    if (found_inf.defined() && found_inf.item<float>() != 0.0f) {
        s.clear();
        return;
    }
    float gscale = maximize ? -1.0f : 1.0f;
    if (grad_scale.defined())
        gscale /= grad_scale.item<float>();
    // Fetch all step counters in a single tiny D2H transfer instead of N syncs.
    auto steps_cpu = at::stack(state_steps).to(at::kCPU, at::kFloat).contiguous();
    const float *step_ptr = steps_cpu.data_ptr<float>();
    for (size_t i = 0; i < params.size(); ++i) {
        auto &p = params[i];
        auto &g = grads[i];
        auto &m = exp_avgs[i];
        auto &v = exp_avg_sqs[i];
        float step = step_ptr[i];
        if (!p.numel())
            continue;
        double bc1 = 1.0 - std::pow(beta1, double(step));
        double bc2 = 1.0 - std::pow(beta2, double(step));
        bool fast = p.is_contiguous() && g.is_contiguous() && m.is_contiguous() &&
                    v.is_contiguous() && m.scalar_type() == at::kFloat &&
                    v.scalar_type() == at::kFloat &&
                    (p.scalar_type() == at::kFloat || p.scalar_type() == at::kHalf ||
                     p.scalar_type() == at::kBFloat16) &&
                    (g.scalar_type() == at::kFloat || g.scalar_type() == at::kHalf ||
                     g.scalar_type() == at::kBFloat16);
        if (fast) {
            check(auroraAdamWStep(p.data_ptr(), g.data_ptr(), m.data_ptr<float>(),
                                  v.data_ptr<float>(), nullptr, blas_type(p), blas_type(g),
                                  p.numel(), lr, float(beta1), float(beta2), float(eps),
                                  float(weight_decay), float(bc1), float(bc2), gscale, stream()));
        } else {
            auto gf = g.to(at::kFloat);
            if (gscale != 1.0f)
                gf = gf * gscale;
            if (weight_decay != 0.0)
                p.mul_(1.0 - double(lr) * weight_decay);
            m.lerp_(gf.to(m.scalar_type()), 1.0 - beta1);
            v.mul_(beta2).addcmul_(gf.to(v.scalar_type()), gf.to(v.scalar_type()), 1.0 - beta2);
            auto denom = (v.to(at::kFloat).sqrt() / std::sqrt(bc2)).add_(eps);
            p.addcdiv_(m.to(p.scalar_type()), denom.to(p.scalar_type()), -double(lr) / bc1);
        }
    }
    s.clear();
}
#endif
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
    static Tensor forward(Context *ctx, Tensor q, Tensor k, Tensor v, double scale, bool causal) {
        auto out = at::empty_like(q);
        auto lse = make(q.sizes().slice(0, 3), at::kFloat);
        check(auroraFlashAttentionForward(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                                          lse.data_ptr<float>(), blas_type(q), q.size(0), q.size(1),
                                          k.size(1), q.size(2), k.size(2), q.size(3), scale, causal,
                                          stream()));
        ctx->save_for_backward({q, k, v, out, lse});
        ctx->saved_data["scale"] = scale;
        ctx->saved_data["causal"] = causal;
        return out;
    }
    static Tensors backward(Context *ctx, Tensors grads) {
        auto saved = ctx->get_saved_variables();
        auto q = saved[0], k = saved[1], v = saved[2], out = saved[3], lse = saved[4];
        auto dq = at::empty_like(q), dk = at::empty_like(k), dv = at::empty_like(v);
        auto dy = grads[0].contiguous();
        check(auroraFlashAttentionBackward(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), dy.data_ptr(),
            lse.data_ptr<float>(), dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), blas_type(q), q.size(0),
            q.size(1), k.size(1), q.size(2), k.size(2), q.size(3), ctx->saved_data["scale"].toDouble(),
            ctx->saved_data["causal"].toBool(), stream()));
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
    m.impl("view", at::native::view);
    m.impl("as_strided", at::native::as_strided_tensorimpl);
    m.impl("_reshape_alias", at::native::_reshape_alias);
    m.impl("resize_", resize);
    m.impl("_copy_from", copy_to);
    m.impl("_copy_from_and_resize", [](const Tensor &a, const Tensor &b) {
        b.resize_(a.sizes());
        return copy_to(a, b);
    });
    m.impl("cat", ta::cat);
    for (auto name : {"_foreach_norm.Scalar", "_foreach_mul_.Scalar", "_foreach_mul_.Tensor",
                      "_foreach_add_.Scalar", "_foreach_sub_.Scalar", "_foreach_zero_"})
        BOX(name, foreach_op);
    m.impl("cumsum", cumulative);
    for (auto name : {"mm", "bmm", "addmm", "baddbmm"})
        BOX(name, gemm);
    for (auto name : {"index_select", "index.Tensor", "embedding", "embedding_dense_backward"})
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
                      "sum", "sum.dim_IntList", "mean", "mean.dim", "amax", "amin", "max.dim",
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
    for (auto name : {"isnan", "isinf", "isfinite", "maximum", "minimum"})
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
