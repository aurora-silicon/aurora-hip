// Optional low-precision linear, routed expert and optimizer bindings.
// Keep registrations with their implementations so each SDK library can
// be omitted without changing registration of the core ATen backend.
#include "op_utils.hpp"
#include <ATen/autocast_mode.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include <cstdlib>
#ifdef AURORA_HAS_TRAIN_LIB
#include <aurora/train.h>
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

namespace ta {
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

TORCH_LIBRARY_FRAGMENT(torch_aurora, m) {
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
}
#endif
} // namespace ta
