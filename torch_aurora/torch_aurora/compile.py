"""AOTAutograd FX fusion for Aurora HIP.

A group has one iteration space, with optional last-axis reductions. Its
external users include tensors saved by AOT for the backward graph. Emit
those as additional stores, leaving views, RNG and native operators in FX.
"""

from __future__ import annotations

import math
import operator
import sys
from functools import partial

import torch
from torch import fx

from . import _C, _compiler_ops, _compile_training

_stats = {
    "fused_graphs": 0,
    "fused_kernels_compiled": 0,
    "cache_hits": 0,
    "ops_fused": 0,
    "graph_captures": 0,
    "graph_replays": 0,
}
_cache = {}
_types = {
    torch.float32: "float",
    torch.float16: "_Float16",
    torch.bfloat16: "unsigned short",
    torch.bool: "unsigned char",
}
_reductions = {"sum", "mean", "amax", "amin"}
_binary = {"mul": "*", "div": "/", "gt": ">", "lt": "<", "ge": ">=", "le": "<=", "eq": "==", "ne": "!="}
_unary = {
    "neg": "-{a}",
    "abs": "fabsf({a})",
    "exp": "expf({a})",
    "expm1": "expm1f({a})",
    "log": "logf({a})",
    "log1p": "log1pf({a})",
    "sqrt": "sqrtf({a})",
    "rsqrt": "rsqrtf({a})",
    "sin": "sinf({a})",
    "cos": "cosf({a})",
    "tanh": "tanhf({a})",
    "sigmoid": "sig({a})",
    "silu": "{a} / (1.f + expf(-{a}))",
    "relu": "{a} < 0.f ? 0.f : {a}",
    "square": "{a}*{a}",
    "reciprocal": "1.f/{a}",
    "_to_copy": "{a}",
    "sign": "float(({a}>0.f)-({a}<0.f))",
    "sgn": "float(({a}>0.f)-({a}<0.f))",
}

_prelude = """
using I = long long;
// Match aten_kernels.cu on negative bases and integral exponents.
__device__ inline float power(float a, float b) {
    return b == 2.f ? a*a : powf(fabsf(a), b) * (a < 0.f ?
        (b != floorf(b) ? __uint_as_float(0x7fc00000u) : ((int)b & 1 ? -1.f : 1.f)) : 1.f);
}
__device__ inline float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float from_bf(unsigned short x) { return __uint_as_float(unsigned(x)<<16); }
__device__ inline unsigned short bf(float x) {
    unsigned u = __float_as_uint(x);
    return (u & 0x7fffffff) > 0x7f800000 ? 0x7fc0 : (u + 32767 + ((u>>16)&1)) >> 16;
}
__device__ inline float hi(float a, float b) { return (isnan(a) || isnan(b)) ? a+b : fmaxf(a,b); }
__device__ inline float lo(float a, float b) { return (isnan(a) || isnan(b)) ? a+b : fminf(a,b); }
"""


def compile_stats():
    """Snapshot of process-wide graph, op and kernel reuse counters."""
    return {**_stats, **_C.jit_cache_stats()}


def compile(model, **kwargs):
    return torch.compile(model, backend="aurora", **kwargs)


def register_compile_backend():
    from torch._dynamo.backends.registry import register_backend

    _compiler_ops.register_compiler_ops()
    if not getattr(aurora_backend, "_registered", False):
        aurora_backend._dynamo_backend_init = _native_boundaries
        register_backend(compiler_fn=aurora_backend, name="aurora")
        aurora_backend._registered = True


def _aurora_trace(tx, x):
    return (
        getattr(tx.output.compiler_fn, "compiler_fn", None) is aurora_backend
        and getattr(getattr(x, "device", None), "type", None) == "aurora"
    )


def _has_aurora_arg(tx, args, kwargs):
    for v in (*args, *kwargs.values()):
        if _aurora_trace(tx, v):
            return True
    return False


def _native_boundaries():
    # AutogradPrivateUse1 executes before FakeTensor dispatch. Unsupported fused
    # kernels dereference real device storage, so break *before* fake execution.
    # Compiler-native ops under torch.ops.aurora have Fake/Meta + AOTAutograd
    # registrations; redirect legacy torch_aurora::* calls to them when ready.
    from torch._dynamo.variables.functions import UserFunctionVariable
    from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

    _compiler_ops.register_compiler_ops()

    def native(self, tx, *args, **kwargs):
        if _has_aurora_arg(tx, args, kwargs):
            raise torch._dynamo.exc.Unsupported("Native Aurora autograd kernel")

    def make_redirect(op_name):
        target = getattr(torch.ops.aurora, op_name)

        def redirect(self, tx, *args, **kwargs):
            if _has_aurora_arg(tx, args, kwargs):
                return TorchInGraphFunctionVariable(target).call_function(
                    tx, list(args), kwargs
                )
            return None

        return redirect

    def inline_aurora(fn):
        # Dynamo's handler table is process-wide. Inline the lowering only
        # for this backend and device. Other traces keep their usual rules.
        def redirect(self, tx, *args, **kwargs):
            if _has_aurora_arg(tx, args, kwargs):
                return UserFunctionVariable(fn).call_function(tx, list(args), kwargs)
            return None

        return redirect

    handlers = TorchInGraphFunctionVariable._get_handlers()
    F = torch.nn.functional
    for op, fn in (
        (F.cross_entropy, _compile_training.cross_entropy),
        (F.scaled_dot_product_attention, _compile_training.scaled_dot_product_attention),
        (F.rms_norm, _compile_training.rms_norm),
        (torch.rms_norm, _compile_training.rms_norm),
        (torch.ops.aten.rms_norm, _compile_training.rms_norm),
        (torch.ops.aten.cross_entropy_loss, _compile_training.cross_entropy_loss),
        (torch.ops.aten.scaled_dot_product_attention, _compile_training.scaled_dot_product_attention),
    ):
        handler = inline_aurora(fn)
        handlers.setdefault(op, handler)
        if isinstance(op, torch._ops.OpOverloadPacket):
            handlers.setdefault(op.default, handler)
    for name in (
        "fused_rope",
        "fused_swiglu",
        "chunked_cross_entropy",
        "moe_swiglu",
        "qlora_linear",
        "flash_attn_varlen",
        "flash_attn_window",
    ):
        op = getattr(_C, name, None)
        if op is not None:
            handler = (
                make_redirect(name)
                if name in _compiler_ops.COMPILER_OP_NAMES
                and _compiler_ops.has_compiler_op(name)
                else native
            )
            handlers.setdefault(op, handler)
            handlers.setdefault(op.default, handler)

    # LoRA is registered directly under aurora, without a pybind alias.
    lora = getattr(torch.ops.aurora, "lora_linear", None)
    if isinstance(lora, torch._ops.OpOverloadPacket):
        handlers.setdefault(lora, native)
        handlers.setdefault(lora.default, native)

    initialize = getattr(aurora_backend, "training_init", None)
    if initialize is not None:
        initialize(_aurora_trace)


def _native_lora(gm):
    """Recognize an isolated bias-free linear plus a low-rank update.

    The native kernel rounds the base before accumulating the update in
    FP32. Leave the choice explicit, especially for BF16 training.
    """
    op = getattr(torch.ops.aurora, "lora_linear", None)
    nodes = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
    if op is None or len(nodes) not in (4, 5) or any(n.op != "call_function" for n in nodes):
        return False

    def binary(node, *targets):
        return (
            isinstance(node, fx.Node) and node.target in targets
            and len(node.args) == 2 and not node.kwargs
        )

    def linear(node):
        return (
            isinstance(node, fx.Node) and node.target == torch.nn.functional.linear
            and (len(node.args) == 2 or (len(node.args) == 3 and node.args[2] is None))
            and not node.kwargs and len(node.users) == 1
        )

    add = nodes[-1]
    if not binary(add, operator.add, torch.add):
        return False
    base, update = add.args
    if not linear(base) or not linear(update):
        return False
    x, w = base.args[:2]
    mid, b = update.args[:2]
    scale = 1.0
    scaled = binary(mid, operator.mul, torch.mul)
    if len(nodes) != 4 + int(scaled):
        return False
    if scaled:
        if len(mid.users) != 1:
            return False
        mid, scale = mid.args
        if type(scale) not in (float, int) or not math.isfinite(scale) or not scale:
            return False
    if not linear(mid) or mid.args[0] is not x:
        return False
    a = mid.args[1]
    inputs = (x, w, a, b)
    if any(not isinstance(n, fx.Node) or n.op != "placeholder" for n in inputs):
        return False
    tx, tw, ta, tb, out = values = [n.meta.get("example_value") for n in (*inputs, add)]
    if any(
        not isinstance(t, torch.Tensor) or t.device.type != "aurora"
        or t.dtype not in (torch.float32, torch.bfloat16)
        or t.dtype != tx.dtype or t.device != tx.device or t.layout != torch.strided
        or any(isinstance(d, torch.SymInt) for d in t.shape) or not t.numel()
        for t in values
    ):
        return False
    # In particular, reject broadcast residuals and preserve all users
    # of an intermediate projection (including auxiliary losses).
    if (not out.requires_grad or tx.ndim < 1 or any(t.ndim != 2 for t in (tw, ta, tb))
            or tb.shape != (tw.shape[0], ta.shape[0]) or tw.shape[1] != ta.shape[1]):
        return False
    add.target = op.default
    add.args = (x, w, None, a, b, float(scale))
    for n in reversed(nodes[:-1]):
        gm.graph.erase_node(n)
    gm.recompile()
    return True


def _rewrite_native_swiglu(gm):
    """Rewrite eligible FP32 SwiGLU patterns to compiler-native ``aurora::fused_swiglu``.

    Unlike the legacy isolated-graph fallback, the rewritten graph continues
    through AOTAutograd so surrounding ops still fuse and HIP graph capture
    remains available. Low precision keeps the eager rounding boundary between
    SiLU and multiplication.
    """
    if not _compiler_ops.has_compiler_op("fused_swiglu"):
        return False
    target_op = torch.ops.aurora.fused_swiglu.default
    rewritten = False
    for mul in list(gm.graph.nodes):
        if (
            mul.op != "call_function"
            or mul.target not in (operator.mul, torch.mul)
            or len(mul.args) != 2
            or mul.kwargs
            or not getattr(mul.meta.get("example_value"), "requires_grad", False)
        ):
            continue
        lhs, rhs = mul.args
        silu = up = None
        for cand, other in ((lhs, rhs), (rhs, lhs)):
            if (
                isinstance(cand, fx.Node)
                and cand.op == "call_function"
                and cand.target == torch.nn.functional.silu
                and len(cand.args) == 1
                and cand.kwargs.get("inplace", False) is False
                and len(cand.users) == 1
                and isinstance(other, fx.Node)
                and other is not cand
            ):
                silu, up = cand, other
                break
        if silu is None:
            continue
        # Delaying the read of gate past a mutation (including via an
        # alias) changes the result. Only cross the pure up projection.
        between = silu.next
        if between is not mul and not (
            between.op == "call_function"
            and between.target == torch.nn.functional.linear
            and between.next is mul
        ):
            continue
        gate = silu.args[0]
        if not isinstance(gate, fx.Node):
            continue
        g, u = (n.meta.get("example_value") for n in (gate, up))
        if any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "aurora"
            or t.dtype != torch.float32
            or t.layout != torch.strided
            or any(isinstance(d, torch.SymInt) for d in t.shape)
            or not t.is_contiguous()
            for t in (g, u)
        ):
            continue
        if g.device != u.device or g.shape != u.shape:
            continue
        mul.target = target_op
        mul.args = (gate, up)
        gm.graph.erase_node(silu)
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


def _native_swiglu(gm):
    """Legacy fallback for isolated SwiGLU when compiler-native schemas are absent."""
    op = getattr(_C, "fused_swiglu", None)
    if op is None:
        return False
    nodes = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
    if any(n.op != "call_function" for n in nodes):
        return False
    core = [n for n in nodes if n.target != torch.nn.functional.linear]
    if len(core) != 2:
        return False
    silu, mul = core
    if (
        silu.target != torch.nn.functional.silu
        or len(silu.args) != 1
        or silu.kwargs.get("inplace", False) is not False
        or len(silu.users) != 1
        or mul.target not in (operator.mul, torch.mul)
        or len(mul.args) != 2
        or mul.kwargs
        or mul.args[0] is not silu
        or not getattr(mul.meta.get("example_value"), "requires_grad", False)
    ):
        return False
    gate, up = silu.args[0], mul.args[1]
    if not isinstance(up, fx.Node) or up is silu:
        return False
    g, u = (n.meta.get("example_value") for n in (gate, up))
    if any(
        not isinstance(t, torch.Tensor)
        or t.device.type != "aurora"
        or t.dtype != torch.float32
        or t.layout != torch.strided
        or any(isinstance(d, torch.SymInt) for d in t.shape)
        or not t.is_contiguous()
        for t in (g, u)
    ):
        return False
    if g.device != u.device or g.shape != u.shape:
        return False
    mul.target = op.default
    mul.args = (gate, up)
    gm.graph.erase_node(silu)
    gm.recompile()
    return True


def aurora_backend(gm, example_inputs, options=None, mode=None, **kwargs):
    from torch._dynamo.backends.common import aot_autograd

    options = options or {}
    config = sys.modules.get("torch._inductor.config")
    default = mode == "reduce-overhead" or getattr(getattr(config, "triton", None), "cudagraphs", False)
    capture = options.get("cudagraphs", options.get("triton.cudagraphs", default))
    if options.get("native_lora", False) and not capture and _native_lora(gm):
        return gm.forward
    if options.get("native_swiglu", False):
        if _compiler_ops.has_compiler_op("fused_swiglu"):
            _rewrite_native_swiglu(gm)
        elif not capture and _native_swiglu(gm):
            return gm.forward
    # A separate low-rank projection can share its input with a native
    # sibling projection across a graph break. AOT would accumulate the base
    # and adapter gradients first, reordering BF16 adds across that boundary.
    for n in gm.graph.nodes:
        if (
            n.op == "placeholder"
            and len(n.users) == 2
            and getattr(n.meta.get("example_value"), "requires_grad", False)
            and any(u.target == torch.nn.functional.linear for u in n.users)
            and any(
                u.target == "to" and any(v.target == torch.nn.functional.linear for v in u.users)
                for u in n.users
            )
        ):
            return gm.forward
    lower = partial(_lower, capture=True) if capture else _lower
    return aot_autograd(fw_compiler=lower, bw_compiler=lower, inference_compiler=lower)(gm, example_inputs)


def _capturable_tensor(x):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "aurora"
        and not any(isinstance(d, torch.SymInt) for d in x.shape)
    )


def _capturable_val(x):
    if isinstance(x, (tuple, list)):
        return bool(x) and all(t is None or _capturable_tensor(t) for t in x)
    return _capturable_tensor(x)


def _capturable(nodes):
    # AOT graphs are flat. RNG, host transfers and data-dependent operators
    # cannot safely repeat the same recorded stream of device commands.
    for n in nodes:
        if n.op == "output":
            continue
        if n.op == "call_function":
            if n.target is operator.getitem:
                if not _capturable_tensor(_val(n)):
                    return False
                continue
            if not isinstance(n.target, torch._ops.OpOverload):
                return False
            op = n.target
            name = op._schema.name
            if (
                not (name.startswith("aten::") or name in _compiler_ops.CAPTURABLE_AURORA_OPS)
                or op._schema.is_mutable
                or torch.Tag.nondeterministic_seeded in op.tags
                or torch.Tag.dynamic_output_shape in op.tags
                or torch.Tag.data_dependent_output in op.tags
                or _op(n) in {"item", "_local_scalar_dense", "as_strided", "set_", "record_stream"}
            ):
                return False
            if not _capturable_val(_val(n)):
                return False
        elif n.op == "placeholder":
            if not _capturable_tensor(_val(n)):
                return False
        else:
            return False
    return True


def _replay(fn):
    """Warm two real calls, then capture once per boxed AOT forward/backward."""
    warmups = 0
    signature = static = outputs = graph = None
    disabled = False

    def run(*args):
        nonlocal warmups, signature, static, outputs, graph, disabled
        if disabled or not args:
            return fn(*args)
        key = (
            torch.aurora.current_stream().stream_id,
            tuple((x.shape, x.stride(), x.dtype, x.device) for x in args),
        )
        if signature is not None and signature != key:
            return fn(*args)
        if warmups < 2:
            signature = key
            fallbacks = _C.cpu_fallback_count()
            result = fn(*args)
            warmups += 1
            if _C.cpu_fallback_count() != fallbacks:
                disabled = True
            # The AOT epilogue can save a weight transpose or a detach of
            # another output. Remember those relationships across replays.
            seen = {x.untyped_storage()._cdata: x for x in args}
            for x in result:
                if x is None:
                    continue
                if not isinstance(x, torch.Tensor) or x.device.type != "aurora":
                    disabled = True
                    break
                base = seen.setdefault(x.untyped_storage()._cdata, x)
                if x.dtype != base.dtype or x.is_conj() or x.is_neg():
                    disabled = True
                    break
                if (
                    base is not x
                    and not any(base is a for a in args)
                    and (x.shape, x.stride(), x.storage_offset())
                    != (base.shape, base.stride(), base.storage_offset())
                ):
                    disabled = True
                    break
            return result

        if graph is None:
            static = tuple(x.detach().clone() for x in args)
            if any(x.stride() != y.stride() for x, y in zip(static, args)):
                disabled = True
                static = None
                return fn(*args)
            candidate = torch.aurora.Graph()
            try:
                with torch.aurora.graph(candidate):
                    result = fn(*static)
            except RuntimeError:
                disabled = True
                static = None
                return fn(*args)
            graph = candidate
            owners = {x.untyped_storage()._cdata: i for i, x in enumerate(static)}
            outputs = []
            for x in result:
                if x is None:
                    outputs.append((None, None))
                    continue
                owner = owners.setdefault(x.untyped_storage()._cdata, len(static) + len(outputs))
                outputs.append((owner, x))
            _stats["graph_captures"] += 1
        else:
            for dst, src in zip(static, args):
                dst.copy_(src)
        graph.replay()
        _stats["graph_replays"] += 1
        # The caller may keep several forwards live before invoking backward.
        values = []
        for owner, x in outputs:
            if owner is None:
                value = None
            elif owner < len(args):
                value = args[owner]
                if x is not static[owner]:
                    value = value.as_strided(x.shape, x.stride(), value.storage_offset() + x.storage_offset())
            elif owner == len(args) + len(values):
                value = x.clone()
            else:
                value = values[owner - len(args)].detach()
            values.append(value)
        return tuple(values)

    return run


def _literal(value):
    v = float(value)
    if math.isnan(v):
        return "__uint_as_float(0x7fc00000u)"
    if math.isinf(v):
        return ("-" if v < 0 else "") + "__uint_as_float(0x7f800000u)"
    return f"({v!r}f)"


def _op(node):
    return node.target._schema.name.split("::")[1]


def _expression(node, names, exponent=None):
    """Map a functional ATen schema to an FP32 expression or decline it."""
    op = _op(node)
    args = node.args

    def arg(i, default=None):
        x = args[i] if i < len(args) else default
        return names[x] if isinstance(x, fx.Node) else _literal(x)

    a = arg(0)
    if op in _unary:
        if op == "_to_copy" and (
            node.kwargs.keys() - {"dtype", "device", "non_blocking", "layout", "memory_format"}
            or node.kwargs.get("layout") not in (None, torch.strided)
            or node.kwargs.get("memory_format") not in (None, torch.preserve_format, torch.contiguous_format)
        ):
            return None
        return _unary[op].format(a=a)
    if op in ("clamp", "clamp_min", "clamp_max"):
        lower = args[1] if len(args) > 1 and op != "clamp_max" else None
        upper = args[1] if op == "clamp_max" else args[2] if len(args) > 2 else None
        if lower is not None:
            a = f"hi({a},{arg(1)})"
        if upper is not None:
            a = f"lo({a},{arg(1 if op == 'clamp_max' else 2)})"
        return a
    if op in ("gelu", "gelu_backward"):
        x = a if op == "gelu" else arg(1)
        if node.kwargs.get("approximate") == "tanh":
            h = f"tanhf(0.79788456f*({x}+0.044715f*{x}*{x}*{x}))"
            d = f"0.79788456f*(1.f+0.134145f*{x}*{x})*(1.f-{h}*{h})"
        else:
            h = f"erff(0.70710678f*{x})"
            d = f"0.79788456f*expf(-0.5f*{x}*{x})"
        extra = "" if op == "gelu" else f"+{x}*{d}"
        return f"0.5f*{a}*(1.f+{h}{extra})"
    if op in ("softplus", "softplus_backward"):
        i = 1 if op == "softplus" else 2
        beta, threshold = arg(i, 1), arg(i + 1, 20)
        z = f"({arg(i - 1)}*{beta})"
        small = f"(fmaxf({z},0.f)+log1pf(expf(-fabsf({z}))))/{beta}" if i == 1 else f"{a}*sig({z})"
        return f"{z}>{threshold} ? {a} : {small}"
    if len(args) < 2:
        return None
    b = arg(1)
    if op in _binary:
        if node.kwargs.get("rounding_mode") is not None:
            return None
        return f"{a} {_binary[op]} {b}"
    if op in ("add", "sub", "rsub"):
        if op == "rsub":
            a, b = b, a
        alpha = _literal(node.kwargs.get("alpha", 1))
        return f"{a} {'+' if op == 'add' else '-'} {alpha}*{b}"
    if op == "where":
        return f"{a} ? {b} : {arg(2)}"
    if op == "pow":
        if not isinstance(args[1], fx.Node) and args[1] == 2:
            return f"{a}*{a}"
        return f"power({a},{exponent or b})"
    if op == "threshold_backward":
        return f"{b}<={arg(2)} ? 0.f : {a}"
    return {
        "maximum": f"hi({a},{b})",
        "minimum": f"lo({a},{b})",
        "silu_backward": f"{a}*sig({b})*(1.f+{b}*(1.f-sig({b})))",
        "sigmoid_backward": f"{a}*{b}*(1.f-{b})",
        "tanh_backward": f"{a}*(1.f-{b}*{b})",
    }.get(op)


def _val(n):
    return n.meta.get("val")


def _shape(n):
    # Do not specialize symbolic dimensions by coercing SymInt to int.
    return tuple(map(str, _val(n).shape))


def _supported(n):
    if n.op != "call_function" or not isinstance(n.target, torch._ops.OpOverload):
        return False
    schema = n.target._schema
    if not schema.name.startswith("aten::") or schema.is_mutable:
        return False
    for t in [n, *n.all_input_nodes]:
        x = _val(t)
        if not isinstance(x, torch.Tensor) or x.device.type != "aurora" or x.dtype not in _types:
            return False
    if not n.all_input_nodes:
        return False
    op = _op(n)
    # Aurora pointwise ops allocate dense outputs even for permuted inputs.
    # A cast alone can preserve its input strides, so leave that allocation
    # to ATen if a strided tensor enters the group through a cast.
    if op == "_to_copy" and not _val(n).is_contiguous():
        return False
    if op in _reductions:
        rank = _val(n.args[0]).ndim
        # Keep the eager division boundary for non-binary reciprocals. A
        # fused multiply-add with epsilon can otherwise change RMSNorm.
        if op == "mean" and rank:
            width = _val(n.args[0]).shape[-1]
            if isinstance(width, torch.SymInt) or width & (width - 1):
                return False
        return (
            rank > 0
            and len(n.args) >= 2
            and isinstance(n.args[1], (tuple, list))
            and list(n.args[1]) in ([-1], [rank - 1])
            and _val(n.args[0]).dtype != torch.bool
        )
    if op == "div" and isinstance(n.args[1], (int, float)) and math.frexp(n.args[1])[0] not in (-0.5, 0.5):
        # A constant reciprocal can round differently from ATen's runtime divide.
        return False
    if op not in (
        *_unary,
        *_binary,
        "add",
        "sub",
        "rsub",
        "clamp",
        "clamp_min",
        "clamp_max",
        "where",
        "pow",
        "maximum",
        "minimum",
        "softplus",
        "softplus_backward",
        "gelu",
        "gelu_backward",
        "silu_backward",
        "threshold_backward",
        "sigmoid_backward",
        "tanh_backward",
    ):
        return False
    if any(_val(t).dtype == torch.bool for t in n.all_input_nodes) and op not in ("where", "_to_copy"):
        return False
    if not all(x is None or isinstance(x, (float, int, fx.Node)) for x in n.args):
        return False
    if not isinstance(n.kwargs.get("alpha", 1), (float, int)):
        return False
    return _expression(n, dict.fromkeys(n.all_input_nodes, "x")) is not None


def _groups(nodes):
    group = []
    full = ()
    row = False
    for n in nodes:
        ok = _supported(n)
        reduction = ok and _op(n) in _reductions
        shape = _shape(n.args[0] if reduction else n) if ok else None
        if group and (
            not ok
            or (shape != full and not (row and not reduction and shape == full[:-1] + ("1",)))
            or len(group) >= 24
        ):
            yield group
            group, row = [], False
        if ok:
            if not group:
                full = shape
            group.append(n)
            row |= reduction
            if reduction and len(_shape(n)) != len(full):
                yield group
                group, row = [], False
    if group:
        yield group


def _read(expr, dtype):
    return f"from_bf({expr})" if dtype == torch.bfloat16 else f"float({expr})"


def _write(expr, dtype):
    if dtype == torch.bfloat16:
        return f"bf({expr})"
    if dtype == torch.bool:
        return f"({expr})!=0.f"
    return f"({_types[dtype]})({expr})"


def _rounded(expr, dtype):
    # Preserve eager rounding at intermediate stores and explicit cast boundaries.
    if dtype == torch.float32:
        return expr
    return _read(_write(expr, dtype), dtype)


def _index(t, shape, scalars, fixed):
    """Use flat addressing for common forms, including expanded gradients."""
    if t.is_contiguous() and tuple(t.shape) == shape:
        return "i"
    if t.numel() == 1:
        return "0"
    strides = [0] * (len(shape) - t.ndim) + [s if d != 1 else 0 for d, s in zip(t.shape, t.stride())]
    # Static inner sizes let the translator turn expensive 64-bit division
    # and remainder into shifts/masks. The outer batch never enters the key.
    width = shape[-1] if fixed else "W"
    if strides[-1] == 1 and not any(strides[:-1]):
        return f"(i%{width})"
    if not strides[-1] and tuple(t.shape[:-1]) == shape[:-1]:
        step = 1
        for size, stride in zip(reversed(shape[:-1]), reversed(strides[:-1])):
            if size != 1 and stride != step:
                break
            step *= size
        else:
            return f"(i/{width})"
    terms = []

    def parameter(value):
        if fixed:
            return str(value)
        scalars.append(value)
        return f"s{len(scalars)}"

    step = 1
    for axis in reversed(range(len(shape))):
        if strides[axis]:
            coord = "i" if axis == len(shape) - 1 else f"(i/{parameter(step)})"
            if axis:
                coord = f"({coord}%{parameter(shape[axis])})"
            terms.append(f"{coord}*{parameter(strides[axis])}")
        step *= shape[axis]
    return "+".join(terms) or "0"


def _combine(op, a, b):
    if op in ("amax", "amin"):
        return f"{'hi' if op == 'amax' else 'lo'}({a},{b})"
    return f"{a}+{b}"


def _source(inputs, group, outputs, indices, lanes, scalar_count, powers):
    """Emit only the dependencies of each pass. Reuse 1 KiB across reductions."""
    names = {n: f"x{i}" for i, n in enumerate([*inputs, *group])}
    pointers = {n: f"p{i}" for i, n in enumerate([*inputs, *outputs])}
    params = [f"{_types[_val(n).dtype]}* {p}" for n, p in pointers.items()]
    params += ["I N", "I W"] + [f"I s{i + 1}" for i in range(scalar_count)]
    exponents = {n: f"e{i}" for i, n in enumerate(powers)}
    params += [f"float {name}" for name in exponents.values()]
    lines = [_prelude, f'extern "C" __global__ void fused({", ".join(params)}) {{', "I tid=threadIdx.x;"]
    # A contracted multiply-add can erase the intermediate FP16 rounding,
    # including ties between adjacent subnormals.
    if any(_val(n).dtype == torch.float16 for n in group):
        lines.insert(2, "#pragma clang fp contract(off)")
    reductions = [n for n in group if _op(n) in _reductions]
    ready = set()
    addresses = dict(zip(inputs, indices))

    def emit(n, seen):
        if n in seen or n in ready:
            return names[n]
        if n in addresses:
            src = f"v{pointers[n]}[lane]" if lanes > 1 else f"{pointers[n]}[{addresses[n]}]"
            expr = _read(src, _val(n).dtype)
        else:
            for arg in n.all_input_nodes:
                emit(arg, seen)
            expr = _rounded(_expression(n, names, exponents.get(n)), _val(n).dtype)
        lines.append(f"float {names[n]} = {expr};")
        seen.add(n)
        return names[n]

    def store(n, index):
        ptr = ("v" if lanes > 1 else "") + pointers[n]
        lines.append(f"{ptr}[{index}] = {_write(names[n], _val(n).dtype)};")

    if reductions:
        lines += ["__shared__ float buf[256];", "for (I r=blockIdx.x; r<N/W; r+=gridDim.x) {", "I base=r*W;"]
        for n in reductions:
            op = _op(n)
            seed = {"amax": _literal(-math.inf), "amin": _literal(math.inf)}.get(op, "0.f")
            acc = "s" + names[n]
            # Eager FP32 statistics use a left fold. A tree can change the
            # following BF16 rounding decision. Stage coalesced loads, then
            # accumulate each tile in order for mixed-precision norms.
            ordered = (
                op in ("sum", "mean")
                and _val(n).dtype == torch.float32
                and any(
                    _val(t).dtype in (torch.float16, torch.bfloat16)
                    or t.target == torch.ops.aten._to_copy.default
                    for t in (*inputs, *group)
                )
            )
            lines.append(f"float {acc}={seed};")
            if ordered:
                lines += ["for(I off=0;off<W;off+=256){", "I i=base+off+tid;", "if(i<base+W){"]
            else:
                lines.append("for (I i=base+tid; i<base+W; i+=256) {")
            seen = set()
            val = emit(n.args[0], seen)
            # Save prologue values while still in registers. AOT backward can
            # need these even if the final result is only a row statistic.
            for out in outputs:
                if out in seen and _shape(out) == _shape(n.args[0]):
                    store(out, "i")
            outputs = [out for out in outputs if out not in seen or _shape(out) != _shape(n.args[0])]
            if ordered:
                lines += [
                    f"buf[tid]={val};",
                    "}",
                    "__syncthreads();",
                    f"if(tid==0) for(int j=0;j<256 && j+off<W;++j) {acc}={acc}+buf[j];",
                    "__syncthreads();",
                    "}",
                    f"if(tid==0) buf[0]={acc};",
                    "__syncthreads();",
                ]
            else:
                lines += [
                    f"{acc}={_combine(op, acc, val)};",
                    "}",
                    f"buf[tid]={acc};",
                    "__syncthreads();",
                    "for(int d=128;d>0;d>>=1){",
                    f"if(tid<d) buf[tid]={_combine(op, 'buf[tid]', 'buf[tid+d]')};",
                    "__syncthreads();",
                    "}",
                ]
            result = "buf[0]/float(W)" if op == "mean" else "buf[0]"
            lines += [f"float {names[n]}={_rounded(result, _val(n).dtype)};", "__syncthreads();"]
            ready.add(n)
        lines += ["if(tid==0){", "I i=base;"]
        seen = set()
        for n in outputs:
            if n in ready or _shape(n) != _shape(reductions[0].args[0]):
                emit(n, seen)
                store(n, "r")
        lines.append("}")
        outputs = [n for n in outputs if n not in ready and _shape(n) == _shape(reductions[0].args[0])]
        lines.append("for(I i=base+tid;i<base+W;i+=256){")
    else:
        lines.append(f"for(I i=I(blockIdx.x)*256+tid;i<N/{lanes};i+=I(gridDim.x)*256){{")
    if lanes > 1:
        dtype = _types[_val(inputs[0]).dtype]
        lines.append(f"typedef {dtype} Pack __attribute__((ext_vector_type({lanes})));")
        for n, p in pointers.items():
            load = f"=((const Pack*){p})[i]" if n in inputs else ""
            lines.append(f"Pack v{p}{load};")
        lines += ["#pragma unroll", f"for (int lane=0;lane<{lanes};++lane) {{"]
    seen = set()
    for n in outputs:
        emit(n, seen)
        store(n, "lane" if lanes > 1 else "i")
    if lanes > 1:
        lines.append("}")
        for n in outputs:
            p = pointers[n]
            lines.append(f"((Pack*){p})[i]=v{p};")
        # Tail lanes share this kernel so changing the batch does not create
        # another specialization when a row statistic is no longer aligned.
        lines += ["}", f"I i=N-N%{lanes}+tid;", "if(blockIdx.x==0 && i<N){"]
        lanes = 1
        seen = set()
        for n in outputs:
            emit(n, seen)
            store(n, "i")
    lines += ["}", "}" if reductions else "", "}"]
    return "\n".join(lines)


def _fusion(inputs, group, outputs):
    reductions = [n for n in group if _op(n) in _reductions]
    full = _shape(reductions[0].args[0] if reductions else group[0])
    result_types = [(_val(n).dtype, _shape(n) != full, len(_shape(n))) for n in outputs]
    # Do not let LLVM strength-reduce pow(x, 1) or pow(x, 3). The eager
    # backward kernel takes a runtime exponent, which has different rounding.
    powers = {
        n: float(n.args[1])
        for n in group
        if _op(n) == "pow" and isinstance(n.args[1], (int, float)) and n.args[1] != 2
    }
    dtypes = {_val(n).dtype for n in [*inputs, *outputs]}
    vector = not reductions and len(dtypes) == 1 and torch.bool not in dtypes
    fixed = all(d.isdecimal() for d in full[1:])
    variants = {}
    plan = None

    def fused(*args):
        nonlocal plan
        if plan is not None:
            values = plan(args)
            if values is not None:
                _stats["cache_hits"] += 1
                return values
        shape = tuple(args[0].shape)
        if any(t.shape != shape for t in args[1:]):
            dims = [1] * len(full)
            for t in args:
                for axis, d in enumerate(reversed(t.shape), 1):
                    if d != 1:
                        dims[-axis] = d
            shape = tuple(dims)
        count = math.prod(shape)
        width = shape[-1] if shape else 1
        scalars = []
        indices = tuple(_index(t, shape, scalars, fixed) for t in args) if count else ()
        limit = 62 - len(args) - len(outputs) - len(powers)
        if count and len(scalars) > limit:
            args = tuple(t.contiguous() if t.shape == shape else t for t in args)
            scalars.clear()
            indices = tuple(_index(t, shape, scalars, fixed) for t in args)
        if (not count and reductions) or len(scalars) > limit:
            # Empty reductions have op-specific identities and errors. Very
            # high rank strided views may exceed the launcher's argument cap.
            values = dict(zip(inputs, args))
            for n in group:
                values[n] = n.target(*fx.map_arg(n.args, values.get), **fx.map_arg(n.kwargs, values.get))
            return tuple(values[n] for n in outputs)
        results = [
            torch.empty((shape[:-1] + (1,))[:rank] if row else shape, device=args[0].device, dtype=dt)
            for dt, row, rank in result_types
        ]
        if not count:
            return tuple(results)
        lanes = 1
        if (
            vector
            and all(idx == "i" for idx in indices)
            and all(t.data_ptr() % 16 == 0 for t in (*args, *results))
        ):
            lanes = 16 // args[0].element_size()
        key = indices, lanes
        handle = variants.get(key)
        if handle is None:
            source = _source(inputs, group, outputs, indices, lanes, len(scalars), powers)
            handle = _cache.get(source)
            if handle is None:
                handle = _C.jit_compile(source, "fused")
                _cache[source] = handle
                _stats["fused_kernels_compiled"] += 1
            else:
                _stats["cache_hits"] += 1
            variants[key] = handle
        else:
            _stats["cache_hits"] += 1
        blocks = count // width if reductions else (count + lanes * 256 - 1) // (lanes * 256)
        blocks = min(65535, blocks)
        params = [count, width, *scalars, *powers.values()]
        _C.jit_launch(handle, (blocks, 1, 1), (256, 1, 1), 0, [*args, *results, *params])
        plan = _C.jit_plan(handle, blocks, args, results, params, lanes > 1)
        return tuple(results)

    return fused


def _lower(gm, example_inputs, capture=False):
    from torch._functorch.aot_autograd import make_boxed_func

    graph = fx.Graph()
    env = {}
    # AOT inserts detach views for saved tensors. Keep the view and its
    # alias identity, but schedule input views first and output views last
    # so they do not split a pointwise chain.
    nodes = list(gm.graph.nodes)
    head, body, tail = [], [], []
    for n in nodes[:-1]:
        if (
            n.op == "placeholder"
            or n.target == torch.ops.aten.detach.default
            and n.args[0].op == "placeholder"
        ):
            head.append(n)
        elif n.target == torch.ops.aten.detach.default and all(u.op == "output" for u in n.users):
            tail.append(n)
        else:
            body.append(n)
    nodes = head + body + tail + [nodes[-1]]
    groups = {g[0]: g for g in _groups(nodes) if len(g) >= 2}
    fused = set()
    for n in nodes:
        if n in fused:
            continue
        if n in groups:
            group = groups[n]
            members = set(group)
            inputs = list(dict.fromkeys(t for op in group for t in op.all_input_nodes if t not in members))
            outputs = [op for op in group if any(t not in members for t in op.users)]
            if outputs and len(inputs) + len(outputs) <= 62:
                fn = _fusion(inputs, group, outputs)
                call = graph.call_function(fn, tuple(env[t] for t in inputs))
                for i, op in enumerate(outputs):
                    env[op] = graph.call_function(operator.getitem, (call, i))
                fused.update(group)
                continue
        env[n] = graph.node_copy(n, env.__getitem__)
    if fused:
        _stats["fused_graphs"] += 1
        _stats["ops_fused"] += len(fused)
        gm = fx.GraphModule(gm, graph)
    fn = _replay(gm.forward) if capture and _capturable(nodes) else gm.forward
    return make_boxed_func(fn)
