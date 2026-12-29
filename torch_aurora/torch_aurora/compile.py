"""AOTAutograd FX fusion for Aurora HIP.

A group has one iteration space, with optional last-axis reductions. Its
external users include tensors saved by AOT for the backward graph. Emit
those as additional stores, leaving views, RNG and native operators in FX.
"""

from __future__ import annotations

import math
import operator

import torch
from torch import fx

from . import _C

_stats = {"fused_graphs": 0, "fused_kernels_compiled": 0, "cache_hits": 0, "ops_fused": 0}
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
    "silu": "{a} * sig({a})",
    "relu": "{a} < 0.f ? 0.f : {a}",
    "square": "{a}*{a}",
    "reciprocal": "1.f/{a}",
    "_to_copy": "{a}",
    "sign": "float(({a}>0.f)-({a}<0.f))",
    "sgn": "float(({a}>0.f)-({a}<0.f))",
}

_prelude = """
using I = long long;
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
    return _stats.copy()


def compile(model, **kwargs):
    return torch.compile(model, backend="aurora", **kwargs)


def register_compile_backend():
    from torch._dynamo.backends.registry import register_backend

    if not getattr(aurora_backend, "_registered", False):
        register_backend(compiler_fn=aurora_backend, name="aurora")
        aurora_backend._registered = True


def aurora_backend(gm, example_inputs, **kwargs):
    from torch._dynamo.backends.common import aot_autograd

    return aot_autograd(fw_compiler=_lower, bw_compiler=_lower, inference_compiler=_lower)(gm, example_inputs)


def _literal(value):
    v = float(value)
    if math.isnan(v):
        return "__uint_as_float(0x7fc00000u)"
    if math.isinf(v):
        return ("-" if v < 0 else "") + "__uint_as_float(0x7f800000u)"
    return f"({v!r}f)"


def _op(node):
    return node.target._schema.name.split("::")[1]


def _expression(node, names):
    """Map a functional ATen schema to an FP32 expression or decline it."""
    op = _op(node)
    args = node.args

    def arg(i, default=None):
        x = args[i] if i < len(args) else default
        return names[x] if isinstance(x, fx.Node) else _literal(x)

    a = arg(0)
    if op in _unary:
        if op == "_to_copy" and node.kwargs.keys() - {"dtype", "device", "non_blocking"}:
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
        if not isinstance(args[1], fx.Node) and args[1] in (2, 3):
            return "*".join([a] * int(args[1]))
        return f"powf({a},{b})"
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
    if not n.all_input_nodes or not _val(n).is_contiguous():
        return False
    op = _op(n)
    if op in _reductions:
        rank = _val(n.args[0]).ndim
        return (
            rank > 0
            and len(n.args) >= 2
            and isinstance(n.args[1], (tuple, list))
            and list(n.args[1]) in ([-1], [rank - 1])
            and _val(n.args[0]).dtype != torch.bool
        )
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


def _index(t, shape, scalars):
    """Use flat addressing for common forms, including expanded gradients."""
    if t.is_contiguous() and tuple(t.shape) == shape:
        return "i"
    if t.numel() == 1:
        return "0"
    strides = [0] * (len(shape) - t.ndim) + [s if d != 1 else 0 for d, s in zip(t.shape, t.stride())]
    if strides[-1] == 1 and not any(strides[:-1]):
        return "(i%W)"
    if not strides[-1] and tuple(t.shape[:-1]) == shape[:-1]:
        step = 1
        for size, stride in zip(reversed(shape[:-1]), reversed(strides[:-1])):
            if size != 1 and stride != step:
                break
            step *= size
        else:
            return "(i/W)"
    terms = []

    def parameter(value):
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


def _source(inputs, group, outputs, indices, lanes, scalar_count):
    """Emit only the dependencies of each pass. Reuse 1 KiB across reductions."""
    names = {n: f"x{i}" for i, n in enumerate([*inputs, *group])}
    pointers = {n: f"p{i}" for i, n in enumerate([*inputs, *outputs])}
    params = [f"{_types[_val(n).dtype]}* {p}" for n, p in pointers.items()]
    params += ["I N", "I W"] + [f"I s{i + 1}" for i in range(scalar_count)]
    lines = [_prelude, f'extern "C" __global__ void fused({", ".join(params)}) {{', "I tid=threadIdx.x;"]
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
            expr = _rounded(_expression(n, names), _val(n).dtype)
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
            lines += [f"float {acc}={seed};", "for (I i=base+tid; i<base+W; i+=256) {"]
            seen = set()
            val = emit(n.args[0], seen)
            # Save prologue values while still in registers. AOT backward can
            # need these even if the final result is only a row statistic.
            for out in outputs:
                if out in seen and _shape(out) == _shape(n.args[0]):
                    store(out, "i")
            outputs = [out for out in outputs if out not in seen or _shape(out) != _shape(n.args[0])]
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
    dtypes = {_val(n).dtype for n in [*inputs, *outputs]}
    vector = not reductions and len(dtypes) == 1 and torch.bool not in dtypes
    variants = {}

    def fused(*args):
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
        indices = tuple(_index(t, shape, scalars) for t in args) if count else ()
        if (not count and reductions) or len(args) + len(outputs) + len(scalars) > 62:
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
            source = _source(inputs, group, outputs, indices, lanes, len(scalars))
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
        _C.jit_launch(
            handle, (min(65535, blocks), 1, 1), (256, 1, 1), 0, [*args, *results, count, width, *scalars]
        )
        return tuple(results)

    return fused


def _lower(gm, example_inputs):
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
    return make_boxed_func(gm.forward)
