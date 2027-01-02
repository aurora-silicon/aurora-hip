"""Fuse a split-half BF16 rotation without changing its rounding points."""

import operator
from functools import lru_cache

import torch
from torch import fx

from . import _C

# The existing native RoPE accumulates in float. Here both multiplies
# round before addition, and the two halves of each table may differ.
_source = """
using B = unsigned short;
__device__ inline B cross_term(float x, I backward) {
    B y = bf(x);
    // Slice backward pads each half with +0 before summing the halves.
    return backward && y == 0x8000 ? 0 : y;
}
extern "C" __global__ void split_rotary(B* x, B* c, B* s, B* y, I pairs,
                                        I heads, I length, I bs, I hs, I ts, I backward) {
    for (Index i = blockIdx.x * 256 + threadIdx.x; i < Index(pairs);
         i += gridDim.x * 256) {
        Index d = i % 32, row = i / 32;
        Index t = row % Index(length), bh = row / Index(length);
        Index h = bh % Index(heads), b = bh / Index(heads);
        I a = b * bs + h * hs + t * ts + d;
        I dst = row * 64 + d, tab = t * 64 + d;
        float u = from_bf(x[a]), v = from_bf(x[a+32]);
        float su = from_bf(s[tab]), sv = from_bf(s[tab+32]);
        B left = bf(u * from_bf(c[tab])), right = bf(v * from_bf(c[tab+32]));
        B m = cross_term(v * (backward ? sv : -su), backward);
        B n = cross_term(u * (backward ? -su : sv), backward);
        y[dst] = bf(from_bf(left) + from_bf(m));
        y[dst+32] = bf(from_bf(right) + from_bf(n));
    }
}
"""


@lru_cache(2)
def _kernel(wide):
    from .compile import _prelude

    index = "long long" if wide else "unsigned"
    return _C.jit_compile(_prelude + f"using Index = {index};\n" + _source, "split_rotary")


def _run(x, c, s, backward):
    if not (
        x.device.type == "aurora" and x.ndim == 4 and x.size(-1) == 64
        and all(t.device == x.device and t.dtype == torch.bfloat16 and t.layout == torch.strided
                for t in (x, c, s))
        and c.shape == s.shape == (1, 1, x.size(2), 64)
        and not (c.requires_grad or s.requires_grad)
    ):
        raise ValueError("Expected Aurora BF16 [B,H,S,64] and constant [1,1,S,64] tables")
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if x.numel():
        x, c, s = x.resolve_neg(), c.resolve_neg(), s.resolve_neg()
        if x.stride(-1) != 1:
            x = x.contiguous()
        pairs = x.numel() // 2
        blocks = min(65535, (pairs + 255) // 256)
        # Only dense output and table coordinates narrow. Input offsets
        # always use the full signed stride width, even for small views.
        args = [x, c.contiguous(), s.contiguous(), y, pairs, x.size(1), x.size(2),
                *x.stride()[:3], int(backward)]
        _C.jit_launch(_kernel(x.numel() >= 2**32), (blocks, 1, 1), (256, 1, 1), 0, args)
    return y


@torch.library.custom_op("aurora::_split_rotary", mutates_args=())
def _rot(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return _run(x, c, s, False)


@torch.library.custom_op("aurora::_split_rotary_grad", mutates_args=())
def _grad(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return _run(x, c, s, True)


@_rot.register_fake
@_grad.register_fake
def _fake(x, c, s):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[1:])


def _backward(ctx, grad):
    return _grad(grad, *ctx.saved_tensors), None, None


_rot.register_autograd(_backward, setup_context=_save)


def _eligible(x, c, s):
    from torch.fx.experimental.symbolic_shapes import statically_known_true as known

    if not all(isinstance(n, fx.Node) for n in (x, c, s)):
        return False
    x, c, s = (n.meta.get("example_value") for n in (x, c, s))
    return (
        all(isinstance(t, torch.Tensor) and t.ndim == 4 and t.dtype == torch.bfloat16
            and t.layout == torch.strided and t.device.type == "aurora" for t in (x, c, s))
        and known(x.shape[3] == 64)
        and all(t.device == x.device and not t.requires_grad
                and all(known(a == b) for a, b in zip(t.shape, (1, 1, x.shape[2], 64)))
                for t in (c, s))
    )


def rewrite(gm):
    """Match x*c + cat((-x[...,32:], x[...,:32]), dim=-1)*s before AOT."""
    changed = False
    for add in list(gm.graph.nodes):
        if add.op != "call_function" or add.target is not operator.add or add.kwargs:
            continue
        # Only replace adjacent reads. A mutation between the two uses
        # of x, or any additional consumer, must retain the original graph.
        nodes = []
        n = add
        for op in (operator.mul, torch.cat, operator.neg, operator.getitem, operator.getitem, operator.mul):
            n = n.prev
            if n.op != "call_function" or n.target is not op or len(n.users) != 1:
                break
            nodes.append(n)
        if len(nodes) != 6:
            continue
        cross, cat, neg, hi, lo, base = nodes
        if not (
            add.args == (base, cross) and len(base.args) == len(cross.args) == 2
            and not any(n.kwargs for n in (base, cross, neg, hi, lo))
            and cross.args[0] is cat and cat.kwargs == {"dim": -1}
            and cat.args == ((neg, lo),) and neg.args == (hi,)
        ):
            continue
        x, c = base.args
        s = cross.args[1]
        if not (lo.args == (x, (Ellipsis, slice(None, 32)))
                and hi.args == (x, (Ellipsis, slice(32, None))) and _eligible(x, c, s)):
            continue
        add.target = torch.ops.aurora._split_rotary.default
        add.args = (x, c, s)
        for n in nodes:
            gm.graph.erase_node(n)
        changed = True
    if changed:
        gm.recompile()
