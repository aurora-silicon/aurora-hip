"""A torch.compile backend for selected FP32 products in CPU graphs.

Dynamo captures the forward graph. The replacement functions use the Aurora
custom operators, so autograd applies their registered rules during backward.
"""
import math
import operator

import torch
from torch.nn import functional as F

from aurora_torch import bmm, mm


def _eligible(*args):
    # Autocast can be entered within the captured graph. Check at the call,
    # when its actual dtype policy and any dynamic shapes are known.
    return not torch.is_autocast_enabled('cpu') and all(
        isinstance(x, torch.Tensor) and x.device.type == 'cpu'
        and x.dtype == torch.float32 and x.layout == torch.strided
        and not x.is_nested and all(d <= 2**31 - 1 for d in x.shape)
        for x in args if x is not None
    )


def _mm(input, mat2):
    if _eligible(input, mat2):
        return mm(input, mat2)
    return torch.mm(input, mat2)


def _bmm(input, mat2):
    if _eligible(input, mat2):
        return bmm(input, mat2)
    return torch.bmm(input, mat2)


def _matmul(input, other):
    if _eligible(input, other):
        if input.ndim == other.ndim == 2:
            return mm(input, other)
        if input.ndim == other.ndim == 3 and input.shape[0] == other.shape[0]:
            return bmm(input, other)
    return torch.matmul(input, other)


def _addmm(input, mat1, mat2, *, beta=1, alpha=1):
    # Preserve PyTorch's handling of empty products, alpha=0 and unsupported
    # scalar types. In particular, 0 * NaN must not leak through a shortcut.
    if (not _eligible(input, mat1, mat2) or not mat1.shape[1]
            or not isinstance(alpha, (int, float)) or not isinstance(beta, (int, float))
            or alpha == 0):
        return torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    product = mm(mat1, mat2)
    if beta == 0:
        # Ignore NaNs in the bias but preserve a zero autograd edge to it.
        return torch.where(torch.zeros((), dtype=torch.bool, device=input.device),
                           input, product * alpha)
    return torch.add(input * beta, product, alpha=alpha)


def _linear(input, weight, bias=None):
    if (_eligible(input, weight, bias) and input.ndim >= 1 and weight.ndim == 2
            and (bias is None or bias.ndim == 1)):
        rows = math.prod(input.shape[:-1])
        if rows <= 2**31 - 1:
            # An explicit row count also works for zero input features.
            flat = input.reshape(rows, input.shape[-1])
            product = mm(flat, weight.t())
            if bias is not None:
                product = product + bias
            return product.reshape(*input.shape[:-1], weight.shape[0])
    return F.linear(input, weight, bias)


# Accept only known non-mutating signatures. Out variants, extra keywords such
# as out_dtype and unrecognized overloads keep their native implementation.
_FUNCTIONS = {
    torch.mm: _mm, torch.ops.aten.mm.default: _mm,
    torch.bmm: _bmm, torch.ops.aten.bmm.default: _bmm,
    torch.matmul: _matmul, operator.matmul: _matmul, torch.ops.aten.matmul.default: _matmul,
    torch.addmm: _addmm, torch.ops.aten.addmm.default: _addmm,
    F.linear: _linear, torch.ops.aten.linear.default: _linear,
}
_METHODS = {'mm': _mm, 'bmm': _bmm, 'matmul': _matmul, 'addmm': _addmm}
_KEYWORDS = {
    _mm: {'input', 'mat2'}, _bmm: {'input', 'mat2'}, _matmul: {'input', 'other'},
    _addmm: {'input', 'mat1', 'mat2', 'alpha', 'beta'},
    _linear: {'input', 'weight', 'bias'},
}


def backend(gm: torch.fx.GraphModule, example_inputs):
    """Use as torch.compile(model, backend=backend). Other nodes stay in PyTorch."""
    for node in gm.graph.nodes:
        if node.op == 'call_function':
            target = _FUNCTIONS.get(node.target)
        elif node.op == 'call_method':
            target = _METHODS.get(node.target)
        else:
            continue
        if target is None or not node.kwargs.keys() <= _KEYWORDS[target]:
            continue
        node.op = 'call_function'
        node.target = target
    gm.graph.lint()
    gm.recompile()
    return gm.forward
