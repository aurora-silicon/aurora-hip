"""A torch.compile backend for resident graphs and selected operators in CPU graphs.

Dynamo captures the forward graph. The replacement functions use the Aurora
custom operators, so autograd applies their registered rules during backward.
"""
import math
import operator

import torch
from torch.nn import functional as F

from aurora_activation import activation
from aurora_attention import attention, compatible
from aurora_batchnorm import batch_norm
from aurora_layernorm import layer_norm, rms_norm
from aurora_conv import conv2d
import aurora_linalg as la
from aurora_pool import pool2d
from aurora_softmax import softmax
from aurora_torch import (AuroraDeviceTensor, bmm, has_half, inner_product, mm,
                          reset_transfer_stats, strict_resident, to_aurora, to_cpu, transfer_stats)
from aurora_torch_fft import FUNCTIONS as FFT_FUNCTIONS
from aurora_torch_scan import cumsum, segment_reduce
from aurora_torch_sort import argsort, sort


def _eligible(*args, dtype=torch.float32):
    # Autocast can be entered within the captured graph. Check at the call,
    # when its actual dtype policy and any dynamic shapes are known.
    return not torch.is_autocast_enabled('cpu') and all(
        isinstance(x, torch.Tensor) and not isinstance(x, AuroraDeviceTensor) and x.device.type == 'cpu'
        and x.dtype == dtype and x.layout == torch.strided
        and not x.is_nested and all(d <= 2**31 - 1 for d in x.shape)
        for x in args if x is not None
    )


def _qr(A, mode='reduced'):
    if (_eligible(A) and A.ndim == 2 and all(0 < d <= 256 for d in A.shape)
            and mode in ('reduced', 'complete', 'r')):
        return torch.return_types.linalg_qr(la.qr(A, mode))
    return torch.linalg.qr(A, mode=mode)


def _square(a):
    return (_eligible(a) and a.ndim == 2 and 0 < a.size(0) <= 256
            and a.size(0) == a.size(1))


def _linear_solve(A, B, *, left=True):
    if (_square(A) and _eligible(B) and B.numel()
            and (B.ndim == 2 or (left and B.ndim == 1))
            and B.size(0 if left else 1) == A.size(0)):
        return la.solve(A, B, left=left)
    return torch.linalg.solve(A, B, left=left)


def _inverse(A):
    if _square(A):
        return la.solve(A, torch.eye(A.size(0), dtype=A.dtype, device=A.device))
    return torch.linalg.inv(A)


def _cholesky(input, *, upper=False):
    if _square(input):
        return la.cholesky(input, upper)
    return torch.linalg.cholesky(input, upper=upper)


def _solve(input, input2, upper=False):
    if (_square(input2) and _eligible(input) and input.ndim == 2
            and input.size(0) == input2.size(0) and input.numel()):
        return la.cholesky_solve(input, input2, upper)
    return torch.cholesky_solve(input, input2, upper=upper)


def _triangular(A, B, *, upper, left=True, unitriangular=False):
    if (_square(A) and _eligible(B) and B.ndim == 2 and B.numel()
            and B.size(0 if left else 1) == A.size(0)):
        return la.triangular(A, B, upper, left, unitriangular)
    return torch.linalg.solve_triangular(A, B, upper=upper, left=left,
                                         unitriangular=unitriangular)


def _product_eligible(a, b):
    return (_eligible(a, b) or _eligible(a, b, dtype=torch.complex64) or
            ((_eligible(a, b, dtype=torch.float16) or _eligible(a, b, dtype=torch.bfloat16))
             and has_half()))


def _vector_pair(input, other, conjugate):
    if (input.dtype in (torch.float32, torch.complex64)
            and _eligible(input, other, dtype=input.dtype)
            and input.ndim == 1 and input.shape == other.shape and input.numel()):
        return inner_product(input, other, conjugate)
    return (torch.vdot if conjugate else torch.dot)(input, other)


def _dot(input, other):
    return _vector_pair(input, other, False)


def _vdot(input, other):
    return _vector_pair(input, other, True)


def _mm(input, mat2):
    if _product_eligible(input, mat2):
        return mm(input, mat2)
    return torch.mm(input, mat2)


def _bmm(input, mat2):
    if _product_eligible(input, mat2):
        return bmm(input, mat2)
    return torch.bmm(input, mat2)


def _matmul(input, other):
    if _product_eligible(input, other):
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
    # A separate FP16 or BF16 bias addition would round the product prematurely.
    eligible = _product_eligible(input, weight) if bias is None else _eligible(input, weight, bias)
    if (eligible and input.ndim >= 1 and weight.ndim == 2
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


def _conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    # Preserve the native path for unbatched and empty tensors, string
    # padding, and layouts whose memory format is part of the result.
    if (_eligible(input, weight, bias) and input.ndim == weight.ndim == 4
            and input.numel() and weight.numel() and not isinstance(padding, str)
            and input.is_contiguous() and weight.is_contiguous()):
        return conv2d(input, weight, bias, stride, padding, dilation, groups)
    return F.conv2d(input, weight, bias, stride, padding, dilation, groups)


def _convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    # Exported and decomposed PyTorch graphs use the generalized ATen
    # signature even for a regular 2D convolution.
    if (input.ndim == 4 and weight.ndim == 4 and not transposed
            and len(output_padding) == 2 and not any(output_padding)):
        return _conv2d(input, weight, bias, stride, padding, dilation, groups)
    return torch.ops.aten.convolution.default(input, weight, bias, stride, padding, dilation,
                                              transposed, output_padding, groups)


def _pair(x):
    return [x, x] if isinstance(x, int) else list(x)


def _poolable(x, ceil_mode):
    return (_eligible(x) and x.ndim == 4 and x.is_contiguous()
            and not ceil_mode and 0 < x.numel() <= 2**31 - 1)


def _max_pool(input, kernel_size, stride=None, padding=0, dilation=1,
              ceil_mode=False, return_indices=False):
    if _poolable(input, ceil_mode) and _pair(dilation) == [1, 1]:
        step = kernel_size if stride is None or stride == [] else stride
        y, indices = pool2d(input, _pair(kernel_size), _pair(step), _pair(padding), 0)
        return (y, indices.long()) if return_indices else y
    return F.max_pool2d(input, kernel_size, stride, padding, dilation, ceil_mode, return_indices)


def _max_indices(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False):
    return _max_pool(input, kernel_size, stride, padding, dilation, ceil_mode, True)


def _avg_pool(input, kernel_size, stride=None, padding=0, ceil_mode=False,
              count_include_pad=True, divisor_override=None):
    if _poolable(input, ceil_mode) and divisor_override is None:
        step = kernel_size if stride is None or stride == [] else stride
        return pool2d(input, _pair(kernel_size), _pair(step), _pair(padding),
                      2 if count_include_pad else 1)[0]
    return F.avg_pool2d(input, kernel_size, stride, padding, ceil_mode,
                        count_include_pad, divisor_override)


def _pointwise(input, mode, native):
    if (_eligible(input) and input.is_contiguous() and 0 < input.numel() <= 2**31 - 1):
        return activation(input, mode)
    return native(input)


def _sigmoid(input):
    return _pointwise(input, 1, torch.sigmoid)


def _tanh(input):
    return _pointwise(input, 2, torch.tanh)


def _relu(input):
    return _pointwise(input, 3, torch.relu)


def _silu(input, inplace=False):
    return F.silu(input, inplace=True) if inplace else _pointwise(input, 1001, F.silu)


def _gelu(input, *, approximate='none'):
    if approximate not in ('none', 'tanh'):
        return F.gelu(input, approximate=approximate)
    return _pointwise(input, 1002 if approximate == 'none' else 1003,
                      lambda t: F.gelu(t, approximate=approximate))


def _functional_relu(input, inplace=False):
    return F.relu(input, inplace=True) if inplace else _relu(input)


def _attention(query, key, value, attn_mask=None, dropout_p=0., is_causal=False, *,
               scale=None, enable_gqa=False):
    if (attn_mask is None and dropout_p == 0
            and _eligible(query, key, value) and compatible(query, key, value, enable_gqa)
            and (scale is None or isinstance(scale, (int, float)) and math.isfinite(scale))):
        factor = query.shape[-1] ** -0.5 if scale is None else float(scale)
        return attention(query, key, value, is_causal, factor, enable_gqa)
    return F.scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal,
                                          scale=scale, enable_gqa=enable_gqa)


def _normalize(input, dim, dtype, log):
    if (_eligible(input) and isinstance(dim, int) and input.ndim
            and 0 < input.numel() <= 2**31 - 1 and dtype in (None, torch.float32)):
        return softmax(input, dim, log)
    op = F.log_softmax if log else F.softmax
    return op(input, dim=dim, dtype=dtype)


def _softmax(input, dim, dtype=None):
    return _normalize(input, dim, dtype, False)


def _log_softmax(input, dim, dtype=None):
    return _normalize(input, dim, dtype, True)


def _functional_softmax(input, dim=None, _stacklevel=3, dtype=None):
    return _normalize(input, dim, dtype, False)


def _functional_log_softmax(input, dim=None, _stacklevel=3, dtype=None):
    return _normalize(input, dim, dtype, True)


def _aten_softmax(self, dim, half_to_float):
    if half_to_float:
        return torch.ops.aten._softmax.default(self, dim, half_to_float)
    return _softmax(self, dim)


def _aten_log_softmax(self, dim, half_to_float):
    if half_to_float:
        return torch.ops.aten._log_softmax.default(self, dim, half_to_float)
    return _log_softmax(self, dim)


# Accept only known non-mutating signatures. Out variants, extra keywords such
# as out_dtype and unrecognized overloads keep their native implementation.
_FUNCTIONS = {
    torch.dot: _dot, torch.ops.aten.dot.default: _dot,
    torch.vdot: _vdot, torch.ops.aten.vdot.default: _vdot,
    torch.segment_reduce: segment_reduce, torch.ops.aten.segment_reduce.default: segment_reduce,
    torch.cumsum: cumsum, torch.ops.aten.cumsum.default: cumsum,
    **FFT_FUNCTIONS,
    torch.linalg.qr: _qr, torch.ops.aten.linalg_qr.default: _qr,
    torch.sort: sort, torch.argsort: argsort,
    F.batch_norm: batch_norm,
    F.silu: _silu, torch.ops.aten.silu.default: _silu,
    F.gelu: _gelu, torch.ops.aten.gelu.default: _gelu,
    F.layer_norm: layer_norm, torch.layer_norm: layer_norm, torch.ops.aten.layer_norm.default: layer_norm,
    F.rms_norm: rms_norm, torch.rms_norm: rms_norm, torch.ops.aten.rms_norm.default: rms_norm,
    torch.linalg.solve: _linear_solve, torch.ops.aten.linalg_solve.default: _linear_solve,
    torch.linalg.inv: _inverse, torch.inverse: _inverse, torch.ops.aten.linalg_inv.default: _inverse,
    torch.linalg.cholesky: _cholesky, torch.ops.aten.linalg_cholesky.default: _cholesky,
    torch.cholesky_solve: _solve, torch.ops.aten.cholesky_solve.default: _solve,
    torch.linalg.solve_triangular: _triangular,
    torch.ops.aten.linalg_solve_triangular.default: _triangular,
    F.max_pool2d: _max_pool, torch.max_pool2d: _max_pool,
    torch.ops.aten.max_pool2d.default: _max_pool,
    torch.ops.aten.max_pool2d_with_indices.default: _max_indices,
    F.avg_pool2d: _avg_pool, torch.ops.aten.avg_pool2d.default: _avg_pool,
    torch.sigmoid: _sigmoid, torch.ops.aten.sigmoid.default: _sigmoid,
    torch.tanh: _tanh, torch.ops.aten.tanh.default: _tanh,
    torch.relu: _relu, F.relu: _functional_relu, torch.ops.aten.relu.default: _relu,
    F.scaled_dot_product_attention: _attention,
    torch.ops.aten.scaled_dot_product_attention.default: _attention,
    torch.softmax: _softmax, torch.log_softmax: _log_softmax,
    F.softmax: _functional_softmax, F.log_softmax: _functional_log_softmax,
    torch.ops.aten._softmax.default: _aten_softmax,
    torch.ops.aten._log_softmax.default: _aten_log_softmax,
    torch.mm: _mm, torch.ops.aten.mm.default: _mm,
    torch.bmm: _bmm, torch.ops.aten.bmm.default: _bmm,
    torch.matmul: _matmul, operator.matmul: _matmul, torch.ops.aten.matmul.default: _matmul,
    torch.addmm: _addmm, torch.ops.aten.addmm.default: _addmm,
    torch.ops.aten.convolution.default: _convolution,
    F.conv2d: _conv2d, torch.ops.aten.conv2d.default: _conv2d,
    F.linear: _linear, torch.ops.aten.linear.default: _linear,
}
_METHODS = {'dot': _dot, 'vdot': _vdot, 'cumsum': cumsum, 'sort': sort, 'argsort': argsort, 'sigmoid': _sigmoid, 'tanh': _tanh, 'relu': _relu,
            'softmax': _softmax, 'log_softmax': _log_softmax,
            'mm': _mm, 'bmm': _bmm, 'matmul': _matmul, 'addmm': _addmm}
_KEYWORDS = {
    _dot: {'input', 'other'}, _vdot: {'input', 'other'},
    segment_reduce: {"data", "reduce", "lengths", "indices", "offsets", "axis", "unsafe", "initial"},
    cumsum: {"input", "dim", "dtype"},
    _qr: {'A', 'mode'},
    sort: {'input', 'dim', 'descending', 'stable'},
    argsort: {'input', 'dim', 'descending', 'stable'},
    batch_norm: {"input", "running_mean", "running_var", "weight", "bias", "training", "momentum", "eps"},
    _silu: {'input', 'inplace'}, _gelu: {'input', 'approximate'},
    layer_norm: {"input", "normalized_shape", "weight", "bias", "eps", "cudnn_enable"},
    rms_norm: {"input", "normalized_shape", "weight", "eps"},
    _linear_solve: {'A', 'B', 'left'}, _inverse: {'A'},
    _cholesky: {'input', 'upper'}, _solve: {'input', 'input2', 'upper'},
    _triangular: {'A', 'B', 'upper', 'left', 'unitriangular'},
    **{fn: {"input", "dim", "norm", "s" if fn.__name__.endswith(("2", "n")) else "n"}
       for fn in FFT_FUNCTIONS.values()},
    _max_pool: {'input', 'kernel_size', 'stride', 'padding', 'dilation', 'ceil_mode', 'return_indices'},
    _max_indices: {'input', 'kernel_size', 'stride', 'padding', 'dilation', 'ceil_mode'},
    _avg_pool: {'input', 'kernel_size', 'stride', 'padding', 'ceil_mode',
                'count_include_pad', 'divisor_override'},
    _sigmoid: {'input'}, _tanh: {'input'}, _relu: {'input'}, _functional_relu: {'input', 'inplace'},
    _attention: {'query', 'key', 'value', 'attn_mask', 'dropout_p', 'is_causal', 'scale', 'enable_gqa'},
    _softmax: {'input', 'dim', 'dtype'}, _log_softmax: {'input', 'dim', 'dtype'},
    _functional_softmax: {'input', 'dim', '_stacklevel', 'dtype'},
    _functional_log_softmax: {'input', 'dim', '_stacklevel', 'dtype'},
    _aten_softmax: {'self', 'dim', 'half_to_float'},
    _aten_log_softmax: {'self', 'dim', 'half_to_float'},
    _mm: {'input', 'mat2'}, _bmm: {'input', 'mat2'}, _matmul: {'input', 'other'},
    _addmm: {'input', 'mat1', 'mat2', 'alpha', 'beta'},
    _convolution: {'input', 'weight', 'bias', 'stride', 'padding', 'dilation',
                   'transposed', 'output_padding', 'groups'},
    _conv2d: {'input', 'weight', 'bias', 'stride', 'padding', 'dilation', 'groups'},
    _linear: {'input', 'weight', 'bias'},
}


def _resident_graph(gm):
    # These functions go directly to ATen. Skip the wrapper's Python
    # __torch_function__ trampoline for the whole graph. SDPA needs its
    # high-level interception before CPU mask construction, so any graph
    # containing it or an unknown call keeps normal subclass dispatch.
    direct = {F.linear, F.gelu, F.relu, F.silu, F.layer_norm, F.conv2d,
              torch.relu, torch.sigmoid, torch.tanh, torch.mm, torch.bmm, torch.matmul}
    for node in gm.graph.nodes:
        if node.op in ('placeholder', 'output'):
            continue
        if node.op != 'call_function' or node.target not in direct:
            return gm.forward

    def run(*args):
        with torch._C.DisableTorchFunctionSubclass():
            return gm.forward(*args)

    return run


def backend(gm: torch.fx.GraphModule, example_inputs):
    """Use as torch.compile(model, backend=backend). Other nodes stay in PyTorch."""
    # The resident wrapper dispatches straight to HIP. Keep its ATen graph
    # intact, avoiding CPU eligibility checks and CPU-returning custom ops.
    if any(isinstance(x, AuroraDeviceTensor) for x in example_inputs):
        if all(isinstance(x, AuroraDeviceTensor) for x in example_inputs):
            return _resident_graph(gm)
        return gm.forward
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


def register_compile_backend():
    """Enable torch.compile(..., backend='aurora') for this process."""
    if 'aurora' not in torch._dynamo.list_backends(exclude_tags=()):
        torch._dynamo.register_backend(backend, name='aurora')
    elif torch._dynamo.lookup_backend('aurora') is not backend:
        raise RuntimeError('a different torch.compile backend already owns the name aurora')
    return backend
