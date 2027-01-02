"""Lower ordinary training calls during Aurora traces, leaving eager dispatch intact."""

import math

import torch
from torch.nn import functional as F

_ops = torch.ops.aurora
_train = hasattr(_ops, "_rms_forward")
_flash = hasattr(_ops, "_sdpa_forward")
_floats = (torch.float32, torch.float16, torch.bfloat16)


def _rms_fake(x, w, eps):
    torch._check(x.ndim > 0 and x.numel() > 0 and x.dtype in _floats)
    if w is not None:
        torch._check(w.shape == x.shape[-1:] and w.dtype == x.dtype and w.device == x.device)
    return torch.empty_like(x), x.new_empty((x.numel() // x.shape[-1],), dtype=torch.float32)


def _rms_grad_fake(dy, x, w, inv, dw):
    return torch.empty_like(x), torch.empty_like(w) if dw else None


def _rms_save(ctx, inputs, output):
    x, w, _ = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(x, w, output[1])


def _rms_grad(ctx, dy, _):
    x, w, inv = ctx.saved_tensors
    dx, dw = _ops._rms_backward(dy, x, w, inv, ctx.needs_input_grad[1])
    return dx, dw, None


def _ce_fake(x, t, reduction, ignore, smoothing, fp32):
    torch._check(x.ndim == 2 and x.numel() > 0 and x.dtype in _floats)
    torch._check(t.shape == x.shape[:1] and t.dtype == torch.long and t.device == x.device)
    torch._check(0 <= reduction <= 2)
    out = x.new_empty(() if reduction else t.shape, dtype=torch.float32 if fp32 else x.dtype)
    return out, x.new_empty((), dtype=torch.float32) if reduction == 1 else None


def _ce_grad_fake(dy, x, t, valid, reduction, ignore, smoothing):
    return torch.empty_like(x)


def _ce_save(ctx, inputs, output):
    x, t, reduction, ignore, smoothing, _ = inputs
    if output[1] is not None:
        ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(x, t, output[1])
    ctx.args = reduction, ignore, smoothing


def _ce_grad(ctx, dy, _):
    dx = _ops._ce_backward(dy, *ctx.saved_tensors, *ctx.args)
    return dx, None, None, None, None, None


def _sdpa_fake(q, k, v, scale, causal):
    torch._check(q.ndim == k.ndim == v.ndim == 4 and q.numel() > 0 and k.numel() > 0)
    torch._check(q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16))
    torch._check(q.device == k.device == v.device and k.shape == v.shape)
    torch._check(q.shape[0] == k.shape[0] and q.shape[1] % k.shape[1] == 0)
    torch._check(q.shape[-1] == k.shape[-1] and q.shape[-1] in (64, 128, 256))
    return torch.empty_like(q), q.new_empty(q.shape[:3], dtype=torch.float32)


def _sdpa_grad_fake(dy, q, k, v, out, lse, scale, causal):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _sdpa_save(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*inputs[:3], *output)
    ctx.args = inputs[3:]


def _sdpa_grad(ctx, dy, _):
    return (*_ops._sdpa_backward(dy, *ctx.saved_tensors, *ctx.args), None, None)


# The C++ schemas exist only for SDK components enabled at build time.
for _name, _fake, _grad_fake, _save, _grad in (
    ("rms", _rms_fake, _rms_grad_fake, _rms_save, _rms_grad),
    ("ce", _ce_fake, _ce_grad_fake, _ce_save, _ce_grad),
    ("sdpa", _sdpa_fake, _sdpa_grad_fake, _sdpa_save, _sdpa_grad),
):
    if hasattr(_ops, f"_{_name}_forward"):
        torch.library.register_fake(f"aurora::_{_name}_forward", _fake)
        torch.library.register_fake(f"aurora::_{_name}_backward", _grad_fake)
        torch.library.register_autograd(f"aurora::_{_name}_forward", _grad, setup_context=_save)


@torch.compiler.disable
def _eager(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def rms_norm(input, normalized_shape, weight=None, eps=None):
    x = input
    if (not _train or x.dtype not in _floats or not x.numel() or x.ndim == 0
            or tuple(normalized_shape) != (x.shape[-1],)
            or (weight is not None and weight.shape != x.shape[-1:])):
        return _eager(F.rms_norm, x, normalized_shape, weight, eps)
    w = weight.to(x.dtype).contiguous() if weight is not None else None
    return _ops._rms_forward(x.contiguous(), w, torch.finfo(x.dtype).eps if eps is None else eps)[0]


def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100,
                  reduce=None, reduction="mean", label_smoothing=0.0):
    if size_average is not None or reduce is not None or reduction not in ("mean", "sum", "none"):
        return _eager(F.cross_entropy, input, target, weight, size_average, ignore_index,
                      reduce, reduction, label_smoothing)
    mode = {"none": 0, "mean": 1, "sum": 2}[reduction]
    return cross_entropy_loss(input, target, weight, mode, ignore_index, label_smoothing)


def cross_entropy_loss(self, target, weight=None, reduction=1, ignore_index=-100, label_smoothing=0.0):
    if (not _train or weight is not None or self.ndim != 2 or not self.numel()
            or target.shape != self.shape[:1] or target.dtype != torch.long
            or self.dtype not in _floats or reduction not in (0, 1, 2)):
        return _eager(torch.ops.aten.cross_entropy_loss.default, self, target, weight,
                      reduction, ignore_index, label_smoothing)
    return _ops._ce_forward(self.contiguous(), target.contiguous(), reduction, ignore_index,
                            label_smoothing, torch.is_autocast_enabled("aurora"))[0]


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                 is_causal=False, *, scale=None, enable_gqa=False):
    q, k, v = query, key, value
    if (dropout_p or (is_causal and attn_mask is not None) or q.ndim != 4 or k.ndim != 4
            or v.ndim != 4 or not q.numel() or not k.numel() or q.shape[0] != k.shape[0]
            or k.shape != v.shape or q.shape[-1] != k.shape[-1]
            or (q.shape[1] != k.shape[1] and (not enable_gqa or q.shape[1] % k.shape[1]))):
        return _eager(F.scaled_dot_product_attention, q, k, v, attn_mask, dropout_p, is_causal,
                      scale=scale, enable_gqa=enable_gqa)
    if torch.is_autocast_enabled("aurora"):
        dtype = torch.get_autocast_dtype("aurora")
        q, k, v = (t.to(dtype) if t.dtype in _floats else t for t in (q, k, v))
        if attn_mask is not None and attn_mask.dtype in _floats:
            attn_mask = attn_mask.to(dtype)
    if (_flash and attn_mask is None and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float16, torch.bfloat16) and q.shape[-1] in (64, 128, 256)
            and (scale is None or scale > 0)):
        return _ops._sdpa_forward(q.contiguous(), k.contiguous(), v.contiguous(),
                                  0.0 if scale is None else scale, is_causal)[0]
    # Mirror the math path in attention(), including zero gradients for
    # fully masked rows. AOTAutograd differentiates these tensor operations.
    if q.shape[1] != k.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k, v = (t.unsqueeze(2).expand(-1, -1, groups, -1, -1).flatten(1, 2) for t in (k, v))
    scores = (q @ k.transpose(-1, -2)).float() * (1 / math.sqrt(q.shape[-1]) if scale is None else scale)
    if is_causal:
        blocked = torch.ones(q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(blocked, -math.inf)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, -math.inf)
        else:
            scores = scores + attn_mask
        empty = scores.amax(-1, keepdim=True) == -math.inf
        scores = scores.masked_fill(empty, 0)
    p = scores.softmax(-1).to(q.dtype)
    if attn_mask is not None:
        p = p.masked_fill(empty, 0)
    return p @ v
