"""Discover small eager training patterns once, when modules move to Aurora.

Do not trace a user forward (which may have side effects), change Parameters,
or put a global forward hook on every module call. Compare against functions
compiled by this interpreter. An unfamiliar implementation simply misses.
"""

import inspect
import math
import sys
import weakref
from functools import partial, wraps
from types import FunctionType

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as hooks

from . import modernbert
from .hf_patch import _can_bypass_child


def _mlp(self, x):
    down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    return down_proj


def _direct(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _functional(self, x):
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _functional_local(self, x):
    down_proj = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
    return down_proj


def _silu(self, input):
    return nn.functional.silu(input)


def _rms(self, hidden_states):
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    return self.weight * hidden_states.to(input_dtype)


def _rms_local(self, hidden_states):
    input_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.variance_epsilon)
    return self.weight * x.to(input_dtype)


def _matches(fn, reference):
    if type(fn) is not FunctionType or fn.__defaults__ or fn.__kwdefaults__ or fn.__closure__:
        return False
    a, b = fn.__code__, reference.__code__
    # Keep formal parameter names exact for keyword calls, while allowing
    # harmlessly renamed local temporaries in the same bytecode slots.
    return (a.co_code == b.co_code and a.co_names == b.co_names
            and a.co_consts == b.co_consts
            and tuple(map(type, a.co_consts)) == tuple(map(type, b.co_consts))
            and a.co_argcount == b.co_argcount
            and a.co_varnames[:b.co_argcount] == b.co_varnames[:b.co_argcount]
            and a.co_nlocals == b.co_nlocals
            and a.co_kwonlyargcount == 0 and a.co_posonlyargcount == 0
            and not (a.co_flags & 0x0c) and not a.co_freevars and not a.co_cellvars
            and getattr(a, "co_exceptiontable", b"") == b"")


def _eager(x):
    return (not torch.compiler.is_compiling() and type(x) is torch.Tensor
            and x.device.type == "aurora"
            and x.layout == torch.strided and not x.is_nested and x.numel()
            and torch.is_grad_enabled()
            and not torch.jit.is_tracing() and torch.autograd.forward_ad._current_level < 0
            and not torch._C._are_functorch_transforms_active())


class _Down(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, weight):
        act = F.silu(gate) * up
        ctx.save_for_backward(gate, up, weight, act)
        return F.linear(act, weight)

    @staticmethod
    def backward(ctx, dy):
        if torch.is_autocast_enabled("aurora"):
            with torch.autocast("aurora", enabled=False):
                return _Down._gradients(ctx, dy)
        return _Down._gradients(ctx, dy)

    @staticmethod
    def _gradients(ctx, dy):
        gate, up, weight, act = ctx.saved_tensors
        dy = dy.reshape(-1, weight.size(0))
        if torch.is_grad_enabled():
            # Higher derivatives need the activation's history as well.
            grad = (dy @ weight).view_as(gate)
            y = F.silu(gate)
            # Match PyTorch's differentiable SiLU backward. Calling the
            # first-order aten::silu_backward would break the next derivative.
            sigmoid = gate.sigmoid()
            dg = (grad * up) * (sigmoid * (1 + gate * (1 - sigmoid)))
            du, act = grad * y, y * up
        else:
            m = weight.size(1)
            dg, du, _ = torch.ops.torch_aurora._swiglu_down_backward(
                dy.contiguous(), weight, gate.view(-1, m), up.view(-1, m), eager=True)
        dw = dy.t() @ act.view(-1, weight.size(1)) if ctx.needs_input_grad[2] else None
        return dg.view_as(gate), du.view_as(up), dw


def _linear(layer, dtypes):
    return (type(layer) is nn.Linear and _can_bypass_child(layer)
            and type(layer.weight) is nn.Parameter and layer.weight.is_contiguous()
            and layer.weight.device.type == "aurora" and layer.weight.dtype in dtypes
            and layer.weight.ndim == 2 and layer.bias is None)


def _plain_activation(act):
    if act is F.silu:
        return True
    if not isinstance(act, nn.Module) or not _can_bypass_child(act):
        return False
    if type(act) is nn.SiLU:
        return not act.inplace
    # Transformers uses its own SiLUActivation. A decorated, overridden
    # or instrumented activation must still receive the original call.
    cls = type(act)
    return (cls.__call__ is nn.Module.__call__ and cls._call_impl is nn.Module._call_impl
            and _matches(cls.forward, _silu) and cls.forward.__globals__.get("nn") is nn)


def _can_fuse(mod, x, functional=False):
    if (not _eager(x) or x.ndim < 2
            or hooks._global_forward_hooks or hooks._global_forward_pre_hooks
            or hooks._global_backward_hooks or hooks._global_backward_pre_hooks):
        return False
    if torch.is_autocast_enabled("aurora"):
        if (torch.get_autocast_dtype("aurora") != torch.bfloat16
                or x.dtype not in (torch.bfloat16, torch.float32)):
            return False
        dtype = (torch.float32, torch.bfloat16)
    elif x.dtype == torch.bfloat16:
        dtype = (torch.bfloat16,)
    else:
        return False
    # Check live children on each call. PEFT, hooks and offload can arrive
    # after device placement. Do not bypass their Python behavior.
    if not functional and not _plain_activation(mod.act_fn):
        return False
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    if not (_linear(g, dtype) and _linear(u, dtype) and _linear(d, dtype)):
        return False
    if not (x.requires_grad or g.weight.requires_grad or u.weight.requires_grad):
        return False
    m, k = d.weight.size(1), d.weight.size(0)
    n = x.numel() // x.size(-1)
    return (g.weight.shape == u.weight.shape == (m, x.size(-1))
            and torch.ops.torch_aurora._can_swiglu_down(m, n, k))


class _Forward(partial):
    """Keep the normal call signature without keeping GPU parameters alive."""

    def __new__(cls, fn, mod, *args):
        return super().__new__(cls, fn, weakref.ref(mod), *args)

    def __reduce__(self):
        # Copy and pickle resolve the owner through their module memo, so
        # the new forward refers to the copy even after the original dies.
        owner, *args = self.args
        return type(self), (self.func, owner(), *args)


def _project(owner, original, functional, /, x):
    mod = owner()
    if not _can_fuse(mod, x, functional):
        return original(mod, x)
    gate, up = mod.gate_proj(x), mod.up_proj(x)
    return _Down.apply(gate, up, mod.down_proj.weight.to(gate.dtype))


def _normalize(owner, original, /, hidden_states):
    mod = owner()
    x = hidden_states
    if (not _eager(x) or x.ndim < 1 or not x.is_contiguous()
            or x.dtype not in (torch.float32, torch.bfloat16)
            or type(mod.weight) is not nn.Parameter or mod.weight.shape != x.shape[-1:]
            or type(mod.variance_epsilon) is not float or not mod.variance_epsilon > 0):
        return original(mod, x)
    # HF casts *before* multiplying the weight. Preserve that rounding and
    # the output promotion when the weight is still FP32.
    y = F.rms_norm(x.float(), (x.size(-1),), None, mod.variance_epsilon)
    return mod.weight * y.to(x.dtype)


def _prepare(root):
    for mod in root.modules():
        if ("forward" in vars(mod) or mod._compiled_call_impl is not None
                or type(mod).__getattribute__ is not nn.Module.__getattribute__):
            continue
        if type(mod).__module__ == modernbert._MODELING:
            modernbert.prepare(mod)
        fn = inspect.getattr_static(type(mod), "forward", None)
        if _matches(fn, _mlp) or _matches(fn, _direct):
            mod.forward = _Forward(_project, mod, fn, False)
        elif (_matches(fn, _functional) or _matches(fn, _functional_local)) and fn.__globals__.get("F") is F:
            mod.forward = _Forward(_project, mod, fn, True)
        elif (_matches(fn, _rms) or _matches(fn, _rms_local)) and fn.__globals__.get("torch") is torch:
            mod.forward = _Forward(_normalize, mod, fn)


def _before_transfer(root):
    # Transformers can enable Hub kernels by default in from_pretrained.
    # Its reset also kernelizes, so it must happen while still on CPU.
    # Never import optional dependencies or override a custom kernel map.
    hf = sys.modules.get("transformers.modeling_utils")
    base = getattr(hf, "PreTrainedModel", None)
    if base is None or not hasattr(base, "reset_kernels"):
        return
    for mod in root.modules():
        if (isinstance(mod, base) and getattr(mod, "use_kernels", False)
                and getattr(mod, "kernel_config", None) is None):
            first = next(mod.parameters(), None)
            if first is not None and first.device.type == "cpu":
                mod.reset_kernels()


def install():
    if getattr(nn.Module.to, "_aurora_training", False):
        return
    if hasattr(torch.ops.torch_aurora, "flash_attn_window"):
        modernbert.install()
    original = nn.Module.to

    @wraps(original)
    def to(self, *args, **kwargs):
        device = args[0] if args else kwargs.get("device", kwargs.get("tensor"))
        if isinstance(device, torch.Tensor):
            device = device.device
        if not ((isinstance(device, str) and device in ("aurora", "aurora:0"))
                or (isinstance(device, torch.device) and device.type == "aurora"
                    and device.index in (None, 0))):
            return original(self, *args, **kwargs)
        _before_transfer(self)
        result = original(self, *args, **kwargs)
        _prepare(result)
        return result

    to._aurora_training = True
    nn.Module.to = to
    move = getattr(nn.Module, "aurora", None)
    if move is not None:
        @wraps(move)
        def aurora(self, *args, **kwargs):
            _before_transfer(self)
            result = move(self, *args, **kwargs)
            _prepare(result)
            return result

        nn.Module.aurora = aurora


def _default_adamw(args, opts):
    if (len(args) != 6 or type(args[0]) is not list or not args[0]
            or type(args[0][0]) not in (nn.Parameter, torch.Tensor)
            or args[0][0].device.type != "aurora"
            or args[0][0].dtype not in (torch.float32, torch.bfloat16)
            or opts.get("decoupled_weight_decay") is not True
            or opts.get("fused") is not None or opts.get("foreach") is not None
            or opts.get("amsgrad") or opts.get("differentiable") or opts.get("capturable")
            or opts.get("grad_scale") is not None or opts.get("found_inf") is not None
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or any(type(opts.get(k)) not in (int, float)
                   or not math.isfinite(opts[k]) or opts[k] < 0
                   for k in ("lr", "weight_decay", "beta1", "beta2", "eps"))
            or max(opts["beta1"], opts["beta2"]) >= 1 - 2**-25):
        return False
    # The multi-tensor kernel updates in parallel. Do not reorder updates
    # to tied / shared storage, or reinterpret tensor subclasses.
    seen = set()
    for index in (0, 1, 2, 3, 5):
        group = args[index]
        if len(group) != len(args[0]):
            return False
        for p, t in zip(args[0], group):
            if (type(t) not in (nn.Parameter, torch.Tensor) or t.is_nested
                    or t.layout != torch.strided
                    or not t.is_contiguous() or t.is_neg()):
                return False
            if index == 5:
                if not t.is_cpu or t.ndim != 0 or t.dtype != torch.float32:
                    return False
            elif (t.device.type != "aurora" or t.shape != p.shape or t.dtype != p.dtype
                  or t.dtype not in (torch.float32, torch.bfloat16)):
                return False
            storage = t.untyped_storage().data_ptr()
            if storage in seen:
                return False
            seen.add(storage)
    return True


def install_adamw():
    from torch.optim import adam as module

    original = module.adam
    if getattr(original, "_aurora_training", False):
        return

    @wraps(original)
    def adam(*args, **kwargs):
        # Dispatch after PyTorch has run the closure, selected gradients and
        # initialized state. Never change flags or the serialized step device.
        if not _default_adamw(args, kwargs):
            return original(*args, **kwargs)
        kwargs["fused"] = True
        result = original(*args, **kwargs)
        # The fused ATen operator writes through raw pointers. Saved tensors
        # must still detect an optimizer step between forward and backward.
        torch.autograd.graph.increment_version(args[0] + args[2] + args[3])
        return result

    adam._aurora_training = True
    module.adam = adam
