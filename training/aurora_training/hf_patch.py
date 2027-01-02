"""Liger-Kernel-style 1-line HuggingFace ``transformers`` accelerator for Aurora HIP.

Calling ``aurora_training.patch_hf(model)`` (also aliased at
``torch_aurora.patch_hf``) replaces unfused Python hot paths in
upstream HuggingFace causal language models (``Qwen3ForCausalLM``,
``Qwen2ForCausalLM``, ``LlamaForCausalLM``, ``MistralForCausalLM``, both raw
and wrapped in ``peft.PeftModel``) with Aurora HIP's fused BDA training kernels:

1. ``RMSNorm`` -> ``F.rms_norm`` (dispatches ``auroraRmsNormForward/Backward``
   without HF's intermediate FP32 upcast).
2. ``SwiGLU`` MLP -> ``torch_aurora.fused_swiglu`` (dispatches
   ``auroraSwigluForward/Backward``).
3. ``RoPE`` (``apply_rotary_pos_emb``) -> ``torch_aurora.fused_rope``
   (dispatches ``auroraRopeForward/Backward`` without ``rotate_half`` / ``cat``).
4. Causal LM loss -> ``torch_aurora.chunked_cross_entropy`` (computes shifted
   LM-head cross-entropy in token chunks when ``labels is not None`` and
   keeps only one chunk of logits by default).
5. Optional 4-bit QLoRA (``qlora=True``) -> replaces target ``nn.Linear``
   projections with :class:`aurora_training.qlora.QloraLinear` backed by
   ``libaurora_qlora`` NF4/INT4 kernels and trainable LoRA adapters.
6. Qwen3MoE and Mixtral sparse blocks -> GPU routing and grouped expert GEMMs
   with the model's original parameters and optimizer state.
7. Optional FP8 (``fp8=True``) -> E4M3 projections with frozen weights and LoRA
   adapters or trainable master weights (``fp8_mode="pretrain"``).
8. Stock PEFT LoRA linear layers -> ``torch.ops.aurora.lora_linear`` for
   a single active vanilla adapter and inactive dropout.

Calling ``aurora_training.unpatch_hf(model)`` cleanly restores every patched
module method, modeling-module function, and merged QLoRA or FP8 linear layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import inspect
import math
import sys
import types
from typing import Any, Sequence
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules import module as nn_module

_RMS_NORM_CLASSES: frozenset[str] = frozenset(
    {"Qwen3RMSNorm", "Qwen2RMSNorm", "LlamaRMSNorm", "MistralRMSNorm",
     "Qwen3MoeRMSNorm", "MixtralRMSNorm"}
)
_DECODER_LAYER_CLASSES: frozenset[str] = frozenset(
    {"Qwen3DecoderLayer", "Qwen2DecoderLayer", "LlamaDecoderLayer", "MistralDecoderLayer"}
)
_MLP_CLASSES: frozenset[str] = frozenset(
    {"Qwen3MLP", "Qwen2MLP", "LlamaMLP", "MistralMLP"}
)
_ATTN_CLASSES: frozenset[str] = frozenset(
    {
        "Qwen3Attention",
        "Qwen2Attention",
        "LlamaAttention",
        "MistralAttention",
        "Qwen3SdpaAttention",
        "Qwen2SdpaAttention",
        "LlamaSdpaAttention",
        "MistralSdpaAttention",
    }
)
_CAUSAL_LM_CLASSES: frozenset[str] = frozenset(
    {
        "Qwen3ForCausalLM",
        "Qwen2ForCausalLM",
        "LlamaForCausalLM",
        "MistralForCausalLM",
    }
)
_GDN_BLOCK_CLASSES: frozenset[str] = frozenset(
    {
        "Qwen3_5GatedDeltaNet",
        "Qwen3NextGatedDeltaNet",
        "GatedDeltaNet",
    }
)
_GDN_NORM_CLASSES: frozenset[str] = frozenset(
    {
        "Qwen3_5RMSNormGated",
        "Qwen3NextRMSNormGated",
        "GatedRMSNorm",
    }
)

_FP_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_PEFT_DEVICE = "aurora"
_PATCH_RECORD_ATTR = "_torch_aurora_hf_patch_record"


@dataclass
class _RopeModulePatch:
    module: types.ModuleType
    orig_fn: Any
    patched_fn: Any
    owners: weakref.WeakSet[nn.Module] = field(default_factory=weakref.WeakSet)


@dataclass
class _ModelPatchRecord:
    peft_lora_restores: list[tuple[nn.Module, Any]] = field(default_factory=list)
    moe_restores: list[tuple[nn.Module, bool, Any]] = field(default_factory=list)
    moe_blocks: int = 0
    rms_norm_restores: list[tuple[nn.Module, bool, Any]] = field(default_factory=list)
    residual_rms_norm_restores: list[tuple[nn.Module, bool, Any]] = field(default_factory=list)
    swiglu_restores: list[tuple[nn.Module, bool, Any]] = field(default_factory=list)
    rope_modules: list[types.ModuleType] = field(default_factory=list)
    causal_lm_restore: tuple[nn.Module, bool, Any] | None = None
    qlora_restores: list[tuple[nn.Module, str, nn.Module]] = field(default_factory=list)
    fp8_restores: list[tuple[nn.Module, str, nn.Module]] = field(default_factory=list)
    fp8_grad_flags: dict[str, bool] = field(default_factory=dict)
    ane_restores: list[tuple[nn.Module, str, nn.Module]] = field(default_factory=list)
    ane_grad_flags: dict[str, bool] = field(default_factory=dict)
    gdn_restores: list[tuple[nn.Module, bool, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


# Module-level registry for patched `apply_rotary_pos_emb` functions so
# multiple models sharing a transformers modeling module cooperate cleanly.
_ROPE_PATCHES: dict[int, _RopeModulePatch] = {}


def _get_torch_aurora_op(name: str):
    ta = sys.modules.get("torch_aurora")
    if ta is not None and hasattr(ta, name):
        return getattr(ta, name)
    ta_ns = getattr(torch, "aurora", None)
    if ta_ns is not None and hasattr(ta_ns, name):
        return getattr(ta_ns, name)
    return None


def _unwrap_causal_lm(model: nn.Module) -> nn.Module:
    """Unwrap ``peft.PeftModel``, ``LoraModel``, or DDP/compile wrappers."""
    cur: nn.Module = model
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        # 1. PEFT PeftModel exposes get_base_model() directly to the underlying CausalLM.
        get_base = getattr(cur, "get_base_model", None)
        if callable(get_base):
            try:
                base = get_base()
                if isinstance(base, nn.Module) and base is not cur:
                    cur = base
                    continue
            except Exception:
                pass
        # 2. Check direct submodules (`_modules`) to avoid PeftModel.__getattr__ delegation.
        mods = getattr(cur, "_modules", {})
        unwrapped = False
        for attr in ("base_model", "module", "_orig_mod"):
            nxt = mods.get(attr)
            if isinstance(nxt, nn.Module) and nxt is not cur:
                cur = nxt
                unwrapped = True
                break
        if unwrapped:
            continue
        # 3. Direct CausalLM match (both `model` and `lm_head` are direct submodules).
        if "model" in mods and "lm_head" in mods:
            return cur
        # 4. PEFT LoraModel wraps the CausalLM as direct child `.model` without `.lm_head`.
        nxt = mods.get("model")
        if isinstance(nxt, nn.Module) and nxt is not cur:
            nxt_mods = getattr(nxt, "_modules", {})
            if "model" in nxt_mods and "lm_head" in nxt_mods:
                cur = nxt
                continue
        break
    return cur


def _is_silu_activation(act_fn: Any) -> bool:
    if act_fn is F.silu:
        return True
    if isinstance(act_fn, nn.SiLU):
        return True
    cls_name = type(act_fn).__name__
    return cls_name in ("SiLU", "SiLUActivation")


def _patch_rms_norm_module(mod: nn.Module) -> tuple[nn.Module, bool, Any]:
    had_instance_fwd = "forward" in mod.__dict__
    orig_fwd = mod.__dict__.get("forward") if had_instance_fwd else None
    orig_bound = mod.forward

    def _aurora_rms_norm_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.device.type == "aurora"
            and hidden_states.dtype in _FP_DTYPES
            and hidden_states.numel() > 0
            and hasattr(F, "rms_norm")
        ):
            w = self.weight
            if w is not None and w.dtype != hidden_states.dtype:
                w = w.to(hidden_states.dtype)
            return F.rms_norm(
                hidden_states,
                (self.weight.shape[0],),
                w,
                float(self.variance_epsilon),
            )
        return orig_bound(hidden_states)

    mod.forward = types.MethodType(_aurora_rms_norm_forward, mod)
    return (mod, had_instance_fwd, orig_fwd)


def _detect_decoder_layer_returns_tuple(mod: nn.Module) -> bool | None:
    """Detect whether a HuggingFace DecoderLayer.forward returns a tuple or bare Tensor."""
    fwd = type(mod).forward
    try:
        src = inspect.getsource(fwd)
    except (OSError, TypeError):
        src = ""
    if src:
        has_tuple_out = "outputs = (hidden_states,)" in src
        has_bare_ret = "return hidden_states" in src
        if has_tuple_out and not has_bare_ret:
            return True
        if has_bare_ret and not has_tuple_out:
            return False
    try:
        ann = inspect.signature(fwd).return_annotation
    except (TypeError, ValueError):
        return None
    if ann is inspect.Signature.empty:
        return None
    ann_str = str(ann).lower()
    if "tuple" in ann_str:
        return True
    if "tensor" in ann_str:
        return False
    return None


def _patch_decoder_layer_residual_rms_norm(
    mod: nn.Module, fused_res_rms_fn: Any
) -> tuple[nn.Module, bool, Any] | None:
    """Fuse ``residual + attn_out`` with ``post_attention_layernorm`` in a HF DecoderLayer."""
    returns_tuple = _detect_decoder_layer_returns_tuple(mod)
    if returns_tuple is None:
        return None

    had_instance_fwd = "forward" in mod.__dict__
    orig_fwd = mod.__dict__.get("forward") if had_instance_fwd else None
    orig_bound = mod.forward

    # Pre-inspect layer & attention parameter names once so steady-state forward has
    # zero inspect overhead across transformers 4.x and 5.x signatures.
    pos_param_names: tuple[str, ...] = ()
    attn_accepts_varkw = True
    attn_param_names: frozenset[str] = frozenset()
    try:
        layer_params = list(inspect.signature(type(mod).forward).parameters.values())
        # Skip `self` and `hidden_states`.
        pos_param_names = tuple(
            p.name
            for p in layer_params[2:]
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        attn_params = list(inspect.signature(mod.self_attn.forward).parameters.values())
        attn_accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in attn_params
        )
        attn_param_names = frozenset(p.name for p in attn_params)
    except (TypeError, ValueError):
        pass

    def _aurora_decoder_layer_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Transformers may implement checkpointing in the class forward
        # wrapper. The instance patch must leave it in charge of replay,
        # including when a trainer turns checkpointing on after patch_hf.
        if getattr(self, "gradient_checkpointing", False) and self.training and torch.is_grad_enabled():
            return orig_bound(hidden_states, *args, **kwargs)
        post_norm = self.post_attention_layernorm
        post_eps_val = getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-6))
        try:
            post_eps = float(post_eps_val)
        except (TypeError, ValueError):
            post_eps = -1.0
        post_weight = post_norm.weight
        can_fuse = (
            hidden_states.device.type == "aurora"
            and hidden_states.dtype in _FP_DTYPES
            and hidden_states.dim() >= 1
            and hidden_states.numel() > 0
            and post_eps >= 0.0
            and not kwargs.get("output_attentions", False)
            and not kwargs.get("use_cache", False)
            and not post_norm._forward_hooks
            and not post_norm._forward_pre_hooks
            and not getattr(post_norm, "_backward_hooks", None)
            and not getattr(post_norm, "_full_backward_hooks", None)
            and not getattr(post_norm, "_backward_pre_hooks", None)
            and (
                post_weight is None
                or (
                    post_weight.device.type == "aurora"
                    and post_weight.dtype in _FP_DTYPES
                    and post_weight.dim() == 1
                    and post_weight.shape[0] == hidden_states.shape[-1]
                )
            )
        )
        if can_fuse and args:
            # Map positional args onto parameter names; fall back if positional count
            # exceeds known signature or requests output_attentions/use_cache.
            if len(args) > len(pos_param_names):
                can_fuse = False
            else:
                merged_kwargs = dict(kwargs)
                for pname, pval in zip(pos_param_names, args):
                    merged_kwargs[pname] = pval
                if merged_kwargs.get("output_attentions", False) or merged_kwargs.get(
                    "use_cache", False
                ):
                    can_fuse = False
        else:
            merged_kwargs = kwargs

        if not can_fuse:
            return orig_bound(hidden_states, *args, **kwargs)

        residual = hidden_states
        normed_in = self.input_layernorm(hidden_states)
        if attn_accepts_varkw:
            attn_kwargs = merged_kwargs
        else:
            attn_kwargs = {k: v for k, v in merged_kwargs.items() if k in attn_param_names}
        attn_res = self.self_attn(hidden_states=normed_in, **attn_kwargs)
        attn_out = attn_res[0] if isinstance(attn_res, tuple) else attn_res
        if (
            not isinstance(attn_out, torch.Tensor)
            or attn_out.device.type != "aurora"
            or attn_out.dtype not in _FP_DTYPES
            or attn_out.shape != residual.shape
        ):
            hidden_states = residual + attn_out
            residual = hidden_states
            hidden_states = post_norm(hidden_states)
        else:
            hidden_states, residual = fused_res_rms_fn(
                residual,
                attn_out,
                post_weight,
                post_eps,
            )
        mlp_out = self.mlp(hidden_states)
        hidden_states = residual + mlp_out
        return (hidden_states,) if returns_tuple else hidden_states

    mod.forward = types.MethodType(_aurora_decoder_layer_forward, mod)
    return (mod, had_instance_fwd, orig_fwd)


_MISSING = object()


def _is_supported_gdn_norm(norm_mod: nn.Module) -> bool:
    if not (
        hasattr(norm_mod, "weight")
        and (hasattr(norm_mod, "eps") or hasattr(norm_mod, "variance_epsilon"))
    ):
        return False
    if getattr(norm_mod, "bias", None) is not None:
        return False
    if getattr(norm_mod, "norm_before_gate", True) is False:
        return False
    act = getattr(norm_mod, "activation", None)
    if act is not None:
        if isinstance(act, str):
            if act.lower() not in ("silu", "swish"):
                return False
        elif not _is_silu_activation(act):
            return False
    return True


def _patch_gdn_norm_module(
    mod: nn.Module, gdn_gated_rmsnorm_fn: Any
) -> tuple[nn.Module, bool, Any]:
    had_instance_fwd = "forward" in mod.__dict__
    orig_fwd = mod.__dict__.get("forward") if had_instance_fwd else None
    orig_unbound = (
        orig_fwd.__func__
        if (had_instance_fwd and isinstance(orig_fwd, types.MethodType) and orig_fwd.__self__ is mod)
        else (None if had_instance_fwd else type(mod).forward)
    )

    def _call_orig(self: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        if orig_unbound is not None:
            return orig_unbound(self, *args, **kwargs)
        return orig_fwd(*args, **kwargs)

    def _aurora_gdn_gated_rmsnorm_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        gate: Any = _MISSING,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if gate is _MISSING:
            return _call_orig(self, hidden_states, *args, **kwargs)
        w = getattr(self, "weight", None)
        if (
            not args
            and not kwargs
            and isinstance(gate, torch.Tensor)
            and w is not None
            and hidden_states.device.type == "aurora"
            and gate.device.type == "aurora"
            and w.device.type == "aurora"
            and hidden_states.dtype in _FP_DTYPES
            and gate.dtype == hidden_states.dtype
            and hidden_states.shape == gate.shape
            and hidden_states.numel() > 0
            and hidden_states.dim() >= 1
            and w.dim() == 1
            and w.shape[0] == hidden_states.shape[-1]
            and not (
                torch.is_grad_enabled()
                and (hidden_states.requires_grad or gate.requires_grad or w.requires_grad)
            )
        ):
            eps = float(getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6)))
            w_f32 = w if w.dtype == torch.float32 else w.float()
            return gdn_gated_rmsnorm_fn(hidden_states, gate, w_f32, eps=eps)
        return _call_orig(self, hidden_states, gate, *args, **kwargs)

    mod.forward = types.MethodType(_aurora_gdn_gated_rmsnorm_forward, mod)
    return (mod, had_instance_fwd, orig_fwd)


def _can_bypass_child(child: nn.Module) -> bool:
    # The PEFT wrapper still goes through Module.__call__, but its children
    # don't. Hooks and Accelerate forward overrides can appear after patching.
    return not (
        child._forward_hooks or child._forward_pre_hooks
        or child._backward_hooks or child._backward_pre_hooks
        or "forward" in child.__dict__ or child._compiled_call_impl is not None
    )


def _peft_lora_args(layer: nn.Module, x: torch.Tensor) -> tuple | None:
    # PEFT can switch, merge, disable, replace or rescale adapters between
    # calls. Never cache a weight, adapter name or scale in the patch record.
    if (
        type(x) is not torch.Tensor or x.device.type != _PEFT_DEVICE
        or x.dtype not in _FP_DTYPES or x.layout != torch.strided
        or x.is_nested or x.ndim == 0 or not x.numel()
        or layer.disable_adapters or layer.merged or layer.fan_in_fan_out
        or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
        or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks
        # Native autograd needs real storage and implements first-order reverse AD.
        or torch.compiler.is_compiling() or torch.jit.is_tracing()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return None
    active = layer.active_adapters
    if len(active) != 1:
        return None
    name = active[0]
    if name in getattr(layer, "lora_variant", ()) or getattr(layer, "use_dora", {}).get(name):
        return None
    scale = layer.scaling.get(name)
    if type(scale) not in (float, int) or not math.isfinite(scale):
        return None

    children = layer._modules
    base = children.get("base_layer")
    adapters_a = children.get("lora_A")
    adapters_b = children.get("lora_B")
    dropouts = children.get("lora_dropout")
    if (type(adapters_a) is not nn.ModuleDict or type(adapters_b) is not nn.ModuleDict
            or type(dropouts) is not nn.ModuleDict):
        return None
    a = adapters_a._modules.get(name)
    b = adapters_b._modules.get(name)
    dropout = dropouts._modules.get(name)
    if (
        type(base) is not nn.Linear or type(a) is not nn.Linear or type(b) is not nn.Linear
        or not (type(dropout) is nn.Identity or (
            type(dropout) is nn.Dropout and (not dropout.training or dropout.p == 0)
        ))
        or not _can_bypass_child(base) or not _can_bypass_child(dropout)
        or not _can_bypass_child(a) or not _can_bypass_child(b)
        or a.bias is not None or b.bias is not None
    ):
        return None

    w, bias, wa, wb = base.weight, base.bias, a.weight, b.weight
    # Outside AMP, PEFT runs FP32 master adapters in FP32 even on BF16
    # activations. The native op would silently downcast them to x.dtype.
    device = x.device
    if torch.is_autocast_enabled(device.type):
        target = torch.get_autocast_dtype(device.type)
        if target not in (torch.bfloat16, torch.float16) or x.dtype not in (target, torch.float32):
            return None
        allowed = (target, torch.float32)
    else:
        allowed = (x.dtype,)
    params = (w, wa, wb) if bias is None else (w, wa, wb, bias)
    for p in params:
        if (type(p) is not nn.Parameter or p.device != device or p.dtype not in allowed
                or p.layout != torch.strided or not p.numel()):
            return None
    if (w.ndim != 2 or wa.ndim != 2 or x.shape[-1] != w.shape[1]
            or wa.shape[1] != w.shape[1] or wb.shape != (w.shape[0], wa.shape[0])
            or (bias is not None and bias.shape != (w.shape[0],))):
        return None
    return w, bias, wa, wb, scale


def _patch_peft_lora(model: nn.Module, record: _ModelPatchRecord) -> None:
    # Only an already-loaded stock PEFT class qualifies. Do not import the
    # optional dependency or match similarly named third-party wrappers.
    linear = getattr(sys.modules.get("peft.tuners.lora.layer"), "Linear", None)
    op = getattr(torch.ops.aurora, "lora_linear", None)
    if linear is None or op is None or getattr(linear.forward, "__module__", None) != linear.__module__:
        return
    original = linear.forward

    def forward(self, x, *args, **kwargs):
        # Includes PEFT's per-example adapter_names and variant arguments.
        if not args and not kwargs:
            params = _peft_lora_args(self, x)
            if params is not None:
                return op(x, *params)
        return original(self, x, *args, **kwargs)

    for layer in model.modules():
        if type(layer) is linear and "forward" not in layer.__dict__:
            layer.forward = types.MethodType(forward, layer)
            record.peft_lora_restores.append((layer, forward))


def _patch_swiglu_module(mod: nn.Module, fused_swiglu_fn: Any) -> tuple[nn.Module, bool, Any]:
    had_instance_fwd = "forward" in mod.__dict__
    orig_fwd = mod.__dict__.get("forward") if had_instance_fwd else None

    def _aurora_swiglu_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if (
            gate.device.type == "aurora"
            and up.device.type == "aurora"
            and gate.dtype == up.dtype
            and gate.dtype in _FP_DTYPES
            and gate.shape == up.shape
        ):
            return self.down_proj(fused_swiglu_fn(gate, up))
        return self.down_proj(self.act_fn(gate) * up)

    mod.forward = types.MethodType(_aurora_swiglu_forward, mod)
    return (mod, had_instance_fwd, orig_fwd)


def _patch_moe_block(block: nn.Module, record: _ModelPatchRecord, op: Any) -> None:
    """Keep PEFT parameter wrappers in the call path, including adapters added later."""
    gate = block.gate
    if hasattr(gate, "get_base_layer"):
        gate = gate.get_base_layer()
    experts = block.experts
    if hasattr(experts, "get_base_layer"):
        experts = experts.get_base_layer()
    legacy = isinstance(experts, nn.ModuleList)
    k = getattr(gate, "top_k", getattr(block, "top_k", None))
    norm = getattr(gate, "norm_topk_prob", getattr(block, "norm_topk_prob", True))
    if legacy:
        names = ("w1", "w3", "w2") if hasattr(experts[0], "w1") else (
            "gate_proj", "up_proj", "down_proj"
        )
        count = len(experts)
    else:
        if (type(experts).__name__ not in ("Qwen3MoeExperts", "MixtralExperts")
                or not _is_silu_activation(experts.act_fn)):
            return
        count = experts.num_experts
    if k is None or not (2 <= count <= 256 and 1 <= k <= min(count, 16)):
        return

    def replace(mod, fn):
        record.moe_restores.append((mod, "forward" in mod.__dict__, mod.__dict__.get("forward")))
        mod.forward = types.MethodType(fn, mod)

    if not legacy:
        original_experts = experts.forward

        def expert_forward(self, hidden_states, *args, _aurora_logits=None, **kwargs):
            if _aurora_logits is None:
                return original_experts(hidden_states, *args, **kwargs)
            # Read the parameters inside Module.__call__ so PEFT's ParamWrapper
            # has already installed its differentiable low-rank parametrization.
            wg, wu = self.gate_up_proj.chunk(2, dim=1)
            return op(hidden_states, _aurora_logits, wg, wu, self.down_proj, k, norm)

        replace(experts, expert_forward)

    original = block.forward

    def block_forward(self, hidden_states):
        if hidden_states.device.type != "aurora" or hidden_states.dtype not in _FP_DTYPES:
            return original(hidden_states)
        if legacy:
            # A legacy expert can itself be a LoRA linear with dropout. Never
            # silently bypass a module's adapter by reading its base weight.
            if any(not _is_silu_activation(expert.act_fn) or
                   any(not _is_plain_unbiased_linear(getattr(expert, n)) for n in names)
                   for expert in self.experts):
                return original(hidden_states)
        jitter = getattr(self, "jitter_noise", 0.0)
        if self.training and jitter:
            hidden_states = hidden_states * torch.empty_like(hidden_states).uniform_(
                1.0 - jitter, 1.0 + jitter
            )
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        router = self.gate
        if legacy:
            logits = router(flat)
            weights = [torch.stack([getattr(expert, n).weight for expert in self.experts])
                       for n in names]
            return op(flat, logits, *weights, k, norm).view_as(hidden_states), logits
        if (type(router).__name__ in ("Qwen3MoeTopKRouter", "MixtralTopKRouter")
                and not router._forward_hooks and not router._forward_pre_hooks
                and "forward" not in router.__dict__):
            logits = F.linear(flat, router.weight)
        else:
            # HF collects router logits via hooks for the load-balancing loss.
            logits = router(flat)[0]
        return self.experts(flat, _aurora_logits=logits).view_as(hidden_states)

    replace(block, block_forward)
    record.moe_blocks += 1


def _make_rope_wrapper(orig_fn: Any, fused_rope_fn: Any):
    def _aurora_apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if "unsqueeze_dim" in kwargs:
            unsqueeze_dim = kwargs["unsqueeze_dim"]
        elif len(args) == 1 and isinstance(args[0], int):
            unsqueeze_dim = args[0]
        elif len(args) >= 2 and isinstance(args[1], int):
            unsqueeze_dim = args[1]
        else:
            unsqueeze_dim = 1

        if (
            q.device.type == "aurora"
            and k.device.type == "aurora"
            and cos.device.type == "aurora"
            and sin.device.type == "aurora"
            and q.dim() == 4
            and k.dim() == 4
            and q.dtype == k.dtype
            and q.dtype in _FP_DTYPES
            and unsqueeze_dim in (1, 2)
            and cos.shape == sin.shape
            and cos.dim() == 3
            and cos.shape[-1] % 2 == 0
            and cos.shape[-1] <= q.shape[-1]
        ):
            bshd = unsqueeze_dim == 2
            seq_axis = 1 if bshd else 2
            seq_len = q.shape[seq_axis]
            if k.shape[seq_axis] == seq_len and cos.shape[1] >= seq_len:
                # Standard causal LM training produces cos/sin of shape [1, S, D]
                # (or a broadcast [B, S, D] view with stride(0) == 0). When B > 1
                # has non-broadcast per-batch position_ids, fall back cleanly to
                # HF's reference implementation with zero D2H synchronization.
                shared_across_batch = (
                    cos.shape[0] == 1
                    or q.shape[0] == 1
                    or (cos.stride(0) == 0 and sin.stride(0) == 0)
                )
                if shared_across_batch:
                    half = cos.shape[-1] // 2
                    cos_2d = cos[0, :seq_len, :half]
                    sin_2d = sin[0, :seq_len, :half]
                    q_out = fused_rope_fn(q, cos_2d, sin_2d, False, bshd)
                    k_out = fused_rope_fn(k, cos_2d, sin_2d, False, bshd)
                    return q_out, k_out

        return orig_fn(q, k, cos, sin, *args, **kwargs)

    return _aurora_apply_rotary_pos_emb


def _patch_rope_for_model(owner: nn.Module, fused_rope_fn: Any) -> list[types.ModuleType]:
    patched_modules: list[types.ModuleType] = []
    seen_mods: set[int] = set()
    for sub in owner.modules():
        cls_name = type(sub).__name__
        if cls_name not in _ATTN_CLASSES and not cls_name.endswith("Attention"):
            continue
        mod = sys.modules.get(type(sub).__module__)
        if mod is None or id(mod) in seen_mods:
            continue
        if not hasattr(mod, "apply_rotary_pos_emb"):
            continue
        seen_mods.add(id(mod))
        mid = id(mod)
        rec = _ROPE_PATCHES.get(mid)
        if rec is None:
            orig_fn = getattr(mod, "apply_rotary_pos_emb")
            wrapped = _make_rope_wrapper(orig_fn, fused_rope_fn)
            setattr(mod, "apply_rotary_pos_emb", wrapped)
            rec = _RopeModulePatch(module=mod, orig_fn=orig_fn, patched_fn=wrapped)
            _ROPE_PATCHES[mid] = rec
        rec.owners.add(owner)
        patched_modules.append(mod)
    return patched_modules


def _build_causal_lm_output(loss: torch.Tensor, outputs: Any, return_dict: bool | None) -> Any:
    if return_dict is False:
        rest = outputs[1:] if isinstance(outputs, tuple) else ()
        return (loss, None) + rest

    try:
        from transformers.modeling_outputs import CausalLMOutputWithPast
    except ImportError:
        return (loss, None)

    fields = getattr(CausalLMOutputWithPast, "__dataclass_fields__", {})
    out_kwargs: dict[str, Any] = {
        "loss": loss,
        "logits": None,
        "hidden_states": getattr(outputs, "hidden_states", None),
        "attentions": getattr(outputs, "attentions", None),
    }
    if "cache" in fields:
        out_kwargs["cache"] = getattr(outputs, "cache", getattr(outputs, "past_key_values", None))
    elif "past_key_values" in fields:
        out_kwargs["past_key_values"] = getattr(
            outputs, "past_key_values", getattr(outputs, "cache", None)
        )
    return CausalLMOutputWithPast(**out_kwargs)


def _is_plain_unbiased_linear(mod: nn.Module) -> bool:
    return (
        isinstance(mod, nn.Linear)
        and type(mod) is nn.Linear
        and mod.bias is None
    )


def _causal_loss_rows(hidden, labels, ignore_index, *, frozen=False):
    """Drop the common masked SFT prefix when the collator supplies host labels."""
    targets = labels[..., 1:]
    if (
        (frozen or hidden.shape[-1] >= 256)
        and labels.device.type == "aurora" and labels.dtype == torch.long
        and labels.shape == hidden.shape[:2] and labels.shape[1] >= 256
        and labels.shape[1] % 64 == 0 and hidden.shape[-1] % 64 == 0
    ):
        # Keep full vocabulary tiles without predicting across sequences.
        # Ignoring the last target is enough for dHidden. For dWeight the
        # discarded hidden state still enters a GEMM, where 0 * NaN is NaN.
        if not frozen:
            hidden = hidden.clone(memory_format=torch.contiguous_format)
            hidden[:, -1, :].zero_()
        last = torch.full_like(labels[..., :1], ignore_index)
        ids = torch.cat((targets, last), dim=-1)
        return hidden.reshape(-1, hidden.shape[-1]), ids.view(-1)
    rows = hidden[..., :-1, :]
    if (
        labels.device.type == "cpu" and labels.ndim == 2
        and labels.dtype == torch.long and labels.shape == hidden.shape[:2]
        and not torch.compiler.is_compiling() and not torch.jit.is_tracing()
    ):
        # No GPU readback. The first supervised label still needs the final
        # prompt state. Keep the all-ignored case on the usual loss path.
        active = targets.ne(ignore_index).any(dim=0).nonzero()
        if active.numel():
            start = int(active[0, 0])
            # Keep a few ignored tokens if that gives the vocabulary
            # projection full 64-row tiles without adding any padding.
            if targets.shape[1] >= 64:
                start = max(0, start - (-(targets.shape[1] - start) % 64))
            rows = rows[:, start:]
            targets = targets[:, start:]
    return rows.contiguous().view(-1, hidden.shape[-1]), targets.contiguous().view(-1)


def _patch_causal_lm_forward(
    causal_lm: nn.Module,
    chunked_ce_fn: Any,
    ce_chunk_size: int,
) -> tuple[nn.Module, bool, Any]:
    had_instance_fwd = "forward" in causal_lm.__dict__
    orig_fwd = causal_lm.__dict__.get("forward") if had_instance_fwd else None
    orig_bound = causal_lm.forward

    def _aurora_causal_lm_forward(
        self: nn.Module,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Any,
    ) -> Any:
        # Fast path only when computing training loss without returning logits.
        lm_head = getattr(self, "lm_head", None)
        use_fast = (
            labels is not None
            and not kwargs.get(
                "output_router_logits", getattr(getattr(self, "config", None), "output_router_logits", False)
            )
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
            and lm_head is not None
            and _is_plain_unbiased_linear(lm_head)
            and lm_head.weight.device.type == "aurora"
            and lm_head.weight.dtype in _FP_DTYPES
            and (
                (input_ids is not None and input_ids.device.type == "aurora")
                or (inputs_embeds is not None and inputs_embeds.device.type == "aurora")
            )
        )

        if not use_fast:
            if past_key_values is not None and "cache" not in kwargs:
                kwargs["past_key_values"] = past_key_values
            return orig_bound(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        # Extract loss-specific kwargs before forwarding to `self.model`.
        model_kwargs = dict(kwargs)
        num_items_in_batch = model_kwargs.pop("num_items_in_batch", None)
        ignore_index = int(model_kwargs.pop("ignore_index", -100))
        shift_labels_arg = model_kwargs.pop("shift_labels", None)
        return_dict = model_kwargs.get("return_dict", None)

        if past_key_values is not None and "cache" not in model_kwargs:
            model_kwargs["past_key_values"] = past_key_values

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **model_kwargs,
        )

        hidden_states = (
            outputs.last_hidden_state
            if hasattr(outputs, "last_hidden_state")
            else outputs[0]
        )

        if (
            hidden_states.device.type != "aurora"
            or hidden_states.dtype not in _FP_DTYPES
            or hidden_states.dim() != 3
            or (shift_labels_arg is None and hidden_states.shape[1] < 2)
        ):
            logits = lm_head(hidden_states)
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                num_items_in_batch=num_items_in_batch,
                ignore_index=ignore_index,
                shift_labels=shift_labels_arg,
            )
            return _build_causal_lm_output(loss, outputs, return_dict)

        if shift_labels_arg is None:
            shift_hidden, shift_labels = _causal_loss_rows(
                hidden_states, labels, ignore_index, frozen=not lm_head.weight.requires_grad
            )
        else:
            shift_hidden = hidden_states.contiguous().reshape(-1, hidden_states.shape[-1])
            shift_labels = shift_labels_arg.contiguous().reshape(-1)

        if shift_labels.device != shift_hidden.device or shift_labels.dtype != torch.long:
            shift_labels = shift_labels.to(device=shift_hidden.device, dtype=torch.long)

        loss = chunked_ce_fn(
            shift_hidden,
            lm_head.weight,
            shift_labels,
            ignore_index,
            0.0,
            int(ce_chunk_size),
        )

        if num_items_in_batch is not None:
            valid = shift_labels.ne(ignore_index).sum().to(loss.dtype)
            if isinstance(num_items_in_batch, torch.Tensor):
                denom = num_items_in_batch.to(device=loss.device, dtype=loss.dtype)
            else:
                denom = float(num_items_in_batch)
            loss = loss * (valid / denom)

        return _build_causal_lm_output(loss, outputs, return_dict)

    causal_lm.forward = types.MethodType(_aurora_causal_lm_forward, causal_lm)
    return (causal_lm, had_instance_fwd, orig_fwd)


def _infer_qlora_device_and_dtype(
    model: nn.Module,
    compute_dtype: torch.dtype | None,
) -> tuple[torch.device, torch.dtype]:
    first_param: torch.Tensor | None = None
    for p in model.parameters():
        first_param = p
        break
    if first_param is None or first_param.is_meta:
        dev = torch.device("aurora")
        dt = compute_dtype if compute_dtype is not None else torch.bfloat16
        return dev, dt
    dev = first_param.device
    if compute_dtype is not None:
        dt = compute_dtype
    elif first_param.dtype in _FP_DTYPES:
        dt = first_param.dtype
    else:
        dt = torch.bfloat16
    return dev, dt


def patch_hf(
    model: nn.Module,
    rms_norm: bool = True,
    rope: bool = True,
    swiglu: bool = True,
    chunked_ce: bool = True,
    ce_chunk_size: int = 1024,
    residual_rms_norm: bool = True,
    qlora: bool = False,
    qlora_r: int = 16,
    qlora_alpha: float = 32.0,
    qlora_dropout: float = 0.0,
    qlora_block_size: int = 64,
    qlora_format: str | int = "nf4",
    qlora_target_modules: Sequence[str] | None = None,
    qlora_compute_dtype: torch.dtype | None = None,
    moe: bool = True,
    fp8: bool = False,
    fp8_mode: str = "lora",
    fp8_r: int = 16,
    fp8_alpha: float = 32.0,
    fp8_block_size: int = 128,
    ane: bool = False,
    ane_quant: str = "int8",
    ane_split: str = "auto",
    ane_chunk_m: int = 512,
    ane_min_tokens: int = 32,
    ane_mode: str = "inference",
    ane_lora_r: int = 16,
    ane_lora_alpha: float = 32.0,
    ane_shared_surfaces: bool = True,
    gdn: bool = False,
    peft_lora: bool = True,
) -> dict[str, Any]:
    """Patch a HuggingFace CausalLM (or ``peft.PeftModel``) to use Aurora fused kernels.

    Safe to call either before or after ``peft.get_peft_model(...)``. Idempotent
    on already-patched models (re-patching first unpatches cleanly).

    Patch after adapter injection to accelerate existing stock PEFT LoRA
    linears. The optional ``peft_lora`` count reports installed wrappers.
    Each call checks eligibility again. Set ``peft_lora=False`` for stock
    PEFT arithmetic or higher-order gradients.

    When ``qlora=True``, matching ``nn.Linear`` projections are quantized in-place
    to 4-bit :class:`aurora_training.qlora.QloraLinear` layers with trainable LoRA
    adapters and frozen base weights (including streaming materialization from
    ``torch.device("meta")`` models).

    Use ``fp8=True`` for FP8 LoRA or ``fp8_mode="pretrain"`` for full training.
    A block size of zero selects per-row scaling. Unpatching merges LoRA
    into the dequantized weights, so quantization loss is irreversible.

    Returns:
        Summary of replacements. The optional ``moe`` count is present for fused sparse blocks.
    """
    if qlora and fp8:
        raise ValueError("qlora and fp8 are mutually exclusive")
    if ane and (qlora or fp8):
        raise ValueError("ane cannot be combined with qlora or fp8")
    if fp8:
        try:
            from torch_aurora.fp8 import FP8Linear
        except ImportError as exc:
            raise ImportError("patch_hf(fp8=True) requires torch_aurora.fp8") from exc
        from .fp8 import convert_model_fp8
    if ane:
        if ane_mode not in ("inference", "lora"):
            raise ValueError(
                f"Unsupported ane_mode {ane_mode!r}; expected 'inference' or 'lora'"
            )
        try:
            importlib.import_module("torch_aurora.ane")
        except ImportError as exc:
            raise ImportError("patch_hf(ane=True) requires torch_aurora.ane") from exc
        from .ane import patch_model_ane
    if ce_chunk_size <= 0:
        raise ValueError(f"ce_chunk_size must be positive, got {ce_chunk_size}")

    causal_lm = _unwrap_causal_lm(model)

    # If already patched, cleanly restore first so repeated calls are idempotent.
    if hasattr(causal_lm, _PATCH_RECORD_ATTR):
        unpatch_hf(causal_lm)

    record = _ModelPatchRecord()

    # 0. Optional 4-bit QLoRA quantization (runs before fused kernel hooks so
    # SwiGLU / RMSNorm / RoPE / ChunkedCE operate seamlessly over QloraLinear).
    if qlora:
        from .qlora import (
            DEFAULT_QLORA_TARGET_MODULES,
            _quantize_model_qlora_impl,
        )

        q_device, q_dtype = _infer_qlora_device_and_dtype(causal_lm, qlora_compute_dtype)
        targets = (
            DEFAULT_QLORA_TARGET_MODULES
            if qlora_target_modules is None
            else tuple(qlora_target_modules)
        )
        _, replaced = _quantize_model_qlora_impl(
            causal_lm,
            target_modules=targets,
            r=qlora_r,
            lora_alpha=qlora_alpha,
            lora_dropout=qlora_dropout,
            block_size=qlora_block_size,
            fmt=qlora_format,
            compute_dtype=q_dtype,
            device=q_device,
        )
        record.qlora_restores = replaced

    if fp8:
        # The converter changes trainability across the model. Retaining the
        # original dense parameters here would defeat FP8 memory savings.
        record.fp8_grad_flags = {name: p.requires_grad for name, p in causal_lm.named_parameters()}
        slots = [(parent, name, child.training)
                 for parent in causal_lm.modules()
                 for name, child in parent.named_children() if type(child) is nn.Linear]
        _, dtype = _infer_qlora_device_and_dtype(causal_lm, None)
        convert_model_fp8(causal_lm, mode=fp8_mode, r=fp8_r, lora_alpha=fp8_alpha,
                          block_size=fp8_block_size, compute_dtype=dtype)
        for parent, name, training in slots:
            child = getattr(parent, name)
            if isinstance(child, FP8Linear):
                child.train(training)
                record.fp8_restores.append((parent, name, child))

    if ane:
        record.ane_grad_flags = {
            name: p.requires_grad for name, p in causal_lm.named_parameters()
        }
        skip_modules: list[nn.Module] = []
        for sub in causal_lm.modules():
            cls_name = type(sub).__name__
            experts = getattr(sub, "_modules", {}).get("experts")
            if cls_name in ("Qwen3MoeSparseMoeBlock", "MixtralSparseMoeBlock"):
                if isinstance(experts, nn.Module):
                    skip_modules.append(experts)
            elif moe and isinstance(experts, nn.ModuleList):
                skip_modules.append(experts)
        _, record.ane_restores = patch_model_ane(
            causal_lm,
            mode=ane_mode,
            quant=ane_quant,
            split=ane_split,
            chunk_m=ane_chunk_m,
            min_tokens=ane_min_tokens,
            lora_r=ane_lora_r,
            lora_alpha=ane_lora_alpha,
            skip_modules=skip_modules,
            shared_surfaces=ane_shared_surfaces,
        )

    if peft_lora:
        _patch_peft_lora(causal_lm, record)

    # 1. Fused RMSNorm
    if rms_norm and hasattr(F, "rms_norm"):
        for sub in causal_lm.modules():
            if (
                type(sub).__name__ in _RMS_NORM_CLASSES
                and hasattr(sub, "weight")
                and hasattr(sub, "variance_epsilon")
            ):
                record.rms_norm_restores.append(_patch_rms_norm_module(sub))

    # 1a. Fused residual_add + post_attention_layernorm in dense DecoderLayers
    fused_res_rms_fn = (
        _get_torch_aurora_op("fused_residual_rms_norm") if residual_rms_norm else None
    )
    if residual_rms_norm and fused_res_rms_fn is not None:
        for sub in causal_lm.modules():
            if (
                type(sub).__name__ in _DECODER_LAYER_CLASSES
                and hasattr(sub, "input_layernorm")
                and hasattr(sub, "self_attn")
                and hasattr(sub, "post_attention_layernorm")
                and hasattr(sub, "mlp")
                and type(sub.post_attention_layernorm).__name__ in _RMS_NORM_CLASSES
                and hasattr(sub.post_attention_layernorm, "weight")
                and hasattr(sub.post_attention_layernorm, "variance_epsilon")
                and type(sub.mlp).__name__ in _MLP_CLASSES
            ):
                restored = _patch_decoder_layer_residual_rms_norm(sub, fused_res_rms_fn)
                if restored is not None:
                    record.residual_rms_norm_restores.append(restored)

    # 1b. Optional Gated DeltaNet gated RMSNorm (inference-only fast path)
    gdn_gated_rmsnorm_fn = _get_torch_aurora_op("gdn_gated_rmsnorm") if gdn else None
    if gdn and gdn_gated_rmsnorm_fn is not None:
        patched_gdn_ids: set[int] = set()
        for sub in causal_lm.modules():
            cls_name = type(sub).__name__
            norm_candidates: list[nn.Module] = []
            if cls_name in _GDN_NORM_CLASSES:
                norm_candidates.append(sub)
            elif cls_name in _GDN_BLOCK_CLASSES or (
                hasattr(sub, "conv1d") and hasattr(sub, "out_proj") and hasattr(sub, "norm")
            ):
                norm_mod = getattr(sub, "norm", None)
                if (
                    isinstance(norm_mod, nn.Module)
                    and type(norm_mod).__name__ not in _RMS_NORM_CLASSES
                    and type(norm_mod) is not nn.RMSNorm
                    and type(norm_mod) is not nn.LayerNorm
                ):
                    norm_candidates.append(norm_mod)
            for norm_mod in norm_candidates:
                if id(norm_mod) in patched_gdn_ids:
                    continue
                if _is_supported_gdn_norm(norm_mod):
                    patched_gdn_ids.add(id(norm_mod))
                    record.gdn_restores.append(
                        _patch_gdn_norm_module(norm_mod, gdn_gated_rmsnorm_fn)
                    )

    # 2. Fused SwiGLU MLP
    fused_swiglu_fn = _get_torch_aurora_op("fused_swiglu") if swiglu else None
    if swiglu and fused_swiglu_fn is not None:
        for sub in causal_lm.modules():
            if (
                type(sub).__name__ in _MLP_CLASSES
                and hasattr(sub, "gate_proj")
                and hasattr(sub, "up_proj")
                and hasattr(sub, "down_proj")
                and hasattr(sub, "act_fn")
                and _is_silu_activation(sub.act_fn)
            ):
                record.swiglu_restores.append(_patch_swiglu_module(sub, fused_swiglu_fn))

    moe_op = getattr(torch.ops.aurora, "moe_swiglu", None) if moe else None
    if moe_op is not None:
        for sub in causal_lm.modules():
            if type(sub).__name__ in ("Qwen3MoeSparseMoeBlock", "MixtralSparseMoeBlock"):
                _patch_moe_block(sub, record, moe_op)

    # 3. Fused RoPE
    fused_rope_fn = _get_torch_aurora_op("fused_rope") if rope else None
    if rope and fused_rope_fn is not None:
        record.rope_modules = _patch_rope_for_model(causal_lm, fused_rope_fn)

    # 4. Fused Chunked LM Head + CrossEntropy
    chunked_ce_fn = _get_torch_aurora_op("chunked_cross_entropy") if chunked_ce else None
    if (
        chunked_ce
        and chunked_ce_fn is not None
        and hasattr(causal_lm, "model")
        and hasattr(causal_lm, "lm_head")
        and (
            type(causal_lm).__name__ in _CAUSAL_LM_CLASSES
            or type(causal_lm).__name__.endswith("ForCausalLM")
        )
    ):
        record.causal_lm_restore = _patch_causal_lm_forward(
            causal_lm, chunked_ce_fn, ce_chunk_size
        )

    summary: dict[str, Any] = {
        "rms_norm": len(record.rms_norm_restores),
        "swiglu": len(record.swiglu_restores),
        "rope": len(record.rope_modules) > 0,
        "chunked_ce": record.causal_lm_restore is not None,
        "qlora": len(record.qlora_restores),
    }
    if record.peft_lora_restores:
        summary["peft_lora"] = len(record.peft_lora_restores)
    if fp8:
        summary["fp8"] = len(record.fp8_restores)
    if ane:
        summary["ane"] = len(record.ane_restores)
    if gdn:
        summary["gdn_norms"] = len(record.gdn_restores)
    if record.moe_blocks:
        summary["moe"] = record.moe_blocks
    if record.residual_rms_norm_restores:
        summary["residual_rms_norm"] = len(record.residual_rms_norm_restores)
    record.summary = summary
    setattr(causal_lm, _PATCH_RECORD_ATTR, record)
    return summary


def _restore_forward(mod: nn.Module, had_instance_fwd: bool, orig_fwd: Any) -> None:
    if had_instance_fwd:
        mod.forward = orig_fwd
    elif "forward" in mod.__dict__:
        del mod.__dict__["forward"]


def unpatch_hf(model: nn.Module) -> dict[str, Any]:
    """Restore every method, function, and QLoRA or FP8 module patched by :func:`patch_hf`."""
    causal_lm = _unwrap_causal_lm(model)
    record: _ModelPatchRecord | None = getattr(causal_lm, _PATCH_RECORD_ATTR, None)
    if record is None:
        return {
            "rms_norm": 0,
            "swiglu": 0,
            "rope": False,
            "chunked_ce": False,
            "qlora": 0,
        }

    for mod, forward in record.peft_lora_restores:
        if getattr(mod.__dict__.get("forward"), "__func__", None) is forward:
            _restore_forward(mod, False, None)

    for mod, had_fwd, orig_fwd in record.rms_norm_restores:
        _restore_forward(mod, had_fwd, orig_fwd)

    for mod, had_fwd, orig_fwd in record.residual_rms_norm_restores:
        _restore_forward(mod, had_fwd, orig_fwd)

    for mod, had_fwd, orig_fwd in record.gdn_restores:
        _restore_forward(mod, had_fwd, orig_fwd)

    for mod, had_fwd, orig_fwd in record.swiglu_restores:
        _restore_forward(mod, had_fwd, orig_fwd)

    for mod, had_fwd, orig_fwd in record.moe_restores:
        _restore_forward(mod, had_fwd, orig_fwd)

    rope_restored = False
    for py_mod in record.rope_modules:
        mid = id(py_mod)
        rope_rec = _ROPE_PATCHES.get(mid)
        if rope_rec is not None:
            rope_rec.owners.discard(causal_lm)
            if len(rope_rec.owners) == 0:
                if getattr(py_mod, "apply_rotary_pos_emb", None) is rope_rec.patched_fn:
                    setattr(py_mod, "apply_rotary_pos_emb", rope_rec.orig_fn)
                _ROPE_PATCHES.pop(mid, None)
                rope_restored = True

    if record.causal_lm_restore is not None:
        mod, had_fwd, orig_fwd = record.causal_lm_restore
        _restore_forward(mod, had_fwd, orig_fwd)

    qlora_restored = 0
    for parent, child_name, qmod in record.qlora_restores:
        if getattr(parent, child_name, None) is qmod and hasattr(qmod, "merge_to_linear"):
            setattr(parent, child_name, qmod.merge_to_linear())
            qlora_restored += 1

    fp8_restored = 0
    for parent, name, projection in record.fp8_restores:
        if getattr(parent, name, None) is projection:
            setattr(parent, name, projection.to_linear().train(projection.training))
            fp8_restored += 1
    if record.fp8_grad_flags:
        for name, param in causal_lm.named_parameters():
            if name in record.fp8_grad_flags:
                param.requires_grad_(record.fp8_grad_flags[name])

    ane_restored = 0
    if record.ane_restores:
        from .ane import unpatch_model_ane

        ane_restored = unpatch_model_ane(record.ane_restores)
    if record.ane_grad_flags:
        for name, param in causal_lm.named_parameters():
            if name in record.ane_grad_flags:
                param.requires_grad_(record.ane_grad_flags[name])

    restored_summary = {
        "rms_norm": len(record.rms_norm_restores),
        "swiglu": len(record.swiglu_restores),
        "rope": rope_restored,
        "chunked_ce": record.causal_lm_restore is not None,
        "qlora": qlora_restored,
    }
    if record.peft_lora_restores:
        restored_summary["peft_lora"] = len(record.peft_lora_restores)
    if "fp8" in record.summary:
        restored_summary["fp8"] = fp8_restored
    if "ane" in record.summary:
        restored_summary["ane"] = ane_restored
    if "gdn_norms" in record.summary:
        restored_summary["gdn_norms"] = len(record.gdn_restores)
    if record.moe_blocks:
        restored_summary["moe"] = record.moe_blocks
    if "residual_rms_norm" in record.summary:
        restored_summary["residual_rms_norm"] = len(record.residual_rms_norm_restores)
    delattr(causal_lm, _PATCH_RECORD_ATTR)
    return restored_summary
