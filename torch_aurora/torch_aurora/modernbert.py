"""Transformers attention backend for unpadded ModernBERT on Aurora."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import cached_property, wraps

import torch


@dataclass
class _Window:
    # Preserve the original mask factory for calls that need ordinary SDPA.
    kwargs: dict

    @cached_property
    def dense(self):
        # HF shares this window across the local layers of one forward pass.
        # Materialize at most one mask, even for FP32 or dropout training.
        from transformers.masking_utils import sdpa_mask

        return sdpa_mask(**self.kwargs)


def _mask(**kwargs):
    from transformers.masking_utils import sdpa_mask

    # Only the built-in bidirectional window builder sets local_size and
    # permits a bidirectional skip. Overlays and packed documents disable it.
    size = kwargs.get("local_size")
    config = kwargs.get("config")
    if (
        getattr(config, "model_type", None) == "modernbert"
        and type(size) is int
        and 0 <= size <= 2**31 - 1
        and size == config.sliding_window
        and kwargs.get("allow_is_bidirectional_skip", False)
        and not kwargs.get("use_vmap", False)
        and not kwargs.get("allow_is_causal_skip", True)
        and getattr(kwargs.get("device"), "type", None) == "aurora"
        and kwargs.get("q_offset", 0) == 0
        and kwargs.get("kv_offset", 0) == 0
        and kwargs.get("q_length") is not None
        and kwargs["q_length"] == kwargs.get("kv_length")
    ):
        if kwargs.get("attention_mask") is not None:
            # Let HF check for padding once, just as for global attention.
            # local_size controls the skip decision. The mask function still
            # includes the window if HF needs to materialize a padded mask.
            mask = sdpa_mask(**{**kwargs, "local_size": None})
            if mask is not None:
                return mask
        return _Window(kwargs)
    return sdpa_mask(**kwargs)


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if isinstance(attention_mask, _Window):
        spec = attention_mask.kwargs
        causal = kwargs.get("is_causal")
        if causal is None:
            causal = module.is_causal
        # ModernBERT passes radius + 1 to flash backends. The mask builder
        # has the actual inclusive distance, including for odd window sizes.
        if (
            query.device.type == "aurora"
            and query.device == key.device == value.device
            and type(query) is type(key) is type(value) is torch.Tensor
            and query.dtype in (torch.bfloat16, torch.float16)
            and query.dtype == key.dtype == value.dtype
            and query.shape == key.shape == value.shape
            and query.ndim == 4 and query.shape[-1] == 64 and 0 < query.numel() <= 2**31 - 1
            and query.shape[-2] == spec["q_length"]
            and not dropout
            and not causal
            and not torch.jit.is_tracing()
            and torch.autograd.forward_ad._current_level < 0
            and not torch._C._are_functorch_transforms_active()
            and kwargs.get("position_bias") is None
            and kwargs.get("softcap") is None
            and (scaling is None or 2**-149 <= scaling <= torch.finfo(torch.float32).max)
            and hasattr(torch.ops.torch_aurora, "flash_attn_window")
        ):
            out = torch.ops.torch_aurora.flash_attn_window(
                query, key, value, spec["local_size"], False, 0.125 if scaling is None else scaling
            )
            return out.transpose(1, 2).contiguous(), None
        attention_mask = attention_mask.dense
    return sdpa_attention_forward(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
    )


def modernbert_attention() -> str:
    """Register and return the Transformers attention implementation name."""
    from transformers.masking_utils import AttentionMaskInterface
    from transformers.modeling_utils import AttentionInterface

    name = "aurora_modernbert"
    AttentionMaskInterface.register(name, _mask)
    AttentionInterface.register(name, _attention)
    return name


_MODELING = "transformers.models.modernbert.modeling_modernbert"


def _observe_default(module):
    """Record the choice before HF normalizes both None and explicit SDPA to 'sdpa'."""
    base = getattr(module, "ModernBertPreTrainedModel", None)
    choose = getattr(base, "get_correct_attn_implementation", None)
    set_backend = getattr(base, "set_attn_implementation", None)
    masks = sys.modules.get("transformers.masking_utils")
    if (choose is None or set_backend is None or not getattr(base, "_supports_attention_backend", False)
            or not hasattr(module, "create_bidirectional_sliding_window_mask")
            or not hasattr(masks, "AttentionMaskInterface")
            or not hasattr(masks, "sdpa_mask")
            or "set_attn_implementation" in vars(base)
            or "get_correct_attn_implementation" in vars(base)):
        return

    @wraps(choose)
    def select(self, requested_attention, *args, **kwargs):
        result = choose(self, requested_attention, *args, **kwargs)
        if (requested_attention is None and result == "sdpa"
                and type(self).__module__ == _MODELING):
            self._aurora_default_sdpa = True
        return result

    @wraps(set_backend)
    def override(self, *args, **kwargs):
        # Even setting "sdpa" while it is already the default is an opt-out.
        result = set_backend(self, *args, **kwargs)
        vars(self).pop("_aurora_default_sdpa", None)
        return result

    base.get_correct_attn_implementation = select
    base.set_attn_implementation = override


def install():
    """Observe only the optional ModernBERT import, never import HF during torch startup."""
    from importlib.machinery import PathFinder, SourceFileLoader

    if _MODELING in sys.modules:
        _observe_default(sys.modules[_MODELING])
        return
    if PathFinder not in sys.meta_path:
        return

    class Loader(SourceFileLoader):
        def exec_module(self, module):
            super().exec_module(module)
            _observe_default(module)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)

    class Finder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != _MODELING:
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec is not None and type(spec.loader) is SourceFileLoader:
                spec.loader = Loader(fullname, spec.origin)
            return spec

    finder = Finder()
    sys.meta_path.insert(sys.meta_path.index(PathFinder), finder)


def prepare(model):
    """Select once on transfer, leaving explicit choices and custom kernels alone."""
    if not vars(model).pop("_aurora_default_sdpa", False):
        return
    config = model.config
    if (config._attn_implementation != "sdpa" or getattr(model, "kernel_config", None) is not None
            or config.hidden_size != 64 * config.num_attention_heads
            or "sliding_attention" not in (getattr(config, "layer_types", None) or ())):
        return
    model.set_attn_implementation(modernbert_attention())
