"""Transformers attention backend for unpadded ModernBERT on Aurora."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class _Window:
    # Preserve the original mask factory for calls that need ordinary SDPA.
    kwargs: dict


def _mask(**kwargs):
    from transformers.masking_utils import sdpa_mask

    # Only the built-in bidirectional window builder sets local_size and
    # permits a bidirectional skip. Overlays and packed documents disable it.
    size = kwargs.get("local_size")
    config = kwargs.get("config")
    if (
        getattr(config, "model_type", None) == "modernbert"
        and isinstance(size, int)
        and 0 <= size <= 2**31 - 1
        and size == config.sliding_window
        and kwargs.get("allow_is_bidirectional_skip", False)
        and not kwargs.get("use_vmap", False)
        and kwargs.get("attention_mask") is None
        and kwargs.get("q_offset", 0) == 0
        and kwargs.get("kv_offset", 0) == 0
        and kwargs["q_length"] == kwargs["kv_length"]
    ):
        return _Window(kwargs)
    return sdpa_mask(**kwargs)


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import sdpa_mask

    if isinstance(attention_mask, _Window):
        spec = attention_mask.kwargs
        # ModernBERT passes radius + 1 to flash backends. The mask builder
        # has the actual inclusive distance, including for odd window sizes.
        if (
            query.device.type == "aurora"
            and query.dtype in (torch.bfloat16, torch.float16)
            and query.dtype == key.dtype == value.dtype
            and query.shape == key.shape == value.shape
            and query.ndim == 4 and query.shape[-1] == 64 and query.numel()
            and query.shape[-2] == spec["q_length"]
            and not dropout
            and not kwargs.get("is_causal", module.is_causal)
            and kwargs.get("position_bias") is None
            and kwargs.get("softcap") is None
            and (scaling is None or scaling > 0)
            and hasattr(torch.ops.torch_aurora, "flash_attn_window")
        ):
            out = torch.ops.torch_aurora.flash_attn_window(
                query, key, value, spec["local_size"], False, 0.125 if scaling is None else scaling
            )
            return out.transpose(1, 2).contiguous(), None
        attention_mask = sdpa_mask(**spec)
    return sdpa_attention_forward(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
    )


def modernbert_attention() -> str:
    """Register and return the opt-in Transformers attention implementation name."""
    from transformers.masking_utils import AttentionMaskInterface
    from transformers.modeling_utils import AttentionInterface

    name = "aurora_modernbert"
    AttentionMaskInterface.register(name, _mask)
    AttentionInterface.register(name, _attention)
    return name
