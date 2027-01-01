"""Automatic training policies, Hugging Face integration and adapter APIs."""

import os
import sys

import torch
import torch_aurora as _backend

from . import hf_patch, modernbert, optim, qlora
from .hf_patch import patch_hf, unpatch_hf
from .modernbert import modernbert_attention
from .optim import AdamW8bit
from .qlora import (
    DEFAULT_QLORA_TARGET_MODULES,
    QLORA_FORMAT_INT4,
    QLORA_FORMAT_NF4,
    QloraLinear,
    export_peft_adapter,
    format_qlora_name,
    from_pretrained_qlora,
    load_lora_adapters,
    load_lora_state_dict,
    load_peft_adapter,
    lora_state_dict,
    parse_qlora_format,
    quantize_model_qlora,
    save_lora_adapters,
)

__all__ = [
    "hf_patch",
    "modernbert",
    "optim",
    "qlora",
    "patch_hf",
    "unpatch_hf",
    "modernbert_attention",
    "AdamW8bit",
    "DEFAULT_QLORA_TARGET_MODULES",
    "QLORA_FORMAT_INT4",
    "QLORA_FORMAT_NF4",
    "QloraLinear",
    "export_peft_adapter",
    "format_qlora_name",
    "from_pretrained_qlora",
    "load_lora_adapters",
    "load_lora_state_dict",
    "load_peft_adapter",
    "lora_state_dict",
    "parse_qlora_format",
    "quantize_model_qlora",
    "save_lora_adapters",
]


def _activate():
    # Old imports and pickled references must resolve to the same objects as
    # the new APIs. Keep a single set of model patches and optimizer classes.
    for name in __all__:
        setattr(_backend, name, globals()[name])
    for module in (hf_patch, modernbert, optim, qlora):
        sys.modules["torch_aurora." + module.__name__.rsplit(".", 1)[1]] = module

    if (os.environ.get("TORCH_AURORA_AUTO_TRAINING", "1") != "0"
            and hasattr(torch.ops.torch_aurora, "_can_swiglu_down")):
        from . import _training

        _backend._training = sys.modules["torch_aurora._training"] = _training
        _training.install()
        _training.install_adamw()


_activate()
