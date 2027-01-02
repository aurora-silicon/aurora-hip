"""Automatic training policies, Hugging Face integration and adapter APIs."""

import os
import sys

import torch
import torch_aurora as _backend

from . import ane, fp8, hf_patch, modernbert, optim, qlora
from .ane import patch_model_ane, unpatch_model_ane
from .fp8 import convert_model_fp8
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
    "patch_model_ane",
    "unpatch_model_ane",
    "convert_model_fp8",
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


def _install_compiler_rules(is_aurora_trace):
    from . import _compile

    return _compile.install(is_aurora_trace)


def _activate():
    policy = None
    modules = [hf_patch, modernbert, optim, qlora]
    if (os.environ.get("TORCH_AURORA_AUTO_TRAINING", "1") != "0"
            and hasattr(torch.ops.torch_aurora, "_can_swiglu_down")):
        from . import _training

        modules.append(_training)
        policy = _training
    _backend.register_training_api(
        sys.modules[__name__], modules=modules, extensions=(ane, fp8),
        compiler_init=_install_compiler_rules,
    )
    # Only touch process-wide PyTorch defaults after alias validation succeeds.
    if policy is not None:
        policy.install()
        policy.install_adamw()


_activate()
