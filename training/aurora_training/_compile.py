"""Hugging Face tracing rules, installed only for the Aurora compiler."""

import sys


def install(is_aurora_trace):
    # Transformers suppresses the data-dependent packing check while tracing.
    # That forces a dense mask (and math SDPA) even on plain causal sequences.
    # Permit the same graph break and value check as eager. Never assume a
    # user-provided position sequence is unpacked, or change the HF module.
    masking = sys.modules.get("transformers.masking_utils")
    packed = getattr(masking, "find_packed_sequence_indices", None)
    tracing = getattr(masking, "is_tracing", None)
    if tracing is not None and hasattr(packed, "__code__"):
        from torch._dynamo import trace_rules
        from torch._dynamo.variables import ConstantVariable, UserFunctionVariable

        class PackingCheck(UserFunctionVariable):
            def call_function(self, tx, args, kwargs):
                if tx.f_code is packed.__code__ and not tx.one_graph and args and is_aurora_trace(tx, args[0]):
                    return ConstantVariable.create(False)
                return super().call_function(tx, args, kwargs)

        trace_rules.get_torch_obj_rule_map().setdefault(tracing, PackingCheck)
