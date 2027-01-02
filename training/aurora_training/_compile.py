"""Hugging Face tracing rules, installed only for the Aurora compiler."""

import operator
import sys

import torch


def _generated_positions(positions) -> bool:
    """Prove that every row is an unmodified, contiguous range from zero."""
    node = getattr(getattr(positions, "proxy", None), "node", None)
    expected_users = ()
    for op in ("expand", "unsqueeze", operator.add):
        if not isinstance(node, torch.fx.Node) or not node.args or node.kwargs:
            return False
        # At entry to the packing check, even a view of these positions
        # might already have been used to write a different sequence.
        if node.target != op:
            if op == "expand" and node.target == "unsqueeze":
                continue
            return False
        if node.op != ("call_method" if isinstance(op, str) else "call_function"):
            return False
        if tuple(node.users) != expected_users:
            return False
        if op == "expand":
            if (len(node.args) != 3 or type(node.args[1]) is not int or node.args[1] < 1
                    or type(node.args[2]) is not int or node.args[2] != -1):
                return False
        elif len(node.args) != 2 or type(node.args[1]) is not int or node.args[1] != 0:
            return False
        expected_users, node = (node,), node.args[0]
    return (isinstance(node, torch.fx.Node) and node.target is torch.arange
            and len(node.args) == 1 and type(node.args[0]) is int and node.args[0] > 1
            and tuple(node.users) == expected_users and node.kwargs.keys() <= {"device", "dtype"}
            and node.kwargs.get("device") == torch.device("aurora", 0)
            and node.kwargs.get("dtype", torch.long) is torch.long)


def install(is_aurora_trace):
    # Transformers suppresses the data-dependent packing check while tracing.
    # For caller positions that can force math SDPA on otherwise dense inputs.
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
                if (tx.f_code is packed.__code__ and not tx.one_graph and args
                        and is_aurora_trace(tx, args[0])):
                    return ConstantVariable.create(False)
                return super().call_function(tx, args, kwargs)

        rules = trace_rules.get_torch_obj_rule_map()
        rules.setdefault(tracing, PackingCheck)
        preprocess = getattr(masking, "_preprocess_mask_arguments", None)
        if not hasattr(preprocess, "__code__"):
            return

        class GeneratedPositions(UserFunctionVariable):
            def call_function(self, tx, args, kwargs):
                # Match the eager packing result before HF decides whether
                # a window, a chunk or an overlay requires a mask at all.
                if (tx.f_code is preprocess.__code__ and not tx.one_graph and len(args) == 1
                        and not kwargs and is_aurora_trace(tx, args[0]) and _generated_positions(args[0])):
                    return ConstantVariable.create(None)
                return super().call_function(tx, args, kwargs)

        rules.setdefault(packed, GeneratedPositions)
