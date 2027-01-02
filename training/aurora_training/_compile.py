"""Hugging Face tracing rules, installed only for the Aurora compiler."""

import operator
import sys

import torch


def _generated_positions(mask) -> bool:
    """Keep the HF segment calculation in graph for static arange positions.

    This only decides whether to force a graph break. Transformers still
    constructs the full mask, and SDPA must independently prove causality.
    """
    node = getattr(getattr(mask, "proxy", None), "node", None)
    for op in ("cumsum", operator.ne, torch.diff, "expand", "unsqueeze", operator.add):
        if not isinstance(node, torch.fx.Node) or not node.args:
            return False
        if op == "expand" and node.target == "unsqueeze":
            continue  # One sequence already has the required batch dimension.
        if node.target != op:
            return False
        # An intervening view can write through to the positions, even
        # when the original producer chain is unchanged. Only the diff
        # reads its input twice, once through the prepended first column.
        source = node.args[0]
        if not isinstance(source, torch.fx.Node):
            return False
        if op is torch.diff:
            prev = node.kwargs.get("prepend")
            if not isinstance(prev, torch.fx.Node) or prev.target != operator.sub or len(prev.args) != 2:
                return False
            first = prev.args[0]
            if (not isinstance(first, torch.fx.Node) or first.target != operator.getitem
                    or first.args != (source, (slice(None), slice(1)))
                    or set(source.users) != {first, node} or set(first.users) != {prev}):
                return False
        elif len(source.users) != 1:
            return False
        if op == "unsqueeze" and node.args[1:] != (0,):
            return False
        if op == "expand" and (len(node.args) != 3 or type(node.args[1]) is not int
                               or type(node.args[2]) is not int or node.args[2] != -1):
            return False
        if op is operator.add and (len(node.args) != 2 or type(node.args[1]) is not int or node.args[1] != 0):
            return False
        node = source
    return (isinstance(node, torch.fx.Node) and node.target is torch.arange
            and len(node.args) == 1 and type(node.args[0]) is int and node.args[0] > 1
            and node.kwargs.keys() <= {"device", "dtype"}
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
                        and is_aurora_trace(tx, args[0]) and not _generated_positions(args[0])):
                    return ConstantVariable.create(False)
                return super().call_function(tx, args, kwargs)

        trace_rules.get_torch_obj_rule_map().setdefault(tracing, PackingCheck)
