"""Prove the full-sequence causal mask from static FX operations alone."""

from __future__ import annotations

import operator

import torch
from torch import fx


class _Mismatch(Exception):
    pass


def _same(actual, expected):
    if type(expected) is tuple:
        return (isinstance(actual, tuple) and len(actual) == len(expected)
                and all(_same(a, b) for a, b in zip(actual, expected)))
    return type(actual) is type(expected) and actual == expected


def is_static_causal(mask: fx.Node) -> bool:
    """Recognize the Transformers unpadded, uncached mask at the SDPA call.

    Match the construction, including the position source and every slice,
    rather than a sample value. An offset, extra mask, input or mutation must
    fail closed. No tensor is read or materialized while compiling.
    """
    if mask.op != "call_method" or mask.target != "expand" or len(mask.args) != 5:
        return False
    _, batch, _, length, _ = mask.args
    if type(batch) is not int or type(length) is not int or batch < 1 or length < 2:
        return False

    # Bound the walk even when a supplied mask depends on an entire model.
    deps = set()
    pending = [mask]
    while pending:
        node = pending.pop()
        if node not in deps:
            if len(deps) >= 32 or node.op not in ("call_function", "call_method"):
                return False
            deps.add(node)
            pending.extend(node.all_input_nodes)
    nodes = iter(n for n in mask.graph.nodes if n in deps)
    device = torch.device("aurora", 0)

    def take(target, *args, **kwargs):
        n = next(nodes, None)
        # All matched ranges have integral bounds and default to int64.
        if target is torch.arange and n is not None and "dtype" in n.kwargs:
            kwargs["dtype"] = torch.long
        kind = "call_method" if isinstance(target, str) else "call_function"
        if (n is None or n.op != kind or n.target != target or not _same(n.args, args)
                or n.kwargs.keys() != kwargs.keys()
                or not all(_same(n.kwargs[k], v) for k, v in kwargs.items())):
            raise _Mismatch
        return n

    def positions():
        return take(operator.add, take(torch.arange, length, device=device), 0)

    try:
        # Starting at zero and advancing by one makes every segment id zero.
        pos = take("unsqueeze", positions(), 0)
        # Transformers skips the batch expansion for one sequence.
        ids = pos if batch == 1 else take("expand", pos, batch, -1)
        all_rows = slice(None)
        first = take(operator.getitem, ids, (all_rows, slice(1)))
        prev = take(operator.sub, first, 1)
        delta = take(torch.diff, ids, prepend=prev, dim=-1)
        segments = take("cumsum", take(operator.ne, delta, 1), -1)
        seq = take("expand", pos, batch, -1)

        batches = take(torch.arange, batch, device=device)
        q, k = positions(), positions()
        b = take(operator.getitem, batches, (all_rows, None, None, None))
        i = take(operator.getitem, q, (None, None, all_rows, None))
        j = take(operator.getitem, k, (None, None, None, all_rows))
        ones = take("new_ones", i, (), dtype=torch.bool)

        def compare(table, op):
            row = take(operator.getitem, table, (b, i))
            col = take(operator.getitem, table, (b, j))
            return take("to", op(row, col), device)

        causal = compare(seq, lambda row, col: take(operator.le, col, row))
        allowed = take(operator.and_, ones, causal)
        same_segment = compare(segments, lambda row, col: take(operator.eq, row, col))
        combined = take(operator.and_, allowed, same_segment)
        if take("expand", combined, batch, -1, length, length) is not mask:
            return False
    except _Mismatch:
        return False

    # Reject other consumers, including writes via aliases. Rotary embeddings
    # also read the positions, but only after the mask has been computed.
    for n in deps:
        for user in n.users:
            if user not in deps and not (n is pos and mask < user):
                return False
    return True
