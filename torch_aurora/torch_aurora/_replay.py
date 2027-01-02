"""Ownership-safe HIP graph replay with DIRECT read-only stable inputs.

Each captured input slot is either:
- ``DIRECT``: reads the caller's live storage directly without a staging copy.
  Only a ``StorageWeakRef`` is held (no strong caller retention), and every
  replay verifies live storage identity, backing pointer, byte size, view
  offset, layout, dtype, device, and inference state.  In-place updates
  (including ``.data``, detached aliases, and inference tensors) are seen
  directly; on any pointer/storage change the old caller buffer is never
  written to and the slot demotes to ``COPY`` with bounded recapture.
- ``COPY``: an exclusively owned static buffer cloned at capture and copied
  into unconditionally on every replay (never skipped on unchanged pointer).

Graph-allocated outputs stay private and are cloned on every replay so public
ownership, aliasing, ``resize_()``, ``retain_graph``, and multiple live
forwards before backward preserve eager semantics.
"""

from __future__ import annotations

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from . import _C

_WARMUP_CALLS, _MAX_RECAPTURES = 2, 4
_ALLOWED_TYPES = (torch.Tensor, torch.nn.Parameter)
_OUT_NONE, _OUT_IN_SAME, _OUT_IN_DETACH, _OUT_IN_VIEW, _OUT_OWNED, _OUT_ALIAS_DETACH, _OUT_ALIAS_VIEW = range(7)
_STAT_KEYS = ("graph_captures", "graph_replays", "graph_recaptures", "graph_input_copies", "graph_input_copies_skipped")


def init_stats(stats: dict[str, int]) -> None:
    for key in _STAT_KEYS:
        stats.setdefault(key, 0)


class _Guard:
    """Non-retaining live-storage and address guard for one DIRECT input."""

    __slots__ = ("idx", "ref", "ref_cdata", "cdata", "data_ptr", "storage_ptr", "nbytes", "offset")

    def __init__(self, idx: int, x: torch.Tensor) -> None:
        s = x.untyped_storage()
        ref = StorageWeakRef(s)
        self.idx, self.ref, self.ref_cdata, self.cdata = idx, ref, ref.cdata, s._cdata
        self.data_ptr, self.storage_ptr, self.nbytes, self.offset = x.data_ptr(), s.data_ptr(), s.nbytes(), x.storage_offset()

    def ok(self, x: torch.Tensor, raw_expired) -> bool:
        if raw_expired(self.ref_cdata) if raw_expired is not None else self.ref.expired():
            return False
        s = x.untyped_storage()
        return (s._cdata == self.cdata and x.data_ptr() == self.data_ptr
                and s.data_ptr() == self.storage_ptr and s.nbytes() == self.nbytes
                and x.storage_offset() == self.offset)


def _plan_outputs(cap_in, direct_ids: set[int], result, *, retain_owned: bool = True):
    """Validate and classify outputs without retaining references to input storages."""
    if not isinstance(result, (tuple, list)):
        return None
    in_by_storage: dict[int, list[int]] = {}
    for i, ci in enumerate(cap_in):
        in_by_storage.setdefault(ci.untyped_storage()._cdata, []).append(i)
    owned: dict[int, tuple[int, torch.Tensor]] = {}
    specs: list[tuple] = []

    for out_idx, x in enumerate(result):
        if x is None:
            specs.append((_OUT_NONE,))
            continue
        if not isinstance(x, torch.Tensor) or x.device.type != "aurora" or x.is_conj() or x.is_neg():
            return None
        cdata = x.untyped_storage()._cdata
        if cdata in in_by_storage:
            same = detach = view_i = view_delta = None
            for i in in_by_storage[cdata]:
                ci = cap_in[i]
                if x.dtype is not ci.dtype:
                    continue
                if x is ci:
                    same = i
                    break
                if detach is None and x.shape == ci.shape and x.stride() == ci.stride() and x.storage_offset() == ci.storage_offset():
                    detach = i
                delta = x.storage_offset() - ci.storage_offset()
                if delta >= 0 and (view_delta is None or view_delta < 0 or delta < view_delta):
                    view_i, view_delta = i, delta
                elif delta < 0 and i in direct_ids and view_delta is None:
                    view_i, view_delta = i, delta
            if same is not None:
                specs.append((_OUT_IN_SAME, same))
            elif detach is not None:
                specs.append((_OUT_IN_DETACH, detach))
            elif view_i is not None:
                specs.append((_OUT_IN_VIEW, view_i, x.shape, x.stride(), view_delta))
            else:
                return None
            continue
        if cdata in owned:
            p_idx, p = owned[cdata]
            if x.dtype is not p.dtype:
                return None
            if x.shape == p.shape and x.stride() == p.stride() and x.storage_offset() == p.storage_offset():
                specs.append((_OUT_ALIAS_DETACH, p_idx))
            elif p.is_contiguous() and x.is_contiguous() and x.storage_offset() == p.storage_offset() and x.numel() == p.numel():
                specs.append((_OUT_ALIAS_VIEW, p_idx, x.shape))
            else:
                return None
            continue
        owned[cdata] = (out_idx, x)
        specs.append((_OUT_OWNED, x if retain_owned else None))
    return tuple(specs)


def replay(fn, stats: dict[str, int]):
    """Warm two real calls, then capture with DIRECT read-only stable inputs."""
    init_stats(stats)
    raw_expired = getattr(torch.UntypedStorage, "_expired", None)
    current_stream, is_inf_mode, is_grad, no_grad = (
        torch.aurora.current_stream, torch.is_inference_mode_enabled, torch.is_grad_enabled, torch.no_grad
    )
    warmups = recaptures = n_args = 0
    disabled = False
    exp_stream = exp_inf_mode = graph = warm_obs = None
    exp_meta = direct_slots = copy_slots = copy_buffers = output_specs = ()
    stable_in: list[bool] = []
    demoted: list[bool] = []

    def _clear() -> None:
        nonlocal graph, direct_slots, copy_slots, copy_buffers, output_specs
        graph = None
        direct_slots = copy_slots = copy_buffers = output_specs = ()

    def _matches(args: tuple, sid: int, inf: bool) -> bool:
        if len(args) != n_args or sid != exp_stream or inf is not exp_inf_mode:
            return False
        for x, (shape, stride, dtype, device, is_inf) in zip(args, exp_meta):
            if (type(x) not in _ALLOWED_TYPES or x.shape != shape or x.stride() != stride
                    or x.dtype is not dtype or x.device != device or x.is_inference() is not is_inf
                    or x.is_neg() or x.is_conj()):
                return False
        return True

    def _materialize(args: tuple) -> tuple:
        values = []
        for spec in output_specs:
            kind = spec[0]
            if kind == _OUT_NONE:
                val = None
            elif kind == _OUT_IN_SAME:
                val = args[spec[1]]
            elif kind == _OUT_IN_DETACH:
                val = args[spec[1]].detach()
            elif kind == _OUT_IN_VIEW:
                src = args[spec[1]]
                val = src.as_strided(spec[2], spec[3], src.storage_offset() + spec[4])
            elif kind == _OUT_OWNED:
                val = spec[1].clone()
            elif kind == _OUT_ALIAS_DETACH:
                val = values[spec[1]].detach()
            else:
                val = values[spec[1]].view(spec[2])
            values.append(val)
        return tuple(values)

    def _capture(args: tuple, *, is_recapture: bool) -> tuple:
        nonlocal disabled, warm_obs, graph, direct_slots, copy_slots, copy_buffers, output_specs
        if not is_recapture:
            for i in range(n_args):
                obs = warm_obs[i] if warm_obs is not None else None
                if not demoted[i] and not (stable_in[i] and obs is not None and args[i].numel() > 0 and args[i].data_ptr() != 0 and obs.ok(args[i], raw_expired)):
                    demoted[i] = True
            warm_obs = None
        elif recaptures >= _MAX_RECAPTURES:
            demoted[:] = [True] * n_args

        new_direct, direct_ids, new_copies, new_bufs, cap_in = [], set(), [], [], []
        # Inputs are detached below. Restrict no_grad to capture itself so
        # an eager retry always inherits the caller's grad mode.
        for i, x in enumerate(args):
            if not demoted[i] and x.numel() > 0 and x.data_ptr() != 0:
                new_direct.append(_Guard(i, x))
                direct_ids.add(i)
                cap_in.append(x.detach())
                new_bufs.append(None)
            else:
                buf = x.detach().clone()
                if buf.stride() != x.stride():
                    disabled = True
                    _clear()
                    return fn(*args)
                cap_in.append(buf)
                new_bufs.append(buf)
                if buf.numel() > 0:
                    new_copies.append((i, buf))
        candidate = torch.aurora.Graph()
        try:
            with no_grad(), torch.aurora.graph(candidate):
                result = fn(*cap_in)
        except RuntimeError:
            disabled = True
            _clear()
            return fn(*args)

        plan = _plan_outputs(cap_in, direct_ids, result)
        del result, cap_in
        if plan is None:
            disabled = True
            _clear()
            return fn(*args)

        graph, direct_slots, copy_slots, copy_buffers, output_specs = (
            candidate, tuple(new_direct), tuple(new_copies), tuple(new_bufs), plan
        )
        stats["graph_captures"] += 1
        stats["graph_recaptures"] += int(is_recapture)
        stats["graph_input_copies"] += len(copy_slots)
        stats["graph_input_copies_skipped"] += len(direct_slots)
        graph.replay()
        stats["graph_replays"] += 1
        return _materialize(args)

    def run(*args):
        nonlocal warmups, recaptures, disabled, exp_stream, exp_inf_mode, n_args, exp_meta, warm_obs, stable_in, demoted
        if disabled or not args:
            return fn(*args)
        sid, inf = current_stream().stream_id, is_inf_mode()

        if graph is not None:
            if not _matches(args, sid, inf):
                return fn(*args)
            mismatched = None
            for slot in direct_slots:
                if not slot.ok(args[slot.idx], raw_expired):
                    if mismatched is None:
                        mismatched = []
                    mismatched.append(slot.idx)
            if mismatched is not None:
                for idx in mismatched:
                    demoted[idx] = True
                _clear()
                recaptures += 1
                return _capture(args, is_recapture=True)
            if copy_slots:
                if is_grad():
                    with no_grad():
                        for idx, dst in copy_slots:
                            dst.copy_(args[idx])
                else:
                    for idx, dst in copy_slots:
                        dst.copy_(args[idx])
                stats["graph_input_copies"] += len(copy_slots)
            stats["graph_input_copies_skipped"] += len(direct_slots)
            graph.replay()
            stats["graph_replays"] += 1
            return _materialize(args)

        if exp_stream is None:
            if not all(type(x) in _ALLOWED_TYPES and x.device.type == "aurora" and not x.is_neg() and not x.is_conj() for x in args):
                disabled = True
                return fn(*args)
            exp_stream, exp_inf_mode, n_args = sid, inf, len(args)
            exp_meta = tuple((x.shape, x.stride(), x.dtype, x.device, x.is_inference()) for x in args)
            demoted = [False] * n_args
        elif not _matches(args, sid, inf):
            return fn(*args)

        if warmups < _WARMUP_CALLS:
            if warmups == 1 and warm_obs is not None:
                for i in range(n_args):
                    if stable_in[i] and (warm_obs[i] is None or not warm_obs[i].ok(args[i], raw_expired)):
                        stable_in[i] = False
            fallbacks = _C.cpu_fallback_count()
            result = fn(*args)
            warmups += 1
            if _C.cpu_fallback_count() != fallbacks or _plan_outputs(args, set(), result, retain_owned=False) is None:
                disabled, warm_obs = True, None
                return result
            if warmups == 1:
                warm_obs = [_Guard(i, x) if x.numel() > 0 and x.data_ptr() != 0 else None for i, x in enumerate(args)]
                stable_in = [obs is not None for obs in warm_obs]
            return result

        return _capture(args, is_recapture=False)

    return run
