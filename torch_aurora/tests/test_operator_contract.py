"""Operator registration, Fake/Meta, autograd, capture and Dynamo hook contract tests."""

from __future__ import annotations

import gc
from pathlib import Path
import types

import pytest
import torch
from torch.nn import functional as F

_AU = pytest.importorskip("torch_aurora")
_AURORA_AVAILABLE = _AU.is_available()

from torch_aurora import _compile_training, _compiler_ops, _dynamo_hooks  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _release_graphs():
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _canonical_contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    acc = 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= max(dim, 1)
    return tuple(reversed(strides))


def _assert_canonical_contiguous(t: torch.Tensor) -> None:
    assert t.is_contiguous()
    assert tuple(t.stride()) == _canonical_contiguous_strides(tuple(t.shape))


def _au_tensor(*shape: int, dtype: torch.dtype = torch.float32, requires_grad: bool = True) -> torch.Tensor:
    return (torch.randn(shape) * 0.25).to("aurora", dtype).requires_grad_(requires_grad)


# ---------------------------------------------------------------------------
# 1. Consolidated registry, zero-drift metadata & capture eligibility
# ---------------------------------------------------------------------------


def test_operator_catalog_consolidated_on_aurora_namespace():
    specs = _compiler_ops.COMPILER_OP_SPECS
    names = tuple(spec.name for spec in specs)
    assert names == _compiler_ops.COMPILER_OP_NAMES
    assert set(names) == {
        "fused_swiglu",
        "fused_rope",
        "split_rotary",
        "flash_attn_window",
        "rms",
        "ce",
        "sdpa",
    }
    assert len(names) == len(set(names))
    assert dict(_compiler_ops.COMPILER_OPS_BY_NAME) == {spec.name: spec for spec in specs}

    seen_schemas: set[str] = set()
    for spec in specs:
        assert spec.forward_schema.startswith("aurora::")
        assert spec.backward_schema.startswith("aurora::")
        assert spec.forward_schema not in seen_schemas
        assert spec.backward_schema not in seen_schemas
        seen_schemas.add(spec.forward_schema)
        seen_schemas.add(spec.backward_schema)
        if spec.public_schema is not None:
            assert spec.public_schema.startswith("aurora::")
            assert spec.public_schema not in seen_schemas
            seen_schemas.add(spec.public_schema)
            assert spec.composite_impl is not None
        if spec.legacy_redirect is not None:
            ns, legacy_name = spec.legacy_redirect
            assert ns == "torch_aurora"
            assert legacy_name == spec.name

    assert _compiler_ops.LEGACY_REDIRECT_OP_NAMES == (
        "fused_swiglu",
        "fused_rope",
        "flash_attn_window",
    )

    # Registration is idempotent and does not leak duplicate Library handles.
    libs_before = len(_compiler_ops._KEEP_ALIVE_LIBS)
    first = _compiler_ops.register_compiler_ops()
    libs_mid = len(_compiler_ops._KEEP_ALIVE_LIBS)
    second = _compiler_ops.register_compiler_ops()
    assert first == second
    assert len(_compiler_ops._KEEP_ALIVE_LIBS) == libs_mid
    assert libs_mid >= libs_before

    # Training lowering availability flags remain synchronized with _compiler_ops.
    _compile_training.refresh_availability()
    assert _compile_training._has_rms is _compiler_ops.has_compiler_op("rms")
    assert _compile_training._has_ce is _compiler_ops.has_compiler_op("ce")
    assert _compile_training._has_sdpa is _compiler_ops.has_compiler_op("sdpa")
    assert _compile_training._train is (
        _compiler_ops.has_compiler_op("rms") and _compiler_ops.has_compiler_op("ce")
    )
    assert _compile_training._flash is _compiler_ops.has_compiler_op("sdpa")


def test_capture_eligibility_derived_from_catalog_and_schema_tags():
    expected_capturable = frozenset(
        schema
        for spec in _compiler_ops.COMPILER_OP_SPECS
        if spec.capturable
        for schema in (spec.forward_schema, spec.backward_schema)
    )
    assert _compiler_ops.CAPTURABLE_AURORA_OPS == expected_capturable
    assert all(name.startswith("aurora::") for name in _compiler_ops.CAPTURABLE_AURORA_OPS)

    # Composite public wrappers decompose before capture; only primitives are listed.
    assert "aurora::flash_attn_window" not in _compiler_ops.CAPTURABLE_AURORA_OPS
    assert "aurora::_flash_attn_window_forward" in _compiler_ops.CAPTURABLE_AURORA_OPS
    assert "aurora::_flash_attn_window_backward" in _compiler_ops.CAPTURABLE_AURORA_OPS

    boundary_schemas = {spec.schema_name for spec in _compiler_ops.NATIVE_BOUNDARY_OPS}
    assert boundary_schemas.isdisjoint(_compiler_ops.CAPTURABLE_AURORA_OPS)
    assert all(not _compiler_ops.is_capturable_aurora_op(s) for s in boundary_schemas)
    assert not _compiler_ops.is_capturable_aurora_op("torch_aurora::fused_swiglu")

    active = _compiler_ops.active_capturable_aurora_ops()
    assert active <= _compiler_ops.CAPTURABLE_AURORA_OPS

    # Every active capturable op schema in torch.ops.aurora must be functional
    # (non-mutable) and free of capture-unsafe PyTorch tags.
    unsafe_tags = (
        torch.Tag.nondeterministic_seeded,
        torch.Tag.dynamic_output_shape,
        torch.Tag.data_dependent_output,
    )
    for schema_name in active:
        ns, op_name = schema_name.split("::", 1)
        assert ns == "aurora"
        packet = getattr(torch.ops.aurora, op_name)
        overload = packet.default
        assert _compiler_ops.is_capturable_aurora_op(packet)
        assert _compiler_ops.is_capturable_aurora_op(overload)
        assert not overload._schema.is_mutable
        for tag in unsafe_tags:
            assert tag not in overload.tags


def test_dynamo_op_routing_disjoint_and_standardized():
    redirects, boundaries = _compiler_ops.resolve_dynamo_op_routing()
    redirect_sources = {src for src, _ in redirects}
    redirect_targets = {dst for _, dst in redirects}
    boundary_ops = {op for op, _ in boundaries}

    # No operator can be both redirected and a native boundary.
    assert redirect_sources.isdisjoint(boundary_ops)
    assert redirect_targets.isdisjoint(boundary_ops)

    # Every redirect targets a compiler-visible torch.ops.aurora packet.
    for src, dst in redirects:
        assert isinstance(src, torch._ops.OpOverloadPacket)
        assert isinstance(dst, torch._ops.OpOverloadPacket)
        assert src.default._schema.name.startswith("torch_aurora::")
        assert dst.default._schema.name.startswith("aurora::")

    # Every active native boundary op present in torch.ops is routed to break.
    for spec in _compiler_ops.NATIVE_BOUNDARY_OPS:
        packet = _compiler_ops._get_op_packet(spec.namespace, spec.op_name)
        if packet is not None:
            assert packet in boundary_ops

    # No compiler-native active aurora op appears in native boundaries.
    for spec in _compiler_ops.COMPILER_OP_SPECS:
        if _compiler_ops.has_compiler_op(spec.name):
            for schema_name in spec.required_schemas:
                packet = _compiler_ops._get_op_packet("aurora", schema_name)
                assert packet is not None
                assert packet not in boundary_ops


# ---------------------------------------------------------------------------
# 2. Private Dynamo hook installation isolation
# ---------------------------------------------------------------------------


def test_private_dynamo_hook_install_is_isolated_and_idempotent():
    # compile.py must not directly touch private TorchInGraphFunctionVariable handlers.
    compile_src = (
        Path(_dynamo_hooks.__file__).resolve().parent / "compile.py"
    ).read_text(encoding="utf-8")
    assert "_get_handlers" not in compile_src
    assert "TorchInGraphFunctionVariable" not in compile_src
    assert "UserFunctionVariable" not in compile_src

    backend = object()
    other_backend = object()

    class _DummyCompilerFn:
        def __init__(self, fn):
            self.compiler_fn = fn

    class _DummyOutput:
        def __init__(self, fn):
            self.compiler_fn = _DummyCompilerFn(fn)

    class _DummyTx:
        def __init__(self, fn):
            self.output = _DummyOutput(fn)

    class _DummyTensorVar:
        def __init__(self, device_type: str):
            self.device = types.SimpleNamespace(type=device_type)

    class _DummyListVar:
        def __init__(self, items):
            self.items = list(items)

    class _DummyUserVar:
        def __init__(self, fn):
            self.fn = fn

        def call_function(self, tx, args, kwargs):
            return ("inline", self.fn, tx, args, kwargs)

    class _DummyTorchVar:
        def __init__(self, fn):
            self.fn = fn

        def call_function(self, tx, args, kwargs):
            return ("redirect", self.fn, tx, args, kwargs)

    class _DummyUnsupported(RuntimeError):
        pass

    prior_calls: list[tuple] = []

    def prior_handler(self, tx, *args, **kwargs):
        prior_calls.append((tx, args, kwargs))
        return "prior-result"

    def dummy_lowering(*args, **kwargs):
        return None

    legacy_op = object()
    target_op = object()
    boundary_op = object()
    handlers: dict = {F.rms_norm: prior_handler}

    summary1 = _dynamo_hooks.install_aurora_hooks(
        backend,
        inline_lowerings=((F.rms_norm, dummy_lowering), (torch.ops.aten.rms_norm, dummy_lowering)),
        op_redirects=((legacy_op, target_op),),
        native_boundaries=((boundary_op, _dynamo_hooks.NATIVE_BOUNDARY_REASON),),
        handlers=handlers,
        user_fn_var_cls=_DummyUserVar,
        torch_fn_var_cls=_DummyTorchVar,
        unsupported_exc_cls=_DummyUnsupported,
    )
    # OpOverloadPacket expands to both packet and .default.
    assert torch.ops.aten.rms_norm in handlers
    assert torch.ops.aten.rms_norm.default in handlers
    assert torch.ops.aten.rms_norm in summary1.inline_targets
    assert torch.ops.aten.rms_norm.default in summary1.inline_targets

    snapshot = dict(handlers)
    _dynamo_hooks.install_aurora_hooks(
        backend,
        inline_lowerings=((F.rms_norm, dummy_lowering), (torch.ops.aten.rms_norm, dummy_lowering)),
        op_redirects=((legacy_op, target_op),),
        native_boundaries=((boundary_op, _dynamo_hooks.NATIVE_BOUNDARY_REASON),),
        handlers=handlers,
        user_fn_var_cls=_DummyUserVar,
        torch_fn_var_cls=_DummyTorchVar,
        unsupported_exc_cls=_DummyUnsupported,
    )
    # Repeated install is strictly idempotent (same handler objects, no double wrapping).
    assert handlers == snapshot

    au_tx = _DummyTx(backend)
    other_tx = _DummyTx(other_backend)
    au_t = _DummyTensorVar("aurora")
    cpu_t = _DummyTensorVar("cpu")

    # Aurora trace + Aurora tensor invokes inline lowering.
    res = handlers[F.rms_norm](None, au_tx, au_t, (32,))
    assert res[0] == "inline" and res[1] is dummy_lowering

    # Non-Aurora backend or CPU tensor delegates to pre-existing handler without interference.
    assert handlers[F.rms_norm](None, other_tx, au_t, (32,)) == "prior-result"
    assert handlers[F.rms_norm](None, au_tx, cpu_t, (32,)) == "prior-result"
    assert len(prior_calls) == 2

    # Redirect activates only on Aurora backend + Aurora arg; passthrough returns None.
    redir = handlers[legacy_op](None, au_tx, au_t, kw=1)
    assert redir == ("redirect", target_op, au_tx, [au_t], {"kw": 1})
    assert handlers[legacy_op](None, other_tx, au_t) is None
    assert handlers[legacy_op](None, au_tx, cpu_t) is None

    # Native boundary breaks on positional, keyword, and nested list/tuple Aurora tensors.
    with pytest.raises(_DummyUnsupported, match=_dynamo_hooks.NATIVE_BOUNDARY_REASON):
        handlers[boundary_op](None, au_tx, au_t)
    with pytest.raises(_DummyUnsupported, match=_dynamo_hooks.NATIVE_BOUNDARY_REASON):
        handlers[boundary_op](None, au_tx, x=au_t)
    with pytest.raises(_DummyUnsupported, match=_dynamo_hooks.NATIVE_BOUNDARY_REASON):
        handlers[boundary_op](None, au_tx, _DummyListVar([cpu_t, au_t]))
    assert handlers[boundary_op](None, other_tx, au_t) is None
    assert handlers[boundary_op](None, au_tx, cpu_t) is None

    # Upgrading an op from native boundary to redirect replaces cleanly without double-wrapping.
    upgrade_op = object()
    handlers[upgrade_op] = prior_handler
    _dynamo_hooks.install_aurora_hooks(
        backend,
        native_boundaries=((upgrade_op, _dynamo_hooks.NATIVE_BOUNDARY_REASON),),
        handlers=handlers,
        user_fn_var_cls=_DummyUserVar,
        torch_fn_var_cls=_DummyTorchVar,
        unsupported_exc_cls=_DummyUnsupported,
    )
    _dynamo_hooks.install_aurora_hooks(
        backend,
        op_redirects=((upgrade_op, target_op),),
        handlers=handlers,
        user_fn_var_cls=_DummyUserVar,
        torch_fn_var_cls=_DummyTorchVar,
        unsupported_exc_cls=_DummyUnsupported,
    )
    assert getattr(handlers[upgrade_op], _dynamo_hooks._AURORA_WRAPPED_ATTR) is prior_handler
    assert handlers[upgrade_op](None, au_tx, au_t)[0] == "redirect"
    assert handlers[upgrade_op](None, au_tx, cpu_t) == "prior-result"

    # Conflicting hooks in a single install call fail loudly.
    with pytest.raises(ValueError, match="Conflicting Dynamo hooks"):
        _dynamo_hooks.install_aurora_hooks(
            backend,
            op_redirects=((legacy_op, target_op),),
            native_boundaries=((legacy_op, _dynamo_hooks.NATIVE_BOUNDARY_REASON),),
            handlers={},
            user_fn_var_cls=_DummyUserVar,
            torch_fn_var_cls=_DummyTorchVar,
            unsupported_exc_cls=_DummyUnsupported,
        )


# ---------------------------------------------------------------------------
# 3. Meta/Fake output contiguity, validation & non-differentiable aux outputs
# ---------------------------------------------------------------------------


def test_meta_flash_attn_window_lse_non_differentiable_and_contiguity():
    if not _compiler_ops.has_compiler_op("flash_attn_window"):
        pytest.skip("requires compiler-native aurora::flash_attn_window")

    q = torch.empty((2, 16, 4, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    k = torch.empty((2, 16, 2, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    v = torch.empty((2, 16, 2, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()

    out, lse = torch.ops.aurora._flash_attn_window_forward(q, k, v, 7, True, 0.125)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert lse.shape == (2, 4, 16) and lse.dtype == torch.float32
    _assert_canonical_contiguous(out)
    _assert_canonical_contiguous(lse)

    # LSE is a saved forward statistic and must not require gradients.
    assert out.requires_grad is True
    assert out.grad_fn is not None
    assert lse.requires_grad is False
    assert lse.grad_fn is None

    # Non-contiguous grad_out still yields canonical contiguous dq, dk, dv.
    dy = torch.empty((2, 16, 4, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2)
    assert not dy.is_contiguous()
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dy)
    for grad, ref in ((dq, q), (dk, k), (dv, v)):
        assert grad.shape == ref.shape and grad.dtype == ref.dtype
        _assert_canonical_contiguous(grad)

    # Partial requires_grad works without computing unnecessary input grads.
    k_frozen = k.detach()
    v_frozen = v.detach()
    out_q_only, lse_q_only = torch.ops.aurora._flash_attn_window_forward(
        q, k_frozen, v_frozen, 7, False, 0.125
    )
    assert out_q_only.requires_grad is True and lse_q_only.requires_grad is False
    (dq_only,) = torch.autograd.grad(out_q_only, (q,), dy)
    _assert_canonical_contiguous(dq_only)


def test_meta_rms_fake_contiguity_non_diff_and_validation():
    if not _compiler_ops.has_compiler_op("rms"):
        pytest.skip("requires compiler-native aurora::_rms_forward")

    # Size-1 transposed tensor has is_contiguous() == True but non-canonical stride (32, 128, 1).
    x_noncanon = torch.empty((1, 4, 32), device="meta", dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    assert x_noncanon.is_contiguous()
    assert tuple(x_noncanon.stride()) != _canonical_contiguous_strides(tuple(x_noncanon.shape))
    w = torch.empty((32,), device="meta", dtype=torch.bfloat16, requires_grad=True)

    out, inv = torch.ops.aurora._rms_forward(x_noncanon, w, 1e-6)
    assert out.shape == x_noncanon.shape and out.dtype == torch.bfloat16
    assert inv.shape == (4,) and inv.dtype == torch.float32
    _assert_canonical_contiguous(out)
    _assert_canonical_contiguous(inv)
    assert out.requires_grad is True
    assert inv.requires_grad is False and inv.grad_fn is None

    # Non-contiguous dy in backward yields canonical contiguous dx and dw.
    x2 = torch.empty((2, 4, 32), device="meta", dtype=torch.bfloat16, requires_grad=True)
    out2, inv2 = torch.ops.aurora._rms_forward(x2, w, 1e-6)
    dy = torch.empty((2, 32, 4), device="meta", dtype=torch.bfloat16).transpose(1, 2)
    assert not dy.is_contiguous()
    dx, dw = torch.autograd.grad(out2, (x2, w), dy)
    assert dx.shape == x2.shape and dw.shape == w.shape
    _assert_canonical_contiguous(dx)
    _assert_canonical_contiguous(dw)

    # Backward primitive direct call with dw=False returns None for dw.
    dx_bwd, dw_bwd = torch.ops.aurora._rms_backward(dy, x2.detach(), None, inv2, False)
    _assert_canonical_contiguous(dx_bwd)
    assert dw_bwd is None

    # Frozen input with trainable weight differentiates cleanly.
    out_w_only, _ = torch.ops.aurora._rms_forward(x2.detach(), w, 1e-6)
    (dw_only,) = torch.autograd.grad(out_w_only, (w,), dy)
    _assert_canonical_contiguous(dw_only)

    # Validation parity with C++ check_rms / _rms_backward.
    non_contig = torch.empty((4, 32), device="meta", dtype=torch.bfloat16).t()
    assert not non_contig.is_contiguous()
    with pytest.raises(RuntimeError):
        torch.ops.aurora._rms_forward(non_contig, w, 1e-6)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._rms_forward(x2.detach(), torch.empty((64,), device="meta", dtype=torch.bfloat16)[::2], 1e-6)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._rms_forward(torch.empty((0, 32), device="meta", dtype=torch.float32), None, 1e-6)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._rms_backward(dy, x2.detach(), None, inv2, True)


@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("fp32", [False, True])
def test_meta_ce_fake_contiguity_non_diff_and_validation(reduction, fp32):
    if not _compiler_ops.has_compiler_op("ce"):
        pytest.skip("requires compiler-native aurora::_ce_forward")

    # Size-1 dim transposed tensor has non-canonical stride while still is_contiguous().
    x = torch.empty((1, 16), device="meta", dtype=torch.bfloat16).t().requires_grad_()
    assert x.is_contiguous()
    assert tuple(x.stride()) != _canonical_contiguous_strides(tuple(x.shape))
    t = torch.empty((16,), device="meta", dtype=torch.long)
    out, valid = torch.ops.aurora._ce_forward(x, t, reduction, -100, 0.1, fp32)
    expected_dtype = torch.float32 if fp32 else torch.bfloat16
    assert out.dtype == expected_dtype
    assert out.shape == (() if reduction else (16,))
    _assert_canonical_contiguous(out)
    assert out.requires_grad is True

    if reduction == 1:
        assert valid is not None
        assert valid.shape == () and valid.dtype == torch.float32
        _assert_canonical_contiguous(valid)
        assert valid.requires_grad is False and valid.grad_fn is None
    else:
        assert valid is None

    if reduction == 0:
        dy = torch.empty((32,), device="meta", dtype=expected_dtype)[::2]
        assert not dy.is_contiguous()
    else:
        dy = torch.empty((), device="meta", dtype=expected_dtype)
    (dx,) = torch.autograd.grad(out, (x,), dy)
    assert dx.shape == x.shape and dx.dtype == x.dtype
    _assert_canonical_contiguous(dx)

    # Also verify multi-class logits with contiguous layout.
    x_vocab = torch.empty((8, 19), device="meta", dtype=torch.float32, requires_grad=True)
    t_vocab = torch.empty((8,), device="meta", dtype=torch.long)
    out_v, valid_v = torch.ops.aurora._ce_forward(x_vocab, t_vocab, reduction, -100, 0.0, fp32)
    _assert_canonical_contiguous(out_v)
    assert (valid_v is not None) == (reduction == 1)
    dy_v = torch.empty((8,) if reduction == 0 else (), device="meta", dtype=out_v.dtype)
    (dx_v,) = torch.autograd.grad(out_v, (x_vocab,), dy_v)
    assert dx_v.shape == (8, 19)
    _assert_canonical_contiguous(dx_v)


def test_meta_ce_validation_errors():
    if not _compiler_ops.has_compiler_op("ce"):
        pytest.skip("requires compiler-native aurora::_ce_forward")

    x = torch.empty((8, 16), device="meta", dtype=torch.float32)
    t = torch.empty((8,), device="meta", dtype=torch.long)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._ce_forward(torch.empty((16, 8), device="meta", dtype=torch.float32).t(), t, 1, -100, 0.0, False)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._ce_forward(x, torch.empty((16,), device="meta", dtype=torch.long)[::2], 1, -100, 0.0, False)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._ce_forward(x, t, 3, -100, 0.0, False)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._ce_backward(torch.empty((), device="meta", dtype=torch.float32), x, t, None, 1, -100, 0.0)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_meta_sdpa_fake_contiguity_non_diff_and_validation(head_dim):
    if not _compiler_ops.has_compiler_op("sdpa"):
        pytest.skip("requires compiler-native aurora::_sdpa_forward")

    # Size-1 transposed tensor has is_contiguous() == True but non-canonical stride.
    q = torch.empty((1, 4, 8, head_dim), device="meta", dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    k = torch.empty((1, 4, 8, head_dim), device="meta", dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    v = torch.empty((1, 4, 8, head_dim), device="meta", dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    assert q.is_contiguous()
    assert tuple(q.stride()) != _canonical_contiguous_strides(tuple(q.shape))

    out, lse = torch.ops.aurora._sdpa_forward(q, k, v, 0.0, True)
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert lse.shape == q.shape[:3] and lse.dtype == torch.float32
    _assert_canonical_contiguous(out)
    _assert_canonical_contiguous(lse)
    assert out.requires_grad is True
    assert lse.requires_grad is False and lse.grad_fn is None

    # Non-contiguous dy with GQA tensors.
    qg = torch.empty((2, 4, 16, head_dim), device="meta", dtype=torch.float16, requires_grad=True)
    kg = torch.empty((2, 2, 16, head_dim), device="meta", dtype=torch.float16, requires_grad=True)
    vg = torch.empty((2, 2, 16, head_dim), device="meta", dtype=torch.float16, requires_grad=True)
    outg, lseg = torch.ops.aurora._sdpa_forward(qg, kg, vg, 0.125, False)
    assert lseg.requires_grad is False
    dy = torch.empty((2, 16, 4, head_dim), device="meta", dtype=torch.float16).transpose(1, 2)
    assert not dy.is_contiguous()
    dq, dk, dv = torch.autograd.grad(outg, (qg, kg, vg), dy)
    for grad, ref in ((dq, qg), (dk, kg), (dv, vg)):
        assert grad.shape == ref.shape and grad.dtype == ref.dtype
        _assert_canonical_contiguous(grad)


def test_meta_sdpa_validation_errors():
    if not _compiler_ops.has_compiler_op("sdpa"):
        pytest.skip("requires compiler-native aurora::_sdpa_forward")

    q = torch.empty((2, 4, 8, 64), device="meta", dtype=torch.bfloat16)
    k = torch.empty((2, 2, 8, 64), device="meta", dtype=torch.bfloat16)
    v = torch.empty((2, 2, 8, 64), device="meta", dtype=torch.bfloat16)
    non_contig = torch.empty((2, 8, 4, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._sdpa_forward(non_contig, k, v, 0.0, False)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._sdpa_forward(q.float(), k.float(), v.float(), 0.0, False)
    with pytest.raises(RuntimeError):
        q32 = torch.empty((2, 4, 8, 32), device="meta", dtype=torch.bfloat16)
        torch.ops.aurora._sdpa_forward(q32, q32, q32, 0.0, False)
    out, lse = torch.ops.aurora._sdpa_forward(q, k, v, 0.0, False)
    with pytest.raises(RuntimeError):
        torch.ops.aurora._sdpa_backward(q, q, k, v, non_contig, lse, 0.0, False)


def test_meta_split_rotary_contract():
    x = torch.empty((2, 8, 4, 64), device="meta", dtype=torch.bfloat16).transpose(1, 2)
    c = torch.empty((1, 1, 8, 64), device="meta", dtype=torch.bfloat16)
    s = torch.empty_like(c)
    y = torch.ops.aurora._split_rotary(x.requires_grad_(), c, s)
    _assert_canonical_contiguous(y)
    (dx,) = torch.autograd.grad(y, (x,), torch.empty_like(x))
    _assert_canonical_contiguous(dx)
    for op in (torch.ops.aurora._split_rotary, torch.ops.aurora._split_rotary_grad):
        for args in (
            (x[0], c, s), (x[..., :32], c, s), (x.float(), c, s),
            (x, c[:, :, :4], s), (x, c, s.float()), (x, c, s.detach().requires_grad_()),
        ):
            with pytest.raises(ValueError, match="Aurora BF16"):
                op(*args)


def test_split_rotary_unused_input_grad():
    from torch_aurora import _rotary

    for needed, grad in ((True, None), (False, torch.empty((), device="meta"))):
        ctx = types.SimpleNamespace(needs_input_grad=(needed, False, False))
        assert _rotary._backward(ctx, grad) == (None, None, None)


def test_meta_swiglu_and_rope_canonical_contiguity_and_partial_grads():
    if _compiler_ops.has_compiler_op("fused_swiglu"):
        raw = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
        g, u = raw.chunk(2, dim=-1)
        g = g.detach().requires_grad_()
        u = u.detach().requires_grad_(False)
        y = torch.ops.aurora.fused_swiglu(g, u)
        _assert_canonical_contiguous(y)
        dy = torch.empty((16, 4), device="meta", dtype=torch.bfloat16).t()
        assert not dy.is_contiguous()
        (dg,) = torch.autograd.grad(y, (g,), dy)
        _assert_canonical_contiguous(dg)

    if _compiler_ops.has_compiler_op("fused_rope"):
        x = torch.empty((2, 8, 4, 32), device="meta", dtype=torch.float16).transpose(1, 2).requires_grad_()
        c = torch.empty((8, 16), device="meta", dtype=torch.float16)
        s = torch.empty((8, 16), device="meta", dtype=torch.float16)
        y = torch.ops.aurora.fused_rope(x, c, s, False, False)
        _assert_canonical_contiguous(y)
        dy = torch.empty((2, 8, 4, 32), device="meta", dtype=torch.float16).transpose(1, 2)
        (dx,) = torch.autograd.grad(y, (x,), dy)
        _assert_canonical_contiguous(dx)


# ---------------------------------------------------------------------------
# 4. Aurora hardware contract: opcheck, non-diff aux outputs, boundaries
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
def test_aurora_opcheck_all_consolidated_primitives():
    def check(op, inputs):
        torch.library.opcheck(op, inputs, test_utils=("test_schema", "test_faketensor"))

    torch.manual_seed(910)

    if _compiler_ops.has_compiler_op("fused_swiglu"):
        raw = _au_tensor(4, 32, dtype=torch.bfloat16, requires_grad=False)
        g, u = raw.chunk(2, dim=-1)
        dy = _au_tensor(16, 4, dtype=torch.bfloat16, requires_grad=False).t()
        check(torch.ops.aurora.fused_swiglu.default, (g, u))
        check(torch.ops.aurora._fused_swiglu_backward.default, (dy, g, u))

    if _compiler_ops.has_compiler_op("fused_rope"):
        x = _au_tensor(2, 8, 4, 16, dtype=torch.float32, requires_grad=False).transpose(1, 2)
        c = _au_tensor(8, 8, dtype=torch.float32, requires_grad=False)
        s = _au_tensor(8, 8, dtype=torch.float32, requires_grad=False)
        dy = _au_tensor(2, 8, 4, 16, dtype=torch.float32, requires_grad=False).transpose(1, 2)
        check(torch.ops.aurora.fused_rope.default, (x, c, s, False, False))
        check(torch.ops.aurora._fused_rope_backward.default, (dy, c, s, False, False))

    x = _au_tensor(2, 8, 4, 64, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2)
    c = _au_tensor(1, 1, 8, 64, dtype=torch.bfloat16, requires_grad=False)
    s = _au_tensor(1, 1, 8, 64, dtype=torch.bfloat16, requires_grad=False)
    check(torch.ops.aurora._split_rotary.default, (x, c, s))
    check(torch.ops.aurora._split_rotary_grad.default, (x, c, s))

    if _compiler_ops.has_compiler_op("flash_attn_window"):
        q = _au_tensor(2, 16, 4, 64, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2)
        k = _au_tensor(2, 16, 2, 64, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2)
        v = _au_tensor(2, 16, 2, 64, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2)
        check(torch.ops.aurora.flash_attn_window.default, (q, k, v, 5, True, 0.125))
        check(torch.ops.aurora._flash_attn_window_forward.default, (q, k, v, 5, True, 0.125))
        out, lse = torch.ops.aurora._flash_attn_window_forward.default(q, k, v, 5, True, 0.125)
        dy = _au_tensor(2, 16, 4, 64, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2)
        check(
            torch.ops.aurora._flash_attn_window_backward.default,
            (dy, q, k, v, out, lse, 5, True, 0.125),
        )

    if _compiler_ops.has_compiler_op("rms"):
        x = _au_tensor(2, 4, 32, dtype=torch.bfloat16, requires_grad=False)
        w = _au_tensor(32, dtype=torch.bfloat16, requires_grad=False)
        check(torch.ops.aurora._rms_forward.default, (x, w, 1e-6))
        _, inv = torch.ops.aurora._rms_forward.default(x, w, 1e-6)
        dy = _au_tensor(2, 32, 4, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2)
        check(torch.ops.aurora._rms_backward.default, (dy, x, w, inv, True))
        check(torch.ops.aurora._rms_backward.default, (dy, x, None, inv, False))

    if _compiler_ops.has_compiler_op("ce"):
        x = _au_tensor(8, 19, dtype=torch.bfloat16, requires_grad=False)
        t = torch.randint(0, 19, (8,), dtype=torch.long).to("aurora")
        for reduction in (0, 1, 2):
            check(torch.ops.aurora._ce_forward.default, (x, t, reduction, -100, 0.05, True))
            _, valid = torch.ops.aurora._ce_forward.default(x, t, reduction, -100, 0.05, True)
            dy = (
                _au_tensor(16, dtype=torch.float32, requires_grad=False)[::2]
                if reduction == 0
                else _au_tensor(dtype=torch.float32, requires_grad=False)
            )
            check(
                torch.ops.aurora._ce_backward.default,
                (dy, x, t, valid, reduction, -100, 0.05),
            )

    if _compiler_ops.has_compiler_op("sdpa"):
        q = _au_tensor(2, 4, 16, 64, dtype=torch.bfloat16, requires_grad=False)
        k = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16, requires_grad=False)
        v = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16, requires_grad=False)
        check(torch.ops.aurora._sdpa_forward.default, (q, k, v, 0.0, True))
        out, lse = torch.ops.aurora._sdpa_forward.default(q, k, v, 0.0, True)
        dy = _au_tensor(2, 16, 4, 64, dtype=torch.bfloat16, requires_grad=False).transpose(1, 2)
        check(torch.ops.aurora._sdpa_backward.default, (dy, q, k, v, out, lse, 0.0, True))


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
def test_aurora_auxiliary_outputs_non_differentiable_and_fullgraph():
    torch.manual_seed(911)

    if _compiler_ops.has_compiler_op("flash_attn_window"):
        q = _au_tensor(2, 4, 16, 64, dtype=torch.bfloat16)
        k = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16)
        v = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16)
        dy = _au_tensor(2, 4, 16, 64, dtype=torch.bfloat16, requires_grad=False)

        out, lse = torch.ops.aurora._flash_attn_window_forward(q, k, v, 5, True, 0.125)
        assert out.requires_grad is True
        assert lse.requires_grad is False and lse.grad_fn is None
        _assert_canonical_contiguous(out)
        _assert_canonical_contiguous(lse)

        def compiled_fn(qi, ki, vi):
            o, _ = torch.ops.aurora._flash_attn_window_forward(qi, ki, vi, 5, True, 0.125)
            return o + qi * 0.25

        def ref_fn(qi, ki, vi):
            return _AU._C.flash_attn_window(qi, ki, vi, 5, True, 0.125) + qi * 0.25

        ref_y = ref_fn(q, k, v)
        ref_grads = torch.autograd.grad(ref_y, (q, k, v), dy)
        compiled = torch.compile(compiled_fn, backend="aurora", fullgraph=True)
        before = _AU.cpu_fallback_count()
        got_y = compiled(q, k, v)
        got_grads = torch.autograd.grad(got_y, (q, k, v), dy)
        assert _AU.cpu_fallback_count() == before
        torch.testing.assert_close(got_y.detach().cpu(), ref_y.detach().cpu(), rtol=0, atol=0)
        for got, want in zip(got_grads, ref_grads, strict=True):
            torch.testing.assert_close(got.detach().cpu(), want.detach().cpu(), rtol=0, atol=0)

    if _compiler_ops.has_compiler_op("rms"):
        x = _au_tensor(4, 32, dtype=torch.bfloat16)
        w = _au_tensor(32, dtype=torch.bfloat16)
        out, inv = torch.ops.aurora._rms_forward(x, w, 1e-6)
        assert out.requires_grad is True
        assert inv.requires_grad is False and inv.grad_fn is None

    if _compiler_ops.has_compiler_op("ce"):
        x = _au_tensor(8, 16, dtype=torch.bfloat16)
        t = torch.randint(0, 16, (8,), dtype=torch.long).to("aurora")
        out, valid = torch.ops.aurora._ce_forward(x, t, 1, -100, 0.0, False)
        assert out.requires_grad is True
        assert valid is not None and valid.requires_grad is False and valid.grad_fn is None

    if _compiler_ops.has_compiler_op("sdpa"):
        q = _au_tensor(2, 4, 16, 64, dtype=torch.bfloat16)
        k = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16)
        v = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16)
        out, lse = torch.ops.aurora._sdpa_forward(q, k, v, 0.0, True)
        assert out.requires_grad is True
        assert lse.requires_grad is False and lse.grad_fn is None


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
def test_aurora_native_boundaries_and_non_aurora_cpu_isolation():
    torch.manual_seed(912)

    if hasattr(_AU, "fused_residual_rms_norm"):
        r = _au_tensor(4, 32, dtype=torch.bfloat16)
        a = _au_tensor(4, 32, dtype=torch.bfloat16)
        w = _au_tensor(32, dtype=torch.bfloat16)
        with pytest.raises(
            torch._dynamo.exc.Unsupported,
            match=_dynamo_hooks.NATIVE_BOUNDARY_REASON,
        ):
            torch.compile(
                lambda ri, ai, wi: _AU.fused_residual_rms_norm(ri, ai, wi, 1e-6)[0] + 1,
                backend="aurora",
                fullgraph=True,
            )(r, a, w)
        compiled = torch.compile(
            lambda ri, ai, wi: _AU.fused_residual_rms_norm(ri, ai, wi, 1e-6)[0] + 1,
            backend="aurora",
            fullgraph=False,
        )
        got = compiled(r, a, w)
        want = _AU.fused_residual_rms_norm(r, a, w, 1e-6)[0] + 1
        torch.testing.assert_close(got.detach().cpu(), want.detach().cpu(), rtol=0, atol=0)

    fp8_linear_op = _compiler_ops._get_op_packet("aurora", "fp8_linear_train")
    if fp8_linear_op is not None:
        x = _au_tensor(4, 32, dtype=torch.bfloat16)
        w = _au_tensor(32, 32, dtype=torch.bfloat16)
        with pytest.raises(
            torch._dynamo.exc.Unsupported,
            match=_dynamo_hooks.NATIVE_BOUNDARY_REASON,
        ):
            torch.compile(
                lambda xi, wi: fp8_linear_op(xi, wi, None, 128) + 1,
                backend="aurora",
                fullgraph=True,
            )(x, w)

    # Non-Aurora traces (CPU + eager backend) remain unaffected by Aurora hooks.
    def cpu_model(x, w, t, q):
        h = F.rms_norm(x, (16,), w, 1e-6)
        loss = F.cross_entropy(h, t)
        attn = F.scaled_dot_product_attention(q, q, q, is_causal=True)
        return loss + attn.sum()

    cx = torch.randn(4, 16, requires_grad=True)
    cw = torch.ones(16, requires_grad=True)
    ct = torch.randint(0, 16, (4,))
    cq = torch.randn(1, 2, 4, 16, requires_grad=True)
    compiled_cpu = torch.compile(cpu_model, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled_cpu(cx, cw, ct, cq), cpu_model(cx, cw, ct, cq))


@pytest.mark.skipif(not _AURORA_AVAILABLE, reason="requires Aurora HIP")
def test_aurora_legacy_eager_fast_paths_and_compiled_redirects():
    torch.manual_seed(913)

    if _compiler_ops.has_compiler_op("fused_rope"):
        x = _au_tensor(2, 4, 8, 16, dtype=torch.bfloat16)
        cos = _au_tensor(8, 8, dtype=torch.bfloat16, requires_grad=False)
        sin = _au_tensor(8, 8, dtype=torch.bfloat16, requires_grad=False)
        dy = _au_tensor(2, 4, 8, 16, dtype=torch.bfloat16, requires_grad=False)

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            y = _AU.fused_rope(x, cos, sin, False, False)
            torch.autograd.grad(y, (x,), dy)
        keys = {e.key: e.count for e in prof.key_averages()}
        assert keys.get("torch_aurora::fused_rope", 0) == 1
        assert keys.get("aurora::fused_rope", 0) == 0

    if _compiler_ops.has_compiler_op("flash_attn_window"):
        q = _au_tensor(2, 4, 16, 64, dtype=torch.bfloat16)
        k = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16)
        v = _au_tensor(2, 2, 16, 64, dtype=torch.bfloat16)
        dy = _au_tensor(2, 4, 16, 64, dtype=torch.bfloat16, requires_grad=False)

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            y = _AU.flash_attn_window(q, k, v, 5, True, 0.125)
            ref_grads = torch.autograd.grad(y, (q, k, v), dy)
        keys = {e.key: e.count for e in prof.key_averages()}
        assert keys.get("torch_aurora::flash_attn_window", 0) == 1
        assert keys.get("aurora::_flash_attn_window_forward", 0) == 0

        # Compiled call redirects legacy torch_aurora::flash_attn_window to aurora::*.
        compiled = torch.compile(
            lambda qi, ki, vi: _AU.flash_attn_window(qi, ki, vi, 5, True, 0.125),
            backend="aurora",
            fullgraph=True,
        )
        before = _AU.cpu_fallback_count()
        compiled_y = compiled(q, k, v)
        torch.autograd.grad(compiled_y, (q, k, v), dy)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            got_y = compiled(q, k, v)
            got_grads = torch.autograd.grad(got_y, (q, k, v), dy)
        ckeys = {e.key: e.count for e in prof.key_averages()}
        assert ckeys.get("aurora::_flash_attn_window_forward", 0) == 1
        assert ckeys.get("aurora::_flash_attn_window_backward", 0) == 1
        assert _AU.cpu_fallback_count() == before
        torch.testing.assert_close(got_y.detach().cpu(), y.detach().cpu(), rtol=0, atol=0)
        for got, want in zip(got_grads, ref_grads, strict=True):
            torch.testing.assert_close(got.detach().cpu(), want.detach().cpu(), rtol=0, atol=0)
