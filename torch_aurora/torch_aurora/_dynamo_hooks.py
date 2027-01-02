"""Isolated PyTorch Dynamo hook installation for the Aurora compiler backend.

PyTorch does not expose a public API to redirect legacy custom operators or
inline device-scoped lowerings before FakeTensor dispatch. All interaction with
private ``torch._dynamo`` internals (``TorchInGraphFunctionVariable._get_handlers``,
``UserFunctionVariable``, ``TorchInGraphFunctionVariable``, ``Unsupported``, and
backend registration hooks) is confined to this module so PyTorch upgrades only
touch one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import torch

NATIVE_BOUNDARY_REASON = "Native Aurora autograd kernel"
_AURORA_HOOK_ATTR = "_aurora_dynamo_hook"
_AURORA_HOOK_KEY_ATTR = "_aurora_hook_key"
_AURORA_WRAPPED_ATTR = "_aurora_wrapped_handler"


@dataclass(frozen=True)
class HookInstallSummary:
    """Targets populated in Dynamo's in-graph handler table during an install pass."""

    inline_targets: tuple[Any, ...]
    redirect_targets: tuple[Any, ...]
    boundary_targets: tuple[Any, ...]


def register_backend_once(
    name: str,
    backend_fn: Any,
    *,
    init_fn: Callable[[], Any] | None = None,
) -> bool:
    """Idempotently register a Dynamo backend and attach its lazy init hook."""
    if getattr(backend_fn, "_registered", False):
        return False
    from torch._dynamo.backends.registry import register_backend

    if init_fn is not None:
        backend_fn._dynamo_backend_init = init_fn
    register_backend(compiler_fn=backend_fn, name=name)
    backend_fn._registered = True
    return True


def _is_backend_trace(backend_fn: Any, tx: Any) -> bool:
    output = getattr(tx, "output", None)
    compiler_fn = getattr(output, "compiler_fn", None)
    return getattr(compiler_fn, "compiler_fn", None) is backend_fn


def _contains_device_arg(value: Any, device_type: str, depth: int = 0) -> bool:
    if getattr(getattr(value, "device", None), "type", None) == device_type:
        return True
    if depth >= 3:
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_device_arg(item, device_type, depth + 1) for item in value)
    # Dynamo 2.15 exposes a raising "items" property on scalar constants.
    # Only recurse into the stored elements of a traced list or tuple.
    items = getattr(value, "__dict__", {}).get("items")
    if isinstance(items, (list, tuple)):
        return any(_contains_device_arg(item, device_type, depth + 1) for item in items)
    return False


def is_backend_device_trace(
    backend_fn: Any,
    tx: Any,
    value: Any,
    *,
    device_type: str = "aurora",
) -> bool:
    """Return True when ``tx`` traces for ``backend_fn`` and ``value`` is on ``device_type``."""
    return (
        _is_backend_trace(backend_fn, tx)
        and getattr(getattr(value, "device", None), "type", None) == device_type
    )


def has_backend_device_arg(
    backend_fn: Any,
    tx: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    device_type: str = "aurora",
) -> bool:
    """Return True if ``tx`` traces for ``backend_fn`` with any argument on ``device_type``."""
    if not _is_backend_trace(backend_fn, tx):
        return False
    for value in (*args, *kwargs.values()):
        if _contains_device_arg(value, device_type):
            return True
    return False


def get_dynamo_torch_handlers() -> dict[Any, Any]:
    """Return Dynamo's private ``TorchInGraphFunctionVariable`` handler table."""
    from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

    getter = getattr(TorchInGraphFunctionVariable, "_get_handlers", None)
    if not callable(getter):
        raise RuntimeError(
            "Unsupported PyTorch Dynamo internals: "
            "TorchInGraphFunctionVariable._get_handlers is unavailable"
        )
    handlers = getter()
    if not isinstance(handlers, dict):
        raise RuntimeError(
            "Unsupported PyTorch Dynamo internals: "
            "TorchInGraphFunctionVariable._get_handlers() did not return a dict"
        )
    return handlers


def _expand_targets(target: Any) -> tuple[Any, ...]:
    if isinstance(target, torch._ops.OpOverloadPacket):
        default = getattr(target, "default", None)
        if default is not None:
            return (target, default)
    return (target,)


def _install_handler(
    handlers: dict[Any, Any],
    target: Any,
    hook_key: tuple[Any, ...],
    build_handler: Callable[[Callable[..., Any] | None], Callable[..., Any]],
) -> None:
    existing = handlers.get(target)
    if existing is not None and getattr(existing, _AURORA_HOOK_ATTR, False):
        if getattr(existing, _AURORA_HOOK_KEY_ATTR, None) == hook_key:
            return
        wrapped = getattr(existing, _AURORA_WRAPPED_ATTR, None)
    else:
        wrapped = existing

    handler = build_handler(wrapped)
    setattr(handler, _AURORA_HOOK_ATTR, True)
    setattr(handler, _AURORA_HOOK_KEY_ATTR, hook_key)
    setattr(handler, _AURORA_WRAPPED_ATTR, wrapped)
    handlers[target] = handler


def install_aurora_hooks(
    backend_fn: Any,
    *,
    inline_lowerings: Iterable[tuple[Any, Callable[..., Any]]] = (),
    mask_lowerings: dict[Callable, Callable] | None = None,
    op_redirects: Iterable[tuple[Any, Any]] = (),
    native_boundaries: Iterable[tuple[Any, str]] = (),
    handlers: dict[Any, Any] | None = None,
    device_type: str = "aurora",
    user_fn_var_cls: Any | None = None,
    torch_fn_var_cls: Any | None = None,
    unsupported_exc_cls: type[BaseException] | None = None,
) -> HookInstallSummary:
    """Install backend- and device-scoped Dynamo hooks idempotently.

    Hooks activate only when tracing for ``backend_fn`` with at least one
    ``device_type`` tensor argument. Other traces pass through (or delegate to
    any pre-existing non-Aurora handler).
    """
    if handlers is None:
        handlers = get_dynamo_torch_handlers()
    if user_fn_var_cls is None:
        from torch._dynamo.variables.functions import UserFunctionVariable

        user_fn_var_cls = UserFunctionVariable
    if torch_fn_var_cls is None:
        from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

        torch_fn_var_cls = TorchInGraphFunctionVariable
    if unsupported_exc_cls is None:
        unsupported_exc_cls = torch._dynamo.exc.Unsupported

    seen: dict[Any, tuple[Any, ...]] = {}

    def record(key: Any, hook_key: tuple[Any, ...]) -> None:
        prior = seen.get(key)
        if prior is not None and prior != hook_key:
            raise ValueError(
                f"Conflicting Dynamo hooks registered for {key!r}: {prior!r} vs {hook_key!r}"
            )
        seen[key] = hook_key

    def make_inline(fn: Callable[..., Any], specialize):
        def build(wrapped: Callable[..., Any] | None) -> Callable[..., Any]:
            def handler(self: Any, tx: Any, *args: Any, **kwargs: Any) -> Any:
                if has_backend_device_arg(
                    backend_fn, tx, args, kwargs, device_type=device_type
                ):
                    selected = fn
                    if specialize is not None:
                        mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
                        proxy = getattr(mask, "proxy", None)
                        if isinstance(proxy, torch.fx.Proxy):
                            selected = specialize(proxy.node)
                    return user_fn_var_cls(selected).call_function(tx, list(args), kwargs)
                if wrapped is not None:
                    return wrapped(self, tx, *args, **kwargs)
                return None

            return handler

        return build

    def make_redirect(target_op: Any):
        def build(wrapped: Callable[..., Any] | None) -> Callable[..., Any]:
            def handler(self: Any, tx: Any, *args: Any, **kwargs: Any) -> Any:
                if has_backend_device_arg(
                    backend_fn, tx, args, kwargs, device_type=device_type
                ):
                    return torch_fn_var_cls(target_op).call_function(
                        tx, list(args), kwargs
                    )
                if wrapped is not None:
                    return wrapped(self, tx, *args, **kwargs)
                return None

            return handler

        return build

    def make_boundary(reason: str):
        def build(wrapped: Callable[..., Any] | None) -> Callable[..., Any]:
            def handler(self: Any, tx: Any, *args: Any, **kwargs: Any) -> Any:
                if has_backend_device_arg(
                    backend_fn, tx, args, kwargs, device_type=device_type
                ):
                    raise unsupported_exc_cls(reason)
                if wrapped is not None:
                    return wrapped(self, tx, *args, **kwargs)
                return None

            return handler

        return build

    inline_targets: list[Any] = []
    for source_op, lowering_fn in inline_lowerings:
        specialize = (mask_lowerings or {}).get(lowering_fn)
        hook_key = ("inline", backend_fn, device_type, lowering_fn, specialize)
        builder = make_inline(lowering_fn, specialize)
        for key in _expand_targets(source_op):
            record(key, hook_key)
            _install_handler(handlers, key, hook_key, builder)
            inline_targets.append(key)

    redirect_targets: list[Any] = []
    for legacy_op, target_op in op_redirects:
        hook_key = ("redirect", backend_fn, device_type, target_op)
        builder = make_redirect(target_op)
        for key in _expand_targets(legacy_op):
            record(key, hook_key)
            _install_handler(handlers, key, hook_key, builder)
            redirect_targets.append(key)

    boundary_targets: list[Any] = []
    for native_op, reason in native_boundaries:
        hook_key = ("boundary", backend_fn, device_type, reason)
        builder = make_boundary(reason)
        for key in _expand_targets(native_op):
            record(key, hook_key)
            _install_handler(handlers, key, hook_key, builder)
            boundary_targets.append(key)

    return HookInstallSummary(
        inline_targets=tuple(inline_targets),
        redirect_targets=tuple(redirect_targets),
        boundary_targets=tuple(boundary_targets),
    )
