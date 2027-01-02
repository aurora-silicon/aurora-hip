"""Isolated optional extension discovery and scoped compatibility aliases."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import importlib
import sys
from types import ModuleType
from typing import Any
import warnings

EXTENSION_ENTRY_POINT_GROUP = "torch_aurora.extensions.v1"
LEGACY_TRAINING_MODULES = frozenset({"_training", "hf_patch", "modernbert", "optim", "qlora"})
LEGACY_TRAINING_EXPORTS = frozenset({
    "hf_patch", "modernbert", "optim", "qlora", "patch_hf", "unpatch_hf",
    "modernbert_attention", "AdamW8bit", "patch_model_ane", "unpatch_model_ane",
    "convert_model_fp8", "DEFAULT_QLORA_TARGET_MODULES", "QLORA_FORMAT_INT4",
    "QLORA_FORMAT_NF4", "QloraLinear", "export_peft_adapter", "format_qlora_name",
    "from_pretrained_qlora", "load_lora_adapters", "load_lora_state_dict",
    "load_peft_adapter", "lora_state_dict", "parse_qlora_format",
    "quantize_model_qlora", "save_lora_adapters",
})
NATIVE_SUBMODULE_EXTENSIONS = {
    "ane": frozenset({"DEFAULT_ANE_TARGET_MODULES", "patch_model_ane", "unpatch_model_ane"}),
    "fp8": frozenset({"DEFAULT_FP8_TARGET_MODULES", "convert_model_fp8", "fp8_lora_state_dict"}),
}
_UNSET = object()


@dataclass(frozen=True)
class ExtensionLoadError:
    """Diagnostic record for a failed optional extension entry point."""

    name: str
    value: str
    group: str
    error_type: str
    message: str
    dist: str | None = None


def _is_dotted(name: Any) -> bool:
    return isinstance(name, str) and bool(name) and all(p.isidentifier() for p in name.split("."))


def _in_pkg(target: str, pkg: str) -> bool:
    return target == pkg or target.startswith(f"{pkg}.")


def _safe_str(obj: Any, attr: str, default: str) -> str:
    try:
        val = getattr(obj, attr)
        return str(val) if val is not None else default
    except Exception:
        return default


def _warn_isolated(message: str) -> None:
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    except Warning:
        if sys.stderr is not None:
            try:
                sys.stderr.write(f"torch_aurora warning: {message}\n")
            except Exception:
                pass


class ExtensionRegistry:
    """Backend-owned isolated extension loader and scoped legacy alias registry."""

    def __init__(self, backend: ModuleType) -> None:
        self._backend = backend
        self._attempted: set[tuple[str, str]] = set()
        self._loaded: list[str] = []
        self._errors: list[ExtensionLoadError] = []
        self._owner: str | None = None
        self._exports: dict[str, tuple[ModuleType, str]] = {}
        self._modules: dict[str, ModuleType] = {}

    load_errors = property(lambda self: tuple(self._errors))
    loaded_extensions = property(lambda self: tuple(self._loaded))
    export_names = property(lambda self: frozenset(self._exports) | frozenset(self._modules))

    def _compile_backend(self) -> Any:
        if "register_compile_backend" not in self._backend.__dict__:
            return None
        return getattr(sys.modules.get(f"{self._backend.__name__}.compile"), "aurora_backend", None)

    def _snapshot(self) -> tuple[Any, ...]:
        bname = self._backend.__name__
        b_attrs = {k: self._backend.__dict__.get(k, _UNSET) for k in LEGACY_TRAINING_EXPORTS | LEGACY_TRAINING_MODULES}
        s_mods = {f"{bname}.{m}": sys.modules.get(f"{bname}.{m}", _UNSET) for m in LEGACY_TRAINING_MODULES}
        cb = self._compile_backend()
        natives = {
            sub: (nat, {a: nat.__dict__.get(a, _UNSET) for a in allowed}, list(nat.__all__) if isinstance(getattr(nat, "__all__", None), list) else None)
            for sub, allowed in NATIVE_SUBMODULE_EXTENSIONS.items() if (nat := sys.modules.get(f"{bname}.{sub}")) is not None
        }
        return (self._owner, dict(self._exports), dict(self._modules), b_attrs, s_mods, getattr(cb, "training_init", _UNSET) if cb is not None else _UNSET, natives)

    def _restore(self, snap: tuple[Any, ...]) -> None:
        bname = self._backend.__name__
        self._owner, self._exports, self._modules, b_attrs, s_mods, c_init, natives = snap
        for target_dict, saved in ((self._backend.__dict__, b_attrs), (sys.modules, s_mods)):
            for k, prev in saved.items():
                target_dict.pop(k, None) if prev is _UNSET else target_dict.__setitem__(k, prev)
        if (cb := self._compile_backend()) is not None:
            if c_init is _UNSET and hasattr(cb, "training_init"):
                delattr(cb, "training_init")
            elif c_init is not _UNSET:
                cb.training_init = c_init
        for sub, allowed in NATIVE_SUBMODULE_EXTENSIONS.items():
            if sub in natives:
                nat, prev_attrs, prev_all = natives[sub]
                for a, prev in prev_attrs.items():
                    nat.__dict__.pop(a, None) if prev is _UNSET else nat.__dict__.__setitem__(a, prev)
                if prev_all is not None and isinstance(getattr(nat, "__all__", None), list):
                    nat.__all__[:] = prev_all
            elif (nat := sys.modules.get(f"{bname}.{sub}")) is not None:
                for a in allowed:
                    nat.__dict__.pop(a, None)
                if isinstance(getattr(nat, "__all__", None), list):
                    nat.__all__[:] = [a for a in nat.__all__ if a not in allowed]

    def _record_error(self, name: str, value: str, group: str, exc: BaseException, dist: str | None = None) -> None:
        self._errors.append(ExtensionLoadError(name, value, group, type(exc).__name__, str(exc), dist))
        src = f" from {dist!r}" if dist else ""
        _warn_isolated(f"Ignoring failed optional {self._backend.__name__} extension {name!r} ({value!r}){src} in {group!r}: {type(exc).__name__}: {exc}")

    def register_training_api(
        self, package: Any, *, modules: Iterable[ModuleType] = (),
        extensions: Iterable[ModuleType] = (), compiler_init: Any = None, exports: Any = None,
    ) -> None:
        """Validate and publish scoped legacy training aliases without shadowing backend APIs."""
        bname, pkg_name = self._backend.__name__, getattr(package, "__name__", None)
        if not _is_dotted(pkg_name) or _in_pkg(pkg_name, bname):
            raise ValueError(f"Invalid training extension package {package!r}")
        if self._owner is not None and self._owner != pkg_name:
            raise RuntimeError(f"Training API already registered by {self._owner!r}; refusing {pkg_name!r}")
        if compiler_init is not None and not callable(compiler_init):
            raise TypeError(f"compiler_init must be callable or None, got {type(compiler_init).__name__}")
        raw_exports = getattr(package, "__all__", ()) if exports is None else exports
        if isinstance(raw_exports, (str, bytes)):
            raise TypeError("exports must be an iterable of names, not a string")
        parsed_exports: dict[str, tuple[ModuleType, str]] = {}
        for name in raw_exports:
            if not isinstance(name, str) or name not in LEGACY_TRAINING_EXPORTS or (name in self._backend.__dict__ and name not in self._exports and name not in self._modules):
                raise ValueError(f"Unsupported or conflicting {bname} compatibility export {name!r}")
            parsed_exports[name] = (package, name)
        parsed_modules: dict[str, ModuleType] = {}
        for mod in modules:
            if not isinstance(mod, ModuleType) or not _is_dotted(mod.__name__) or not _in_pkg(mod.__name__, pkg_name) or (short := mod.__name__.rsplit(".", 1)[-1]) not in LEGACY_TRAINING_MODULES:
                raise ValueError(f"Unsupported {bname} legacy module alias {mod!r}")
            parsed_modules[short] = mod
        parsed_exts: list[tuple[str, ModuleType, tuple[str, ...]]] = []
        for ext in extensions:
            if not isinstance(ext, ModuleType) or not _is_dotted(ext.__name__) or not _in_pkg(ext.__name__, pkg_name):
                raise ValueError(f"Native submodule extension must belong to {pkg_name!r}, got {ext!r}")
            short = ext.__name__.rsplit(".", 1)[-1]
            allowed, attrs = NATIVE_SUBMODULE_EXTENSIONS.get(short), tuple(dict.fromkeys(getattr(ext, "__all__", ())))
            if allowed is None or any(not isinstance(a, str) or a not in allowed for a in attrs):
                raise ValueError(f"Unsupported native submodule extension {bname}.{short}: {attrs!r}")
            parsed_exts.append((short, ext, attrs))

        snap = self._snapshot()
        try:
            self._owner = pkg_name
            self._exports.update(parsed_exports)
            for short, mod in parsed_modules.items():
                self._modules[short] = sys.modules[f"{bname}.{short}"] = mod
                if short == "_training":
                    setattr(self._backend, short, mod)
            for short, ext, attrs in parsed_exts:
                try:
                    native = importlib.import_module(f"{bname}.{short}")
                except ImportError:
                    continue
                resolved = [(a, getattr(ext, a)) for a in attrs]
                for a, val in resolved:
                    if (prev := native.__dict__.get(a, _UNSET)) is not _UNSET and prev is not val:
                        raise RuntimeError(f"Refusing to overwrite native {bname}.{short}.{a}")
                native_all = getattr(native, "__all__", None)
                for a, val in resolved:
                    setattr(native, a, val)
                    if isinstance(native_all, list) and a not in native_all:
                        native_all.append(a)
            if compiler_init is not None and (cb := self._compile_backend()) is not None:
                cb.training_init = compiler_init
        except Exception:
            self._restore(snap)
            raise

    def resolve_attr(self, name: str) -> tuple[bool, Any]:
        if name in self._modules:
            val = self._modules[name]
        elif name in self._exports:
            val = getattr(*self._exports[name])
        else:
            return False, None
        setattr(self._backend, name, val)
        return True, val

    def load_extensions(self, *, entries: Iterable[Any] | None = None, group: str = EXTENSION_ENTRY_POINT_GROUP) -> tuple[str, ...]:
        """Discover and load optional extensions with per-entry failure isolation."""
        try:
            discovered = list(importlib.import_module("importlib.metadata").entry_points(group=group) if entries is None else entries)
        except Exception as exc:
            self._record_error("<discovery>", group, group, exc)
            return ()
        bname, newly_loaded = self._backend.__name__, []
        for entry in discovered:
            name, value = _safe_str(entry, "name", "<unknown>"), _safe_str(entry, "value", "<invalid>")
            dist = _safe_str(getattr(entry, "dist", None), "name", "") or None
            if (name, value) in self._attempted:
                continue
            self._attempted.add((name, value))
            snap = None
            try:
                mod_name, attr_name = entry.module, entry.attr
                if not _is_dotted(mod_name) or _in_pkg(mod_name, bname):
                    raise ValueError(f"Invalid extension target {mod_name!r} in {name!r} ({value!r})")
                parts = mod_name.split(".")
                if any(sys.modules.get(".".join(parts[:i]), _UNSET) is None for i in range(1, len(parts) + 1)):
                    continue
                existing = sys.modules.get(mod_name)
                if existing is not None and (attr_name is None or getattr(getattr(existing, "__spec__", None), "_initializing", False)):
                    continue
                snap = self._snapshot()
                entry.load()
                self._loaded.append(name)
                newly_loaded.append(name)
            except Exception as exc:
                if snap is not None:
                    self._restore(snap)
                self._record_error(name, value, group, exc, dist)
        return tuple(newly_loaded)
